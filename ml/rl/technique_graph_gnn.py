"""
VEXT Brain - Technique Graph GNN

GraphSAGE model that learns attack path patterns from technique_nodes + technique_edges.

Each run produces a directed graph where:
  - Nodes = technique attempts (tool + target + outcome)
  - Edges = adaptations (parent → child with reason)

The GNN produces:
  - Per-endpoint embeddings: encode "what has been tried on this endpoint and what worked"
  - Global graph embedding: encode "overall attack progress and patterns in this run"

These embeddings feed into both the Strategist and Operator policies.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple

from ml.rl.state_encoder import (
    ACTION_TYPE_TO_IDX, NUM_ACTION_TYPES,
    ACTION_TO_IDX, NUM_ACTIONS,
    FAILURE_TO_IDX, NUM_FAILURE_CLASSES,
)


# ── Constants ────────────────────────────────────────────────────────────────

NODE_FEATURE_DIM = 55  # Raw node feature size
EDGE_FEATURE_DIM = 9   # Raw edge feature size
GNN_HIDDEN_DIM = 128   # Hidden dimension for GNN layers
GNN_OUTPUT_DIM = 128   # Output embedding dimension
NUM_GNN_LAYERS = 3
GNN_DROPOUT = 0.1

# Edge reason vocabulary
EDGE_REASONS = ["adaptation", "bypass", "escalation", "retry", "fallback", "pivot", "chain", "unknown"]
REASON_TO_IDX = {r: i for i, r in enumerate(EDGE_REASONS)}

# HTTP status buckets
HTTP_BUCKETS = ["1xx", "2xx", "3xx", "4xx", "5xx"]


# ── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class GraphNode:
    """A single technique attempt in the graph."""
    node_id: str
    action_type: str = "cli_tool"
    command_id: str = ""
    target_endpoint: str = ""
    success: bool = False
    failure_class: Optional[str] = None
    adaptation_round: int = 0
    http_status: Optional[int] = None
    execution_time_sec: float = 0.0
    validation_outcome: Optional[str] = None  # VALIDATED, FALSE_POSITIVE, None


@dataclass
class GraphEdge:
    """An adaptation relationship between two technique attempts."""
    from_id: str
    to_id: str
    reason: str = "adaptation"
    confidence_delta: float = 0.0


@dataclass
class TechniqueGraphData:
    """Complete technique graph for a run."""
    nodes: List[GraphNode] = field(default_factory=list)
    edges: List[GraphEdge] = field(default_factory=list)
    run_id: Optional[str] = None


# ── Feature Encoding ─────────────────────────────────────────────────────────

def encode_node_features(node: GraphNode) -> np.ndarray:
    """
    Encode a GraphNode into a fixed-dimension feature vector.

    Returns:
        np.ndarray of shape (NODE_FEATURE_DIM,)
    """
    features = []

    # Action type one-hot (6)
    at_vec = np.zeros(NUM_ACTION_TYPES, dtype=np.float32)
    if node.action_type in ACTION_TYPE_TO_IDX:
        at_vec[ACTION_TYPE_TO_IDX[node.action_type]] = 1.0
    features.append(at_vec)

    # Command ID embedding (32-dim, will be learned; for now use hash-based)
    cmd_vec = np.zeros(32, dtype=np.float32)
    if node.command_id in ACTION_TO_IDX:
        idx = ACTION_TO_IDX[node.command_id]
        # Deterministic pseudo-embedding from index
        for d in range(32):
            cmd_vec[d] = np.sin(idx * (d + 1) * 0.1)
    features.append(cmd_vec)

    # Success (1)
    features.append(np.array([1.0 if node.success else 0.0], dtype=np.float32))

    # Failure class one-hot (9)
    fc_vec = np.zeros(NUM_FAILURE_CLASSES, dtype=np.float32)
    if node.failure_class and node.failure_class.upper() in FAILURE_TO_IDX:
        fc_vec[FAILURE_TO_IDX[node.failure_class.upper()]] = 1.0
    features.append(fc_vec)

    # Adaptation round normalized (1)
    features.append(np.array([min(node.adaptation_round / 5.0, 1.0)], dtype=np.float32))

    # HTTP status bucket one-hot (5)
    http_vec = np.zeros(5, dtype=np.float32)
    if node.http_status:
        bucket = min(node.http_status // 100 - 1, 4)
        if 0 <= bucket < 5:
            http_vec[bucket] = 1.0
    features.append(http_vec)

    # Execution time log-scaled (1)
    features.append(np.array([
        min(np.log1p(node.execution_time_sec) / 5.0, 1.0)
    ], dtype=np.float32))

    return np.concatenate(features)


def encode_edge_features(edge: GraphEdge) -> np.ndarray:
    """
    Encode a GraphEdge into a fixed-dimension feature vector.

    Returns:
        np.ndarray of shape (EDGE_FEATURE_DIM,)
    """
    features = []

    # Reason one-hot (8)
    reason_vec = np.zeros(len(EDGE_REASONS), dtype=np.float32)
    reason_key = edge.reason.lower() if edge.reason else "unknown"
    if reason_key in REASON_TO_IDX:
        reason_vec[REASON_TO_IDX[reason_key]] = 1.0
    else:
        reason_vec[REASON_TO_IDX["unknown"]] = 1.0
    features.append(reason_vec)

    # Confidence delta (1)
    features.append(np.array([edge.confidence_delta], dtype=np.float32))

    return np.concatenate(features)


def build_graph_tensors(
    graph_data: TechniqueGraphData,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, int]]:
    """
    Convert TechniqueGraphData into PyTorch tensors for GNN.

    Returns:
        (node_features, edge_index, edge_features, node_id_to_idx)
        - node_features: (num_nodes, NODE_FEATURE_DIM)
        - edge_index: (2, num_edges) — COO format
        - edge_features: (num_edges, EDGE_FEATURE_DIM)
        - node_id_to_idx: mapping from node_id to integer index
    """
    if not graph_data.nodes:
        return (
            torch.zeros(1, NODE_FEATURE_DIM),
            torch.zeros(2, 0, dtype=torch.long),
            torch.zeros(0, EDGE_FEATURE_DIM),
            {},
        )

    # Build node ID mapping
    node_id_to_idx = {n.node_id: i for i, n in enumerate(graph_data.nodes)}

    # Encode node features
    node_feats = np.stack([encode_node_features(n) for n in graph_data.nodes])

    # Build edge index and features
    edge_src = []
    edge_dst = []
    edge_feats = []

    for edge in graph_data.edges:
        if edge.from_id in node_id_to_idx and edge.to_id in node_id_to_idx:
            edge_src.append(node_id_to_idx[edge.from_id])
            edge_dst.append(node_id_to_idx[edge.to_id])
            edge_feats.append(encode_edge_features(edge))

    if edge_src:
        edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
        edge_features = torch.tensor(np.stack(edge_feats), dtype=torch.float32)
    else:
        edge_index = torch.zeros(2, 0, dtype=torch.long)
        edge_features = torch.zeros(0, EDGE_FEATURE_DIM)

    return (
        torch.tensor(node_feats, dtype=torch.float32),
        edge_index,
        edge_features,
        node_id_to_idx,
    )


# ── GraphSAGE Layers ─────────────────────────────────────────────────────────

class SAGEConv(nn.Module):
    """
    GraphSAGE convolution layer.

    Aggregates neighbor features via mean pooling, concatenates with
    self features, and applies linear transformation.

    Implements without PyG dependency for portability.
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        # Transform concatenation of [self_features, neighbor_aggregate]
        self.linear = nn.Linear(in_dim * 2, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(
        self,
        x: torch.Tensor,        # (num_nodes, in_dim)
        edge_index: torch.Tensor,  # (2, num_edges)
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Node feature matrix (num_nodes, in_dim)
            edge_index: COO edge index (2, num_edges)

        Returns:
            Updated node features (num_nodes, out_dim)
        """
        num_nodes = x.size(0)

        if edge_index.size(1) == 0:
            # No edges — just self-transform
            self_features = x
            neighbor_agg = torch.zeros_like(x)
            combined = torch.cat([self_features, neighbor_agg], dim=-1)
            return self.norm(self.linear(combined))

        src, dst = edge_index[0], edge_index[1]

        # Mean aggregation of neighbor features
        # For each destination node, average features of source nodes
        neighbor_sum = torch.zeros(num_nodes, x.size(1), device=x.device)
        neighbor_count = torch.zeros(num_nodes, 1, device=x.device)

        neighbor_sum.index_add_(0, dst, x[src])
        ones = torch.ones(src.size(0), 1, device=x.device)
        neighbor_count.index_add_(0, dst, ones)

        # Avoid division by zero
        neighbor_count = neighbor_count.clamp(min=1)
        neighbor_agg = neighbor_sum / neighbor_count

        # Concatenate self + neighbor and transform
        combined = torch.cat([x, neighbor_agg], dim=-1)
        out = self.norm(self.linear(combined))

        return out


class AttentionReadout(nn.Module):
    """
    Attention-weighted global readout for graph-level embedding.

    Each node gets an attention weight, then weighted mean produces
    the global graph embedding.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Node embeddings (num_nodes, hidden_dim)

        Returns:
            Global graph embedding (hidden_dim,)
        """
        weights = self.attention(x)  # (num_nodes, 1)
        weights = F.softmax(weights, dim=0)
        return (weights * x).sum(dim=0)  # (hidden_dim,)


# ── Main GNN Model ───────────────────────────────────────────────────────────

class TechniqueGraphGNN(nn.Module):
    """
    GraphSAGE model for learning attack path patterns.

    Architecture:
        Layer 1: SAGEConv(NODE_FEATURE_DIM, 128) + ReLU + Dropout
        Layer 2: SAGEConv(128, 128) + ReLU + Dropout
        Layer 3: SAGEConv(128, 128) + ReLU

    Outputs:
        - node_embeddings: (num_nodes, 128) — per-node learned representations
        - endpoint_embeddings: dict of endpoint → (128,) — mean-pooled per endpoint
        - graph_embedding: (128,) — attention-weighted global readout
    """

    def __init__(
        self,
        node_feature_dim: int = NODE_FEATURE_DIM,
        hidden_dim: int = GNN_HIDDEN_DIM,
        output_dim: int = GNN_OUTPUT_DIM,
        num_layers: int = NUM_GNN_LAYERS,
        dropout: float = GNN_DROPOUT,
    ):
        super().__init__()

        self.input_proj = nn.Linear(node_feature_dim, hidden_dim)

        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(SAGEConv(hidden_dim, hidden_dim))

        self.dropout = nn.Dropout(dropout)
        self.readout = AttentionReadout(hidden_dim)

        # Output projection (if output_dim != hidden_dim)
        self.output_proj = (
            nn.Linear(hidden_dim, output_dim)
            if output_dim != hidden_dim
            else nn.Identity()
        )

        # Node-level prediction heads (for training objectives)
        self.success_head = nn.Linear(hidden_dim, 1)  # predict success
        self.link_pred_head = nn.Linear(hidden_dim * 2, 1)  # predict edge success

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        endpoint_assignments: Optional[Dict[str, List[int]]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        """
        Forward pass through the GNN.

        Args:
            node_features: (num_nodes, node_feature_dim)
            edge_index: (2, num_edges) COO format
            endpoint_assignments: mapping endpoint_str → [node_indices]

        Returns:
            (node_embeddings, endpoint_embeddings, graph_embedding)
            - node_embeddings: (num_nodes, output_dim)
            - endpoint_embeddings: {endpoint: (output_dim,)} dict
            - graph_embedding: (output_dim,)
        """
        # Initial projection
        x = F.relu(self.input_proj(node_features))

        # Message passing layers
        for i, conv in enumerate(self.convs):
            x_new = conv(x, edge_index)
            x_new = F.relu(x_new)
            if i < len(self.convs) - 1:
                x_new = self.dropout(x_new)
            # Residual connection after first layer
            if i > 0:
                x_new = x_new + x
            x = x_new

        node_embeddings = self.output_proj(x)

        # Per-endpoint embeddings (mean-pool nodes per endpoint)
        endpoint_embeddings = {}
        if endpoint_assignments:
            for endpoint, node_indices in endpoint_assignments.items():
                if node_indices:
                    indices = torch.tensor(node_indices, dtype=torch.long, device=x.device)
                    endpoint_embeddings[endpoint] = node_embeddings[indices].mean(dim=0)

        # Global graph embedding
        graph_embedding = self.readout(node_embeddings)
        graph_embedding = self.output_proj(graph_embedding.unsqueeze(0)).squeeze(0)

        return node_embeddings, endpoint_embeddings, graph_embedding

    def predict_success(self, node_embeddings: torch.Tensor) -> torch.Tensor:
        """Predict success probability for each node (training objective 1)."""
        return torch.sigmoid(self.success_head(node_embeddings)).squeeze(-1)

    def predict_link(
        self,
        node_embeddings: torch.Tensor,
        src_indices: torch.Tensor,
        dst_indices: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predict whether an adaptation edge will lead to success (training objective 2).

        Args:
            node_embeddings: (num_nodes, hidden_dim)
            src_indices: (num_pairs,) source node indices
            dst_indices: (num_pairs,) destination node indices

        Returns:
            (num_pairs,) success probabilities
        """
        src_emb = node_embeddings[src_indices]
        dst_emb = node_embeddings[dst_indices]
        combined = torch.cat([src_emb, dst_emb], dim=-1)
        return torch.sigmoid(self.link_pred_head(combined)).squeeze(-1)


# ── Graph Construction from DB ───────────────────────────────────────────────

def build_graph_from_db_rows(
    nodes_rows: List[Dict[str, Any]],
    edges_rows: List[Dict[str, Any]],
) -> TechniqueGraphData:
    """
    Construct TechniqueGraphData from raw database rows.

    Args:
        nodes_rows: Rows from technique_nodes table.
        edges_rows: Rows from technique_edges table.

    Returns:
        TechniqueGraphData ready for GNN processing.
    """
    nodes = []
    for row in nodes_rows:
        node = GraphNode(
            node_id=str(row.get("technique_id", row.get("id", ""))),
            action_type=row.get("action_type", "cli_tool"),
            command_id=row.get("command_id", ""),
            target_endpoint=row.get("target_endpoint", ""),
            success=bool(row.get("success", False)),
            failure_class=row.get("failure_class"),
            adaptation_round=int(row.get("adaptation_round", 0)),
            http_status=row.get("http_status"),
            execution_time_sec=float(row.get("execution_time_sec", 0)),
            validation_outcome=row.get("validation_outcome"),
        )
        nodes.append(node)

    edges = []
    for row in edges_rows:
        edge = GraphEdge(
            from_id=str(row.get("from_technique", "")),
            to_id=str(row.get("to_technique", "")),
            reason=row.get("reason", "adaptation"),
            confidence_delta=float(row.get("confidence_delta", 0)),
        )
        edges.append(edge)

    run_id = nodes_rows[0].get("run_id") if nodes_rows else None

    return TechniqueGraphData(nodes=nodes, edges=edges, run_id=str(run_id) if run_id else None)


def get_endpoint_assignments(
    graph_data: TechniqueGraphData,
    node_id_to_idx: Dict[str, int],
) -> Dict[str, List[int]]:
    """
    Group node indices by target endpoint.

    Args:
        graph_data: The technique graph.
        node_id_to_idx: Mapping from node_id to tensor index.

    Returns:
        Dict mapping endpoint string to list of node indices.
    """
    assignments: Dict[str, List[int]] = {}
    for node in graph_data.nodes:
        ep = node.target_endpoint
        if ep and node.node_id in node_id_to_idx:
            if ep not in assignments:
                assignments[ep] = []
            assignments[ep].append(node_id_to_idx[node.node_id])
    return assignments
