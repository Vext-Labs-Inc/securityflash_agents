"""
VEXT Brain - Heterogeneous GNN (#15)

Heterogeneous graph neural network that handles multiple node
and edge types in the attack technique graph (e.g., technique,
target, vulnerability, tool nodes with different relation types).

Integrates with: technique_graph_gnn.py — heterogeneous graph backend.

Usage:
    hgnn = HeterogeneousGNN(node_types={"technique": 64, "target": 32})
    embeddings = hgnn.forward(node_features, edge_index, edge_types)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_NODE_TYPES = {
    "technique": 64,
    "target": 32,
    "vulnerability": 48,
    "tool": 24,
}

DEFAULT_EDGE_TYPES = [
    "technique_to_target",
    "technique_to_vulnerability",
    "tool_to_technique",
    "target_to_vulnerability",
    "technique_to_technique",
]


class HeteroMessageLayer:
    """Message passing layer for heterogeneous graphs."""

    def __init__(
        self,
        edge_type: str,
        src_dim: int,
        dst_dim: int,
        out_dim: int,
    ):
        self.edge_type = edge_type
        s = np.sqrt(2.0 / src_dim)
        self.W_msg = np.random.randn(out_dim, src_dim).astype(np.float32) * s
        self.W_self = np.random.randn(out_dim, dst_dim).astype(np.float32) * np.sqrt(2.0 / dst_dim)
        self.bias = np.zeros(out_dim, dtype=np.float32)

    def forward(
        self,
        src_features: np.ndarray,
        dst_features: np.ndarray,
        src_indices: np.ndarray,
        dst_indices: np.ndarray,
        n_dst: int,
    ) -> np.ndarray:
        """Aggregate messages from src to dst nodes."""
        out_dim = self.W_msg.shape[0]
        agg = np.zeros((n_dst, out_dim), dtype=np.float32)
        counts = np.zeros(n_dst, dtype=np.float32)

        for i in range(len(src_indices)):
            src = int(src_indices[i])
            dst = int(dst_indices[i])
            if src < len(src_features) and dst < n_dst:
                msg = self.W_msg @ src_features[src]
                agg[dst] += msg
                counts[dst] += 1

        # Normalize by degree
        counts = np.maximum(counts, 1)[:, None]
        agg /= counts

        # Self-loop + aggregated messages
        result = np.zeros((n_dst, out_dim), dtype=np.float32)
        for i in range(min(n_dst, len(dst_features))):
            result[i] = self.W_self @ dst_features[i] + agg[i] + self.bias

        return result


class HeterogeneousGNN:
    """
    R-GCN style heterogeneous graph neural network.

    Maintains separate message functions per edge type,
    then aggregates across types for each node.
    """

    def __init__(
        self,
        node_types: Optional[Dict[str, int]] = None,
        edge_types: Optional[List[str]] = None,
        hidden_dim: int = 64,
        output_dim: int = 64,
        n_layers: int = 2,
        lr: float = 1e-3,
    ):
        self.node_types = node_types or DEFAULT_NODE_TYPES
        self.edge_types = edge_types or DEFAULT_EDGE_TYPES
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.lr = lr

        # Projection layers: map each node type to hidden_dim
        self.projections = {}
        for ntype, dim in self.node_types.items():
            s = np.sqrt(2.0 / dim)
            self.projections[ntype] = {
                "W": np.random.randn(hidden_dim, dim).astype(np.float32) * s,
                "b": np.zeros(hidden_dim, dtype=np.float32),
            }

        # Message layers per edge type
        self.message_layers = {}
        for etype in self.edge_types:
            self.message_layers[etype] = HeteroMessageLayer(
                edge_type=etype,
                src_dim=hidden_dim,
                dst_dim=hidden_dim,
                out_dim=hidden_dim,
            )

        # Output projection
        s_h = np.sqrt(2.0 / hidden_dim)
        self.W_out = np.random.randn(output_dim, hidden_dim).astype(np.float32) * s_h
        self.b_out = np.zeros(output_dim, dtype=np.float32)

        self._n_updates = 0

    def project_nodes(
        self, node_features: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """Project all node types to shared hidden dimension."""
        projected = {}
        for ntype, features in node_features.items():
            if ntype in self.projections:
                proj = self.projections[ntype]
                # (N, dim) → (N, hidden_dim)
                h = features @ proj["W"].T + proj["b"]
                projected[ntype] = np.maximum(0, h)  # ReLU
            else:
                projected[ntype] = features
        return projected

    def forward(
        self,
        node_features: Dict[str, np.ndarray],
        edges: Dict[str, Tuple[np.ndarray, np.ndarray]],
    ) -> Dict[str, np.ndarray]:
        """
        Forward pass through heterogeneous GNN.

        Args:
            node_features: {node_type: (N_type, dim)} feature matrices.
            edges: {edge_type: (src_indices, dst_indices)} edge lists.
                   Edge type format: "src_type_to_dst_type".

        Returns:
            {node_type: (N_type, output_dim)} node embeddings.
        """
        # Project to shared space
        h = self.project_nodes(node_features)

        # Message passing per edge type
        aggregated = {ntype: np.zeros_like(feat) for ntype, feat in h.items()}
        type_counts = {ntype: np.zeros(len(feat)) for ntype, feat in h.items()}

        for etype, (src_idx, dst_idx) in edges.items():
            if etype not in self.message_layers:
                continue

            # Parse src/dst types from edge type name
            parts = etype.split("_to_")
            if len(parts) != 2:
                continue
            src_type, dst_type = parts[0], parts[1]

            if src_type not in h or dst_type not in h:
                continue

            layer = self.message_layers[etype]
            n_dst = len(h[dst_type])
            msgs = layer.forward(h[src_type], h[dst_type], src_idx, dst_idx, n_dst)

            aggregated[dst_type] += msgs
            for d in dst_idx:
                if int(d) < n_dst:
                    type_counts[dst_type][int(d)] += 1

        # Combine self + aggregated
        output = {}
        for ntype in h:
            counts = np.maximum(type_counts[ntype], 1)[:, None]
            combined = h[ntype] + aggregated[ntype] / counts
            combined = np.maximum(0, combined)  # ReLU

            # Output projection
            out = combined @ self.W_out.T + self.b_out
            output[ntype] = out

        return output

    def get_unified_embeddings(
        self,
        node_features: Dict[str, np.ndarray],
        edges: Dict[str, Tuple[np.ndarray, np.ndarray]],
    ) -> np.ndarray:
        """Get all node embeddings concatenated into single matrix."""
        embeddings = self.forward(node_features, edges)
        all_embeds = []
        for ntype in sorted(embeddings.keys()):
            all_embeds.append(embeddings[ntype])
        if all_embeds:
            return np.concatenate(all_embeds, axis=0)
        return np.zeros((0, self.output_dim), dtype=np.float32)

    def get_stats(self) -> Dict[str, float]:
        stats = {
            "n_updates": self._n_updates,
            "n_node_types": len(self.node_types),
            "n_edge_types": len(self.edge_types),
            "output_norm": float(np.linalg.norm(self.W_out)),
        }
        for ntype, proj in self.projections.items():
            stats[f"proj_norm_{ntype}"] = float(np.linalg.norm(proj["W"]))
        return stats

    def save(self, path: str):
        data = {"W_out": self.W_out, "b_out": self.b_out}
        for ntype, proj in self.projections.items():
            data[f"proj_{ntype}_W"] = proj["W"]
            data[f"proj_{ntype}_b"] = proj["b"]
        for etype, layer in self.message_layers.items():
            data[f"msg_{etype}_W_msg"] = layer.W_msg
            data[f"msg_{etype}_W_self"] = layer.W_self
            data[f"msg_{etype}_bias"] = layer.bias
        np.savez(path, **data)

    def load(self, path: str):
        d = np.load(path)
        self.W_out, self.b_out = d["W_out"], d["b_out"]
        for ntype in self.projections:
            if f"proj_{ntype}_W" in d:
                self.projections[ntype]["W"] = d[f"proj_{ntype}_W"]
                self.projections[ntype]["b"] = d[f"proj_{ntype}_b"]
        for etype in self.message_layers:
            if f"msg_{etype}_W_msg" in d:
                self.message_layers[etype].W_msg = d[f"msg_{etype}_W_msg"]
                self.message_layers[etype].W_self = d[f"msg_{etype}_W_self"]
                self.message_layers[etype].bias = d[f"msg_{etype}_bias"]
