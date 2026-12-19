"""
VEXT Brain - Runtime Technique Graph

Maintains an in-memory technique graph during live pentesting runs
for real-time GNN inference. Each action the agent takes adds a node;
each adaptation adds an edge.

Produces endpoint embeddings that feed into the Strategist and Operator
policies for context-aware action selection.

This is the live counterpart to the Redis-based technique_graph.py
in the unified_agent — but optimized for GNN tensor operations.
"""

import logging
import time
from typing import Dict, List, Optional, Any

import numpy as np

logger = logging.getLogger(__name__)


class RuntimeTechniqueGraph:
    """
    In-memory technique graph for GNN inference during a run.

    Tracks:
      - Nodes: every tool execution (action + outcome)
      - Edges: adaptation chains (parent → child)
      - Endpoint assignments: which nodes belong to which endpoint

    Usage:
        graph = RuntimeTechniqueGraph()
        graph.add_action(action_type, tool, target, success, ...)
        embeddings = graph.get_endpoint_embeddings(gnn_model)
    """

    def __init__(self, run_id: str = ""):
        self.run_id = run_id
        self._nodes: List[Dict[str, Any]] = []
        self._edges: List[Dict[str, Any]] = []
        self._node_id_counter = 0

        # Index: endpoint → list of node indices
        self._endpoint_nodes: Dict[str, List[int]] = {}

        # Index: node_id → parent_node_id (for adaptation chains)
        self._parent_map: Dict[str, str] = {}

        # Cached tensors (invalidated on update)
        self._tensor_cache = None
        self._embedding_cache = None
        self._cache_version = 0
        self._last_computed_version = -1

    @property
    def num_nodes(self) -> int:
        return len(self._nodes)

    @property
    def num_edges(self) -> int:
        return len(self._edges)

    @property
    def num_endpoints(self) -> int:
        return len(self._endpoint_nodes)

    def add_action(
        self,
        action_type: str,
        command_id: str,
        target_endpoint: str = "",
        success: bool = False,
        failure_class: Optional[str] = None,
        adaptation_round: int = 0,
        http_status: Optional[int] = None,
        execution_time_sec: float = 0.0,
        parent_node_id: Optional[str] = None,
    ) -> str:
        """
        Add an action node to the technique graph.

        Args:
            action_type: cli_tool, browser, shell, etc.
            command_id: Tool identifier (e.g., "vuln.sqli").
            target_endpoint: Target URL/endpoint.
            success: Whether the action succeeded.
            failure_class: Failure classification (WAF_BLOCK, etc.).
            adaptation_round: Which adaptation attempt this is.
            http_status: HTTP response status code.
            execution_time_sec: Execution duration.
            parent_node_id: Parent node (for adaptation edges).

        Returns:
            Node ID of the added node.
        """
        node_id = f"rt_{self._node_id_counter}"
        self._node_id_counter += 1

        node = {
            "node_id": node_id,
            "action_type": action_type,
            "command_id": command_id,
            "target_endpoint": target_endpoint,
            "success": success,
            "failure_class": failure_class,
            "adaptation_round": adaptation_round,
            "http_status": http_status,
            "execution_time_sec": execution_time_sec,
        }
        self._nodes.append(node)

        # Track endpoint assignment
        if target_endpoint:
            if target_endpoint not in self._endpoint_nodes:
                self._endpoint_nodes[target_endpoint] = []
            self._endpoint_nodes[target_endpoint].append(len(self._nodes) - 1)

        # Add adaptation edge
        if parent_node_id is not None:
            reason = "adaptation"
            if failure_class == "WAF_BLOCK":
                reason = "bypass"
            elif adaptation_round > 0:
                reason = "retry"

            self._edges.append({
                "from_id": parent_node_id,
                "to_id": node_id,
                "reason": reason,
                "confidence_delta": 0.0,
            })
            self._parent_map[node_id] = parent_node_id

        # Invalidate cache
        self._cache_version += 1

        return node_id

    def get_graph_data(self) -> Any:
        """
        Convert to TechniqueGraphData for GNN inference.

        Returns:
            TechniqueGraphData instance.
        """
        from ml.rl.technique_graph_gnn import TechniqueGraphData, GraphNode, GraphEdge

        nodes = [
            GraphNode(
                node_id=n["node_id"],
                action_type=n["action_type"],
                command_id=n["command_id"],
                target_endpoint=n["target_endpoint"],
                success=n["success"],
                failure_class=n["failure_class"],
                adaptation_round=n["adaptation_round"],
                http_status=n["http_status"],
                execution_time_sec=n["execution_time_sec"],
            )
            for n in self._nodes
        ]

        edges = [
            GraphEdge(
                from_id=e["from_id"],
                to_id=e["to_id"],
                reason=e["reason"],
                confidence_delta=e["confidence_delta"],
            )
            for e in self._edges
        ]

        return TechniqueGraphData(nodes=nodes, edges=edges, run_id=self.run_id)

    def get_graph_tensors(self):
        """
        Get tensor representation for GNN forward pass.

        Returns cached tensors if graph hasn't changed.

        Returns:
            (node_features, edge_index, edge_features, node_id_to_idx)
        """
        if self._cache_version == self._last_computed_version and self._tensor_cache is not None:
            return self._tensor_cache

        from ml.rl.technique_graph_gnn import build_graph_tensors

        graph_data = self.get_graph_data()
        tensors = build_graph_tensors(graph_data)

        self._tensor_cache = tensors
        self._last_computed_version = self._cache_version
        return tensors

    def get_endpoint_embeddings(self, gnn_model) -> Dict[str, np.ndarray]:
        """
        Run GNN inference and return per-endpoint embeddings.

        Args:
            gnn_model: TechniqueGraphGNN instance (eval mode).

        Returns:
            Dict mapping endpoint → embedding (128-dim numpy array).
        """
        import torch
        from ml.rl.technique_graph_gnn import get_endpoint_assignments

        if self.num_nodes == 0:
            return {}

        node_features, edge_index, edge_features, node_id_to_idx = self.get_graph_tensors()

        # Build endpoint assignments
        graph_data = self.get_graph_data()
        ep_assignments = get_endpoint_assignments(graph_data, node_id_to_idx)

        with torch.no_grad():
            node_emb, ep_emb, graph_emb = gnn_model(
                node_features, edge_index, ep_assignments,
            )

        # Convert to numpy
        return {ep: emb.numpy() for ep, emb in ep_emb.items()}

    def get_graph_embedding(self, gnn_model) -> Optional[np.ndarray]:
        """
        Run GNN inference and return global graph embedding.

        Args:
            gnn_model: TechniqueGraphGNN instance.

        Returns:
            Global graph embedding (128-dim numpy array) or None.
        """
        import torch

        if self.num_nodes == 0:
            return None

        node_features, edge_index, _, _ = self.get_graph_tensors()

        with torch.no_grad():
            _, _, graph_emb = gnn_model(node_features, edge_index)

        return graph_emb.numpy()

    def get_endpoint_stats(self) -> Dict[str, Dict[str, Any]]:
        """
        Get per-endpoint statistics for state encoding.

        Returns:
            Dict of endpoint → {action_count, success_count, failure_classes, ...}
        """
        stats = {}
        for ep, node_indices in self._endpoint_nodes.items():
            nodes = [self._nodes[i] for i in node_indices]
            success_count = sum(1 for n in nodes if n["success"])
            failure_classes = {}
            for n in nodes:
                fc = n.get("failure_class")
                if fc:
                    failure_classes[fc] = failure_classes.get(fc, 0) + 1

            stats[ep] = {
                "action_count": len(nodes),
                "success_count": success_count,
                "success_rate": success_count / len(nodes) if nodes else 0,
                "failure_classes": failure_classes,
                "has_waf_block": "WAF_BLOCK" in failure_classes,
                "tools_used": list(set(n["command_id"] for n in nodes)),
            }
        return stats

    def reset(self):
        """Clear the graph for a new run."""
        self._nodes.clear()
        self._edges.clear()
        self._endpoint_nodes.clear()
        self._parent_map.clear()
        self._node_id_counter = 0
        self._tensor_cache = None
        self._embedding_cache = None
        self._cache_version = 0
        self._last_computed_version = -1
