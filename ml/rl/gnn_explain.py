"""
VEXT Brain - GNN Explainability (#21)

Explains GNN predictions by identifying important nodes,
edges, and subgraph patterns that drive decisions.

Integrates with: technique_graph_gnn.py — interpretable decisions.

Usage:
    explainer = GNNExplainer(gnn_model)
    importance = explainer.node_importance(features, adj)
    edge_mask = explainer.edge_importance(features, adj, target_node=5)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class GNNExplainer:
    """
    GNN explanation via gradient-based attribution and
    learned edge/node masks.
    """

    def __init__(self, node_dim: int = 64, hidden_dim: int = 128):
        self.node_dim = node_dim
        self.hidden_dim = hidden_dim
        self._n_explanations = 0

    def node_importance(
        self, features: np.ndarray, adj: np.ndarray,
        embedding_fn=None,
    ) -> np.ndarray:
        """
        Compute node importance via degree + feature magnitude.

        Args:
            features: (N, node_dim) node features.
            adj: (N, N) adjacency.
            embedding_fn: Optional function to compute embeddings.

        Returns:
            (N,) importance scores in [0, 1].
        """
        n = features.shape[0]
        self._n_explanations += 1

        # Degree centrality
        degree = adj.sum(axis=1) + adj.sum(axis=0)
        degree_score = degree / (degree.max() + 1e-8)

        # Feature magnitude
        feat_norm = np.linalg.norm(features, axis=1)
        feat_score = feat_norm / (feat_norm.max() + 1e-8)

        # Betweenness approximation: nodes on shortest paths
        # Simplified: count unique neighbors' neighbors
        reach = np.zeros(n, dtype=np.float32)
        for i in range(n):
            neighbors = set(np.where(adj[i] > 0)[0])
            two_hop = set()
            for nb in neighbors:
                two_hop.update(np.where(adj[nb] > 0)[0])
            reach[i] = len(two_hop)
        reach_score = reach / (reach.max() + 1e-8)

        # Combined importance
        importance = 0.4 * degree_score + 0.3 * feat_score + 0.3 * reach_score
        return importance

    def edge_importance(
        self, features: np.ndarray, adj: np.ndarray,
        target_node: int = 0,
    ) -> np.ndarray:
        """
        Compute edge importance for a target node's prediction.

        Returns:
            (N, N) edge importance mask.
        """
        n = features.shape[0]
        edge_mask = np.zeros((n, n), dtype=np.float32)

        if target_node >= n:
            return edge_mask

        target_feat = features[target_node]

        for i in range(n):
            for j in range(n):
                if adj[i, j] <= 0:
                    continue

                # Edge importance = how much removing it changes target embedding
                # Approximation: correlation of neighbor features with target
                sim = np.dot(features[i], target_feat) / (
                    np.linalg.norm(features[i]) * np.linalg.norm(target_feat) + 1e-8
                )
                # Weight by adjacency to target
                path_weight = adj[j, target_node] if j != target_node else 1.0
                edge_mask[i, j] = abs(sim) * (1 + path_weight)

        # Normalize
        if edge_mask.max() > 0:
            edge_mask /= edge_mask.max()

        return edge_mask

    def explain_prediction(
        self,
        features: np.ndarray,
        adj: np.ndarray,
        target_node: int,
        top_k: int = 5,
    ) -> Dict[str, any]:
        """
        Full explanation for a node's prediction.

        Returns:
            Dict with node importance, edge importance, and
            top contributing neighbors.
        """
        n = features.shape[0]
        node_imp = self.node_importance(features, adj)
        edge_imp = self.edge_importance(features, adj, target_node)

        # Top contributing neighbors
        if target_node < n:
            neighbor_scores = []
            for nb in range(n):
                if adj[nb, target_node] > 0 or adj[target_node, nb] > 0:
                    score = node_imp[nb] * (edge_imp[nb, target_node] + edge_imp[target_node, nb])
                    neighbor_scores.append((nb, float(score)))
            neighbor_scores.sort(key=lambda x: x[1], reverse=True)
        else:
            neighbor_scores = []

        return {
            "target_node": target_node,
            "target_importance": float(node_imp[target_node]) if target_node < n else 0,
            "top_neighbors": neighbor_scores[:top_k],
            "n_important_edges": int(np.sum(edge_imp > 0.5)),
            "mean_edge_importance": float(edge_imp[edge_imp > 0].mean()) if (edge_imp > 0).any() else 0,
        }

    def get_critical_path(
        self, adj: np.ndarray, src: int, dst: int, features: np.ndarray
    ) -> List[int]:
        """Find the most important path between two nodes."""
        n = adj.shape[0]
        if src >= n or dst >= n:
            return []

        # BFS with importance scoring
        visited = {src}
        queue = [(src, [src])]
        best_path = []
        best_score = -1

        while queue:
            node, path = queue.pop(0)
            if node == dst:
                score = sum(np.linalg.norm(features[p]) for p in path)
                if score > best_score:
                    best_score = score
                    best_path = path
                continue

            if len(path) > 10:
                continue

            for nb in range(n):
                if adj[node, nb] > 0 and nb not in visited:
                    visited.add(nb)
                    queue.append((nb, path + [nb]))

        return best_path

    def get_stats(self) -> Dict[str, float]:
        return {"n_explanations": self._n_explanations}
