"""
VEXT Brain - Graph Pooling (#20)

Hierarchical graph pooling for producing fixed-size graph
representations from variable-size attack technique graphs.

Integrates with: technique_graph_gnn.py — graph-level embeddings.

Usage:
    pool = GraphPooling(node_dim=64, output_dim=128)
    graph_emb = pool.forward(node_features, adjacency)
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class GraphPooling:
    """
    Multi-strategy graph pooling.

    Supports: mean, max, attention-weighted, and DiffPool-style
    hierarchical pooling.
    """

    def __init__(
        self,
        node_dim: int = 64,
        output_dim: int = 128,
        strategy: str = "attention",
        n_clusters: int = 8,
        lr: float = 1e-3,
    ):
        self.node_dim = node_dim
        self.output_dim = output_dim
        self.strategy = strategy
        self.n_clusters = n_clusters
        self.lr = lr

        # Attention pooling parameters
        s = np.sqrt(2.0 / node_dim)
        self.W_attn = np.random.randn(1, node_dim).astype(np.float32) * s
        self.b_attn = np.zeros(1, dtype=np.float32)

        # DiffPool cluster assignment
        self.W_cluster = np.random.randn(n_clusters, node_dim).astype(np.float32) * s
        self.b_cluster = np.zeros(n_clusters, dtype=np.float32)

        # Output MLP
        pool_dim = node_dim if strategy != "diffpool" else n_clusters * node_dim
        so = np.sqrt(2.0 / pool_dim)
        self.W_out = np.random.randn(output_dim, min(pool_dim, 1024)).astype(np.float32) * so
        self.b_out = np.zeros(output_dim, dtype=np.float32)

        self._n_calls = 0

    def forward(
        self, node_features: np.ndarray, adj: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Pool node features into a graph-level embedding.

        Args:
            node_features: (N, node_dim) node features.
            adj: (N, N) adjacency (needed for diffpool).

        Returns:
            (output_dim,) graph embedding.
        """
        if len(node_features) == 0:
            return np.zeros(self.output_dim, dtype=np.float32)

        self._n_calls += 1

        if self.strategy == "mean":
            pooled = self._mean_pool(node_features)
        elif self.strategy == "max":
            pooled = self._max_pool(node_features)
        elif self.strategy == "attention":
            pooled = self._attention_pool(node_features)
        elif self.strategy == "diffpool":
            pooled = self._diff_pool(node_features, adj)
        elif self.strategy == "combined":
            pooled = self._combined_pool(node_features)
        else:
            pooled = self._mean_pool(node_features)

        # Project to output dim
        if len(pooled) > self.W_out.shape[1]:
            pooled = pooled[:self.W_out.shape[1]]
        elif len(pooled) < self.W_out.shape[1]:
            pooled = np.pad(pooled, (0, self.W_out.shape[1] - len(pooled)))

        out = self.W_out @ pooled + self.b_out
        return out

    def _mean_pool(self, features: np.ndarray) -> np.ndarray:
        """Simple mean pooling."""
        return features.mean(axis=0)

    def _max_pool(self, features: np.ndarray) -> np.ndarray:
        """Max pooling over nodes."""
        return features.max(axis=0)

    def _attention_pool(self, features: np.ndarray) -> np.ndarray:
        """Attention-weighted pooling."""
        # Compute attention scores
        scores = features @ self.W_attn.T + self.b_attn  # (N, 1)
        scores = scores.flatten()

        # Softmax
        scores = scores - scores.max()
        weights = np.exp(scores)
        weights /= weights.sum() + 1e-8

        # Weighted sum
        return (features * weights[:, None]).sum(axis=0)

    def _diff_pool(
        self, features: np.ndarray, adj: Optional[np.ndarray]
    ) -> np.ndarray:
        """DiffPool-style hierarchical pooling."""
        n_nodes = features.shape[0]

        # Soft cluster assignment: S = softmax(features @ W_cluster^T)
        scores = features @ self.W_cluster.T + self.b_cluster  # (N, K)
        scores = scores - scores.max(axis=1, keepdims=True)
        S = np.exp(scores)
        S /= S.sum(axis=1, keepdims=True) + 1e-8  # (N, K)

        # Cluster features: X_pool = S^T @ X
        pooled_features = S.T @ features  # (K, node_dim)

        # Flatten
        return pooled_features.flatten()

    def _combined_pool(self, features: np.ndarray) -> np.ndarray:
        """Concatenate mean, max, and attention pooling."""
        mean_p = self._mean_pool(features)
        max_p = self._max_pool(features)
        attn_p = self._attention_pool(features)
        # Average them (same dim)
        return (mean_p + max_p + attn_p) / 3.0

    def get_attention_weights(self, node_features: np.ndarray) -> np.ndarray:
        """Get attention weights for visualization."""
        scores = node_features @ self.W_attn.T + self.b_attn
        scores = scores.flatten()
        scores = scores - scores.max()
        weights = np.exp(scores)
        weights /= weights.sum() + 1e-8
        return weights

    def get_cluster_assignments(self, node_features: np.ndarray) -> np.ndarray:
        """Get DiffPool cluster assignments. Returns (N,) cluster IDs."""
        scores = node_features @ self.W_cluster.T + self.b_cluster
        return np.argmax(scores, axis=1)

    def get_stats(self) -> Dict[str, float]:
        return {
            "strategy": hash(self.strategy) % 1000,
            "n_calls": self._n_calls,
            "attn_norm": float(np.linalg.norm(self.W_attn)),
            "out_norm": float(np.linalg.norm(self.W_out)),
        }

    def save(self, path: str):
        np.savez(
            path,
            W_attn=self.W_attn, b_attn=self.b_attn,
            W_cluster=self.W_cluster, b_cluster=self.b_cluster,
            W_out=self.W_out, b_out=self.b_out,
        )

    def load(self, path: str):
        d = np.load(path)
        self.W_attn, self.b_attn = d["W_attn"], d["b_attn"]
        self.W_cluster, self.b_cluster = d["W_cluster"], d["b_cluster"]
        self.W_out, self.b_out = d["W_out"], d["b_out"]
