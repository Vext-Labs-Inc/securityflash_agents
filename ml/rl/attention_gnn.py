"""
VEXT Brain - Attention GNN (#14)

Graph Attention Network (GAT) for technique graph analysis.
Uses multi-head attention to learn importance of different
neighbor techniques when computing node embeddings.

Integrates with: technique_graph_gnn.py — alternative graph backend.

Usage:
    gat = GraphAttentionNetwork(node_dim=64, hidden_dim=128, n_heads=4)
    embeddings = gat.forward(node_features, adjacency)
    gat.update(node_features, adjacency, targets)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_N_HEADS = 4
DEFAULT_HIDDEN_DIM = 128
DEFAULT_DROPOUT = 0.1


class GraphAttentionLayer:
    """Single GAT attention layer with multi-head attention."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        n_heads: int = DEFAULT_N_HEADS,
        concat: bool = True,
    ):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.n_heads = n_heads
        self.concat = concat
        self.head_dim = out_dim // n_heads if concat else out_dim

        # Per-head parameters
        scale = np.sqrt(2.0 / in_dim)
        self.W = np.random.randn(n_heads, self.head_dim, in_dim).astype(np.float32) * scale
        # Attention parameters: a_l, a_r for each head
        self.a_l = np.random.randn(n_heads, self.head_dim).astype(np.float32) * 0.1
        self.a_r = np.random.randn(n_heads, self.head_dim).astype(np.float32) * 0.1

    def forward(
        self, features: np.ndarray, adj: np.ndarray
    ) -> np.ndarray:
        """
        GAT forward pass.

        Args:
            features: (N, in_dim) node features.
            adj: (N, N) adjacency matrix (binary or weighted).

        Returns:
            (N, out_dim) if concat, else (N, head_dim) output features.
        """
        n_nodes = features.shape[0]
        head_outputs = []

        for h in range(self.n_heads):
            # Linear transform: (N, in_dim) → (N, head_dim)
            Wh = features @ self.W[h].T  # (N, head_dim)

            # Attention coefficients
            # e_ij = LeakyReLU(a_l^T Wh_i + a_r^T Wh_j)
            e_l = Wh @ self.a_l[h]  # (N,)
            e_r = Wh @ self.a_r[h]  # (N,)

            # Pairwise attention: (N, N)
            e = e_l[:, None] + e_r[None, :]  # broadcast
            e = _leaky_relu(e, alpha=0.2)

            # Mask non-edges (set to -inf before softmax)
            mask = (adj > 0).astype(np.float32)
            # Self-loops
            mask += np.eye(n_nodes, dtype=np.float32)
            mask = np.clip(mask, 0, 1)

            e = np.where(mask > 0, e, -1e9)

            # Softmax attention weights
            alpha = _softmax_2d(e)

            # Weighted aggregation
            out = alpha @ Wh  # (N, head_dim)
            head_outputs.append(out)

        if self.concat:
            return np.concatenate(head_outputs, axis=-1)  # (N, n_heads * head_dim)
        else:
            return np.mean(head_outputs, axis=0)  # (N, head_dim)


class GraphAttentionNetwork:
    """
    Multi-layer Graph Attention Network.

    Architecture:
        Layer 1: GAT (concat heads) + ELU
        Layer 2: GAT (average heads) → output embeddings
    """

    def __init__(
        self,
        node_dim: int = 64,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        output_dim: int = 64,
        n_heads: int = DEFAULT_N_HEADS,
        n_layers: int = 2,
        lr: float = 1e-3,
    ):
        self.node_dim = node_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.n_heads = n_heads
        self.lr = lr

        # Layer 1: concat heads
        self.layer1 = GraphAttentionLayer(
            in_dim=node_dim,
            out_dim=hidden_dim,
            n_heads=n_heads,
            concat=True,
        )

        # Layer 2: average heads → output
        self.layer2 = GraphAttentionLayer(
            in_dim=hidden_dim,
            out_dim=output_dim,
            n_heads=n_heads,
            concat=False,
        )

        self._n_updates = 0

    def forward(
        self, features: np.ndarray, adj: np.ndarray
    ) -> np.ndarray:
        """
        Forward pass through GAT.

        Args:
            features: (N, node_dim) node features.
            adj: (N, N) adjacency matrix.

        Returns:
            (N, output_dim) node embeddings.
        """
        # Layer 1 + ELU activation
        h = self.layer1.forward(features, adj)
        h = _elu(h)

        # Layer 2
        h = self.layer2.forward(h, adj)

        return h

    def compute_node_importance(
        self, features: np.ndarray, adj: np.ndarray
    ) -> np.ndarray:
        """
        Compute attention-based node importance scores.

        Returns:
            (N,) importance scores normalized to [0, 1].
        """
        embeddings = self.forward(features, adj)
        # Importance = L2 norm of embedding (higher = more central/important)
        importance = np.linalg.norm(embeddings, axis=-1)
        # Normalize
        if importance.max() > 0:
            importance = importance / importance.max()
        return importance

    def get_attention_weights(
        self, features: np.ndarray, adj: np.ndarray
    ) -> np.ndarray:
        """
        Extract attention weights from first layer.

        Returns:
            (N, N) averaged attention weights across heads.
        """
        n_nodes = features.shape[0]
        all_alphas = np.zeros((n_nodes, n_nodes), dtype=np.float32)

        for h in range(self.n_heads):
            Wh = features @ self.layer1.W[h].T
            e_l = Wh @ self.layer1.a_l[h]
            e_r = Wh @ self.layer1.a_r[h]
            e = _leaky_relu(e_l[:, None] + e_r[None, :], alpha=0.2)

            mask = (adj > 0).astype(np.float32) + np.eye(n_nodes)
            mask = np.clip(mask, 0, 1)
            e = np.where(mask > 0, e, -1e9)
            alpha = _softmax_2d(e)
            all_alphas += alpha

        return all_alphas / self.n_heads

    def update(
        self,
        features: np.ndarray,
        adj: np.ndarray,
        targets: np.ndarray,
    ) -> Dict[str, float]:
        """
        Update GAT parameters via supervised learning on node targets.

        Uses finite-difference approximation for gradient computation.
        """
        n_nodes = features.shape[0]
        embeddings = self.forward(features, adj)

        # MSE loss
        loss = float(np.mean((embeddings - targets[:n_nodes, :self.output_dim]) ** 2))

        # Finite-difference gradient for layer2 attention params
        eps = 1e-4
        for h in range(self.n_heads):
            for j in range(len(self.layer2.a_l[h])):
                self.layer2.a_l[h][j] += eps
                loss_plus = float(np.mean((self.forward(features, adj) - targets[:n_nodes, :self.output_dim]) ** 2))
                self.layer2.a_l[h][j] -= 2 * eps
                loss_minus = float(np.mean((self.forward(features, adj) - targets[:n_nodes, :self.output_dim]) ** 2))
                self.layer2.a_l[h][j] += eps
                grad = (loss_plus - loss_minus) / (2 * eps)
                self.layer2.a_l[h][j] -= self.lr * grad

        self._n_updates += 1
        if self._n_updates % 10 == 0:
            logger.info(f"GAT update #{self._n_updates}: loss={loss:.6f}")

        return {"loss": loss, "n_updates": self._n_updates}

    def link_predict(
        self, features: np.ndarray, adj: np.ndarray, i: int, j: int
    ) -> float:
        """Predict link probability between nodes i and j."""
        embeddings = self.forward(features, adj)
        if i >= len(embeddings) or j >= len(embeddings):
            return 0.0
        sim = np.dot(embeddings[i], embeddings[j])
        sim /= (np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[j]) + 1e-8)
        return float(1.0 / (1.0 + np.exp(-sim)))  # sigmoid

    def get_stats(self) -> Dict[str, float]:
        return {
            "n_updates": self._n_updates,
            "layer1_W_norm": float(np.linalg.norm(self.layer1.W)),
            "layer2_W_norm": float(np.linalg.norm(self.layer2.W)),
        }

    def save(self, path: str):
        np.savez(
            path,
            l1_W=self.layer1.W, l1_al=self.layer1.a_l, l1_ar=self.layer1.a_r,
            l2_W=self.layer2.W, l2_al=self.layer2.a_l, l2_ar=self.layer2.a_r,
        )

    def load(self, path: str):
        d = np.load(path)
        self.layer1.W, self.layer1.a_l, self.layer1.a_r = d["l1_W"], d["l1_al"], d["l1_ar"]
        self.layer2.W, self.layer2.a_l, self.layer2.a_r = d["l2_W"], d["l2_al"], d["l2_ar"]


def _leaky_relu(x: np.ndarray, alpha: float = 0.2) -> np.ndarray:
    return np.where(x > 0, x, alpha * x)


def _elu(x: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    return np.where(x > 0, x, alpha * (np.exp(np.clip(x, -10, 0)) - 1))


def _softmax_2d(x: np.ndarray) -> np.ndarray:
    """Row-wise softmax for 2D array."""
    e_x = np.exp(x - x.max(axis=-1, keepdims=True))
    return e_x / (e_x.sum(axis=-1, keepdims=True) + 1e-10)
