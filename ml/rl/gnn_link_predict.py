"""
VEXT Brain - GNN Link Prediction (#17)

Predicts missing edges in the attack technique graph.
E.g., "if technique A and B both lead to target C, there
may be an unexplored path from A to B."

Integrates with: technique_graph_gnn.py — attack path discovery.

Usage:
    lp = LinkPredictor(node_dim=64, hidden_dim=128)
    lp.fit(node_features, adjacency)
    score = lp.predict_link(i=3, j=7)
    candidates = lp.get_top_candidates(k=10)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class LinkPredictor:
    """
    Link prediction via GNN + bilinear scoring.

    Architecture:
        node_features → GCN encoder → embeddings
        score(i, j) = σ(e_i^T W e_j)
    """

    def __init__(
        self,
        node_dim: int = 64,
        hidden_dim: int = 128,
        lr: float = 1e-3,
        negative_ratio: int = 5,
    ):
        self.node_dim = node_dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.negative_ratio = negative_ratio

        # GCN encoder
        s = np.sqrt(2.0 / node_dim)
        self.W_gcn = np.random.randn(hidden_dim, node_dim).astype(np.float32) * s
        self.b_gcn = np.zeros(hidden_dim, dtype=np.float32)

        # Bilinear scoring matrix
        self.W_score = np.eye(hidden_dim, dtype=np.float32) * 0.1

        self._embeddings: Optional[np.ndarray] = None
        self._adj: Optional[np.ndarray] = None
        self._n_updates = 0

    def _gcn_forward(
        self, features: np.ndarray, adj: np.ndarray
    ) -> np.ndarray:
        """Single GCN layer: D^{-1/2} A D^{-1/2} X W."""
        n = adj.shape[0]
        # Add self-loops
        a_hat = adj + np.eye(n, dtype=np.float32)
        # Degree normalization
        d = a_hat.sum(axis=1)
        d_inv_sqrt = np.where(d > 0, 1.0 / np.sqrt(d), 0)
        d_mat = np.diag(d_inv_sqrt)
        a_norm = d_mat @ a_hat @ d_mat

        # Aggregate and transform
        agg = a_norm @ features  # (N, node_dim)
        h = agg @ self.W_gcn.T + self.b_gcn  # (N, hidden_dim)
        return np.maximum(0, h)  # ReLU

    def _score(self, ei: np.ndarray, ej: np.ndarray) -> float:
        """Bilinear link score: σ(e_i^T W e_j)."""
        raw = float(ei @ self.W_score @ ej)
        return _sigmoid(raw)

    def encode(
        self, features: np.ndarray, adj: np.ndarray
    ) -> np.ndarray:
        """Encode all nodes. Returns (N, hidden_dim) embeddings."""
        self._embeddings = self._gcn_forward(features, adj)
        self._adj = adj
        return self._embeddings

    def predict_link(self, i: int, j: int) -> float:
        """Predict link probability between nodes i and j."""
        if self._embeddings is None:
            return 0.5
        if i >= len(self._embeddings) or j >= len(self._embeddings):
            return 0.0
        return self._score(self._embeddings[i], self._embeddings[j])

    def get_top_candidates(
        self, k: int = 10, threshold: float = 0.5
    ) -> List[Tuple[int, int, float]]:
        """
        Find top-K missing links with highest predicted probability.

        Returns:
            List of (src, dst, score) tuples, sorted by score.
        """
        if self._embeddings is None or self._adj is None:
            return []

        n = len(self._embeddings)
        candidates = []

        for i in range(n):
            for j in range(i + 1, n):
                # Skip existing edges
                if self._adj[i, j] > 0 or self._adj[j, i] > 0:
                    continue

                score = self._score(self._embeddings[i], self._embeddings[j])
                if score >= threshold:
                    candidates.append((i, j, score))

        candidates.sort(key=lambda x: x[2], reverse=True)
        return candidates[:k]

    def fit(
        self,
        features: np.ndarray,
        adj: np.ndarray,
        n_epochs: int = 50,
    ) -> Dict[str, float]:
        """
        Train link predictor on observed graph.

        Uses positive edges from adj and random negative sampling.
        """
        n = features.shape[0]

        # Collect positive edges
        pos_edges = []
        for i in range(n):
            for j in range(n):
                if adj[i, j] > 0:
                    pos_edges.append((i, j))

        if not pos_edges:
            return {"loss": 0.0, "auc": 0.0}

        best_loss = float("inf")

        for epoch in range(n_epochs):
            # Encode
            embeddings = self._gcn_forward(features, adj)
            total_loss = 0.0

            for src, dst in pos_edges:
                ei, ej = embeddings[src], embeddings[dst]

                # Positive loss: -log(σ(score))
                pos_score = self._score(ei, ej)
                total_loss -= np.log(pos_score + 1e-10)

                # Gradient for positive: push score up
                d_score = 1.0 - pos_score
                self.W_score += self.lr * d_score * np.outer(ei, ej) / len(pos_edges)

                # Negative samples
                for _ in range(self.negative_ratio):
                    neg_dst = np.random.randint(0, n)
                    while adj[src, neg_dst] > 0:
                        neg_dst = np.random.randint(0, n)

                    en = embeddings[neg_dst]
                    neg_score = self._score(ei, en)
                    total_loss -= np.log(1 - neg_score + 1e-10)

                    # Gradient for negative: push score down
                    d_neg = -neg_score
                    self.W_score += self.lr * d_neg * np.outer(ei, en) / (len(pos_edges) * self.negative_ratio)

            avg_loss = total_loss / max(len(pos_edges), 1)
            if avg_loss < best_loss:
                best_loss = avg_loss

            self._n_updates += 1

        # Final encode
        self._embeddings = self._gcn_forward(features, adj)
        self._adj = adj

        # Compute AUC on training data
        auc = self._compute_auc(features, adj, pos_edges)

        logger.info(f"Link predictor fit: loss={best_loss:.4f}, AUC={auc:.4f}")
        return {"loss": best_loss, "auc": auc, "n_edges": len(pos_edges)}

    def _compute_auc(
        self, features: np.ndarray, adj: np.ndarray, pos_edges: List[Tuple[int, int]]
    ) -> float:
        """Approximate AUC by sampling."""
        n = features.shape[0]
        if not pos_edges or n < 2:
            return 0.5

        n_samples = min(len(pos_edges), 100)
        correct = 0
        total = 0

        for idx in range(n_samples):
            src, dst = pos_edges[idx % len(pos_edges)]
            pos_score = self.predict_link(src, dst)

            # Random negative
            neg_dst = np.random.randint(0, n)
            neg_score = self.predict_link(src, neg_dst)

            if pos_score > neg_score:
                correct += 1
            elif pos_score == neg_score:
                correct += 0.5
            total += 1

        return correct / max(total, 1)

    def get_stats(self) -> Dict[str, float]:
        return {
            "n_updates": self._n_updates,
            "score_norm": float(np.linalg.norm(self.W_score)),
            "gcn_norm": float(np.linalg.norm(self.W_gcn)),
            "n_cached_nodes": len(self._embeddings) if self._embeddings is not None else 0,
        }

    def save(self, path: str):
        np.savez(
            path,
            W_gcn=self.W_gcn, b_gcn=self.b_gcn, W_score=self.W_score,
        )

    def load(self, path: str):
        d = np.load(path)
        self.W_gcn, self.b_gcn = d["W_gcn"], d["b_gcn"]
        self.W_score = d["W_score"]


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + np.exp(-x))
    else:
        ex = np.exp(x)
        return ex / (1.0 + ex)
