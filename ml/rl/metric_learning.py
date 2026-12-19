"""
VEXT Brain - Metric Learning (#27)

Triplet-loss metric learning for vulnerability fingerprinting.
Learns an embedding space where similar vulnerabilities are close
and dissimilar ones are far apart.

Depends on: #26 (contrastive_encoder.py) for base features.
Integrates with: contrastive_encoder.py — enhanced distance metric.

Usage:
    ml = MetricLearner(input_dim=64, embed_dim=32)
    ml.fit(anchors, positives, negatives)
    dist = ml.distance(emb_a, emb_b)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_MARGIN = 1.0
DEFAULT_EMBED_DIM = 32


class MetricLearner:
    """
    Triplet-loss metric learning for vulnerability embeddings.

    Learns f(x) such that ||f(a) - f(p)||² < ||f(a) - f(n)||² + margin
    where (a, p, n) = (anchor, positive, negative).
    """

    def __init__(
        self,
        input_dim: int = 64,
        embed_dim: int = DEFAULT_EMBED_DIM,
        hidden_dim: int = 64,
        margin: float = DEFAULT_MARGIN,
        lr: float = 1e-3,
        mining: str = "semi-hard",
    ):
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.margin = margin
        self.lr = lr
        self.mining = mining  # "hard", "semi-hard", "all"

        # Embedding network: input → hidden → embed
        s1 = np.sqrt(2.0 / input_dim)
        self.W1 = np.random.randn(hidden_dim, input_dim).astype(np.float32) * s1
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        s2 = np.sqrt(2.0 / hidden_dim)
        self.W2 = np.random.randn(embed_dim, hidden_dim).astype(np.float32) * s2
        self.b2 = np.zeros(embed_dim, dtype=np.float32)

        self._n_updates = 0
        self._fitted = False

    def embed(self, x: np.ndarray) -> np.ndarray:
        """Embed input vector into metric space."""
        h = np.maximum(0, self.W1 @ x + self.b1)
        e = self.W2 @ h + self.b2
        # L2 normalize
        norm = np.linalg.norm(e) + 1e-8
        return e / norm

    def embed_batch(self, X: np.ndarray) -> np.ndarray:
        """Embed batch of vectors."""
        H = np.maximum(0, X @ self.W1.T + self.b1)
        E = H @ self.W2.T + self.b2
        norms = np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
        return E / norms

    def distance(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute distance between two embeddings."""
        ea = self.embed(a) if len(a) == self.input_dim else a
        eb = self.embed(b) if len(b) == self.input_dim else b
        return float(np.sum((ea - eb) ** 2))

    def fit(
        self,
        anchors: np.ndarray,
        positives: np.ndarray,
        negatives: np.ndarray,
        n_epochs: int = 50,
    ) -> Dict[str, float]:
        """
        Train with triplet loss.

        Args:
            anchors: (N, input_dim) anchor samples.
            positives: (N, input_dim) positive samples (same class as anchor).
            negatives: (N, input_dim) negative samples (different class).
        """
        n = len(anchors)
        best_loss = float("inf")
        n_violations = 0

        for epoch in range(n_epochs):
            indices = np.random.permutation(n)
            total_loss = 0.0
            violations = 0

            for idx in indices:
                a, p, neg = anchors[idx], positives[idx], negatives[idx]

                # Forward
                h_a = np.maximum(0, self.W1 @ a + self.b1)
                e_a = self.W2 @ h_a + self.b2
                e_a /= np.linalg.norm(e_a) + 1e-8

                h_p = np.maximum(0, self.W1 @ p + self.b1)
                e_p = self.W2 @ h_p + self.b2
                e_p /= np.linalg.norm(e_p) + 1e-8

                h_n = np.maximum(0, self.W1 @ neg + self.b1)
                e_n = self.W2 @ h_n + self.b2
                e_n /= np.linalg.norm(e_n) + 1e-8

                d_pos = np.sum((e_a - e_p) ** 2)
                d_neg = np.sum((e_a - e_n) ** 2)

                loss = max(0, d_pos - d_neg + self.margin)
                total_loss += loss

                if loss > 0:
                    violations += 1

                    # Semi-hard mining: only update if margin violated but neg still farther
                    if self.mining == "semi-hard" and d_neg < d_pos:
                        continue

                    # Gradient of triplet loss
                    grad_a = 2 * (e_a - e_p) - 2 * (e_a - e_n)
                    grad_p = -2 * (e_a - e_p)
                    grad_n = 2 * (e_a - e_n)

                    # Backprop through embedding network for anchor
                    dW2 = np.outer(grad_a, h_a) / n
                    db2 = grad_a / n
                    dh = self.W2.T @ grad_a
                    dh *= (h_a > 0).astype(np.float32)
                    dW1 = np.outer(dh, a) / n
                    db1 = dh / n

                    # Positive
                    dW2 += np.outer(grad_p, h_p) / n
                    db2 += grad_p / n
                    dh_p = self.W2.T @ grad_p
                    dh_p *= (h_p > 0).astype(np.float32)
                    dW1 += np.outer(dh_p, p) / n
                    db1 += dh_p / n

                    # Negative
                    dW2 += np.outer(grad_n, h_n) / n
                    db2 += grad_n / n
                    dh_n = self.W2.T @ grad_n
                    dh_n *= (h_n > 0).astype(np.float32)
                    dW1 += np.outer(dh_n, neg) / n
                    db1 += dh_n / n

                    self.W1 -= self.lr * dW1
                    self.b1 -= self.lr * db1
                    self.W2 -= self.lr * dW2
                    self.b2 -= self.lr * db2

            avg_loss = total_loss / max(n, 1)
            if avg_loss < best_loss:
                best_loss = avg_loss
            n_violations = violations
            self._n_updates += 1

        self._fitted = True
        metrics = {
            "loss": best_loss,
            "violations": n_violations,
            "violation_rate": n_violations / max(n, 1),
        }
        logger.info(f"Metric learning: loss={best_loss:.4f}, violations={n_violations}/{n}")
        return metrics

    def mine_triplets(
        self, features: np.ndarray, labels: np.ndarray, n_triplets: int = 500
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Mine triplets from labeled data."""
        unique_labels = np.unique(labels)
        anchors, positives, negatives = [], [], []

        for _ in range(n_triplets):
            # Pick random anchor class
            cls = unique_labels[np.random.randint(len(unique_labels))]
            cls_mask = labels == cls
            neg_mask = ~cls_mask

            if cls_mask.sum() < 2 or neg_mask.sum() < 1:
                continue

            cls_indices = np.where(cls_mask)[0]
            neg_indices = np.where(neg_mask)[0]

            a_idx, p_idx = np.random.choice(cls_indices, size=2, replace=False)
            n_idx = np.random.choice(neg_indices)

            anchors.append(features[a_idx])
            positives.append(features[p_idx])
            negatives.append(features[n_idx])

        return np.array(anchors), np.array(positives), np.array(negatives)

    def get_stats(self) -> Dict[str, float]:
        return {
            "fitted": float(self._fitted),
            "n_updates": self._n_updates,
            "W1_norm": float(np.linalg.norm(self.W1)),
            "W2_norm": float(np.linalg.norm(self.W2)),
        }

    def save(self, path: str):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    def load(self, path: str):
        d = np.load(path)
        self.W1, self.b1 = d["W1"], d["b1"]
        self.W2, self.b2 = d["W2"], d["b2"]
        self._fitted = True
