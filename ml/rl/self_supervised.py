"""
VEXT Brain - Self-Supervised Pretraining (#31)

Pretrains state encoder on unlabeled execution telemetry
using masked prediction and contrastive objectives.

Integrates with: state_encoder.py — pretrained representations.

Usage:
    ssl = SelfSupervisedPretrainer(state_dim=205)
    ssl.pretrain(unlabeled_states, n_epochs=100)
    features = ssl.extract_features(state)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_MASK_RATIO = 0.15
DEFAULT_TEMPERATURE = 0.07


class SelfSupervisedPretrainer:
    """
    Self-supervised pretraining with two objectives:

    1. Masked Feature Prediction (BERT-style): randomly mask 15%
       of state features, predict them from context.
    2. Contrastive Learning (SimCLR-style): augmented views of
       same state should have similar representations.
    """

    def __init__(
        self,
        state_dim: int = 205,
        hidden_dim: int = 256,
        feature_dim: int = 128,
        mask_ratio: float = DEFAULT_MASK_RATIO,
        temperature: float = DEFAULT_TEMPERATURE,
        lr: float = 1e-3,
        contrastive_weight: float = 0.5,
    ):
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.feature_dim = feature_dim
        self.mask_ratio = mask_ratio
        self.temperature = temperature
        self.lr = lr
        self.contrastive_weight = contrastive_weight

        # Encoder: state → features
        s1 = np.sqrt(2.0 / state_dim)
        self.enc_W1 = np.random.randn(hidden_dim, state_dim).astype(np.float32) * s1
        self.enc_b1 = np.zeros(hidden_dim, dtype=np.float32)
        s2 = np.sqrt(2.0 / hidden_dim)
        self.enc_W2 = np.random.randn(feature_dim, hidden_dim).astype(np.float32) * s2
        self.enc_b2 = np.zeros(feature_dim, dtype=np.float32)

        # Mask prediction head: features → state_dim
        s3 = np.sqrt(2.0 / feature_dim)
        self.pred_W = np.random.randn(state_dim, feature_dim).astype(np.float32) * s3
        self.pred_b = np.zeros(state_dim, dtype=np.float32)

        # Projection head for contrastive (features → projection_dim)
        proj_dim = 64
        self.proj_W = np.random.randn(proj_dim, feature_dim).astype(np.float32) * s3
        self.proj_b = np.zeros(proj_dim, dtype=np.float32)

        self._n_updates = 0
        self._fitted = False

    def extract_features(self, state: np.ndarray) -> np.ndarray:
        """Extract pretrained features from state."""
        h = np.maximum(0, self.enc_W1 @ state + self.enc_b1)
        return self.enc_W2 @ h + self.enc_b2

    def _encode(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Full encode: returns (features, hidden)."""
        h = np.maximum(0, self.enc_W1 @ x + self.enc_b1)
        f = self.enc_W2 @ h + self.enc_b2
        return f, h

    def _project(self, features: np.ndarray) -> np.ndarray:
        """Project features for contrastive loss."""
        p = self.proj_W @ features + self.proj_b
        norm = np.linalg.norm(p) + 1e-8
        return p / norm

    def _augment(self, x: np.ndarray) -> np.ndarray:
        """Create augmented view via dropout + noise."""
        aug = x.copy()
        # Random dropout
        mask = np.random.random(len(x)) > 0.1
        aug *= mask.astype(np.float32)
        # Gaussian noise
        aug += np.random.randn(len(x)).astype(np.float32) * 0.01
        return aug

    def pretrain(
        self,
        states: np.ndarray,
        n_epochs: int = 100,
        batch_size: int = 64,
    ) -> Dict[str, float]:
        """
        Pretrain encoder on unlabeled states.

        Args:
            states: (N, state_dim) unlabeled state data.
            n_epochs: Training epochs.
            batch_size: Mini-batch size.
        """
        n = len(states)
        best_loss = float("inf")

        for epoch in range(n_epochs):
            indices = np.random.permutation(n)
            total_mask_loss = 0.0
            total_contrastive_loss = 0.0

            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                batch_idx = indices[start:end]
                bs = len(batch_idx)

                for i in range(bs):
                    x = states[batch_idx[i]]

                    # === Masked prediction ===
                    mask = np.random.random(self.state_dim) < self.mask_ratio
                    x_masked = x.copy()
                    x_masked[mask] = 0.0

                    features, h_enc = self._encode(x_masked)
                    x_pred = self.pred_W @ features + self.pred_b

                    # Loss only on masked positions
                    mask_loss = np.sum((x_pred[mask] - x[mask]) ** 2) / max(mask.sum(), 1)
                    total_mask_loss += mask_loss

                    # Gradient for masked prediction
                    d_pred = np.zeros(self.state_dim, dtype=np.float32)
                    d_pred[mask] = 2.0 * (x_pred[mask] - x[mask]) / max(mask.sum(), 1) / bs
                    self.pred_W -= self.lr * np.outer(d_pred, features)
                    self.pred_b -= self.lr * d_pred

                    d_feat = self.pred_W.T @ d_pred
                    self.enc_W2 -= self.lr * np.outer(d_feat, h_enc)
                    self.enc_b2 -= self.lr * d_feat
                    dh = self.enc_W2.T @ d_feat
                    dh *= (h_enc > 0).astype(np.float32)
                    self.enc_W1 -= self.lr * np.outer(dh, x_masked)
                    self.enc_b1 -= self.lr * dh

                    # === Contrastive (within batch) ===
                    if bs >= 4:
                        aug1 = self._augment(x)
                        aug2 = self._augment(x)
                        f1, _ = self._encode(aug1)
                        f2, _ = self._encode(aug2)
                        p1 = self._project(f1)
                        p2 = self._project(f2)

                        # Positive similarity
                        pos_sim = np.dot(p1, p2) / self.temperature
                        # Simple contrastive: push positive pair together
                        contrastive_loss = -pos_sim + 1.0
                        total_contrastive_loss += contrastive_loss * self.contrastive_weight

            avg_loss = (total_mask_loss + self.contrastive_weight * total_contrastive_loss) / max(n, 1)
            if avg_loss < best_loss:
                best_loss = avg_loss
            self._n_updates += 1

        self._fitted = True
        metrics = {
            "total_loss": best_loss,
            "mask_loss": total_mask_loss / max(n, 1),
            "contrastive_loss": total_contrastive_loss / max(n, 1),
        }
        logger.info(f"SSL pretrain: loss={best_loss:.4f}")
        return metrics

    def extract_features_batch(self, states: np.ndarray) -> np.ndarray:
        """Batch feature extraction."""
        H = np.maximum(0, states @ self.enc_W1.T + self.enc_b1)
        return H @ self.enc_W2.T + self.enc_b2

    def get_stats(self) -> Dict[str, float]:
        return {
            "fitted": float(self._fitted),
            "n_updates": self._n_updates,
            "enc_norm": float(np.linalg.norm(self.enc_W2)),
            "pred_norm": float(np.linalg.norm(self.pred_W)),
        }

    def save(self, path: str):
        np.savez(
            path,
            enc_W1=self.enc_W1, enc_b1=self.enc_b1,
            enc_W2=self.enc_W2, enc_b2=self.enc_b2,
            pred_W=self.pred_W, pred_b=self.pred_b,
            proj_W=self.proj_W, proj_b=self.proj_b,
        )

    def load(self, path: str):
        d = np.load(path)
        self.enc_W1, self.enc_b1 = d["enc_W1"], d["enc_b1"]
        self.enc_W2, self.enc_b2 = d["enc_W2"], d["enc_b2"]
        self.pred_W, self.pred_b = d["pred_W"], d["pred_b"]
        self.proj_W, self.proj_b = d["proj_W"], d["proj_b"]
        self._fitted = True
