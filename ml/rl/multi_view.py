"""
VEXT Brain - Multi-View Learning (#30)

Learns shared representations from multiple views of the
same pentesting state: raw telemetry, tool outputs, network
topology, and response features.

Integrates with: state_encoder.py — multi-modal fusion.

Usage:
    mv = MultiViewLearner(view_dims={"telemetry": 100, "response": 52, "graph": 64})
    fused = mv.fuse({"telemetry": t_feat, "response": r_feat, "graph": g_feat})
"""

import logging
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_VIEW_DIMS = {
    "telemetry": 100,
    "response": 52,
    "graph": 64,
    "tool_output": 48,
}


class MultiViewLearner:
    """
    Multi-view representation learning via CCA-style alignment.

    Each view has a dedicated encoder that maps to a shared
    latent space. Views are aligned by maximizing correlation
    between their shared representations.
    """

    def __init__(
        self,
        view_dims: Optional[Dict[str, int]] = None,
        shared_dim: int = 64,
        lr: float = 1e-3,
        correlation_weight: float = 1.0,
    ):
        self.view_dims = view_dims or DEFAULT_VIEW_DIMS
        self.shared_dim = shared_dim
        self.lr = lr
        self.correlation_weight = correlation_weight

        # Per-view encoders: view_dim → shared_dim
        self.encoders = {}
        for name, dim in self.view_dims.items():
            s = np.sqrt(2.0 / dim)
            self.encoders[name] = {
                "W1": np.random.randn(shared_dim, dim).astype(np.float32) * s,
                "b1": np.zeros(shared_dim, dtype=np.float32),
                "W2": np.random.randn(shared_dim, shared_dim).astype(np.float32) * np.sqrt(2.0 / shared_dim),
                "b2": np.zeros(shared_dim, dtype=np.float32),
            }

        # Fusion layer
        n_views = len(self.view_dims)
        sf = np.sqrt(2.0 / (shared_dim * n_views))
        self.W_fuse = np.random.randn(shared_dim, shared_dim * n_views).astype(np.float32) * sf
        self.b_fuse = np.zeros(shared_dim, dtype=np.float32)

        self._n_updates = 0
        self._fitted = False

    def encode_view(self, view_name: str, features: np.ndarray) -> np.ndarray:
        """Encode a single view to shared space."""
        if view_name not in self.encoders:
            return np.zeros(self.shared_dim, dtype=np.float32)

        enc = self.encoders[view_name]
        h = np.maximum(0, enc["W1"] @ features + enc["b1"])
        z = enc["W2"] @ h + enc["b2"]
        # L2 normalize
        norm = np.linalg.norm(z) + 1e-8
        return z / norm

    def fuse(self, views: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Fuse multiple views into a single representation.

        Args:
            views: {view_name: features} dict. Missing views use zeros.

        Returns:
            (shared_dim,) fused representation.
        """
        encoded = []
        for name in sorted(self.view_dims.keys()):
            if name in views:
                encoded.append(self.encode_view(name, views[name]))
            else:
                encoded.append(np.zeros(self.shared_dim, dtype=np.float32))

        concat = np.concatenate(encoded)
        # Pad or truncate to match W_fuse input dim
        expected = self.W_fuse.shape[1]
        if len(concat) < expected:
            concat = np.pad(concat, (0, expected - len(concat)))
        elif len(concat) > expected:
            concat = concat[:expected]

        fused = np.maximum(0, self.W_fuse @ concat + self.b_fuse)
        return fused

    def fit(
        self,
        view_data: Dict[str, np.ndarray],
        n_epochs: int = 50,
    ) -> Dict[str, float]:
        """
        Train multi-view alignment.

        Minimizes cross-view correlation loss: encoded views of the
        same sample should be similar, different samples dissimilar.
        """
        view_names = sorted(view_data.keys())
        if len(view_names) < 2:
            return {"loss": 0.0}

        # Get sample count (assume all views have same N)
        n = len(next(iter(view_data.values())))
        best_loss = float("inf")

        for epoch in range(n_epochs):
            total_loss = 0.0

            for i in range(n):
                # Encode all views for sample i
                encoded = {}
                for name in view_names:
                    if name in self.encoders and i < len(view_data[name]):
                        encoded[name] = self.encode_view(name, view_data[name][i])

                # Pairwise correlation loss: maximize similarity between views
                for v1 in range(len(view_names)):
                    for v2 in range(v1 + 1, len(view_names)):
                        n1, n2 = view_names[v1], view_names[v2]
                        if n1 not in encoded or n2 not in encoded:
                            continue

                        z1, z2 = encoded[n1], encoded[n2]
                        # Cosine similarity loss: maximize cos(z1, z2)
                        sim = np.dot(z1, z2)
                        loss = 1.0 - sim  # minimize
                        total_loss += loss * self.correlation_weight

                        # Gradient: push z1 toward z2 and vice versa
                        grad1 = -z2 * self.correlation_weight / n
                        grad2 = -z1 * self.correlation_weight / n

                        # Update encoder for view 1
                        enc1 = self.encoders[n1]
                        h1 = np.maximum(0, enc1["W1"] @ view_data[n1][i] + enc1["b1"])
                        enc1["W2"] -= self.lr * np.outer(grad1, h1)
                        enc1["b2"] -= self.lr * grad1

                        # Update encoder for view 2
                        enc2 = self.encoders[n2]
                        h2 = np.maximum(0, enc2["W1"] @ view_data[n2][i] + enc2["b1"])
                        enc2["W2"] -= self.lr * np.outer(grad2, h2)
                        enc2["b2"] -= self.lr * grad2

            avg_loss = total_loss / max(n, 1)
            if avg_loss < best_loss:
                best_loss = avg_loss
            self._n_updates += 1

        self._fitted = True
        logger.info(f"Multi-view fit: loss={best_loss:.4f}, views={len(view_names)}")
        return {"loss": best_loss, "n_views": len(view_names)}

    def get_view_similarities(self, views: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Compute pairwise cosine similarities between view embeddings."""
        encoded = {}
        for name, feat in views.items():
            if name in self.encoders:
                encoded[name] = self.encode_view(name, feat)

        sims = {}
        names = sorted(encoded.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                sim = float(np.dot(encoded[names[i]], encoded[names[j]]))
                sims[f"{names[i]}_vs_{names[j]}"] = sim
        return sims

    def get_stats(self) -> Dict[str, float]:
        stats = {"fitted": float(self._fitted), "n_updates": self._n_updates}
        for name, enc in self.encoders.items():
            stats[f"enc_norm_{name}"] = float(np.linalg.norm(enc["W2"]))
        return stats

    def save(self, path: str):
        data = {"W_fuse": self.W_fuse, "b_fuse": self.b_fuse}
        for name, enc in self.encoders.items():
            for k, v in enc.items():
                data[f"enc_{name}_{k}"] = v
        np.savez(path, **data)

    def load(self, path: str):
        d = np.load(path)
        self.W_fuse, self.b_fuse = d["W_fuse"], d["b_fuse"]
        for name in self.encoders:
            for k in ["W1", "b1", "W2", "b2"]:
                key = f"enc_{name}_{k}"
                if key in d:
                    self.encoders[name][k] = d[key]
        self._fitted = True
