"""
VEXT Brain - Autoencoder Anomaly Detection (#54)

Deep autoencoder for anomaly detection on state vectors and response
features. Learns to reconstruct "normal" patterns; high reconstruction
error indicates anomalous states worth investigating.

Complements #53 (Isolation Forest) — AE captures nonlinear anomalies
while IsoForest handles linear/density-based anomalies.

Integrates with: state_encoder.py — adds reconstruction_error feature.

Usage:
    ae = AnomalyAutoencoder(input_dim=205)
    ae.fit(normal_states, epochs=50)
    error = ae.reconstruction_error(new_state)
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class AnomalyAutoencoder:
    """
    Shallow autoencoder for anomaly detection via reconstruction error.

    Architecture: input_dim → 128 → 64 → 32 → 64 → 128 → input_dim
    Uses numpy for lightweight inference (no PyTorch at runtime).
    Training uses PyTorch offline.
    """

    def __init__(
        self,
        input_dim: int = 205,
        latent_dim: int = 32,
        anomaly_percentile: float = 95.0,
    ):
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.anomaly_percentile = anomaly_percentile

        self._weights: Optional[Dict[str, np.ndarray]] = None
        self._threshold: float = 0.0
        self._input_mean: Optional[np.ndarray] = None
        self._input_std: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, epochs: int = 50, lr: float = 1e-3, batch_size: int = 256):
        """
        Train autoencoder on normal data using PyTorch.

        Args:
            X: (N, input_dim) normal state vectors.
            epochs: Training epochs.
            lr: Learning rate.
            batch_size: Batch size.
        """
        import torch
        import torch.nn as nn

        # Normalize
        self._input_mean = X.mean(axis=0).astype(np.float32)
        self._input_std = X.std(axis=0).astype(np.float32)
        self._input_std[self._input_std < 1e-8] = 1.0
        X_norm = (X - self._input_mean) / self._input_std

        d = self.input_dim
        z = self.latent_dim

        class AE(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Linear(d, 128), nn.ReLU(),
                    nn.Linear(128, 64), nn.ReLU(),
                    nn.Linear(64, z),
                )
                self.decoder = nn.Sequential(
                    nn.Linear(z, 64), nn.ReLU(),
                    nn.Linear(64, 128), nn.ReLU(),
                    nn.Linear(128, d),
                )

            def forward(self, x):
                return self.decoder(self.encoder(x))

        model = AE()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        dataset = torch.from_numpy(X_norm.astype(np.float32))
        n = len(dataset)

        for epoch in range(epochs):
            perm = torch.randperm(n)
            total_loss = 0.0
            n_batches = 0

            for i in range(0, n, batch_size):
                batch = dataset[perm[i:i + batch_size]]
                recon = model(batch)
                loss = nn.functional.mse_loss(recon, batch)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                n_batches += 1

            if (epoch + 1) % 10 == 0:
                logger.info(f"AE epoch {epoch+1}/{epochs}: loss={total_loss/n_batches:.4f}")

        # Extract numpy weights
        model.eval()
        state = model.state_dict()
        self._weights = {k: v.numpy() for k, v in state.items()}

        # Compute threshold on training data
        errors = self._compute_errors_batch(X_norm)
        self._threshold = float(np.percentile(errors, self.anomaly_percentile))
        logger.info(f"AE anomaly threshold (p{self.anomaly_percentile}): {self._threshold:.4f}")

    def _forward_numpy(self, x: np.ndarray) -> np.ndarray:
        """Forward pass using numpy weights."""
        w = self._weights
        # Encoder
        h = x @ w["encoder.0.weight"].T + w["encoder.0.bias"]
        h = np.maximum(h, 0)
        h = h @ w["encoder.2.weight"].T + w["encoder.2.bias"]
        h = np.maximum(h, 0)
        h = h @ w["encoder.4.weight"].T + w["encoder.4.bias"]
        # Decoder
        h = h @ w["decoder.0.weight"].T + w["decoder.0.bias"]
        h = np.maximum(h, 0)
        h = h @ w["decoder.2.weight"].T + w["decoder.2.bias"]
        h = np.maximum(h, 0)
        h = h @ w["decoder.4.weight"].T + w["decoder.4.bias"]
        return h

    def _compute_errors_batch(self, X_norm: np.ndarray) -> np.ndarray:
        """Compute reconstruction errors for a batch."""
        errors = np.zeros(len(X_norm), dtype=np.float32)
        for i in range(0, len(X_norm), 256):
            batch = X_norm[i:i+256]
            recon = self._forward_numpy(batch)
            errors[i:i+len(batch)] = np.mean((batch - recon) ** 2, axis=1)
        return errors

    def reconstruction_error(self, x: np.ndarray) -> float:
        """
        Compute reconstruction error for a single state vector.

        Args:
            x: (input_dim,) state vector.

        Returns:
            MSE reconstruction error. Higher = more anomalous.
        """
        if self._weights is None:
            return 0.0
        x_norm = (x - self._input_mean) / self._input_std
        recon = self._forward_numpy(x_norm.reshape(1, -1))
        return float(np.mean((x_norm - recon[0]) ** 2))

    def is_anomalous(self, x: np.ndarray) -> bool:
        """Check if state is anomalous (above threshold)."""
        return self.reconstruction_error(x) > self._threshold

    def get_latent(self, x: np.ndarray) -> np.ndarray:
        """Get latent representation (encoder output)."""
        if self._weights is None:
            return np.zeros(self.latent_dim, dtype=np.float32)
        x_norm = (x - self._input_mean) / self._input_std
        w = self._weights
        h = x_norm @ w["encoder.0.weight"].T + w["encoder.0.bias"]
        h = np.maximum(h, 0)
        h = h @ w["encoder.2.weight"].T + w["encoder.2.bias"]
        h = np.maximum(h, 0)
        h = h @ w["encoder.4.weight"].T + w["encoder.4.bias"]
        return h.flatten()

    def save_weights(self, path: str):
        """Save numpy weights to .npz file."""
        if self._weights is None:
            raise RuntimeError("Not trained")
        np.savez_compressed(
            path,
            **self._weights,
            _input_mean=self._input_mean,
            _input_std=self._input_std,
            _threshold=np.array([self._threshold]),
        )

    def load_weights(self, path: str):
        """Load numpy weights from .npz file."""
        data = np.load(path)
        self._input_mean = data["_input_mean"]
        self._input_std = data["_input_std"]
        self._threshold = float(data["_threshold"][0])
        self._weights = {
            k: data[k] for k in data.files
            if not k.startswith("_")
        }
