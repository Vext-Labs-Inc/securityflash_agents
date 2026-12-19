"""
VEXT Brain - VAE Representation (#25)

Variational Autoencoder for learning compact, generative
state representations. Unlike #28 (β-VAE), this focuses
on reconstruction quality for state compression.

Integrates with: state_encoder.py — compressed representations.

Usage:
    vae = VAERepresentation(input_dim=205, latent_dim=32)
    vae.fit(states)
    z = vae.encode(state)
    reconstructed = vae.decode(z)
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class VAERepresentation:
    """
    Standard VAE for state compression.

    Encoder: x → μ, log σ² → z (reparameterized)
    Decoder: z → x̂
    Loss: ||x - x̂||² + KL(q(z|x) || p(z))
    """

    def __init__(
        self,
        input_dim: int = 205,
        hidden_dim: int = 128,
        latent_dim: int = 32,
        lr: float = 1e-3,
        kl_weight: float = 1.0,
    ):
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.kl_weight = kl_weight
        self.lr = lr

        # Encoder
        s1 = np.sqrt(2.0 / input_dim)
        self.enc_W1 = np.random.randn(hidden_dim, input_dim).astype(np.float32) * s1
        self.enc_b1 = np.zeros(hidden_dim, dtype=np.float32)
        s2 = np.sqrt(2.0 / hidden_dim)
        self.enc_W_mu = np.random.randn(latent_dim, hidden_dim).astype(np.float32) * s2
        self.enc_b_mu = np.zeros(latent_dim, dtype=np.float32)
        self.enc_W_lv = np.random.randn(latent_dim, hidden_dim).astype(np.float32) * 0.01
        self.enc_b_lv = np.zeros(latent_dim, dtype=np.float32)

        # Decoder
        s3 = np.sqrt(2.0 / latent_dim)
        self.dec_W1 = np.random.randn(hidden_dim, latent_dim).astype(np.float32) * s3
        self.dec_b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.dec_W2 = np.random.randn(input_dim, hidden_dim).astype(np.float32) * s2
        self.dec_b2 = np.zeros(input_dim, dtype=np.float32)

        self._fitted = False
        self._n_updates = 0

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Deterministic encoding (uses mean)."""
        h = np.maximum(0, self.enc_W1 @ x + self.enc_b1)
        return self.enc_W_mu @ h + self.enc_b_mu

    def encode_stochastic(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = np.maximum(0, self.enc_W1 @ x + self.enc_b1)
        mu = self.enc_W_mu @ h + self.enc_b_mu
        lv = np.clip(self.enc_W_lv @ h + self.enc_b_lv, -10, 2)
        z = mu + np.exp(0.5 * lv) * np.random.randn(self.latent_dim).astype(np.float32)
        return z, mu, lv

    def decode(self, z: np.ndarray) -> np.ndarray:
        h = np.maximum(0, self.dec_W1 @ z + self.dec_b1)
        return self.dec_W2 @ h + self.dec_b2

    def reconstruct(self, x: np.ndarray) -> np.ndarray:
        return self.decode(self.encode(x))

    def fit(self, data: np.ndarray, n_epochs: int = 50, batch_size: int = 64) -> Dict[str, float]:
        n = len(data)
        best_loss = float("inf")

        for epoch in range(n_epochs):
            idx = np.random.permutation(n)
            total_recon = 0.0
            total_kl = 0.0

            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                batch = data[idx[start:end]]
                bs = len(batch)

                for i in range(bs):
                    x = batch[i]
                    h = np.maximum(0, self.enc_W1 @ x + self.enc_b1)
                    mu = self.enc_W_mu @ h + self.enc_b_mu
                    lv = np.clip(self.enc_W_lv @ h + self.enc_b_lv, -10, 2)
                    z = mu + np.exp(0.5 * lv) * np.random.randn(self.latent_dim).astype(np.float32)

                    h_dec = np.maximum(0, self.dec_W1 @ z + self.dec_b1)
                    x_hat = self.dec_W2 @ h_dec + self.dec_b2

                    recon = np.sum((x - x_hat) ** 2)
                    kl = -0.5 * np.sum(1 + lv - mu ** 2 - np.exp(lv))
                    total_recon += recon
                    total_kl += kl

                    # Decoder gradient
                    dx = -2.0 * (x - x_hat) / (bs * n)
                    self.dec_W2 -= self.lr * np.outer(dx, h_dec)
                    self.dec_b2 -= self.lr * dx
                    dh_dec = self.dec_W2.T @ dx * (h_dec > 0).astype(np.float32)
                    self.dec_W1 -= self.lr * np.outer(dh_dec, z)
                    self.dec_b1 -= self.lr * dh_dec

                    # Encoder KL gradient
                    d_mu = self.kl_weight * mu / (bs * n)
                    d_lv = self.kl_weight * 0.5 * (np.exp(lv) - 1) / (bs * n)
                    self.enc_W_mu -= self.lr * np.outer(d_mu, h)
                    self.enc_b_mu -= self.lr * d_mu
                    self.enc_W_lv -= self.lr * np.outer(d_lv, h)
                    self.enc_b_lv -= self.lr * d_lv

            total = (total_recon + self.kl_weight * total_kl) / n
            if total < best_loss:
                best_loss = total
            self._n_updates += 1

        self._fitted = True
        logger.info(f"VAE fit: loss={best_loss:.4f}, recon={total_recon/n:.4f}, kl={total_kl/n:.4f}")
        return {"loss": best_loss, "recon": total_recon / n, "kl": total_kl / n}

    def sample(self, n: int = 1) -> np.ndarray:
        """Sample from prior p(z) = N(0, I) and decode."""
        z = np.random.randn(n, self.latent_dim).astype(np.float32)
        return np.array([self.decode(z[i]) for i in range(n)])

    def get_stats(self) -> Dict[str, float]:
        return {"fitted": float(self._fitted), "n_updates": self._n_updates}

    def save(self, path: str):
        np.savez(path, enc_W1=self.enc_W1, enc_b1=self.enc_b1, enc_W_mu=self.enc_W_mu, enc_b_mu=self.enc_b_mu, enc_W_lv=self.enc_W_lv, enc_b_lv=self.enc_b_lv, dec_W1=self.dec_W1, dec_b1=self.dec_b1, dec_W2=self.dec_W2, dec_b2=self.dec_b2)

    def load(self, path: str):
        d = np.load(path)
        self.enc_W1, self.enc_b1 = d["enc_W1"], d["enc_b1"]
        self.enc_W_mu, self.enc_b_mu = d["enc_W_mu"], d["enc_b_mu"]
        self.enc_W_lv, self.enc_b_lv = d["enc_W_lv"], d["enc_b_lv"]
        self.dec_W1, self.dec_b1 = d["dec_W1"], d["dec_b1"]
        self.dec_W2, self.dec_b2 = d["dec_W2"], d["dec_b2"]
        self._fitted = True
