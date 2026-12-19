"""
VEXT Brain - Disentangled Representation (#28)

β-VAE style disentangled representation learning.
Separates state encoding into independent factors:
target properties, agent state, vuln indicators, etc.

Integrates with: state_encoder.py — structured feature extraction.

Usage:
    dr = DisentangledRepr(input_dim=205, n_factors=8, factor_dim=16)
    factors = dr.encode(state)
    reconstructed = dr.decode(factors)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

FACTOR_NAMES = [
    "target_properties",
    "agent_state",
    "vuln_indicators",
    "tool_history",
    "network_topology",
    "auth_state",
    "response_patterns",
    "temporal_context",
]


class DisentangledRepr:
    """
    β-VAE disentangled representation learning.

    Learns latent factors z = [z_1, ..., z_K] where each z_k
    captures an independent aspect of the state. Uses higher
    β for stronger disentanglement (at cost of reconstruction).
    """

    def __init__(
        self,
        input_dim: int = 205,
        n_factors: int = 8,
        factor_dim: int = 16,
        beta: float = 4.0,
        lr: float = 1e-3,
    ):
        self.input_dim = input_dim
        self.n_factors = n_factors
        self.factor_dim = factor_dim
        self.latent_dim = n_factors * factor_dim
        self.beta = beta
        self.lr = lr

        # Encoder: input → hidden → (mu, log_var)
        hidden = 128
        s1 = np.sqrt(2.0 / input_dim)
        self.enc_W1 = np.random.randn(hidden, input_dim).astype(np.float32) * s1
        self.enc_b1 = np.zeros(hidden, dtype=np.float32)

        s2 = np.sqrt(2.0 / hidden)
        self.enc_W_mu = np.random.randn(self.latent_dim, hidden).astype(np.float32) * s2
        self.enc_b_mu = np.zeros(self.latent_dim, dtype=np.float32)
        self.enc_W_logvar = np.random.randn(self.latent_dim, hidden).astype(np.float32) * 0.01
        self.enc_b_logvar = np.zeros(self.latent_dim, dtype=np.float32)

        # Decoder: latent → hidden → input
        s3 = np.sqrt(2.0 / self.latent_dim)
        self.dec_W1 = np.random.randn(hidden, self.latent_dim).astype(np.float32) * s3
        self.dec_b1 = np.zeros(hidden, dtype=np.float32)
        self.dec_W2 = np.random.randn(input_dim, hidden).astype(np.float32) * s2
        self.dec_b2 = np.zeros(input_dim, dtype=np.float32)

        self._n_updates = 0
        self._fitted = False

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Encode input to disentangled factors (deterministic)."""
        h = np.maximum(0, self.enc_W1 @ x + self.enc_b1)
        mu = self.enc_W_mu @ h + self.enc_b_mu
        return mu  # Deterministic: use mean

    def encode_stochastic(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encode with reparameterization. Returns (z, mu, log_var)."""
        h = np.maximum(0, self.enc_W1 @ x + self.enc_b1)
        mu = self.enc_W_mu @ h + self.enc_b_mu
        log_var = self.enc_W_logvar @ h + self.enc_b_logvar
        log_var = np.clip(log_var, -10, 2)

        # Reparameterization trick
        std = np.exp(0.5 * log_var)
        eps = np.random.randn(*mu.shape).astype(np.float32)
        z = mu + std * eps

        return z, mu, log_var

    def decode(self, z: np.ndarray) -> np.ndarray:
        """Decode latent factors back to input space."""
        h = np.maximum(0, self.dec_W1 @ z + self.dec_b1)
        return self.dec_W2 @ h + self.dec_b2

    def get_factor(self, x: np.ndarray, factor_idx: int) -> np.ndarray:
        """Get a specific disentangled factor."""
        z = self.encode(x)
        start = factor_idx * self.factor_dim
        end = start + self.factor_dim
        return z[start:end]

    def get_all_factors(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """Get all named factors."""
        z = self.encode(x)
        factors = {}
        for i in range(self.n_factors):
            name = FACTOR_NAMES[i] if i < len(FACTOR_NAMES) else f"factor_{i}"
            start = i * self.factor_dim
            factors[name] = z[start:start + self.factor_dim]
        return factors

    def fit(
        self, data: np.ndarray, n_epochs: int = 50, batch_size: int = 64
    ) -> Dict[str, float]:
        """
        Train β-VAE on state data.

        Loss = Reconstruction + β * KL-divergence
        """
        n = len(data)
        best_loss = float("inf")

        for epoch in range(n_epochs):
            indices = np.random.permutation(n)
            total_recon = 0.0
            total_kl = 0.0

            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                batch = data[indices[start:end]]
                bs = len(batch)

                for i in range(bs):
                    x = batch[i]

                    # Encode
                    h_enc = np.maximum(0, self.enc_W1 @ x + self.enc_b1)
                    mu = self.enc_W_mu @ h_enc + self.enc_b_mu
                    log_var = np.clip(
                        self.enc_W_logvar @ h_enc + self.enc_b_logvar, -10, 2
                    )

                    # Sample
                    std = np.exp(0.5 * log_var)
                    eps = np.random.randn(*mu.shape).astype(np.float32)
                    z = mu + std * eps

                    # Decode
                    h_dec = np.maximum(0, self.dec_W1 @ z + self.dec_b1)
                    x_hat = self.dec_W2 @ h_dec + self.dec_b2

                    # Losses
                    recon_loss = np.sum((x - x_hat) ** 2)
                    kl_loss = -0.5 * np.sum(1 + log_var - mu ** 2 - np.exp(log_var))

                    total_recon += recon_loss
                    total_kl += kl_loss

                    # Gradient: d_recon / d_decoder
                    d_xhat = -2.0 * (x - x_hat) / (bs * n)
                    self.dec_W2 -= self.lr * np.outer(d_xhat, h_dec)
                    self.dec_b2 -= self.lr * d_xhat
                    dh_dec = self.dec_W2.T @ d_xhat
                    dh_dec *= (h_dec > 0).astype(np.float32)
                    self.dec_W1 -= self.lr * np.outer(dh_dec, z)
                    self.dec_b1 -= self.lr * dh_dec

                    # KL gradient on mu and log_var
                    d_mu = self.beta * mu / (bs * n)
                    d_logvar = self.beta * 0.5 * (np.exp(log_var) - 1) / (bs * n)

                    self.enc_W_mu -= self.lr * np.outer(d_mu, h_enc)
                    self.enc_b_mu -= self.lr * d_mu
                    self.enc_W_logvar -= self.lr * np.outer(d_logvar, h_enc)
                    self.enc_b_logvar -= self.lr * d_logvar

            avg_loss = (total_recon + self.beta * total_kl) / n
            if avg_loss < best_loss:
                best_loss = avg_loss
            self._n_updates += 1

        self._fitted = True
        metrics = {
            "total_loss": best_loss,
            "recon_loss": total_recon / n,
            "kl_loss": total_kl / n,
        }
        logger.info(f"β-VAE fit: loss={best_loss:.4f}, β={self.beta}")
        return metrics

    def interpolate(
        self, x1: np.ndarray, x2: np.ndarray, factor_idx: int, steps: int = 5
    ) -> List[np.ndarray]:
        """Interpolate a single factor between two inputs."""
        z1 = self.encode(x1)
        z2 = self.encode(x2)
        results = []
        for t in np.linspace(0, 1, steps):
            z = z1.copy()
            start = factor_idx * self.factor_dim
            end = start + self.factor_dim
            z[start:end] = (1 - t) * z1[start:end] + t * z2[start:end]
            results.append(self.decode(z))
        return results

    def get_stats(self) -> Dict[str, float]:
        return {
            "fitted": float(self._fitted),
            "n_updates": self._n_updates,
            "beta": self.beta,
            "enc_norm": float(np.linalg.norm(self.enc_W_mu)),
            "dec_norm": float(np.linalg.norm(self.dec_W2)),
        }

    def save(self, path: str):
        np.savez(
            path,
            enc_W1=self.enc_W1, enc_b1=self.enc_b1,
            enc_W_mu=self.enc_W_mu, enc_b_mu=self.enc_b_mu,
            enc_W_logvar=self.enc_W_logvar, enc_b_logvar=self.enc_b_logvar,
            dec_W1=self.dec_W1, dec_b1=self.dec_b1,
            dec_W2=self.dec_W2, dec_b2=self.dec_b2,
        )

    def load(self, path: str):
        d = np.load(path)
        self.enc_W1, self.enc_b1 = d["enc_W1"], d["enc_b1"]
        self.enc_W_mu, self.enc_b_mu = d["enc_W_mu"], d["enc_b_mu"]
        self.enc_W_logvar, self.enc_b_logvar = d["enc_W_logvar"], d["enc_b_logvar"]
        self.dec_W1, self.dec_b1 = d["dec_W1"], d["dec_b1"]
        self.dec_W2, self.dec_b2 = d["dec_W2"], d["dec_b2"]
        self._fitted = True
