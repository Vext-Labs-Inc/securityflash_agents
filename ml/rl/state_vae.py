"""
VEXT Brain — Variational Autoencoder for State Compression

Learns a compressed latent representation of the 205-dim state vector.
The encoder maps states to a 32-dim latent space, enabling smoother
policy learning and better generalization.

Usage:
    trainer = VAETrainer()
    trainer.train(states)
    latent = trainer.encode(state)  # 205-dim → 32-dim
"""

import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from ml.rl.state_encoder import RAW_STATE_DIM

logger = logging.getLogger(__name__)


@dataclass
class VAEConfig:
    state_dim: int = RAW_STATE_DIM
    hidden_dim: int = 128
    latent_dim: int = 32
    kl_weight: float = 0.001  # Beta-VAE weight (low for reconstruction priority)

    epochs: int = 50
    batch_size: int = 256
    learning_rate: float = 1e-3
    patience: int = 10
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir: str = "models/vext-vae"
    seed: int = 42


class StateVAE(nn.Module):
    """
    Variational Autoencoder for state compression.

    Encoder: 205 → 128 → (mu, logvar) → 32-dim latent
    Decoder: 32 → 64 → 128 → 205
    """

    def __init__(self, state_dim: int = RAW_STATE_DIM, hidden_dim: int = 128, latent_dim: int = 32):
        super().__init__()

        # Encoder
        self.enc1 = nn.Linear(state_dim, hidden_dim)
        self.enc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.mu_head = nn.Linear(hidden_dim // 2, latent_dim)
        self.logvar_head = nn.Linear(hidden_dim // 2, latent_dim)

        # Decoder
        self.dec1 = nn.Linear(latent_dim, hidden_dim // 2)
        self.dec2 = nn.Linear(hidden_dim // 2, hidden_dim)
        self.dec3 = nn.Linear(hidden_dim, state_dim)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.relu(self.enc1(x))
        h = F.relu(self.enc2(h))
        return self.mu_head(h), self.logvar_head(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.dec1(z))
        h = F.relu(self.dec2(h))
        return self.dec3(h)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

    @torch.no_grad()
    def get_latent(self, x: torch.Tensor) -> torch.Tensor:
        """Encode to latent space (deterministic: use mu only)."""
        self.eval()
        mu, _ = self.encode(x)
        return mu


class VAETrainer:
    """Trains the StateVAE on flywheel state vectors."""

    def __init__(self, config: VAEConfig = None):
        self.config = config or VAEConfig()
        torch.manual_seed(self.config.seed)

        self.model = StateVAE(
            state_dim=self.config.state_dim,
            hidden_dim=self.config.hidden_dim,
            latent_dim=self.config.latent_dim,
        ).to(self.config.device)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.config.learning_rate,
        )
        os.makedirs(self.config.output_dir, exist_ok=True)
        self._best_loss = float("inf")

    def train(self, states: np.ndarray) -> List[Dict[str, float]]:
        """
        Train VAE on state vectors.

        Args:
            states: (N, state_dim) numpy array.

        Returns:
            Per-epoch metrics.
        """
        # Split 90/10
        n = len(states)
        n_train = int(n * 0.9)
        perm = np.random.permutation(n)
        train_states = torch.from_numpy(states[perm[:n_train]]).float()
        val_states = torch.from_numpy(states[perm[n_train:]]).float()

        train_loader = DataLoader(
            TensorDataset(train_states), batch_size=self.config.batch_size, shuffle=True,
        )
        val_loader = DataLoader(
            TensorDataset(val_states), batch_size=self.config.batch_size,
        )

        logger.info("VAE training: %d train, %d val, latent_dim=%d",
                     n_train, n - n_train, self.config.latent_dim)

        all_metrics = []
        patience_counter = 0

        for epoch in range(self.config.epochs):
            train_loss, train_recon, train_kl = self._train_epoch(train_loader)
            val_loss, val_recon, val_kl = self._eval_epoch(val_loader)

            metrics = {
                "epoch": epoch + 1,
                "train_loss": train_loss, "train_recon": train_recon, "train_kl": train_kl,
                "val_loss": val_loss, "val_recon": val_recon, "val_kl": val_kl,
            }
            all_metrics.append(metrics)
            logger.info(
                "VAE Epoch %d/%d — train: loss=%.4f recon=%.4f kl=%.4f | val: loss=%.4f",
                epoch + 1, self.config.epochs, train_loss, train_recon, train_kl, val_loss,
            )

            if val_loss < self._best_loss - 1e-4:
                self._best_loss = val_loss
                patience_counter = 0
                self._save("vae_best.pt")
            else:
                patience_counter += 1
                if patience_counter >= self.config.patience:
                    logger.info("VAE early stopping at epoch %d", epoch + 1)
                    break

        self._save("vae_final.pt")
        return all_metrics

    def _train_epoch(self, loader: DataLoader) -> Tuple[float, float, float]:
        self.model.train()
        total_loss, total_recon, total_kl, n = 0, 0, 0, 0
        for (batch,) in loader:
            batch = batch.to(self.config.device)
            recon, mu, logvar = self.model(batch)

            recon_loss = F.mse_loss(recon, batch, reduction="sum")
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + self.config.kl_weight * kl_loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kl += kl_loss.item()
            n += batch.size(0)

        return total_loss / n, total_recon / n, total_kl / n

    @torch.no_grad()
    def _eval_epoch(self, loader: DataLoader) -> Tuple[float, float, float]:
        self.model.eval()
        total_loss, total_recon, total_kl, n = 0, 0, 0, 0
        for (batch,) in loader:
            batch = batch.to(self.config.device)
            recon, mu, logvar = self.model(batch)

            recon_loss = F.mse_loss(recon, batch, reduction="sum")
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + self.config.kl_weight * kl_loss

            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kl += kl_loss.item()
            n += batch.size(0)

        return total_loss / n, total_recon / n, total_kl / n

    def _save(self, filename: str):
        path = os.path.join(self.config.output_dir, filename)
        torch.save({"model_state_dict": self.model.state_dict(), "config": self.config}, path)

    def encode(self, state: np.ndarray) -> np.ndarray:
        """Encode a single state to latent space."""
        self.model.eval()
        with torch.no_grad():
            s = torch.from_numpy(state).float().unsqueeze(0).to(self.config.device)
            latent = self.model.get_latent(s)
            return latent[0].cpu().numpy()
