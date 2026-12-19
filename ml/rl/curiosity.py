"""
VEXT Brain - Intrinsic Curiosity Module

Provides exploration bonus for the online RL loop by rewarding
the agent for visiting novel (state, action) combinations.

Uses Random Network Distillation (RND) — a fixed random network
produces target embeddings, a learned predictor tries to match them.
High prediction error = novel state = curiosity bonus.

This drives the agent to try tool/target combinations it has never
seen before, discovering attack paths beyond the offline training data.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional

from ml.rl.state_encoder import RAW_STATE_DIM, NUM_ACTIONS


class CuriosityModule:
    """
    Random Network Distillation (RND) for intrinsic curiosity.

    Two networks:
      - Target: random, fixed (never trained)
      - Predictor: trained to match target's output

    Novel states → predictor can't match → high error → high bonus.
    Familiar states → predictor matches well → low error → low bonus.

    The bonus is added to the extrinsic reward during online RL.
    """

    def __init__(
        self,
        state_dim: int = RAW_STATE_DIM,
        num_actions: int = NUM_ACTIONS,
        embedding_dim: int = 64,
        bonus_scale: float = 0.1,
        learning_rate: float = 1e-3,
        device: str = "cpu",
    ):
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.embedding_dim = embedding_dim
        self.bonus_scale = bonus_scale
        self.device = device

        input_dim = state_dim + num_actions  # concat state + action one-hot

        # Target network (fixed random)
        self.target_net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, embedding_dim),
        ).to(device)

        # Freeze target network
        for param in self.target_net.parameters():
            param.requires_grad = False

        # Predictor network (trained)
        self.predictor_net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, embedding_dim),
        ).to(device)

        self.optimizer = torch.optim.Adam(
            self.predictor_net.parameters(), lr=learning_rate,
        )

        # Running stats for normalization
        self._bonus_mean = 0.0
        self._bonus_var = 1.0
        self._bonus_count = 0

    @torch.no_grad()
    def compute_bonus(
        self,
        state: np.ndarray,       # (state_dim,)
        action_type_idx: int,
        tool_idx: int,
    ) -> float:
        """
        Compute intrinsic curiosity bonus for a (state, action) pair.

        High bonus = novel, unexplored combination.
        Low bonus = familiar, well-explored combination.

        Returns:
            Scalar curiosity bonus (non-negative).
        """
        # Build input: state + action one-hot
        action_onehot = np.zeros(self.num_actions, dtype=np.float32)
        if 0 <= tool_idx < self.num_actions:
            action_onehot[tool_idx] = 1.0

        x = np.concatenate([state, action_onehot])
        x_tensor = torch.from_numpy(x).float().unsqueeze(0).to(self.device)

        # Compute prediction error
        target_emb = self.target_net(x_tensor)
        pred_emb = self.predictor_net(x_tensor)
        error = ((target_emb - pred_emb) ** 2).sum().item()

        # Normalize bonus
        self._update_stats(error)
        normalized = (error - self._bonus_mean) / max(np.sqrt(self._bonus_var), 1e-8)
        bonus = max(normalized * self.bonus_scale, 0.0)

        return bonus

    def update(
        self,
        states: np.ndarray,       # (batch, state_dim)
        action_indices: np.ndarray,  # (batch,) tool indices
    ) -> float:
        """
        Train predictor network on a batch of (state, action) pairs.

        This makes the predictor better at predicting familiar states,
        which reduces their curiosity bonus over time.

        Returns:
            Mean prediction loss.
        """
        batch_size = states.shape[0]

        # Build action one-hots
        action_onehots = np.zeros((batch_size, self.num_actions), dtype=np.float32)
        for i, idx in enumerate(action_indices):
            if 0 <= idx < self.num_actions:
                action_onehots[i, idx] = 1.0

        x = np.concatenate([states, action_onehots], axis=1)
        x_tensor = torch.from_numpy(x).float().to(self.device)

        # Forward
        with torch.no_grad():
            target_emb = self.target_net(x_tensor)
        pred_emb = self.predictor_net(x_tensor)

        # MSE loss
        loss = ((target_emb - pred_emb) ** 2).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def _update_stats(self, value: float):
        """Update running mean/variance for normalization."""
        self._bonus_count += 1
        if self._bonus_count == 1:
            self._bonus_mean = value
            self._bonus_var = 0.0
        else:
            old_mean = self._bonus_mean
            self._bonus_mean += (value - old_mean) / self._bonus_count
            self._bonus_var += (value - old_mean) * (value - self._bonus_mean)
            self._bonus_var /= self._bonus_count

    def state_dict(self) -> dict:
        """Save curiosity module state."""
        return {
            "predictor": self.predictor_net.state_dict(),
            "target": self.target_net.state_dict(),
            "bonus_mean": self._bonus_mean,
            "bonus_var": self._bonus_var,
            "bonus_count": self._bonus_count,
        }

    def load_state_dict(self, state: dict):
        """Load curiosity module state."""
        self.predictor_net.load_state_dict(state["predictor"])
        self.target_net.load_state_dict(state["target"])
        self._bonus_mean = state["bonus_mean"]
        self._bonus_var = state["bonus_var"]
        self._bonus_count = state["bonus_count"]
