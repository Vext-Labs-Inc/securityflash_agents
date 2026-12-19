"""
VEXT Brain - RND v2 Enhanced (#34b)

Enhanced Random Network Distillation with per-state
normalization, running observation stats, and combined
intrinsic/extrinsic reward shaping.

Integrates with: curiosity.py — enhanced exploration bonus.

Usage:
    rnd = RNDv2(state_dim=205)
    bonus = rnd.compute_bonus(state)
    rnd.update(states)
"""

import logging
from typing import Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


class RNDv2:
    """
    Enhanced RND with observation normalization and
    reward normalization for stable training.
    """

    def __init__(
        self,
        state_dim: int = 205,
        embed_dim: int = 64,
        hidden_dim: int = 128,
    ):
        self.state_dim = state_dim
        self.embed_dim = embed_dim

        s = np.sqrt(2.0 / state_dim)
        s_h = np.sqrt(2.0 / hidden_dim)

        # Fixed target network (random, never updated)
        self.target_W1 = np.random.randn(hidden_dim, state_dim).astype(np.float32) * s
        self.target_b1 = np.random.randn(hidden_dim).astype(np.float32) * 0.01
        self.target_W2 = np.random.randn(embed_dim, hidden_dim).astype(np.float32) * s_h

        # Predictor network (trained to match target)
        self.pred_W1 = np.random.randn(hidden_dim, state_dim).astype(np.float32) * s
        self.pred_b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.pred_W2 = np.random.randn(hidden_dim, hidden_dim).astype(np.float32) * s_h
        self.pred_b2 = np.zeros(hidden_dim, dtype=np.float32)
        self.pred_W3 = np.random.randn(embed_dim, hidden_dim).astype(np.float32) * s_h
        self.pred_b3 = np.zeros(embed_dim, dtype=np.float32)

        # Running observation normalization (Welford's)
        self._obs_mean = np.zeros(state_dim, dtype=np.float64)
        self._obs_var = np.ones(state_dim, dtype=np.float64)
        self._obs_count = 0

        # Running reward normalization
        self._reward_mean = 0.0
        self._reward_var = 1.0
        self._reward_count = 0

        self._total_steps = 0

    def _normalize_obs(self, state: np.ndarray) -> np.ndarray:
        """Normalize observation using running stats."""
        std = np.sqrt(self._obs_var + 1e-8).astype(np.float32)
        return ((state - self._obs_mean.astype(np.float32)) / std).astype(np.float32)

    def _update_obs_stats(self, states: np.ndarray):
        """Update running observation stats (Welford's)."""
        for state in states:
            self._obs_count += 1
            delta = state.astype(np.float64) - self._obs_mean
            self._obs_mean += delta / self._obs_count
            delta2 = state.astype(np.float64) - self._obs_mean
            self._obs_var += (delta * delta2 - self._obs_var) / self._obs_count

    def _normalize_reward(self, reward: float) -> float:
        """Normalize intrinsic reward."""
        self._reward_count += 1
        delta = reward - self._reward_mean
        self._reward_mean += delta / self._reward_count
        delta2 = reward - self._reward_mean
        self._reward_var += (delta * delta2 - self._reward_var) / self._reward_count
        return reward / (np.sqrt(self._reward_var) + 1e-8)

    def _target_forward(self, state: np.ndarray) -> np.ndarray:
        """Fixed target network."""
        h = np.maximum(0, self.target_W1 @ state + self.target_b1)
        return self.target_W2 @ h

    def _predictor_forward(self, state: np.ndarray) -> np.ndarray:
        """Trainable predictor network."""
        h1 = np.maximum(0, self.pred_W1 @ state + self.pred_b1)
        h2 = np.maximum(0, self.pred_W2 @ h1 + self.pred_b2)
        return self.pred_W3 @ h2 + self.pred_b3

    def compute_bonus(self, state: np.ndarray) -> float:
        """Compute exploration bonus for a state."""
        if len(state) < self.state_dim:
            state = np.pad(state, (0, self.state_dim - len(state)))
        elif len(state) > self.state_dim:
            state = state[:self.state_dim]

        norm_state = self._normalize_obs(state)
        target = self._target_forward(norm_state)
        pred = self._predictor_forward(norm_state)

        raw_bonus = float(np.mean((target - pred) ** 2))
        normalized = self._normalize_reward(raw_bonus)

        self._total_steps += 1
        return max(0, normalized)

    def compute_bonus_batch(self, states: np.ndarray) -> np.ndarray:
        """Compute bonuses for a batch of states."""
        return np.array([self.compute_bonus(s) for s in states])

    def update(self, states: np.ndarray, lr: float = 0.001):
        """Train predictor to match target on given states."""
        self._update_obs_stats(states)

        for state in states:
            if len(state) < self.state_dim:
                state = np.pad(state, (0, self.state_dim - len(state)))
            elif len(state) > self.state_dim:
                state = state[:self.state_dim]

            norm_state = self._normalize_obs(state)
            target = self._target_forward(norm_state)
            pred = self._predictor_forward(norm_state)

            # Backprop through predictor
            error = pred - target
            h1 = np.maximum(0, self.pred_W1 @ norm_state + self.pred_b1)
            h2 = np.maximum(0, self.pred_W2 @ h1 + self.pred_b2)

            grad_W3 = np.outer(error, h2)
            self.pred_W3 -= lr * grad_W3
            self.pred_b3 -= lr * error

    def get_novelty_ranking(self, states: np.ndarray) -> np.ndarray:
        """Rank states by novelty (higher = more novel)."""
        bonuses = self.compute_bonus_batch(states)
        return np.argsort(bonuses)[::-1]

    def get_stats(self) -> Dict[str, float]:
        return {
            "total_steps": self._total_steps,
            "obs_count": self._obs_count,
            "reward_mean": self._reward_mean,
            "reward_std": float(np.sqrt(self._reward_var)),
        }

    def save(self, path: str):
        np.savez(path, pred_W1=self.pred_W1, pred_b1=self.pred_b1,
                 pred_W2=self.pred_W2, pred_b2=self.pred_b2,
                 pred_W3=self.pred_W3, pred_b3=self.pred_b3,
                 target_W1=self.target_W1, target_b1=self.target_b1,
                 target_W2=self.target_W2,
                 obs_mean=self._obs_mean, obs_var=self._obs_var,
                 obs_count=np.array([self._obs_count]))

    def load(self, path: str):
        d = np.load(path)
        self.pred_W1, self.pred_b1 = d["pred_W1"], d["pred_b1"]
        self.pred_W2, self.pred_b2 = d["pred_W2"], d["pred_b2"]
        self.pred_W3, self.pred_b3 = d["pred_W3"], d["pred_b3"]
        self.target_W1, self.target_b1 = d["target_W1"], d["target_b1"]
        self.target_W2 = d["target_W2"]
        self._obs_mean, self._obs_var = d["obs_mean"], d["obs_var"]
        self._obs_count = int(d["obs_count"][0])
