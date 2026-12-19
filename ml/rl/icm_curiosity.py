"""
VEXT Brain - Intrinsic Curiosity Module (#35)

ICM (Pathak et al.) for curiosity-driven exploration.
Learns forward and inverse dynamics models to generate
intrinsic reward from prediction error.

Complements #34 (RND) — ICM uses learned features while
RND uses random features. ICM better handles stochastic envs.

Integrates with: curiosity.py — alternative exploration bonus.

Usage:
    icm = ICMCuriosity(state_dim=205, num_actions=50)
    bonus = icm.compute_intrinsic_reward(state, action, next_state)
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_FEATURE_DIM = 64
DEFAULT_BONUS_SCALE = 0.01
DEFAULT_FORWARD_WEIGHT = 0.2


class ICMCuriosity:
    """
    Intrinsic Curiosity Module.

    Components:
    1. Feature encoder: φ(s) maps raw state to feature space
    2. Inverse model: predicts action from (φ(s), φ(s'))
    3. Forward model: predicts φ(s') from (φ(s), a)

    Intrinsic reward = ||φ(s') - forward_model(φ(s), a)||²
    """

    def __init__(
        self,
        state_dim: int = 205,
        num_actions: int = 50,
        feature_dim: int = DEFAULT_FEATURE_DIM,
        bonus_scale: float = DEFAULT_BONUS_SCALE,
        forward_weight: float = DEFAULT_FORWARD_WEIGHT,
        lr: float = 1e-3,
        max_bonus: float = 1.0,
    ):
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.feature_dim = feature_dim
        self.bonus_scale = bonus_scale
        self.forward_weight = forward_weight
        self.lr = lr
        self.max_bonus = max_bonus

        # Feature encoder: state → features
        s1 = np.sqrt(2.0 / state_dim)
        self.enc_W1 = np.random.randn(128, state_dim).astype(np.float32) * s1
        self.enc_b1 = np.zeros(128, dtype=np.float32)
        self.enc_W2 = np.random.randn(feature_dim, 128).astype(np.float32) * np.sqrt(2.0 / 128)
        self.enc_b2 = np.zeros(feature_dim, dtype=np.float32)

        # Inverse model: (φ(s), φ(s')) → action logits
        inv_in = feature_dim * 2
        si = np.sqrt(2.0 / inv_in)
        self.inv_W1 = np.random.randn(128, inv_in).astype(np.float32) * si
        self.inv_b1 = np.zeros(128, dtype=np.float32)
        self.inv_W2 = np.random.randn(num_actions, 128).astype(np.float32) * np.sqrt(2.0 / 128)
        self.inv_b2 = np.zeros(num_actions, dtype=np.float32)

        # Forward model: (φ(s), action_onehot) → predicted φ(s')
        fwd_in = feature_dim + num_actions
        sf = np.sqrt(2.0 / fwd_in)
        self.fwd_W1 = np.random.randn(128, fwd_in).astype(np.float32) * sf
        self.fwd_b1 = np.zeros(128, dtype=np.float32)
        self.fwd_W2 = np.random.randn(feature_dim, 128).astype(np.float32) * np.sqrt(2.0 / 128)
        self.fwd_b2 = np.zeros(feature_dim, dtype=np.float32)

        # Running stats for normalization
        self._reward_ema = 0.01
        self._n_updates = 0

    def _encode(self, state: np.ndarray) -> np.ndarray:
        """Encode state to feature space."""
        h = np.maximum(0, self.enc_W1 @ state + self.enc_b1)
        return self.enc_W2 @ h + self.enc_b2

    def _forward_model(self, phi_s: np.ndarray, action: int) -> np.ndarray:
        """Predict next state features from current features and action."""
        action_oh = np.zeros(self.num_actions, dtype=np.float32)
        action_oh[action] = 1.0
        x = np.concatenate([phi_s, action_oh])
        h = np.maximum(0, self.fwd_W1 @ x + self.fwd_b1)
        return self.fwd_W2 @ h + self.fwd_b2

    def _inverse_model(self, phi_s: np.ndarray, phi_next: np.ndarray) -> np.ndarray:
        """Predict action from state feature pair. Returns logits."""
        x = np.concatenate([phi_s, phi_next])
        h = np.maximum(0, self.inv_W1 @ x + self.inv_b1)
        return self.inv_W2 @ h + self.inv_b2

    def compute_intrinsic_reward(
        self, state: np.ndarray, action: int, next_state: np.ndarray
    ) -> float:
        """
        Compute curiosity reward and update models.

        Returns:
            Intrinsic reward bonus in [0, max_bonus].
        """
        phi_s = self._encode(state)
        phi_next = self._encode(next_state)

        # Forward prediction error = intrinsic reward
        phi_next_pred = self._forward_model(phi_s, action)
        forward_error = np.mean((phi_next - phi_next_pred) ** 2)

        # Normalize
        self._reward_ema = 0.99 * self._reward_ema + 0.01 * forward_error
        normalized = forward_error / (self._reward_ema + 1e-8)
        bonus = min(normalized * self.bonus_scale, self.max_bonus)

        # Update models
        self._update(state, action, next_state, phi_s, phi_next, phi_next_pred)

        return float(bonus)

    def _update(
        self,
        state: np.ndarray,
        action: int,
        next_state: np.ndarray,
        phi_s: np.ndarray,
        phi_next: np.ndarray,
        phi_next_pred: np.ndarray,
    ):
        """Update forward, inverse, and encoder models."""
        # Forward model gradient
        fwd_err = phi_next_pred - phi_next
        action_oh = np.zeros(self.num_actions, dtype=np.float32)
        action_oh[action] = 1.0
        fwd_in = np.concatenate([phi_s, action_oh])
        h_fwd = np.maximum(0, self.fwd_W1 @ fwd_in + self.fwd_b1)

        d_fwd = 2.0 * fwd_err * self.forward_weight
        self.fwd_W2 -= self.lr * np.outer(d_fwd, h_fwd)
        self.fwd_b2 -= self.lr * d_fwd
        dh_fwd = self.fwd_W2.T @ d_fwd
        dh_fwd *= (h_fwd > 0).astype(np.float32)
        self.fwd_W1 -= self.lr * np.outer(dh_fwd, fwd_in)
        self.fwd_b1 -= self.lr * dh_fwd

        # Inverse model gradient
        inv_in = np.concatenate([phi_s, phi_next])
        h_inv = np.maximum(0, self.inv_W1 @ inv_in + self.inv_b1)
        logits = self.inv_W2 @ h_inv + self.inv_b2
        probs = _softmax(logits)

        d_logits = -probs.copy()
        d_logits[action] += 1.0
        d_logits *= (1.0 - self.forward_weight)

        self.inv_W2 += self.lr * np.outer(d_logits, h_inv)
        self.inv_b2 += self.lr * d_logits
        dh_inv = self.inv_W2.T @ d_logits
        dh_inv *= (h_inv > 0).astype(np.float32)
        self.inv_W1 += self.lr * np.outer(dh_inv, inv_in)
        self.inv_b1 += self.lr * dh_inv

        self._n_updates += 1

    def get_prediction_accuracy(
        self, states: np.ndarray, actions: np.ndarray, next_states: np.ndarray
    ) -> float:
        """Evaluate inverse model accuracy on a batch."""
        correct = 0
        for i in range(len(states)):
            phi_s = self._encode(states[i])
            phi_next = self._encode(next_states[i])
            logits = self._inverse_model(phi_s, phi_next)
            if np.argmax(logits) == actions[i]:
                correct += 1
        return correct / max(len(states), 1)

    def get_stats(self) -> Dict[str, float]:
        return {
            "n_updates": self._n_updates,
            "reward_ema": self._reward_ema,
            "enc_norm": float(np.linalg.norm(self.enc_W2)),
            "fwd_norm": float(np.linalg.norm(self.fwd_W2)),
            "inv_norm": float(np.linalg.norm(self.inv_W2)),
        }

    def save(self, path: str):
        np.savez(
            path,
            enc_W1=self.enc_W1, enc_b1=self.enc_b1,
            enc_W2=self.enc_W2, enc_b2=self.enc_b2,
            inv_W1=self.inv_W1, inv_b1=self.inv_b1,
            inv_W2=self.inv_W2, inv_b2=self.inv_b2,
            fwd_W1=self.fwd_W1, fwd_b1=self.fwd_b1,
            fwd_W2=self.fwd_W2, fwd_b2=self.fwd_b2,
            reward_ema=np.array([self._reward_ema]),
        )

    def load(self, path: str):
        d = np.load(path)
        self.enc_W1, self.enc_b1 = d["enc_W1"], d["enc_b1"]
        self.enc_W2, self.enc_b2 = d["enc_W2"], d["enc_b2"]
        self.inv_W1, self.inv_b1 = d["inv_W1"], d["inv_b1"]
        self.inv_W2, self.inv_b2 = d["inv_W2"], d["inv_b2"]
        self.fwd_W1, self.fwd_b1 = d["fwd_W1"], d["fwd_b1"]
        self.fwd_W2, self.fwd_b2 = d["fwd_W2"], d["fwd_b2"]
        if "reward_ema" in d:
            self._reward_ema = float(d["reward_ema"][0])


def _softmax(x: np.ndarray) -> np.ndarray:
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()
