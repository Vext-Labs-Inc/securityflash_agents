"""
VEXT Brain - Surprise Metric (#89)

Measures how surprising an observation is relative to the agent's
learned model of the environment. Uses KL divergence between
predicted and actual outcome distributions.

Complements #34 (RND Curiosity) — RND measures state novelty via
random networks, while Surprise measures prediction error of the
learned world model.

Integrates with: reward_shaper.py — surprise bonus for unexpected outcomes.

Usage:
    surprise = SurpriseMetric(state_dim=205)
    surprise.update_predictor(state, next_state)
    bonus = surprise.compute_surprise(state, next_state)
"""

import logging
from typing import Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_SURPRISE_COEFFICIENT = 0.1


class SurpriseMetric:
    """
    Prediction-error-based surprise for reward shaping.

    Maintains a simple linear predictor: s_{t+1} ≈ W @ s_t + b.
    Surprise = ||s_{t+1} - predicted||^2 (normalized).

    High surprise = environment behaved unexpectedly = worth investigating.
    """

    def __init__(
        self,
        state_dim: int = 205,
        learning_rate: float = 0.01,
        coefficient: float = DEFAULT_SURPRISE_COEFFICIENT,
        max_bonus: float = 1.0,
    ):
        self.state_dim = state_dim
        self.learning_rate = learning_rate
        self.coefficient = coefficient
        self.max_bonus = max_bonus

        # Simple linear predictor: next_state ≈ W @ state + b
        self._W = np.eye(state_dim, dtype=np.float64) * 0.9  # near-identity init
        self._b = np.zeros(state_dim, dtype=np.float64)

        # Running stats for normalization
        self._error_ema = 0.1
        self._n_updates = 0

    def predict(self, state: np.ndarray) -> np.ndarray:
        """Predict next state from current state."""
        return (self._W @ state + self._b).astype(np.float32)

    def compute_surprise(self, state: np.ndarray, next_state: np.ndarray) -> float:
        """
        Compute surprise score for a state transition.

        Args:
            state: (D,) current state.
            next_state: (D,) actual next state.

        Returns:
            Surprise score in [0, max_bonus].
        """
        predicted = self.predict(state)
        error = np.mean((next_state - predicted) ** 2)

        # Normalize by running average error
        if self._error_ema > 0:
            normalized_error = error / (self._error_ema + 1e-8)
        else:
            normalized_error = error

        # Clip to max bonus
        surprise = min(normalized_error * self.coefficient, self.max_bonus)
        return float(surprise)

    def update_predictor(self, state: np.ndarray, next_state: np.ndarray):
        """
        Online update of the linear predictor using SGD.

        Args:
            state: (D,) current state.
            next_state: (D,) actual next state.
        """
        predicted = self._W @ state + self._b
        error = next_state - predicted

        # SGD update
        self._W += self.learning_rate * np.outer(error, state) / (self.state_dim + 1e-8)
        self._b += self.learning_rate * error

        # Update error EMA
        mse = float(np.mean(error ** 2))
        self._error_ema = 0.99 * self._error_ema + 0.01 * mse
        self._n_updates += 1

    def surprise_reward_bonus(
        self, state: np.ndarray, next_state: np.ndarray
    ) -> float:
        """
        Compute and update: get surprise bonus AND train predictor.

        Call this once per step. Returns the bonus, then updates
        the predictor so future similar transitions are less surprising.
        """
        bonus = self.compute_surprise(state, next_state)
        self.update_predictor(state, next_state)
        return bonus

    def get_stats(self) -> Dict[str, float]:
        """Monitoring statistics."""
        return {
            "error_ema": self._error_ema,
            "n_updates": self._n_updates,
            "coefficient": self.coefficient,
            "predictor_norm": float(np.linalg.norm(self._W)),
        }

    def reset(self):
        """Reset predictor to initial state."""
        self._W = np.eye(self.state_dim, dtype=np.float64) * 0.9
        self._b = np.zeros(self.state_dim, dtype=np.float64)
        self._error_ema = 0.1
        self._n_updates = 0
