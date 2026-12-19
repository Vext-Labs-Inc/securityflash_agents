"""
VEXT Brain - Ensemble Selection (#91)

Dynamic ensemble selection for combining multiple policy models.
Selects or weights ensemble members based on their recent performance
on similar states, rather than using fixed equal weights.

Depends on: #92 (MC Dropout) for individual model uncertainty.
Integrates with: policy_inference.py — replaces fixed averaging
with adaptive weighting.

Usage:
    selector = EnsembleSelector(n_models=3)
    selector.record_outcome(model_idx=0, state=s, reward=1.0)
    weights = selector.get_weights(current_state)
    blended = sum(w * logits for w, logits in zip(weights, model_outputs))
"""

import logging
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_WINDOW_SIZE = 100
DEFAULT_N_MODELS = 3


class EnsembleSelector:
    """
    Adaptive ensemble weighting based on recent model performance.

    Tracks each model's reward history and adjusts weights using
    exponential moving average of per-model returns. Models that
    have been performing well on recent states get higher weight.
    """

    def __init__(
        self,
        n_models: int = DEFAULT_N_MODELS,
        window_size: int = DEFAULT_WINDOW_SIZE,
        min_weight: float = 0.1,
        ema_alpha: float = 0.1,
    ):
        self.n_models = n_models
        self.window_size = window_size
        self.min_weight = min_weight
        self.ema_alpha = ema_alpha

        # Per-model performance tracking
        self._reward_history: List[deque] = [
            deque(maxlen=window_size) for _ in range(n_models)
        ]
        self._ema_rewards = np.ones(n_models, dtype=np.float64) / n_models
        self._total_samples = np.zeros(n_models, dtype=np.int64)

    def record_outcome(self, model_idx: int, reward: float):
        """
        Record the reward obtained when following model_idx's suggestion.

        Args:
            model_idx: Which model's action was executed.
            reward: Reward received.
        """
        if not 0 <= model_idx < self.n_models:
            return

        self._reward_history[model_idx].append(reward)
        self._total_samples[model_idx] += 1

        # Update EMA
        self._ema_rewards[model_idx] = (
            (1 - self.ema_alpha) * self._ema_rewards[model_idx]
            + self.ema_alpha * reward
        )

    def get_weights(self) -> np.ndarray:
        """
        Get current ensemble weights based on model performance.

        Returns:
            (n_models,) weight vector summing to 1.0.
        """
        # Softmax over EMA rewards
        scores = self._ema_rewards.copy()

        # Temperature-scaled softmax
        scores = scores - scores.max()  # numerical stability
        weights = np.exp(scores)
        weights = weights / weights.sum()

        # Enforce minimum weight (no model is fully ignored)
        weights = np.maximum(weights, self.min_weight)
        weights = weights / weights.sum()

        return weights.astype(np.float32)

    def blend_logits(self, all_logits: List[np.ndarray]) -> np.ndarray:
        """
        Blend logits from multiple models using adaptive weights.

        Args:
            all_logits: List of (num_actions,) arrays, one per model.

        Returns:
            (num_actions,) blended logits.
        """
        weights = self.get_weights()
        blended = np.zeros_like(all_logits[0], dtype=np.float32)
        for w, logits in zip(weights, all_logits):
            blended += w * logits
        return blended

    def select_best_model(self) -> int:
        """Select the model with highest recent performance."""
        return int(np.argmax(self._ema_rewards))

    def get_stats(self) -> Dict[str, any]:
        """Performance statistics for monitoring."""
        weights = self.get_weights()
        return {
            "weights": weights.tolist(),
            "ema_rewards": self._ema_rewards.tolist(),
            "total_samples": self._total_samples.tolist(),
            "best_model": int(np.argmax(self._ema_rewards)),
            "weight_entropy": float(-np.sum(weights * np.log(weights + 1e-10))),
        }

    def reset(self):
        """Reset all tracking."""
        for h in self._reward_history:
            h.clear()
        self._ema_rewards[:] = 1.0 / self.n_models
        self._total_samples[:] = 0
