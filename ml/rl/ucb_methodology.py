"""
VEXT Brain - UCB1 Methodology Selection (#38)

Upper Confidence Bound algorithm for Strategist methodology exploration.
Balances exploitation (methodologies with high success rates) against
exploration (under-tried methodologies) using UCB1 formula.

Integrates with: strategist_policy.py — biases methodology logits
toward under-explored options.

UCB1 formula:
  score(m) = mean_reward(m) + c * sqrt(ln(N) / n(m))
  where N = total selections, n(m) = times methodology m was selected,
  c = exploration constant (default 1.41 = sqrt(2))
"""

import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

NUM_METHODOLOGIES = 55
DEFAULT_EXPLORATION_C = 1.41  # sqrt(2), standard UCB1


class UCBMethodologySelector:
    """
    UCB1-based methodology selection for the Strategist policy.

    Maintains per-methodology visit counts and reward statistics.
    Produces a UCB bonus vector that can be added to Strategist logits
    to encourage exploration of under-tried methodologies.
    """

    def __init__(
        self,
        num_methodologies: int = NUM_METHODOLOGIES,
        exploration_c: float = DEFAULT_EXPLORATION_C,
        decay: float = 0.999,
    ):
        self.num_methodologies = num_methodologies
        self.exploration_c = exploration_c
        self.decay = decay

        self._counts = np.zeros(num_methodologies, dtype=np.float64)
        self._reward_sum = np.zeros(num_methodologies, dtype=np.float64)
        self._total_count = 0

    def update(self, methodology_idx: int, reward: float):
        """Record outcome of selecting a methodology."""
        if not 0 <= methodology_idx < self.num_methodologies:
            return
        self._counts[methodology_idx] += 1
        self._reward_sum[methodology_idx] += reward
        self._total_count += 1

        # Apply decay to old statistics (non-stationary bandit)
        self._counts *= self.decay
        self._reward_sum *= self.decay

    def get_ucb_scores(self) -> np.ndarray:
        """
        Compute UCB1 scores for all methodologies.

        Returns:
            (num_methodologies,) array of UCB scores.
            Unvisited methodologies get +inf (forced exploration).
        """
        scores = np.zeros(self.num_methodologies, dtype=np.float32)

        if self._total_count == 0:
            return scores

        log_total = math.log(max(self._total_count, 1))

        for i in range(self.num_methodologies):
            if self._counts[i] < 1.0:
                scores[i] = float("inf")
            else:
                mean_reward = self._reward_sum[i] / self._counts[i]
                exploration_bonus = self.exploration_c * math.sqrt(
                    log_total / self._counts[i]
                )
                scores[i] = mean_reward + exploration_bonus

        return scores

    def get_logit_bonus(self, temperature: float = 1.0) -> np.ndarray:
        """
        Get additive bonus for Strategist methodology logits.

        Normalizes UCB scores to a reasonable range for logit addition.

        Args:
            temperature: Scaling factor for the bonus magnitude.

        Returns:
            (num_methodologies,) bonus to add to raw logits.
        """
        scores = self.get_ucb_scores()

        # Replace inf with max finite + 1
        finite_mask = np.isfinite(scores)
        if finite_mask.any():
            max_finite = scores[finite_mask].max()
            scores[~finite_mask] = max_finite + 1.0
        else:
            scores[:] = 1.0

        # Normalize to zero-mean, unit-variance
        mean = scores.mean()
        std = scores.std()
        if std > 0:
            scores = (scores - mean) / std

        return (scores * temperature).astype(np.float32)

    def select(self, policy_logits: Optional[np.ndarray] = None) -> int:
        """
        Select methodology using UCB1 (optionally combined with policy).

        Args:
            policy_logits: Optional raw logits from Strategist.
                If provided, adds UCB bonus before argmax.

        Returns:
            Index of selected methodology.
        """
        if policy_logits is not None:
            combined = policy_logits + self.get_logit_bonus()
            return int(np.argmax(combined))
        return int(np.argmax(self.get_ucb_scores()))

    def get_stats(self) -> Dict[str, float]:
        """Summary statistics for monitoring."""
        visited = (self._counts >= 1.0).sum()
        return {
            "total_selections": float(self._total_count),
            "methodologies_visited": float(visited),
            "coverage_pct": float(visited / self.num_methodologies * 100),
            "max_count": float(self._counts.max()),
            "min_count": float(self._counts[self._counts >= 1.0].min())
            if visited > 0
            else 0.0,
        }

    def reset(self):
        """Reset all statistics."""
        self._counts[:] = 0
        self._reward_sum[:] = 0
        self._total_count = 0
