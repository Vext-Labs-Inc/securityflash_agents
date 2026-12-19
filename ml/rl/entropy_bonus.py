"""
VEXT Brain - Entropy Exploration Bonus (#88)

Adds entropy-based exploration bonus to the policy's reward signal.
Encourages the policy to maintain action diversity (high entropy in
action distribution) rather than collapsing to a narrow set of tools.

Integrates with: reward_shaper.py — additional reward term.

Usage:
    bonus = EntropyExplorationBonus(coefficient=0.01)
    reward_bonus = bonus.compute(action_probs)
    # Add to step reward: total_reward = base_reward + reward_bonus
"""

import logging
from typing import Dict

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_COEFFICIENT = 0.01
DEFAULT_TARGET_ENTROPY_RATIO = 0.5


class EntropyExplorationBonus:
    """
    Entropy bonus for encouraging action diversity.

    Adds H(π(·|s)) * coefficient to the reward, where H is the
    Shannon entropy of the policy's action distribution. This
    prevents premature convergence to a narrow set of tools.

    The bonus decays as the policy improves (measured by a
    target entropy ratio that decreases over training).
    """

    def __init__(
        self,
        num_actions: int = 50,
        coefficient: float = DEFAULT_COEFFICIENT,
        target_entropy_ratio: float = DEFAULT_TARGET_ENTROPY_RATIO,
        adaptive: bool = True,
    ):
        self.num_actions = num_actions
        self.coefficient = coefficient
        self.target_entropy_ratio = target_entropy_ratio
        self.adaptive = adaptive

        self._max_entropy = np.log(num_actions)
        self._target_entropy = self._max_entropy * target_entropy_ratio
        self._ema_entropy = self._max_entropy

    def compute(self, action_probs: np.ndarray) -> float:
        """
        Compute entropy bonus for current action distribution.

        Args:
            action_probs: (num_actions,) probability distribution.

        Returns:
            Entropy bonus value (always >= 0).
        """
        # Clip for numerical stability
        probs = np.clip(action_probs, 1e-10, 1.0)
        probs = probs / probs.sum()

        entropy = -np.sum(probs * np.log(probs))

        if self.adaptive:
            # Adaptive coefficient: increase bonus when entropy is below target
            self._ema_entropy = 0.95 * self._ema_entropy + 0.05 * entropy
            if self._ema_entropy < self._target_entropy:
                adaptive_coeff = self.coefficient * 2.0
            else:
                adaptive_coeff = self.coefficient
            return float(entropy * adaptive_coeff)

        return float(entropy * self.coefficient)

    def compute_from_logits(self, logits: np.ndarray) -> float:
        """Compute entropy bonus from raw logits (applies softmax)."""
        probs = _softmax(logits)
        return self.compute(probs)

    def get_entropy_ratio(self, action_probs: np.ndarray) -> float:
        """Get current entropy as ratio of maximum possible entropy."""
        probs = np.clip(action_probs, 1e-10, 1.0)
        probs = probs / probs.sum()
        entropy = -np.sum(probs * np.log(probs))
        return float(entropy / self._max_entropy)

    def get_stats(self) -> Dict[str, float]:
        """Statistics for monitoring."""
        return {
            "coefficient": self.coefficient,
            "target_entropy": self._target_entropy,
            "ema_entropy": self._ema_entropy,
            "max_entropy": self._max_entropy,
            "entropy_ratio": self._ema_entropy / self._max_entropy,
        }


def _softmax(x: np.ndarray) -> np.ndarray:
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()
