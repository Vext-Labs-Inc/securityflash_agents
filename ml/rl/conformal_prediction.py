"""
VEXT Brain - Conformal Prediction (#94)

Distribution-free prediction sets with guaranteed coverage.
Given a confidence level α, produces a set of actions that
contains the correct action with probability ≥ 1-α.

Depends on: #92 (MC Dropout) for nonconformity scores.
Integrates with: hybrid_decider.py — when prediction set is large
(high uncertainty), fall back to LLM.

Usage:
    cp = ConformalPredictor(alpha=0.1)
    cp.calibrate(val_logits, val_outcomes)
    pred_set = cp.predict_set(new_logits)
    # pred_set contains indices of valid actions
    # len(pred_set) indicates uncertainty
"""

import logging
from typing import Dict, List, Optional, Set

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_ALPHA = 0.1  # 90% coverage guarantee


class ConformalPredictor:
    """
    Split conformal prediction for action selection.

    Calibrates on a held-out validation set to determine the
    threshold for including actions in the prediction set.
    Guarantees: P(correct action ∈ prediction set) ≥ 1 - α.
    """

    def __init__(self, alpha: float = DEFAULT_ALPHA):
        self.alpha = alpha
        self._threshold: float = 0.0
        self._calibrated = False

    def calibrate(self, logits: np.ndarray, outcomes: np.ndarray):
        """
        Calibrate conformal threshold on validation data.

        Args:
            logits: (N, A) raw logits from policy.
            outcomes: (N,) integer indices of correct actions.
        """
        n = len(logits)
        # Compute nonconformity scores: 1 - softmax(correct action)
        probs = _softmax_batch(logits)
        scores = 1.0 - probs[np.arange(n), outcomes.astype(int)]

        # Threshold = (1-α)(1 + 1/n) quantile of calibration scores
        q = min((1 - self.alpha) * (1 + 1 / n), 1.0)
        self._threshold = float(np.quantile(scores, q))
        self._calibrated = True

        # Compute average prediction set size on calibration data
        avg_size = np.mean([
            len(self._make_set(logits[i]))
            for i in range(min(n, 500))
        ])
        logger.info(
            f"Conformal calibration: α={self.alpha}, "
            f"threshold={self._threshold:.4f}, "
            f"avg set size={avg_size:.1f}"
        )

    def predict_set(self, logits: np.ndarray) -> List[int]:
        """
        Compute prediction set with coverage guarantee.

        Args:
            logits: (A,) raw logits for a single state.

        Returns:
            List of action indices in the prediction set.
            Guaranteed to contain correct action with prob ≥ 1-α.
        """
        if not self._calibrated:
            return list(range(len(logits)))
        return self._make_set(logits)

    def _make_set(self, logits: np.ndarray) -> List[int]:
        """Build prediction set from logits and calibrated threshold."""
        probs = _softmax(logits)
        # Include action i if 1 - p(i) ≤ threshold
        # i.e., p(i) ≥ 1 - threshold
        included = []
        for i in range(len(probs)):
            if 1.0 - probs[i] <= self._threshold:
                included.append(i)

        # Always include at least the top action
        if not included:
            included = [int(np.argmax(probs))]

        return included

    def prediction_set_size(self, logits: np.ndarray) -> int:
        """Get size of prediction set (proxy for uncertainty)."""
        return len(self.predict_set(logits))

    def is_uncertain(self, logits: np.ndarray, size_threshold: int = 5) -> bool:
        """
        Check if the prediction is uncertain (large prediction set).

        A large prediction set means many actions are plausible →
        the policy is uncertain and should fall back to LLM.

        Args:
            logits: (A,) raw logits.
            size_threshold: Maximum set size before declaring uncertain.
        """
        return self.prediction_set_size(logits) > size_threshold

    def get_adaptive_mask(self, logits: np.ndarray) -> np.ndarray:
        """
        Get binary mask from conformal prediction set.

        Can be used to constrain the policy to only consider
        actions in the prediction set.

        Args:
            logits: (A,) raw logits.

        Returns:
            (A,) binary mask (1 = in set, 0 = excluded).
        """
        pred_set = set(self.predict_set(logits))
        mask = np.zeros(len(logits), dtype=np.float32)
        for idx in pred_set:
            mask[idx] = 1.0
        return mask

    def evaluate_coverage(
        self, logits: np.ndarray, outcomes: np.ndarray
    ) -> Dict[str, float]:
        """
        Evaluate empirical coverage and set sizes on test data.

        Args:
            logits: (N, A) test logits.
            outcomes: (N,) correct action indices.

        Returns:
            Dict with coverage rate and average set size.
        """
        n = len(logits)
        covered = 0
        total_size = 0

        for i in range(n):
            pred_set = self.predict_set(logits[i])
            if int(outcomes[i]) in pred_set:
                covered += 1
            total_size += len(pred_set)

        return {
            "empirical_coverage": covered / max(n, 1),
            "target_coverage": 1 - self.alpha,
            "avg_set_size": total_size / max(n, 1),
            "threshold": self._threshold,
        }


def _softmax(x: np.ndarray) -> np.ndarray:
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()


def _softmax_batch(x: np.ndarray) -> np.ndarray:
    e_x = np.exp(x - x.max(axis=-1, keepdims=True))
    return e_x / e_x.sum(axis=-1, keepdims=True)
