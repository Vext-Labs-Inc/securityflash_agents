"""
VEXT Brain - Local Outlier Factor Novelty Detection (#55)

LOF-based novelty scoring for agent actions and state transitions.
Identifies genuinely novel states vs. redundant exploration, used
to shape exploration rewards.

Integrates with: reward_shaper.py — novelty bonus for visiting
truly novel states (vs. revisiting familiar territory).

Usage:
    lof = LOFNoveltyScorer(n_neighbors=20)
    lof.fit(historical_states)
    novelty = lof.novelty_score(new_state)  # higher = more novel
"""

import logging
from typing import Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_N_NEIGHBORS = 20
DEFAULT_NOVELTY_THRESHOLD = 1.5


class LOFNoveltyScorer:
    """
    Local Outlier Factor for state novelty scoring.

    LOF measures how isolated a point is relative to its neighbors.
    Points with LOF >> 1 are in sparser regions (more novel).
    Points with LOF ~ 1 are in regions of similar density (familiar).
    """

    def __init__(
        self,
        n_neighbors: int = DEFAULT_N_NEIGHBORS,
        novelty_threshold: float = DEFAULT_NOVELTY_THRESHOLD,
    ):
        self.n_neighbors = n_neighbors
        self.novelty_threshold = novelty_threshold
        self._lof = None
        self._fitted = False

    def fit(self, X: np.ndarray):
        """
        Fit LOF on historical state vectors.

        Args:
            X: (N, D) array of state vectors from training runs.
        """
        from sklearn.neighbors import LocalOutlierFactor

        self._lof = LocalOutlierFactor(
            n_neighbors=min(self.n_neighbors, len(X) - 1),
            novelty=True,
            contamination="auto",
            n_jobs=-1,
        )
        self._lof.fit(X)
        self._fitted = True
        logger.info(f"LOF fitted on {X.shape[0]} samples, {X.shape[1]} features")

    def novelty_score(self, x: np.ndarray) -> float:
        """
        Compute novelty score for a single state.

        Args:
            x: (D,) state vector.

        Returns:
            Novelty score. Higher = more novel.
            Based on negative LOF decision function (flipped so positive = novel).
        """
        if not self._fitted:
            return 0.0
        # decision_function returns negative for outliers
        score = -self._lof.decision_function(x.reshape(1, -1))[0]
        return float(max(score, 0.0))

    def is_novel(self, x: np.ndarray) -> bool:
        """Check if state is novel (above threshold)."""
        return self.novelty_score(x) > self.novelty_threshold

    def novelty_reward_bonus(
        self, x: np.ndarray, max_bonus: float = 0.5
    ) -> float:
        """
        Compute reward bonus for visiting a novel state.

        Returns a bonus in [0, max_bonus] proportional to novelty.
        Used by reward_shaper.py to encourage genuine exploration.

        Args:
            x: (D,) state vector.
            max_bonus: Maximum reward bonus.

        Returns:
            Reward bonus value.
        """
        score = self.novelty_score(x)
        if score <= 0:
            return 0.0
        # Sigmoid-like scaling: bonus saturates at high novelty
        normalized = min(score / (self.novelty_threshold * 2), 1.0)
        return float(normalized * max_bonus)

    def score_batch(self, X: np.ndarray) -> np.ndarray:
        """Score novelty for a batch of states."""
        if not self._fitted:
            return np.zeros(len(X), dtype=np.float32)
        scores = -self._lof.decision_function(X)
        return np.maximum(scores, 0.0).astype(np.float32)
