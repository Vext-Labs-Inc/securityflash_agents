"""
VEXT Brain - Mutual Information Feature Selection (#87)

Ranks state features by mutual information with action success.
Identifies which dimensions of the 205-dim state vector carry the
most predictive signal, enabling:
  1. Feature pruning for faster inference
  2. State encoder debugging (which features matter?)
  3. Guided feature engineering (what's missing?)

Integrates with: state_encoder.py — reports feature importance,
optionally masks low-MI features.

Usage:
    selector = MIFeatureSelector()
    selector.fit(states, action_successes)
    importance = selector.get_importance()
    mask = selector.get_feature_mask(top_k=100)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_N_BINS = 10
DEFAULT_TOP_K = 100


class MIFeatureSelector:
    """
    Mutual Information-based feature importance ranking.

    Computes I(X_i; Y) for each feature X_i and binary outcome Y
    (action success). Uses binned MI estimation for continuous features.
    """

    def __init__(
        self,
        n_bins: int = DEFAULT_N_BINS,
        top_k: int = DEFAULT_TOP_K,
    ):
        self.n_bins = n_bins
        self.top_k = top_k
        self._mi_scores: Optional[np.ndarray] = None
        self._feature_names: Optional[List[str]] = None
        self._n_features: int = 0

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ):
        """
        Compute MI between each feature and the target.

        Args:
            X: (N, D) state feature matrix.
            y: (N,) binary action success labels (0 or 1).
            feature_names: Optional names for each feature.
        """
        n_samples, n_features = X.shape
        self._n_features = n_features
        self._feature_names = feature_names

        y_binary = (y > 0.5).astype(int)
        self._mi_scores = np.zeros(n_features, dtype=np.float64)

        for i in range(n_features):
            self._mi_scores[i] = self._compute_mi(X[:, i], y_binary)

        n_informative = (self._mi_scores > 0.01).sum()
        logger.info(
            f"MI feature selection: {n_features} features, "
            f"{n_informative} with MI > 0.01"
        )

    def _compute_mi(self, x: np.ndarray, y: np.ndarray) -> float:
        """
        Compute mutual information I(X; Y) using binned estimation.

        Args:
            x: (N,) continuous feature values.
            y: (N,) binary labels.

        Returns:
            Estimated MI in nats.
        """
        # Bin continuous feature
        x_min, x_max = x.min(), x.max()
        if x_max - x_min < 1e-10:
            return 0.0

        bins = np.linspace(x_min - 1e-10, x_max + 1e-10, self.n_bins + 1)
        x_binned = np.digitize(x, bins) - 1
        x_binned = np.clip(x_binned, 0, self.n_bins - 1)

        # Compute joint and marginal distributions
        n = len(x)
        mi = 0.0

        for xi in range(self.n_bins):
            for yi in range(2):
                # P(X=xi, Y=yi)
                joint_count = np.sum((x_binned == xi) & (y == yi))
                if joint_count == 0:
                    continue
                p_xy = joint_count / n

                # P(X=xi), P(Y=yi)
                p_x = np.sum(x_binned == xi) / n
                p_y = np.sum(y == yi) / n

                if p_x > 0 and p_y > 0:
                    mi += p_xy * np.log(p_xy / (p_x * p_y))

        return max(mi, 0.0)

    def get_importance(self) -> np.ndarray:
        """Get MI scores for all features. Shape (D,)."""
        if self._mi_scores is None:
            raise RuntimeError("Call fit() first")
        return self._mi_scores.copy()

    def get_ranked_features(self) -> List[Tuple[int, float, str]]:
        """
        Get features ranked by MI, descending.

        Returns:
            List of (feature_index, mi_score, feature_name) tuples.
        """
        if self._mi_scores is None:
            raise RuntimeError("Call fit() first")

        ranked_indices = np.argsort(self._mi_scores)[::-1]
        result = []
        for idx in ranked_indices:
            name = (
                self._feature_names[idx]
                if self._feature_names
                else f"feature_{idx}"
            )
            result.append((int(idx), float(self._mi_scores[idx]), name))
        return result

    def get_feature_mask(self, top_k: Optional[int] = None) -> np.ndarray:
        """
        Get binary mask selecting the top-K most informative features.

        Args:
            top_k: Number of features to keep. Defaults to self.top_k.

        Returns:
            (D,) boolean mask.
        """
        if self._mi_scores is None:
            raise RuntimeError("Call fit() first")

        k = top_k or self.top_k
        k = min(k, self._n_features)

        mask = np.zeros(self._n_features, dtype=bool)
        top_indices = np.argsort(self._mi_scores)[::-1][:k]
        mask[top_indices] = True
        return mask

    def get_stats(self) -> Dict[str, float]:
        """Summary statistics."""
        if self._mi_scores is None:
            return {}
        return {
            "n_features": self._n_features,
            "mean_mi": float(self._mi_scores.mean()),
            "max_mi": float(self._mi_scores.max()),
            "n_above_0.01": int((self._mi_scores > 0.01).sum()),
            "n_above_0.1": int((self._mi_scores > 0.1).sum()),
        }
