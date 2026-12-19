"""
VEXT Brain - Isolation Forest Anomaly Detection (#53)

Anomaly detection on HTTP response features and agent state vectors
using Isolation Forest. Flags responses/states that are unusual
compared to the learned "normal" distribution from 297K runs.

Integrates with: state_encoder.py — adds anomaly_score feature.
Also used by: reward_shaper.py — bonus reward for investigating anomalies.

Usage:
    detector = ResponseAnomalyDetector()
    detector.fit(normal_response_features)  # offline on training data
    score = detector.score(new_response_features)  # online per action
    is_anomalous = detector.is_anomalous(new_response_features)
"""

import logging
import pickle
from typing import Dict, List, Optional, Tuple, Any

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_CONTAMINATION = 0.05
DEFAULT_N_ESTIMATORS = 200
DEFAULT_ANOMALY_THRESHOLD = -0.3  # isolation forest decision boundary


class ResponseAnomalyDetector:
    """
    Isolation Forest-based anomaly detection for HTTP responses.

    Learns the distribution of "normal" responses from training data
    (non-finding responses across 297K runs). At inference time, flags
    responses that deviate from this distribution.

    Anomalous responses often indicate:
    - Misconfigured endpoints (unusual headers, status codes)
    - Debug/development endpoints (verbose error messages)
    - Hidden functionality (unexpected response sizes)
    - WAF/IDS behavioral changes (timing anomalies)
    """

    def __init__(
        self,
        n_estimators: int = DEFAULT_N_ESTIMATORS,
        contamination: float = DEFAULT_CONTAMINATION,
        anomaly_threshold: float = DEFAULT_ANOMALY_THRESHOLD,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.anomaly_threshold = anomaly_threshold
        self.random_state = random_state

        self._forest = None
        self._fitted = False
        self._feature_means = None
        self._feature_stds = None

    def fit(self, X: np.ndarray):
        """
        Fit Isolation Forest on normal response features.

        Args:
            X: (N, D) array of response feature vectors.
               Typically D=52 from response_features.py.
        """
        from sklearn.ensemble import IsolationForest

        # Normalize features for stable anomaly scoring
        self._feature_means = X.mean(axis=0)
        self._feature_stds = X.std(axis=0)
        self._feature_stds[self._feature_stds < 1e-8] = 1.0

        X_norm = (X - self._feature_means) / self._feature_stds

        self._forest = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self._forest.fit(X_norm)
        self._fitted = True

        logger.info(
            f"Fitted IsolationForest on {X.shape[0]} samples, "
            f"{X.shape[1]} features, contamination={self.contamination}"
        )

    def score(self, x: np.ndarray) -> float:
        """
        Compute anomaly score for a single response.

        Args:
            x: (D,) response feature vector.

        Returns:
            Anomaly score in [-1, 0]. More negative = more anomalous.
            Returns 0.0 if model not fitted.
        """
        if not self._fitted:
            return 0.0

        x_norm = (x - self._feature_means) / self._feature_stds
        return float(self._forest.decision_function(x_norm.reshape(1, -1))[0])

    def is_anomalous(self, x: np.ndarray) -> bool:
        """Check if a response is anomalous."""
        return self.score(x) < self.anomaly_threshold

    def score_batch(self, X: np.ndarray) -> np.ndarray:
        """Score a batch of responses."""
        if not self._fitted:
            return np.zeros(len(X), dtype=np.float32)

        X_norm = (X - self._feature_means) / self._feature_stds
        return self._forest.decision_function(X_norm).astype(np.float32)

    def get_anomaly_details(
        self, x: np.ndarray, feature_names: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Get detailed anomaly explanation.

        Identifies which features contribute most to the anomaly score
        by checking per-feature deviation from the training distribution.

        Args:
            x: (D,) response feature vector.
            feature_names: Optional names for each feature dimension.

        Returns:
            Dict with score, is_anomalous, and top contributing features.
        """
        score = self.score(x)
        is_anom = score < self.anomaly_threshold

        # Compute per-feature z-scores
        z_scores = np.abs((x - self._feature_means) / self._feature_stds)
        top_indices = np.argsort(z_scores)[::-1][:5]

        contributors = []
        for idx in top_indices:
            name = feature_names[idx] if feature_names else f"feature_{idx}"
            contributors.append({
                "feature": name,
                "z_score": float(z_scores[idx]),
                "value": float(x[idx]),
                "mean": float(self._feature_means[idx]),
            })

        return {
            "anomaly_score": score,
            "is_anomalous": is_anom,
            "threshold": self.anomaly_threshold,
            "top_contributors": contributors,
        }

    def save(self, path: str):
        """Save fitted model to disk."""
        if not self._fitted:
            raise RuntimeError("Model not fitted")
        with open(path, "wb") as f:
            pickle.dump({
                "forest": self._forest,
                "feature_means": self._feature_means,
                "feature_stds": self._feature_stds,
                "config": {
                    "n_estimators": self.n_estimators,
                    "contamination": self.contamination,
                    "anomaly_threshold": self.anomaly_threshold,
                },
            }, f)
        logger.info(f"Saved anomaly detector to {path}")

    def load(self, path: str):
        """Load fitted model from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        self._forest = data["forest"]
        self._feature_means = data["feature_means"]
        self._feature_stds = data["feature_stds"]
        config = data.get("config", {})
        self.anomaly_threshold = config.get(
            "anomaly_threshold", DEFAULT_ANOMALY_THRESHOLD
        )
        self._fitted = True
        logger.info(f"Loaded anomaly detector from {path}")
