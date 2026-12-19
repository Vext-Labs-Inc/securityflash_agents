"""
VEXT Brain - Out-of-Distribution Detection (#80)

Detects when the model encounters states outside its
training distribution. Uses energy-based and Mahalanobis
distance methods for OOD detection.

Depends on: #92 (mc_dropout.py) for uncertainty estimates.
Integrates with: hybrid_decider.py — OOD alerts.

Usage:
    ood = OODDetector(state_dim=205)
    ood.fit(training_states)
    is_ood, score = ood.detect(new_state)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class OODDetector:
    """
    Out-of-distribution detection for safe deployment.

    Combines energy score, Mahalanobis distance, and
    feature space density estimation.
    """

    def __init__(
        self,
        state_dim: int = 205,
        threshold_percentile: float = 95.0,
        n_components: int = 10,
    ):
        self.state_dim = state_dim
        self.threshold_percentile = threshold_percentile
        self.n_components = n_components

        # Running statistics for Mahalanobis distance
        self._mean = np.zeros(state_dim, dtype=np.float64)
        self._cov_inv: Optional[np.ndarray] = None
        self._n_samples = 0

        # Energy-based: logit statistics
        self._energy_threshold = 0.0
        self._energy_scores: List[float] = []

        # Cluster centroids for density estimation
        self._centroids: Optional[np.ndarray] = None
        self._centroid_radii: Optional[np.ndarray] = None

        # OOD threshold
        self._threshold = float("inf")
        self._fitted = False

    def fit(self, training_states: np.ndarray):
        """Fit OOD detector on training data distribution."""
        n, d = training_states.shape
        d = min(d, self.state_dim)
        data = training_states[:, :d]

        # Mean and covariance
        self._mean = np.mean(data, axis=0).astype(np.float64)
        cov = np.cov(data.T).astype(np.float64)
        # Regularize
        cov += np.eye(d) * 1e-5
        try:
            self._cov_inv = np.linalg.inv(cov).astype(np.float32)
        except np.linalg.LinAlgError:
            self._cov_inv = np.eye(d, dtype=np.float32)
        self._n_samples = n

        # K-means clustering for density
        self._fit_clusters(data)

        # Compute threshold from training data
        scores = [self._compute_score(data[i]) for i in range(n)]
        self._threshold = float(np.percentile(scores, self.threshold_percentile))
        self._fitted = True

        logger.info(f"OOD detector fitted on {n} samples, threshold={self._threshold:.4f}")

    def _fit_clusters(self, data: np.ndarray, n_iter: int = 20):
        """Simple k-means for density estimation."""
        k = min(self.n_components, len(data))
        # Random initialization
        indices = np.random.choice(len(data), k, replace=False)
        self._centroids = data[indices].copy().astype(np.float32)

        for _ in range(n_iter):
            # Assign
            dists = np.array([[np.linalg.norm(x - c) for c in self._centroids] for x in data])
            assignments = np.argmin(dists, axis=1)

            # Update
            for j in range(k):
                mask = assignments == j
                if mask.any():
                    self._centroids[j] = data[mask].mean(axis=0)

        # Compute radii (max distance to cluster center)
        self._centroid_radii = np.zeros(k, dtype=np.float32)
        dists = np.array([[np.linalg.norm(x - c) for c in self._centroids] for x in data])
        assignments = np.argmin(dists, axis=1)
        for j in range(k):
            mask = assignments == j
            if mask.any():
                cluster_dists = dists[mask, j]
                self._centroid_radii[j] = float(np.percentile(cluster_dists, 95))

    def _compute_score(self, state: np.ndarray) -> float:
        """Compute OOD score (higher = more OOD)."""
        if len(state) < self.state_dim:
            state = np.pad(state, (0, self.state_dim - len(state)))
        elif len(state) > self.state_dim:
            state = state[:self.state_dim]

        scores = []

        # Mahalanobis distance
        if self._cov_inv is not None:
            d = min(len(state), len(self._mean))
            diff = (state[:d] - self._mean[:d]).astype(np.float32)
            mahal = float(np.sqrt(np.abs(diff @ self._cov_inv[:d, :d] @ diff)))
            scores.append(mahal)

        # Cluster distance (min distance to nearest centroid / radius)
        if self._centroids is not None:
            dists = [np.linalg.norm(state[:len(c)] - c) for c in self._centroids]
            min_idx = int(np.argmin(dists))
            radius = self._centroid_radii[min_idx] + 1e-8
            scores.append(dists[min_idx] / radius)

        return float(np.mean(scores)) if scores else 0.0

    def detect(self, state: np.ndarray) -> Tuple[bool, float]:
        """
        Detect if state is out-of-distribution.

        Returns:
            (is_ood, score) tuple.
        """
        score = self._compute_score(state)
        is_ood = score > self._threshold if self._fitted else False
        return is_ood, score

    def detect_batch(self, states: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Detect OOD for a batch of states."""
        results = [self.detect(s) for s in states]
        is_ood = np.array([r[0] for r in results])
        scores = np.array([r[1] for r in results])
        return is_ood, scores

    def get_stats(self) -> Dict[str, float]:
        return {
            "fitted": float(self._fitted),
            "n_training_samples": self._n_samples,
            "threshold": self._threshold if self._fitted else 0.0,
            "n_clusters": len(self._centroids) if self._centroids is not None else 0,
        }

    def save(self, path: str):
        data = {"mean": self._mean, "threshold": np.array([self._threshold]),
                "n_samples": np.array([self._n_samples])}
        if self._cov_inv is not None:
            data["cov_inv"] = self._cov_inv
        if self._centroids is not None:
            data["centroids"] = self._centroids
            data["radii"] = self._centroid_radii
        np.savez(path, **data)

    def load(self, path: str):
        d = np.load(path)
        self._mean = d["mean"]
        self._threshold = float(d["threshold"][0])
        self._n_samples = int(d["n_samples"][0])
        if "cov_inv" in d:
            self._cov_inv = d["cov_inv"]
        if "centroids" in d:
            self._centroids = d["centroids"]
            self._centroid_radii = d["radii"]
        self._fitted = True
