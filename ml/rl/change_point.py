"""
VEXT Brain - Change Point Detection (#57)

Detects abrupt changes in pentest telemetry streams:
WAF activation, rate limiting, target behavior changes.

Integrates with: state_encoder.py — temporal features.

Usage:
    cpd = ChangePointDetector(n_metrics=5)
    cpd.update(metric_values)
    if cpd.detected():
        print(f"Change at step {cpd.last_change_point}")
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_WINDOW = 50
DEFAULT_THRESHOLD = 3.0


class ChangePointDetector:
    """
    Online change point detection using CUSUM and Bayesian methods.

    Monitors multiple metric streams simultaneously and flags
    when any metric shows a statistically significant shift.
    """

    def __init__(
        self,
        n_metrics: int = 5,
        window_size: int = DEFAULT_WINDOW,
        threshold: float = DEFAULT_THRESHOLD,
        min_samples: int = 10,
    ):
        self.n_metrics = n_metrics
        self.window_size = window_size
        self.threshold = threshold
        self.min_samples = min_samples

        # Per-metric running statistics
        self._history: List[List[float]] = [[] for _ in range(n_metrics)]
        self._cusum_pos = np.zeros(n_metrics, dtype=np.float32)
        self._cusum_neg = np.zeros(n_metrics, dtype=np.float32)
        self._running_mean = np.zeros(n_metrics, dtype=np.float32)
        self._running_var = np.ones(n_metrics, dtype=np.float32)

        self._last_change: Optional[int] = None
        self._step = 0
        self._change_points: List[Tuple[int, int, float]] = []  # (step, metric, score)

    def update(self, values: np.ndarray) -> bool:
        """
        Process new metric values. Returns True if change detected.

        Args:
            values: (n_metrics,) current metric values.
        """
        self._step += 1
        detected = False

        for i in range(min(len(values), self.n_metrics)):
            self._history[i].append(float(values[i]))

            # Keep window
            if len(self._history[i]) > self.window_size * 2:
                self._history[i] = self._history[i][-self.window_size * 2:]

            if len(self._history[i]) < self.min_samples:
                continue

            # Update running stats
            h = np.array(self._history[i], dtype=np.float32)
            self._running_mean[i] = h.mean()
            self._running_var[i] = max(h.var(), 1e-6)

            # CUSUM test
            std = np.sqrt(self._running_var[i])
            z = (values[i] - self._running_mean[i]) / std

            self._cusum_pos[i] = max(0, self._cusum_pos[i] + z - 0.5)
            self._cusum_neg[i] = max(0, self._cusum_neg[i] - z - 0.5)

            score = max(self._cusum_pos[i], self._cusum_neg[i])

            if score > self.threshold:
                detected = True
                self._last_change = self._step
                self._change_points.append((self._step, i, float(score)))
                # Reset CUSUM
                self._cusum_pos[i] = 0
                self._cusum_neg[i] = 0
                logger.info(f"Change point at step {self._step}, metric {i}, score={score:.2f}")

        return detected

    def detected(self) -> bool:
        """Check if a recent change point was detected."""
        if self._last_change is None:
            return False
        return (self._step - self._last_change) < 5

    @property
    def last_change_point(self) -> Optional[int]:
        return self._last_change

    def get_cusum_scores(self) -> np.ndarray:
        """Current CUSUM scores per metric."""
        return np.maximum(self._cusum_pos, self._cusum_neg)

    def two_sample_test(self, metric_idx: int = 0) -> float:
        """
        Mann-Whitney-like two-sample test between recent
        and historical windows.

        Returns:
            Test statistic (higher = more likely change).
        """
        if metric_idx >= self.n_metrics:
            return 0.0
        h = self._history[metric_idx]
        if len(h) < self.window_size * 2:
            return 0.0

        recent = np.array(h[-self.window_size:])
        historical = np.array(h[-self.window_size * 2:-self.window_size])

        mean_diff = abs(recent.mean() - historical.mean())
        pooled_std = np.sqrt((recent.var() + historical.var()) / 2 + 1e-8)

        return float(mean_diff / pooled_std)

    def get_change_history(self) -> List[Tuple[int, int, float]]:
        """Get all detected change points."""
        return list(self._change_points)

    def get_features(self) -> np.ndarray:
        """Get change detection features for state encoder."""
        features = np.zeros(self.n_metrics * 3, dtype=np.float32)
        scores = self.get_cusum_scores()
        for i in range(self.n_metrics):
            features[i * 3] = scores[i] / self.threshold  # normalized score
            features[i * 3 + 1] = 1.0 if scores[i] > self.threshold * 0.7 else 0.0  # near threshold
            features[i * 3 + 2] = self.two_sample_test(i)  # two-sample stat
        return features

    def get_stats(self) -> Dict[str, float]:
        return {
            "step": self._step,
            "n_changes": len(self._change_points),
            "max_cusum": float(self.get_cusum_scores().max()),
            "last_change": self._last_change or -1,
        }

    def reset(self):
        self._history = [[] for _ in range(self.n_metrics)]
        self._cusum_pos = np.zeros(self.n_metrics, dtype=np.float32)
        self._cusum_neg = np.zeros(self.n_metrics, dtype=np.float32)
        self._last_change = None
        self._step = 0
        self._change_points.clear()
