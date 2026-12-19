"""
VEXT Brain - Time-Series Forecasting (#56)

Forecasts agent performance metrics (finding rate, WAF block rate,
exploration coverage) over time to enable proactive strategy changes.

Uses exponential smoothing + linear trend for lightweight forecasting
without heavy dependencies.

Integrates with: state_encoder.py — adds trend features to state.
Also used by: strategist_policy.py — trigger phase/approach changes
based on predicted performance trajectory.

Usage:
    forecaster = TimeSeriesForecaster(window=20)
    forecaster.update(finding_rate=0.05)
    forecast = forecaster.forecast(horizon=10)
    trend = forecaster.get_trend()  # "improving" / "declining" / "stable"
"""

import logging
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_WINDOW = 20
DEFAULT_ALPHA = 0.3  # EMA smoothing factor


class TimeSeriesForecaster:
    """
    Lightweight time-series forecaster for agent performance metrics.

    Tracks multiple metrics simultaneously with exponential smoothing
    and linear trend estimation.
    """

    def __init__(
        self,
        window: int = DEFAULT_WINDOW,
        alpha: float = DEFAULT_ALPHA,
    ):
        self.window = window
        self.alpha = alpha

        self._series: Dict[str, deque] = {}
        self._ema: Dict[str, float] = {}
        self._trend: Dict[str, float] = {}

    def update(self, **metrics):
        """
        Record new metric values.

        Args:
            **metrics: Keyword arguments of metric_name=value pairs.
                e.g., finding_rate=0.05, waf_blocks=3, coverage=0.45
        """
        for name, value in metrics.items():
            if name not in self._series:
                self._series[name] = deque(maxlen=self.window)
                self._ema[name] = value
                self._trend[name] = 0.0

            self._series[name].append(float(value))

            # Double exponential smoothing (Holt's method)
            prev_ema = self._ema[name]
            prev_trend = self._trend[name]

            self._ema[name] = self.alpha * value + (1 - self.alpha) * (prev_ema + prev_trend)
            self._trend[name] = self.alpha * (self._ema[name] - prev_ema) + (1 - self.alpha) * prev_trend

    def forecast(self, metric: str, horizon: int = 10) -> np.ndarray:
        """
        Forecast future values for a metric.

        Args:
            metric: Metric name.
            horizon: Number of steps to forecast.

        Returns:
            (horizon,) array of predicted values.
        """
        if metric not in self._ema:
            return np.zeros(horizon, dtype=np.float32)

        base = self._ema[metric]
        trend = self._trend[metric]

        forecasts = np.array(
            [base + (i + 1) * trend for i in range(horizon)],
            dtype=np.float32,
        )
        return forecasts

    def get_trend_direction(self, metric: str) -> str:
        """
        Get qualitative trend direction for a metric.

        Returns:
            "improving", "declining", or "stable"
        """
        if metric not in self._trend:
            return "stable"

        trend = self._trend[metric]
        ema = abs(self._ema.get(metric, 1.0))
        relative_trend = trend / max(ema, 1e-8)

        if relative_trend > 0.05:
            return "improving"
        elif relative_trend < -0.05:
            return "declining"
        return "stable"

    def get_trend_features(self) -> np.ndarray:
        """
        Get trend features for all tracked metrics.

        Returns feature vector: [ema_1, trend_1, ema_2, trend_2, ...]
        for integration into state_encoder.
        """
        features = []
        for name in sorted(self._series.keys()):
            features.append(self._ema.get(name, 0.0))
            features.append(self._trend.get(name, 0.0))
        return np.array(features, dtype=np.float32) if features else np.array([], dtype=np.float32)

    def should_pivot(
        self,
        metric: str = "finding_rate",
        decline_threshold: float = -0.02,
        min_steps: int = 10,
    ) -> bool:
        """
        Check if performance is declining enough to warrant a strategy pivot.

        Args:
            metric: Which metric to check.
            decline_threshold: Trend threshold for triggering pivot.
            min_steps: Minimum observations before making recommendations.

        Returns:
            True if the Strategist should consider pivoting.
        """
        if metric not in self._series:
            return False
        if len(self._series[metric]) < min_steps:
            return False

        return self._trend.get(metric, 0.0) < decline_threshold

    def get_stats(self) -> Dict[str, Dict[str, float]]:
        """Get summary for all tracked metrics."""
        stats = {}
        for name in self._series:
            series = list(self._series[name])
            stats[name] = {
                "current": series[-1] if series else 0.0,
                "ema": self._ema.get(name, 0.0),
                "trend": self._trend.get(name, 0.0),
                "direction": self.get_trend_direction(name),
                "n_observations": len(series),
            }
        return stats

    def reset(self):
        """Clear all tracking."""
        self._series.clear()
        self._ema.clear()
        self._trend.clear()
