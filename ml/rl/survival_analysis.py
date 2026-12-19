"""
VEXT Brain - Survival Analysis (#58)

Models time-to-event for pentesting: how long until a
vulnerability is found, WAF activates, or session expires.

Integrates with: reward_shaper.py — time-aware rewards.

Usage:
    sa = SurvivalAnalyzer(n_features=205)
    sa.fit(durations, events, features)
    prob = sa.survival_probability(features, t=100)
    hazard = sa.hazard_rate(features, t=50)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class SurvivalAnalyzer:
    """
    Cox Proportional Hazards model for pentesting events.

    h(t|x) = h_0(t) * exp(β^T x)

    Uses Breslow estimator for baseline hazard and
    partial likelihood for β estimation.
    """

    def __init__(
        self,
        n_features: int = 205,
        lr: float = 0.01,
        l2_reg: float = 0.01,
    ):
        self.n_features = n_features
        self.lr = lr
        self.l2_reg = l2_reg

        # Cox regression coefficients
        self.beta = np.zeros(n_features, dtype=np.float32)

        # Baseline hazard (step function at observed event times)
        self._baseline_times: Optional[np.ndarray] = None
        self._baseline_hazard: Optional[np.ndarray] = None

        self._fitted = False
        self._n_updates = 0

    def fit(
        self,
        durations: np.ndarray,
        events: np.ndarray,
        features: np.ndarray,
        n_epochs: int = 100,
    ) -> Dict[str, float]:
        """
        Fit Cox PH model.

        Args:
            durations: (N,) time-to-event or censoring.
            events: (N,) 1 = event observed, 0 = censored.
            features: (N, n_features) covariate matrix.
        """
        n = len(durations)

        # Sort by duration (descending for risk set computation)
        order = np.argsort(-durations)
        durations = durations[order]
        events = events[order]
        features = features[order]

        best_ll = -float("inf")

        for epoch in range(n_epochs):
            # Compute risk scores
            risk_scores = features @ self.beta  # (N,)
            exp_scores = np.exp(np.clip(risk_scores, -20, 20))

            # Partial log-likelihood gradient
            gradient = np.zeros(self.n_features, dtype=np.float32)

            # Cumulative risk set (iterate from longest to shortest)
            cum_exp = 0.0
            cum_weighted_x = np.zeros(self.n_features, dtype=np.float32)

            for i in range(n):
                cum_exp += exp_scores[i]
                cum_weighted_x += exp_scores[i] * features[i]

            # Now compute gradient going forward
            running_exp = cum_exp
            running_wx = cum_weighted_x.copy()

            log_likelihood = 0.0
            for i in range(n):
                if events[i] > 0 and running_exp > 0:
                    # Gradient contribution of this event
                    gradient += features[i] - running_wx / running_exp
                    log_likelihood += risk_scores[i] - np.log(running_exp + 1e-10)

                running_exp -= exp_scores[i]
                running_wx -= exp_scores[i] * features[i]

            # L2 regularization
            gradient -= self.l2_reg * self.beta

            # Update
            self.beta += self.lr * gradient / max(events.sum(), 1)
            self._n_updates += 1

            if log_likelihood > best_ll:
                best_ll = log_likelihood

        # Estimate baseline hazard (Breslow)
        self._estimate_baseline(durations, events, features)
        self._fitted = True

        concordance = self._concordance_index(durations, events, features)
        logger.info(f"Survival fit: C-index={concordance:.4f}, LL={best_ll:.2f}")
        return {"concordance": concordance, "log_likelihood": best_ll}

    def _estimate_baseline(
        self, durations: np.ndarray, events: np.ndarray, features: np.ndarray
    ):
        """Breslow estimator for baseline hazard."""
        event_times = np.unique(durations[events > 0])
        event_times.sort()

        risk_scores = np.exp(np.clip(features @ self.beta, -20, 20))
        baseline = []

        for t in event_times:
            at_risk = durations >= t
            n_events = ((durations == t) & (events > 0)).sum()
            risk_sum = risk_scores[at_risk].sum()
            h0 = n_events / max(risk_sum, 1e-10)
            baseline.append(h0)

        self._baseline_times = event_times
        self._baseline_hazard = np.array(baseline, dtype=np.float32)

    def survival_probability(self, features: np.ndarray, t: float) -> float:
        """
        Compute S(t|x) = exp(-H_0(t) * exp(β^T x)).

        Args:
            features: (n_features,) covariate vector.
            t: Time point.

        Returns:
            Survival probability in [0, 1].
        """
        if not self._fitted or self._baseline_times is None:
            return 0.5

        # Cumulative baseline hazard up to t
        mask = self._baseline_times <= t
        cum_h0 = self._baseline_hazard[mask].sum() if mask.any() else 0.0

        risk = np.exp(np.clip(float(features @ self.beta), -20, 20))
        return float(np.exp(-cum_h0 * risk))

    def hazard_rate(self, features: np.ndarray, t: float) -> float:
        """Compute instantaneous hazard rate at time t."""
        if not self._fitted or self._baseline_times is None:
            return 0.0

        # Find nearest baseline time
        idx = np.searchsorted(self._baseline_times, t)
        if idx >= len(self._baseline_hazard):
            idx = len(self._baseline_hazard) - 1
        h0 = self._baseline_hazard[idx] if idx >= 0 else 0.0

        risk = np.exp(np.clip(float(features @ self.beta), -20, 20))
        return float(h0 * risk)

    def expected_time(self, features: np.ndarray, max_t: float = 1000) -> float:
        """Estimate expected time-to-event via numerical integration."""
        if not self._fitted:
            return max_t

        # Simple trapezoidal integration of S(t)
        dt = max_t / 100
        integral = 0.0
        for step in range(100):
            t = step * dt
            integral += self.survival_probability(features, t) * dt
        return float(integral)

    def _concordance_index(
        self, durations: np.ndarray, events: np.ndarray, features: np.ndarray
    ) -> float:
        """Compute Harrell's concordance index."""
        risk_scores = features @ self.beta
        concordant = 0
        total = 0

        n = len(durations)
        # Sample pairs for efficiency
        max_pairs = min(n * (n - 1) // 2, 5000)
        for _ in range(max_pairs):
            i, j = np.random.randint(0, n, size=2)
            if i == j:
                continue
            if events[i] == 0 and events[j] == 0:
                continue

            if durations[i] < durations[j] and events[i] > 0:
                total += 1
                if risk_scores[i] > risk_scores[j]:
                    concordant += 1
            elif durations[j] < durations[i] and events[j] > 0:
                total += 1
                if risk_scores[j] > risk_scores[i]:
                    concordant += 1

        return concordant / max(total, 1)

    def get_top_risk_factors(self, k: int = 10) -> List[Tuple[int, float]]:
        """Get feature indices with largest absolute coefficients."""
        abs_beta = np.abs(self.beta)
        top_k = np.argsort(abs_beta)[-k:][::-1]
        return [(int(idx), float(self.beta[idx])) for idx in top_k]

    def get_stats(self) -> Dict[str, float]:
        return {
            "fitted": float(self._fitted),
            "n_updates": self._n_updates,
            "beta_norm": float(np.linalg.norm(self.beta)),
            "n_nonzero": int(np.sum(np.abs(self.beta) > 0.01)),
        }

    def save(self, path: str):
        data = {"beta": self.beta}
        if self._baseline_times is not None:
            data["baseline_times"] = self._baseline_times
            data["baseline_hazard"] = self._baseline_hazard
        np.savez(path, **data)

    def load(self, path: str):
        d = np.load(path)
        self.beta = d["beta"]
        if "baseline_times" in d:
            self._baseline_times = d["baseline_times"]
            self._baseline_hazard = d["baseline_hazard"]
        self._fitted = True
