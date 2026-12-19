"""
VEXT Brain - Acquisition Functions (#59)

Extended acquisition functions for Bayesian optimization
in the fuzzing and payload selection pipeline.

Depends on: #37 (bayesian_fuzzer.py) for GP surrogate.
Integrates with: bayesian_fuzzer.py — acquisition strategy.

Usage:
    acq = AcquisitionFunctions()
    score = acq.expected_improvement(mean=0.5, std=0.2, best=0.7)
    score = acq.ucb(mean=0.5, std=0.2, beta=2.0)
"""

import logging
from typing import Dict, Optional

import numpy as np
from scipy import stats as _try_scipy

logger = logging.getLogger(__name__)


def _norm_cdf(x: float) -> float:
    """Standard normal CDF approximation."""
    return 0.5 * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def _norm_pdf(x: float) -> float:
    """Standard normal PDF."""
    return np.exp(-0.5 * x ** 2) / np.sqrt(2.0 * np.pi)


class AcquisitionFunctions:
    """
    Collection of acquisition functions for Bayesian optimization.

    Supports: EI, PI, UCB, Thompson, Knowledge Gradient, Entropy Search.
    """

    def __init__(self, xi: float = 0.01, kappa: float = 2.576):
        self.xi = xi  # exploration-exploitation tradeoff for EI/PI
        self.kappa = kappa  # UCB exploration parameter

    def expected_improvement(
        self, mean: float, std: float, best: float
    ) -> float:
        """
        Expected Improvement: E[max(f(x) - f(x*), 0)].

        The standard acquisition function for Bayesian optimization.
        """
        if std <= 1e-8:
            return 0.0

        z = (mean - best - self.xi) / std
        return float(std * (z * _norm_cdf(z) + _norm_pdf(z)))

    def probability_of_improvement(
        self, mean: float, std: float, best: float
    ) -> float:
        """
        Probability of Improvement: P(f(x) > f(x*) + xi).

        More exploitative than EI — prefers likely improvements.
        """
        if std <= 1e-8:
            return 0.0 if mean <= best + self.xi else 1.0

        z = (mean - best - self.xi) / std
        return float(_norm_cdf(z))

    def upper_confidence_bound(
        self, mean: float, std: float, beta: Optional[float] = None
    ) -> float:
        """
        Upper Confidence Bound: μ(x) + κ σ(x).

        Higher κ = more exploration. Default κ=2.576 (99% CI).
        """
        b = beta if beta is not None else self.kappa
        return float(mean + b * std)

    def thompson_sample(self, mean: float, std: float) -> float:
        """Thompson Sampling: sample from posterior N(μ, σ²)."""
        return float(np.random.normal(mean, std))

    def knowledge_gradient(
        self,
        mean: float,
        std: float,
        best: float,
        n_samples: int = 100,
    ) -> float:
        """
        Knowledge Gradient: expected improvement in the best
        after observing one more sample.
        """
        if std <= 1e-8:
            return 0.0

        # Monte Carlo estimate
        total_improvement = 0.0
        for _ in range(n_samples):
            # Sample an observation
            y = np.random.normal(mean, std)
            # Updated posterior mean (simplified: just the observation)
            new_best = max(best, y)
            total_improvement += new_best - best

        return float(total_improvement / n_samples)

    def entropy_search(
        self,
        mean: float,
        std: float,
        best: float,
        n_samples: int = 50,
    ) -> float:
        """
        Entropy Search approximation: expected information gain
        about the location of the optimum.
        """
        if std <= 1e-8:
            return 0.0

        # Simplified: use variance of improvement as proxy
        improvements = []
        for _ in range(n_samples):
            y = np.random.normal(mean, std)
            improvements.append(max(y - best, 0))

        imp_arr = np.array(improvements)
        if imp_arr.var() < 1e-10:
            return 0.0

        # Information gain proxy: entropy of improvement distribution
        return float(0.5 * np.log(imp_arr.var() + 1e-8) + 0.5)

    def batch_ei(
        self,
        means: np.ndarray,
        stds: np.ndarray,
        best: float,
    ) -> np.ndarray:
        """Batch Expected Improvement for multiple candidates."""
        scores = np.zeros(len(means), dtype=np.float32)
        for i in range(len(means)):
            scores[i] = self.expected_improvement(means[i], stds[i], best)
        return scores

    def batch_ucb(
        self,
        means: np.ndarray,
        stds: np.ndarray,
        beta: Optional[float] = None,
    ) -> np.ndarray:
        """Batch UCB for multiple candidates."""
        b = beta if beta is not None else self.kappa
        return means + b * stds

    def portfolio(
        self,
        mean: float,
        std: float,
        best: float,
        weights: Optional[Dict[str, float]] = None,
    ) -> float:
        """
        Portfolio acquisition: weighted combination of multiple
        acquisition functions for robust optimization.
        """
        if weights is None:
            weights = {"ei": 0.4, "ucb": 0.3, "pi": 0.2, "thompson": 0.1}

        score = 0.0
        if "ei" in weights:
            score += weights["ei"] * self.expected_improvement(mean, std, best)
        if "ucb" in weights:
            score += weights["ucb"] * self.upper_confidence_bound(mean, std)
        if "pi" in weights:
            score += weights["pi"] * self.probability_of_improvement(mean, std, best)
        if "thompson" in weights:
            score += weights["thompson"] * self.thompson_sample(mean, std)

        return float(score)

    def select_best(
        self,
        means: np.ndarray,
        stds: np.ndarray,
        best: float,
        method: str = "ei",
    ) -> int:
        """Select best candidate index by acquisition function."""
        if method == "ei":
            scores = self.batch_ei(means, stds, best)
        elif method == "ucb":
            scores = self.batch_ucb(means, stds)
        elif method == "thompson":
            scores = np.array([self.thompson_sample(m, s) for m, s in zip(means, stds)])
        else:
            scores = self.batch_ei(means, stds, best)

        return int(np.argmax(scores))
