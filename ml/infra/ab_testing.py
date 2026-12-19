"""
VEXT Brain - A/B Testing Framework (#99)

Statistical A/B testing for comparing model versions,
strategies, and configurations in production.

Integrates with: hybrid_decider.py — model comparison.

Usage:
    ab = ABTesting()
    ab.create_experiment("new_model", variants=["control", "treatment"])
    variant = ab.assign("new_model", run_id="abc123")
    ab.record("new_model", "treatment", reward=1.0)
    results = ab.analyze("new_model")
"""

import logging
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class Experiment:
    """A single A/B experiment."""

    def __init__(self, name: str, variants: List[str], traffic_split: Optional[Dict[str, float]] = None):
        self.name = name
        self.variants = variants
        self.traffic_split = traffic_split or {v: 1.0 / len(variants) for v in variants}
        self.created_at = time.time()

        # Per-variant metrics
        self.observations: Dict[str, List[float]] = {v: [] for v in variants}
        self.assignments: Dict[str, str] = {}  # entity_id → variant

    def n_observations(self) -> int:
        return sum(len(obs) for obs in self.observations.values())


class ABTesting:
    """
    A/B testing framework with statistical significance testing.

    Supports multi-variant experiments, traffic splitting,
    and sequential analysis with early stopping.
    """

    def __init__(self, min_samples_per_variant: int = 30):
        self.min_samples = min_samples_per_variant
        self._experiments: Dict[str, Experiment] = {}

    def create_experiment(
        self,
        name: str,
        variants: List[str],
        traffic_split: Optional[Dict[str, float]] = None,
    ):
        """Create a new A/B experiment."""
        self._experiments[name] = Experiment(name, variants, traffic_split)
        logger.info(f"Created experiment '{name}' with variants {variants}")

    def assign(self, experiment_name: str, entity_id: str) -> str:
        """Assign an entity to a variant (sticky assignment)."""
        exp = self._experiments.get(experiment_name)
        if not exp:
            return "control"

        # Sticky: return existing assignment
        if entity_id in exp.assignments:
            return exp.assignments[entity_id]

        # New assignment based on traffic split
        r = self._hash_to_float(entity_id, experiment_name)
        cumulative = 0.0
        for variant, weight in exp.traffic_split.items():
            cumulative += weight
            if r < cumulative:
                exp.assignments[entity_id] = variant
                return variant

        # Fallback
        variant = exp.variants[0]
        exp.assignments[entity_id] = variant
        return variant

    def _hash_to_float(self, entity_id: str, salt: str) -> float:
        """Deterministic hash to [0, 1)."""
        h = 0
        for ch in entity_id + salt:
            h = ((h * 31) + ord(ch)) & 0x7FFFFFFF
        return (h % 10000) / 10000.0

    def record(self, experiment_name: str, variant: str, reward: float):
        """Record an observation for a variant."""
        exp = self._experiments.get(experiment_name)
        if not exp or variant not in exp.observations:
            return
        exp.observations[variant].append(reward)

    def analyze(self, experiment_name: str) -> Dict[str, any]:
        """
        Analyze experiment results.

        Returns statistical comparison between variants.
        """
        exp = self._experiments.get(experiment_name)
        if not exp:
            return {"error": "experiment not found"}

        results = {
            "experiment": experiment_name,
            "variants": {},
            "significant": False,
            "recommendation": "continue",
        }

        for variant in exp.variants:
            obs = exp.observations[variant]
            n = len(obs)
            results["variants"][variant] = {
                "n": n,
                "mean": float(np.mean(obs)) if obs else 0.0,
                "std": float(np.std(obs)) if obs else 0.0,
                "min": float(np.min(obs)) if obs else 0.0,
                "max": float(np.max(obs)) if obs else 0.0,
            }

        # Pairwise significance tests
        if len(exp.variants) >= 2:
            v1, v2 = exp.variants[0], exp.variants[1]
            obs1, obs2 = exp.observations[v1], exp.observations[v2]

            if len(obs1) >= self.min_samples and len(obs2) >= self.min_samples:
                significant, p_value, effect_size = self._welch_t_test(obs1, obs2)
                results["p_value"] = p_value
                results["effect_size"] = effect_size
                results["significant"] = significant

                if significant:
                    winner = v1 if np.mean(obs1) > np.mean(obs2) else v2
                    results["recommendation"] = f"deploy_{winner}"
                else:
                    results["recommendation"] = "continue"

        return results

    def _welch_t_test(
        self,
        group1: List[float],
        group2: List[float],
        alpha: float = 0.05,
    ) -> Tuple[bool, float, float]:
        """Welch's t-test for unequal variances."""
        a, b = np.array(group1), np.array(group2)
        n1, n2 = len(a), len(b)
        m1, m2 = np.mean(a), np.mean(b)
        v1, v2 = np.var(a, ddof=1), np.var(b, ddof=1)

        # Welch's t-statistic
        se = np.sqrt(v1 / n1 + v2 / n2 + 1e-8)
        t_stat = (m1 - m2) / se

        # Degrees of freedom (Welch-Satterthwaite)
        num = (v1 / n1 + v2 / n2) ** 2
        den = (v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1) + 1e-8
        df = num / den

        # p-value approximation (t-distribution → normal for large df)
        p_value = 2 * (1 - self._normal_cdf(abs(t_stat)))

        # Cohen's d effect size
        pooled_std = np.sqrt((v1 + v2) / 2 + 1e-8)
        effect_size = abs(m1 - m2) / pooled_std

        return p_value < alpha, float(p_value), float(effect_size)

    def _normal_cdf(self, x: float) -> float:
        return 0.5 * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))

    def list_experiments(self) -> List[Dict[str, any]]:
        """List all experiments with summary."""
        return [{
            "name": exp.name,
            "variants": exp.variants,
            "total_observations": exp.n_observations(),
            "created_at": exp.created_at,
        } for exp in self._experiments.values()]

    def get_stats(self) -> Dict[str, float]:
        return {
            "n_experiments": len(self._experiments),
            "total_observations": sum(e.n_observations() for e in self._experiments.values()),
        }
