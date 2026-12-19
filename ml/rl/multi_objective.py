"""
VEXT Brain - Multi-Objective Optimization (#60)

Handles multiple conflicting objectives in pentesting:
- Maximize finding rate
- Minimize false positives
- Minimize detection/WAF triggers
- Maximize coverage breadth

Integrates with: reward_shaper.py — multi-objective rewards.

Usage:
    mo = MultiObjective(n_objectives=4)
    scalarized = mo.scalarize(objectives)
    pareto = mo.get_pareto_front(solutions)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

OBJECTIVE_NAMES = [
    "finding_rate",
    "precision",
    "stealth",
    "coverage",
]


class MultiObjective:
    """
    Multi-objective optimization for pentesting rewards.

    Supports: linear scalarization, Chebyshev scalarization,
    and Pareto front maintenance.
    """

    def __init__(
        self,
        n_objectives: int = 4,
        weights: Optional[np.ndarray] = None,
        method: str = "linear",
    ):
        self.n_objectives = n_objectives
        self.weights = weights if weights is not None else np.ones(n_objectives) / n_objectives
        self.method = method  # "linear", "chebyshev", "adaptive"

        # Running stats per objective
        self._obj_history: List[np.ndarray] = []
        self._pareto_front: List[np.ndarray] = []

        # Adaptive weights
        self._adaptive_weights = self.weights.copy()
        self._obj_ema = np.zeros(n_objectives, dtype=np.float32)

    def scalarize(self, objectives: np.ndarray) -> float:
        """
        Convert multi-objective vector to scalar reward.

        Args:
            objectives: (n_objectives,) objective values.

        Returns:
            Scalar reward.
        """
        w = self._adaptive_weights if self.method == "adaptive" else self.weights

        if self.method == "chebyshev":
            # Minimize maximum weighted deviation from ideal
            ideal = np.ones(self.n_objectives)
            return float(-np.max(w * np.abs(ideal - objectives)))
        else:
            # Linear scalarization
            return float(np.dot(w, objectives))

    def update(self, objectives: np.ndarray):
        """Update history and adaptive weights."""
        self._obj_history.append(objectives.copy())

        # EMA
        self._obj_ema = 0.95 * self._obj_ema + 0.05 * objectives

        # Adaptive: increase weight on lagging objectives
        if self.method == "adaptive" and len(self._obj_history) > 10:
            mean_obj = np.mean(self._obj_history[-10:], axis=0)
            # Inverse proportional: lower-performing objectives get higher weight
            inv = 1.0 / (mean_obj + 0.1)
            self._adaptive_weights = inv / inv.sum()

        # Update Pareto front
        self._update_pareto(objectives)

    def _update_pareto(self, new_point: np.ndarray):
        """Maintain Pareto front."""
        # Check if new point is dominated
        dominated = False
        to_remove = []

        for i, existing in enumerate(self._pareto_front):
            if np.all(existing >= new_point) and np.any(existing > new_point):
                dominated = True
                break
            if np.all(new_point >= existing) and np.any(new_point > existing):
                to_remove.append(i)

        if not dominated:
            for i in reversed(to_remove):
                self._pareto_front.pop(i)
            self._pareto_front.append(new_point.copy())

    def get_pareto_front(
        self, solutions: Optional[List[np.ndarray]] = None
    ) -> List[np.ndarray]:
        """Get current Pareto front."""
        if solutions is not None:
            front = []
            for sol in solutions:
                dominated = False
                for other in solutions:
                    if np.all(other >= sol) and np.any(other > sol):
                        dominated = True
                        break
                if not dominated:
                    front.append(sol)
            return front

        return list(self._pareto_front)

    def hypervolume(self, reference: Optional[np.ndarray] = None) -> float:
        """Approximate hypervolume indicator of Pareto front."""
        if not self._pareto_front:
            return 0.0

        ref = reference if reference is not None else np.zeros(self.n_objectives)
        # 2D exact, higher-D approximation via sampling
        if self.n_objectives == 2:
            return self._hv_2d(ref)

        # Monte Carlo approximation
        n_samples = 1000
        front = np.array(self._pareto_front)
        bounds_max = front.max(axis=0)
        count = 0
        for _ in range(n_samples):
            point = np.random.uniform(ref, bounds_max)
            if any(np.all(point <= f) for f in front):
                count += 1

        vol = np.prod(bounds_max - ref) * count / n_samples
        return float(vol)

    def _hv_2d(self, ref: np.ndarray) -> float:
        """Exact 2D hypervolume."""
        front = sorted(self._pareto_front, key=lambda x: x[0], reverse=True)
        hv = 0.0
        prev_y = ref[1]
        for point in front:
            if point[0] > ref[0] and point[1] > prev_y:
                hv += (point[0] - ref[0]) * (point[1] - prev_y)
                prev_y = point[1]
        return hv

    def get_current_weights(self) -> np.ndarray:
        return self._adaptive_weights.copy() if self.method == "adaptive" else self.weights.copy()

    def get_stats(self) -> Dict[str, float]:
        stats = {
            "pareto_size": len(self._pareto_front),
            "n_evaluations": len(self._obj_history),
        }
        for i, name in enumerate(OBJECTIVE_NAMES[:self.n_objectives]):
            stats[f"weight_{name}"] = float(self.get_current_weights()[i])
            stats[f"ema_{name}"] = float(self._obj_ema[i])
        return stats
