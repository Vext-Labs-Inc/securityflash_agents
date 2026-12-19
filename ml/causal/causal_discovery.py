"""
VEXT Brain - Causal Discovery (#73)

PC algorithm for discovering causal structure in
pentesting execution data. Identifies which actions
causally influence outcomes.

Integrates with: reward_shaper.py — causal rewards.

Usage:
    cd = CausalDiscovery(n_vars=20)
    cd.fit(observational_data)
    graph = cd.get_causal_graph()
    effects = cd.estimate_effect(cause_var, effect_var)
"""

import logging
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class CausalDiscovery:
    """
    PC algorithm for causal structure learning.

    Discovers causal DAG from observational data using
    conditional independence tests.
    """

    def __init__(
        self,
        n_vars: int = 20,
        alpha: float = 0.05,
        max_cond_set: int = 3,
    ):
        self.n_vars = n_vars
        self.alpha = alpha
        self.max_cond_set = max_cond_set

        # Adjacency matrix (1 = edge, 0 = no edge)
        self._adj = np.ones((n_vars, n_vars), dtype=np.float32)
        np.fill_diagonal(self._adj, 0)

        # Edge orientations (1 = i→j, -1 = j→i, 0 = undirected)
        self._orientation = np.zeros((n_vars, n_vars), dtype=np.float32)

        # Separation sets
        self._sep_sets: Dict[Tuple[int, int], Set[int]] = {}

        # Causal effect estimates
        self._effects = np.zeros((n_vars, n_vars), dtype=np.float32)

        self._fitted = False

    def _partial_correlation(
        self,
        data: np.ndarray,
        i: int,
        j: int,
        cond: List[int],
    ) -> Tuple[float, float]:
        """Compute partial correlation and p-value approximation."""
        n = len(data)
        if not cond:
            # Simple correlation
            xi, xj = data[:, i], data[:, j]
            r = np.corrcoef(xi, xj)[0, 1]
        else:
            # Partial correlation via residuals
            C = data[:, cond]
            # Residualize i and j on conditioning set
            if C.ndim == 1:
                C = C.reshape(-1, 1)

            # OLS residuals
            try:
                pinv = np.linalg.pinv(C)
                ri = data[:, i] - C @ (pinv @ data[:, i])
                rj = data[:, j] - C @ (pinv @ data[:, j])
                corr = np.corrcoef(ri, rj)
                r = corr[0, 1] if not np.isnan(corr[0, 1]) else 0.0
            except np.linalg.LinAlgError:
                r = 0.0

        # Fisher z-transform for p-value
        z = 0.5 * np.log((1 + r + 1e-8) / (1 - r + 1e-8))
        df = n - len(cond) - 2
        se = 1.0 / np.sqrt(max(df, 1))
        p_value = 2 * (1 - self._normal_cdf(abs(z) / se))

        return float(r), float(p_value)

    def _normal_cdf(self, x: float) -> float:
        """Approximation of standard normal CDF."""
        return 0.5 * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))

    def fit(self, data: np.ndarray):
        """
        Learn causal graph from observational data.

        Args:
            data: (n_samples, n_vars) matrix.
        """
        n_vars = min(data.shape[1], self.n_vars)

        # Initialize complete graph
        self._adj = np.ones((n_vars, n_vars), dtype=np.float32)
        np.fill_diagonal(self._adj, 0)

        # PC algorithm: remove edges via conditional independence
        for cond_size in range(self.max_cond_set + 1):
            for i in range(n_vars):
                for j in range(i + 1, n_vars):
                    if self._adj[i, j] == 0:
                        continue

                    # Find neighbors of i (excluding j)
                    neighbors = [k for k in range(n_vars)
                                 if k != i and k != j and self._adj[i, k] > 0]

                    if len(neighbors) < cond_size:
                        continue

                    # Test all conditioning sets of given size
                    removed = False
                    for cond_set in self._combinations(neighbors, cond_size):
                        _, p_value = self._partial_correlation(data[:, :n_vars], i, j, list(cond_set))
                        if p_value > self.alpha:
                            self._adj[i, j] = self._adj[j, i] = 0
                            self._sep_sets[(i, j)] = set(cond_set)
                            self._sep_sets[(j, i)] = set(cond_set)
                            removed = True
                            break
                    if removed:
                        continue

        # Orient edges (simplified v-structure detection)
        self._orient_edges(n_vars)

        # Estimate causal effects
        self._estimate_effects(data[:, :n_vars])
        self._fitted = True

    def _combinations(self, items: List[int], size: int):
        """Generate combinations of given size."""
        if size == 0:
            yield ()
            return
        for i, item in enumerate(items):
            for rest in self._combinations(items[i + 1:], size - 1):
                yield (item,) + rest

    def _orient_edges(self, n_vars: int):
        """Orient edges using v-structures."""
        self._orientation = np.zeros((n_vars, n_vars), dtype=np.float32)
        for j in range(n_vars):
            parents = [i for i in range(n_vars) if self._adj[i, j] > 0 and i != j]
            for pi in range(len(parents)):
                for pj in range(pi + 1, len(parents)):
                    a, b = parents[pi], parents[pj]
                    # v-structure: a → j ← b if a and b not adjacent
                    if self._adj[a, b] == 0:
                        sep = self._sep_sets.get((a, b), set())
                        if j not in sep:
                            self._orientation[a, j] = 1
                            self._orientation[b, j] = 1

    def _estimate_effects(self, data: np.ndarray):
        """Estimate causal effects via regression."""
        n_vars = data.shape[1]
        self._effects = np.zeros((n_vars, n_vars), dtype=np.float32)

        for j in range(n_vars):
            parents = [i for i in range(n_vars) if self._orientation[i, j] > 0]
            if parents:
                X = data[:, parents]
                y = data[:, j]
                try:
                    coeffs = np.linalg.pinv(X) @ y
                    for k, p in enumerate(parents):
                        self._effects[p, j] = float(coeffs[k])
                except np.linalg.LinAlgError:
                    pass

    def get_causal_graph(self) -> np.ndarray:
        """Get oriented adjacency matrix."""
        return self._orientation.copy()

    def estimate_effect(self, cause: int, effect: int) -> float:
        """Get estimated causal effect."""
        if cause < self._effects.shape[0] and effect < self._effects.shape[1]:
            return float(self._effects[cause, effect])
        return 0.0

    def get_parents(self, var: int) -> List[int]:
        """Get causal parents of a variable."""
        if var >= self._orientation.shape[0]:
            return []
        return [i for i in range(self._orientation.shape[0]) if self._orientation[i, var] > 0]

    def get_children(self, var: int) -> List[int]:
        """Get causal children of a variable."""
        if var >= self._orientation.shape[0]:
            return []
        return [j for j in range(self._orientation.shape[1]) if self._orientation[var, j] > 0]

    def get_stats(self) -> Dict[str, float]:
        return {
            "n_edges": float(np.sum(self._adj > 0) / 2),
            "n_oriented": float(np.sum(self._orientation > 0)),
            "fitted": float(self._fitted),
        }

    def save(self, path: str):
        np.savez(path, adj=self._adj, orientation=self._orientation,
                 effects=self._effects)

    def load(self, path: str):
        d = np.load(path)
        self._adj = d["adj"]
        self._orientation = d["orientation"]
        self._effects = d["effects"]
        self._fitted = True
