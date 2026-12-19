"""
VEXT Brain - Active Learning (#40)

Selects the most informative samples for labeling/training
to maximize learning efficiency. Uses uncertainty, diversity,
and expected model change criteria.

Integrates with: online_trainer.py — sample selection.

Usage:
    al = ActiveLearning(state_dim=205, n_strategies=3)
    indices = al.select_batch(unlabeled_pool, budget=10)
    al.update(selected_indices, rewards)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class ActiveLearning:
    """
    Active learning for efficient training sample selection.

    Combines uncertainty sampling, diversity sampling, and
    expected gradient length for batch selection.
    """

    def __init__(
        self,
        state_dim: int = 205,
        n_strategies: int = 3,
        embed_dim: int = 32,
    ):
        self.state_dim = state_dim
        self.n_strategies = n_strategies
        self.embed_dim = embed_dim

        # Strategy weights (learned)
        self._strategy_weights = np.ones(n_strategies, dtype=np.float32) / n_strategies
        self._strategy_names = ["uncertainty", "diversity", "egl"]

        # Uncertainty estimator (ensemble disagreement proxy)
        s = np.sqrt(2.0 / state_dim)
        self._ensemble = [
            np.random.randn(1, state_dim).astype(np.float32) * s
            for _ in range(5)
        ]

        # Diversity projection
        self._proj = np.random.randn(embed_dim, state_dim).astype(np.float32) * s

        # Expected gradient length model
        self._egl_weights = np.random.randn(1, state_dim).astype(np.float32) * s

        self._n_selections = 0
        self._strategy_rewards: List[List[float]] = [[] for _ in range(n_strategies)]

    def _uncertainty_scores(self, pool: np.ndarray) -> np.ndarray:
        """Compute uncertainty as ensemble variance."""
        predictions = np.array([w @ pool.T for w in self._ensemble])  # (5, N)
        return np.var(predictions, axis=0).flatten()

    def _diversity_scores(self, pool: np.ndarray, selected: List[int]) -> np.ndarray:
        """Compute diversity as distance to already-selected points."""
        embeddings = pool @ self._proj.T  # (N, embed_dim)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
        embeddings = embeddings / norms

        if not selected:
            return np.ones(len(pool), dtype=np.float32)

        selected_embs = embeddings[selected]
        # Min distance to selected set
        scores = np.zeros(len(pool), dtype=np.float32)
        for i in range(len(pool)):
            dists = np.linalg.norm(embeddings[i] - selected_embs, axis=1)
            scores[i] = float(np.min(dists))
        return scores

    def _egl_scores(self, pool: np.ndarray) -> np.ndarray:
        """Compute expected gradient length."""
        predictions = (self._egl_weights @ pool.T).flatten()
        probs = 1.0 / (1.0 + np.exp(-np.clip(predictions, -20, 20)))
        # Gradient magnitude ~ p * (1-p) * ||x||
        grad_mag = probs * (1 - probs) * np.linalg.norm(pool, axis=1)
        return grad_mag

    def select_batch(
        self,
        pool: np.ndarray,
        budget: int = 10,
        already_selected: Optional[List[int]] = None,
    ) -> List[int]:
        """
        Select most informative samples from pool.

        Args:
            pool: (N, state_dim) unlabeled samples.
            budget: Number of samples to select.
            already_selected: Indices already labeled.

        Returns:
            List of selected indices.
        """
        n = len(pool)
        budget = min(budget, n)
        selected = list(already_selected or [])

        # Compute all strategy scores
        unc_scores = self._uncertainty_scores(pool)
        egl_scores = self._egl_scores(pool)

        for _ in range(budget):
            div_scores = self._diversity_scores(pool, selected)

            # Weighted combination
            combined = (
                self._strategy_weights[0] * self._normalize(unc_scores) +
                self._strategy_weights[1] * self._normalize(div_scores) +
                self._strategy_weights[2] * self._normalize(egl_scores)
            )

            # Mask already selected
            for idx in selected:
                combined[idx] = -float("inf")

            best = int(np.argmax(combined))
            selected.append(best)

        self._n_selections += 1
        return selected[len(already_selected or []):]

    def _normalize(self, scores: np.ndarray) -> np.ndarray:
        """Min-max normalize scores."""
        mn, mx = scores.min(), scores.max()
        if mx - mn < 1e-8:
            return np.zeros_like(scores)
        return (scores - mn) / (mx - mn)

    def update(self, strategy_idx: int, reward: float):
        """Update strategy weight based on outcome."""
        if 0 <= strategy_idx < self.n_strategies:
            self._strategy_rewards[strategy_idx].append(reward)
            # Recompute weights from average rewards
            means = []
            for rewards in self._strategy_rewards:
                means.append(np.mean(rewards[-20:]) if rewards else 0.5)
            means = np.array(means) + 0.01
            self._strategy_weights = means / means.sum()

    def update_ensemble(self, X: np.ndarray, y: np.ndarray, lr: float = 0.01):
        """Update uncertainty ensemble on new labeled data."""
        for i, w in enumerate(self._ensemble):
            noise = np.random.randn(*w.shape).astype(np.float32) * 0.01
            pred = (w + noise) @ X.T
            error = pred - y.reshape(1, -1)
            self._ensemble[i] -= lr * (error @ X) / len(X)

    def get_stats(self) -> Dict[str, float]:
        stats = {"n_selections": self._n_selections}
        for i, name in enumerate(self._strategy_names):
            stats[f"weight_{name}"] = float(self._strategy_weights[i])
        return stats

    def save(self, path: str):
        data = {"proj": self._proj, "egl_weights": self._egl_weights,
                "strategy_weights": self._strategy_weights}
        for i, w in enumerate(self._ensemble):
            data[f"ensemble_{i}"] = w
        np.savez(path, **data)

    def load(self, path: str):
        d = np.load(path)
        self._proj = d["proj"]
        self._egl_weights = d["egl_weights"]
        self._strategy_weights = d["strategy_weights"]
        for i in range(len(self._ensemble)):
            self._ensemble[i] = d[f"ensemble_{i}"]
