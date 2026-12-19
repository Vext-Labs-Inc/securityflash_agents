"""
VEXT Brain - Go-Explore (#36)

First return, then explore: maintains an archive of interesting
states and deterministically returns to them before exploring.

Integrates with: online_trainer.py — exploration strategy.

Usage:
    ge = GoExplore(state_dim=205, num_actions=50)
    ge.process_state(state, trajectory)
    target = ge.select_go_target()
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_CELL_DIM = 16
DEFAULT_ARCHIVE_SIZE = 1000


@dataclass
class CellEntry:
    """Entry in the Go-Explore archive."""
    cell_key: Tuple
    state: np.ndarray
    trajectory: List[int]  # actions to reach this state
    score: float  # novelty/interest score
    visit_count: int = 0
    best_reward: float = 0.0


class GoExplore:
    """
    Go-Explore for systematic pentesting exploration.

    1. ARCHIVE: Hash states into cells, keep best trajectory per cell
    2. SELECT: Choose under-explored cell weighted by novelty
    3. GO: Replay trajectory to reach chosen cell's state
    4. EXPLORE: Random/policy exploration from there
    """

    def __init__(
        self,
        state_dim: int = 205,
        num_actions: int = 50,
        cell_dim: int = DEFAULT_CELL_DIM,
        archive_size: int = DEFAULT_ARCHIVE_SIZE,
        novelty_bonus: float = 0.5,
    ):
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.cell_dim = cell_dim
        self.archive_size = archive_size
        self.novelty_bonus = novelty_bonus

        # Cell projection: state → cell_key
        self._cell_proj = np.random.randn(cell_dim, state_dim).astype(np.float32) * 0.1

        # Archive: cell_key → CellEntry
        self._archive: Dict[Tuple, CellEntry] = {}
        self._total_states = 0

    def _state_to_cell(self, state: np.ndarray) -> Tuple:
        """Map state to discrete cell key."""
        projected = self._cell_proj @ state
        # Discretize: round to nearest 0.5
        discretized = np.round(projected * 2) / 2
        return tuple(discretized.tolist())

    def process_state(
        self,
        state: np.ndarray,
        trajectory: List[int],
        reward: float = 0.0,
    ) -> float:
        """
        Process a visited state. Updates archive if new/better.

        Returns:
            Novelty bonus (high for new cells).
        """
        cell_key = self._state_to_cell(state)
        self._total_states += 1

        if cell_key not in self._archive:
            # New cell discovered
            entry = CellEntry(
                cell_key=cell_key,
                state=state.copy(),
                trajectory=list(trajectory),
                score=1.0,
                visit_count=1,
                best_reward=reward,
            )
            self._archive[cell_key] = entry

            # Evict lowest-score if archive full
            if len(self._archive) > self.archive_size:
                worst_key = min(
                    self._archive,
                    key=lambda k: self._archive[k].score / max(self._archive[k].visit_count, 1)
                )
                del self._archive[worst_key]

            return self.novelty_bonus
        else:
            entry = self._archive[cell_key]
            entry.visit_count += 1
            # Update if better trajectory (shorter or higher reward)
            if reward > entry.best_reward or (
                reward >= entry.best_reward and len(trajectory) < len(entry.trajectory)
            ):
                entry.state = state.copy()
                entry.trajectory = list(trajectory)
                entry.best_reward = reward

            # Diminishing novelty
            return self.novelty_bonus / (1 + entry.visit_count)

    def select_go_target(self) -> Optional[CellEntry]:
        """
        Select target cell to return to.

        Weighted by: novelty (1/visits) * score.
        """
        if not self._archive:
            return None

        entries = list(self._archive.values())
        weights = np.array([
            e.score / max(e.visit_count, 1)
            for e in entries
        ], dtype=np.float32)

        # Normalize
        total = weights.sum()
        if total <= 0:
            return entries[np.random.randint(len(entries))]

        probs = weights / total
        idx = np.random.choice(len(entries), p=probs)
        return entries[idx]

    def get_go_trajectory(self) -> Optional[List[int]]:
        """Get action trajectory to reach selected target."""
        target = self.select_go_target()
        if target is None:
            return None
        return target.trajectory

    def get_frontier_cells(self, k: int = 10) -> List[CellEntry]:
        """Get K most promising frontier cells (high score, low visits)."""
        entries = list(self._archive.values())
        entries.sort(
            key=lambda e: e.score / max(e.visit_count, 1),
            reverse=True,
        )
        return entries[:k]

    def compute_coverage(self) -> float:
        """Estimate exploration coverage as archive utilization."""
        return len(self._archive) / self.archive_size

    def update_scores(self, cell_rewards: Dict[Tuple, float]):
        """Update cell scores based on downstream rewards."""
        for key, reward in cell_rewards.items():
            if key in self._archive:
                entry = self._archive[key]
                entry.score = 0.9 * entry.score + 0.1 * reward
                entry.best_reward = max(entry.best_reward, reward)

    def get_stats(self) -> Dict[str, float]:
        visits = [e.visit_count for e in self._archive.values()] if self._archive else [0]
        return {
            "archive_size": len(self._archive),
            "total_states": self._total_states,
            "coverage": self.compute_coverage(),
            "mean_visits": float(np.mean(visits)),
            "max_visits": float(np.max(visits)),
            "min_visits": float(np.min(visits)),
        }

    def save(self, path: str):
        # Save projection and archive metadata
        data = {"cell_proj": self._cell_proj}
        states = []
        trajectories = []
        scores = []
        visits = []
        for entry in self._archive.values():
            states.append(entry.state)
            trajectories.append(len(entry.trajectory))  # just length
            scores.append(entry.score)
            visits.append(entry.visit_count)
        if states:
            data["states"] = np.array(states)
            data["scores"] = np.array(scores)
            data["visits"] = np.array(visits)
        np.savez(path, **data)

    def load(self, path: str):
        d = np.load(path, allow_pickle=True)
        self._cell_proj = d["cell_proj"]
