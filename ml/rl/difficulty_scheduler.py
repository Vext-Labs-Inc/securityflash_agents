"""
VEXT Brain - Difficulty Scheduling (#85)

Schedules training difficulty based on agent performance.
Uses learning progress signals to maintain the agent in
the "zone of proximal development."

Integrates with: online_trainer.py — difficulty control.

Usage:
    ds = DifficultyScheduler(n_levels=10)
    difficulty = ds.get_difficulty()
    ds.record(success=True)
"""

import logging
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class DifficultyScheduler:
    """
    Adaptive difficulty scheduling based on learning progress.

    Maintains difficulty in the sweet spot where the agent
    is challenged but not overwhelmed.
    """

    def __init__(
        self,
        n_levels: int = 10,
        target_success_rate: float = 0.6,
        window_size: int = 50,
        adjustment_rate: float = 0.1,
    ):
        self.n_levels = n_levels
        self.target_success_rate = target_success_rate
        self.window_size = window_size
        self.adjustment_rate = adjustment_rate

        self._current_difficulty = 0.0  # [0, 1] continuous
        self._history: List[float] = []
        self._level_stats: List[List[float]] = [[] for _ in range(n_levels)]
        self._total_episodes = 0

    def get_difficulty(self) -> float:
        """Get current difficulty level [0, 1]."""
        return self._current_difficulty

    def get_discrete_level(self) -> int:
        """Get discrete difficulty level [0, n_levels-1]."""
        return min(int(self._current_difficulty * self.n_levels), self.n_levels - 1)

    def record(self, success: bool, reward: float = 0.0):
        """Record episode outcome."""
        self._total_episodes += 1
        self._history.append(1.0 if success else 0.0)

        level = self.get_discrete_level()
        self._level_stats[level].append(1.0 if success else 0.0)

        # Adjust difficulty based on recent performance
        if len(self._history) >= 10:
            recent_rate = np.mean(self._history[-self.window_size:])

            if recent_rate > self.target_success_rate + 0.1:
                # Too easy — increase difficulty
                self._current_difficulty = min(1.0,
                    self._current_difficulty + self.adjustment_rate * (recent_rate - self.target_success_rate))
            elif recent_rate < self.target_success_rate - 0.1:
                # Too hard — decrease difficulty
                self._current_difficulty = max(0.0,
                    self._current_difficulty - self.adjustment_rate * (self.target_success_rate - recent_rate))

    def get_success_rate(self) -> float:
        """Get recent success rate."""
        if not self._history:
            return 0.5
        return float(np.mean(self._history[-self.window_size:]))

    def get_learning_progress(self) -> float:
        """Estimate learning progress (improvement rate)."""
        if len(self._history) < 20:
            return 0.0
        old = np.mean(self._history[-40:-20]) if len(self._history) >= 40 else np.mean(self._history[:len(self._history)//2])
        new = np.mean(self._history[-20:])
        return float(new - old)

    def get_stats(self) -> Dict[str, float]:
        stats = {
            "difficulty": self._current_difficulty,
            "discrete_level": self.get_discrete_level(),
            "success_rate": self.get_success_rate(),
            "learning_progress": self.get_learning_progress(),
            "total_episodes": self._total_episodes,
        }
        for i in range(min(self.get_discrete_level() + 2, self.n_levels)):
            if self._level_stats[i]:
                stats[f"level_{i}_rate"] = float(np.mean(self._level_stats[i][-20:]))
        return stats

    def save(self, path: str):
        np.savez(path, difficulty=np.array([self._current_difficulty]),
                 total=np.array([self._total_episodes]))

    def load(self, path: str):
        d = np.load(path)
        self._current_difficulty = float(d["difficulty"][0])
        self._total_episodes = int(d["total"][0])
