"""
VEXT Brain - Curriculum Learning (#41)

Automatically schedules training difficulty to maximize
learning speed. Starts with easy targets and progressively
introduces harder ones based on agent competence.

Integrates with: online_trainer.py — difficulty scheduling.

Usage:
    cl = CurriculumLearning(n_levels=10)
    level = cl.select_level(agent_performance)
    cl.update(level, success)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class CurriculumLearning:
    """
    Automatic curriculum with competence-based progression.

    Tracks agent performance at each difficulty level and
    advances when mastery criteria are met.
    """

    def __init__(
        self,
        n_levels: int = 10,
        mastery_threshold: float = 0.7,
        window_size: int = 20,
    ):
        self.n_levels = n_levels
        self.mastery_threshold = mastery_threshold
        self.window_size = window_size

        # Per-level tracking
        self._level_history: List[List[float]] = [[] for _ in range(n_levels)]
        self._current_max_level = 0
        self._total_episodes = 0

        # Level difficulty features (for state encoding)
        self._level_features = np.linspace(0, 1, n_levels).astype(np.float32)

        # Sampling weights
        self._level_weights = np.zeros(n_levels, dtype=np.float32)
        self._level_weights[0] = 1.0

    def select_level(
        self,
        agent_performance: Optional[float] = None,
        explore: bool = True,
    ) -> int:
        """
        Select difficulty level for next episode.

        Args:
            agent_performance: Current agent metric (optional).
            explore: Whether to sample or always pick frontier.

        Returns:
            Selected difficulty level (0-indexed).
        """
        self._update_max_level()

        if explore:
            # Sample from available levels weighted by learning potential
            available = self._current_max_level + 1
            weights = self._level_weights[:available].copy()

            # Boost frontier levels
            if self._current_max_level > 0:
                weights[self._current_max_level] *= 2.0
                weights[max(0, self._current_max_level - 1)] *= 1.5

            weights = weights / (weights.sum() + 1e-8)
            level = int(np.random.choice(available, p=weights))
        else:
            level = self._current_max_level

        return level

    def _update_max_level(self):
        """Check if agent has mastered current level."""
        for lvl in range(self._current_max_level, self.n_levels - 1):
            history = self._level_history[lvl]
            if len(history) >= self.window_size:
                recent = history[-self.window_size:]
                if np.mean(recent) >= self.mastery_threshold:
                    self._current_max_level = lvl + 1
                    self._level_weights[lvl + 1] = 1.0
                    logger.info(f"Curriculum: advanced to level {lvl + 1}")
                else:
                    break
            else:
                break

    def update(self, level: int, reward: float):
        """Record outcome for a level."""
        if 0 <= level < self.n_levels:
            self._level_history[level].append(reward)
            self._total_episodes += 1

            # Update sampling weights based on learning progress
            history = self._level_history[level]
            if len(history) >= 5:
                recent = np.mean(history[-5:])
                older = np.mean(history[-10:-5]) if len(history) >= 10 else 0.0
                improvement = recent - older
                # Higher weight for levels where we're improving most
                self._level_weights[level] = max(0.1, 1.0 - recent + abs(improvement))

    def get_mastery(self, level: int) -> float:
        """Get mastery score for a level."""
        if level >= self.n_levels or not self._level_history[level]:
            return 0.0
        recent = self._level_history[level][-self.window_size:]
        return float(np.mean(recent))

    def get_features(self) -> np.ndarray:
        """Get curriculum state features for the encoder."""
        features = np.zeros(self.n_levels * 2, dtype=np.float32)
        for i in range(self.n_levels):
            features[i] = self.get_mastery(i)
            features[self.n_levels + i] = len(self._level_history[i]) / max(self._total_episodes, 1)
        return features

    def get_stats(self) -> Dict[str, float]:
        stats = {
            "current_max_level": self._current_max_level,
            "total_episodes": self._total_episodes,
        }
        for i in range(min(self._current_max_level + 2, self.n_levels)):
            stats[f"mastery_level_{i}"] = self.get_mastery(i)
        return stats

    def save(self, path: str):
        np.savez(path, max_level=np.array([self._current_max_level]),
                 weights=self._level_weights,
                 total=np.array([self._total_episodes]))

    def load(self, path: str):
        d = np.load(path)
        self._current_max_level = int(d["max_level"][0])
        self._level_weights = d["weights"]
        self._total_episodes = int(d["total"][0])
