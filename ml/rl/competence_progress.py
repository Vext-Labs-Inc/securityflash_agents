"""
VEXT Brain - Competence Progress (#86)

Tracks agent competence across vulnerability types and
attack techniques. Provides competence-based task selection
and skill gap analysis.

Integrates with: online_trainer.py — competence tracking.

Usage:
    cp = CompetenceProgress(n_skills=20)
    cp.record("sqli", success=True)
    skill_gaps = cp.get_skill_gaps()
    next_focus = cp.recommend_focus()
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

SKILL_CATEGORIES = [
    "sqli", "xss", "ssrf", "lfi", "rce", "auth_bypass", "idor",
    "ssti", "csrf", "xxe", "open_redirect", "info_disclosure",
    "recon", "enumeration", "fuzzing", "browser_exploit",
    "api_testing", "file_upload", "deserialization", "race_condition",
]


class CompetenceProgress:
    """
    Skill competence tracking and gap analysis.

    Maintains per-skill success rates and learning curves
    to guide training focus.
    """

    def __init__(
        self,
        n_skills: int = 20,
        window_size: int = 30,
        mastery_threshold: float = 0.8,
    ):
        self.n_skills = min(n_skills, len(SKILL_CATEGORIES))
        self.window_size = window_size
        self.mastery_threshold = mastery_threshold
        self.skill_names = SKILL_CATEGORIES[:self.n_skills]

        self._skill_history: Dict[str, List[float]] = {s: [] for s in self.skill_names}
        self._total_attempts = 0

    def record(self, skill: str, success: bool, difficulty: float = 0.5):
        """Record a skill attempt."""
        self._total_attempts += 1
        if skill not in self._skill_history:
            if skill in SKILL_CATEGORIES:
                self._skill_history[skill] = []
            else:
                return

        # Weight by difficulty
        score = (1.0 if success else 0.0) * (0.5 + difficulty * 0.5)
        self._skill_history[skill].append(score)

    def get_competence(self, skill: str) -> float:
        """Get competence level for a skill [0, 1]."""
        history = self._skill_history.get(skill, [])
        if not history:
            return 0.0
        recent = history[-self.window_size:]
        return float(np.mean(recent))

    def get_all_competences(self) -> Dict[str, float]:
        """Get competence for all skills."""
        return {s: self.get_competence(s) for s in self.skill_names}

    def get_skill_gaps(self) -> List[Tuple[str, float]]:
        """Get skills sorted by gap from mastery (biggest gaps first)."""
        gaps = []
        for skill in self.skill_names:
            comp = self.get_competence(skill)
            gap = self.mastery_threshold - comp
            if gap > 0:
                gaps.append((skill, gap))
        gaps.sort(key=lambda x: x[1], reverse=True)
        return gaps

    def get_mastered_skills(self) -> List[str]:
        """Get skills that have reached mastery."""
        return [s for s in self.skill_names if self.get_competence(s) >= self.mastery_threshold]

    def recommend_focus(self, n: int = 3) -> List[str]:
        """Recommend skills to focus training on."""
        gaps = self.get_skill_gaps()

        # Prioritize: skills with some history but below mastery
        # (not totally unknown skills — those need more data first)
        with_history = [(s, g) for s, g in gaps if len(self._skill_history.get(s, [])) >= 5]
        without_history = [(s, g) for s, g in gaps if len(self._skill_history.get(s, [])) < 5]

        recommended = [s for s, _ in with_history[:n]]
        if len(recommended) < n:
            recommended.extend([s for s, _ in without_history[:n - len(recommended)]])
        return recommended

    def get_learning_rate(self, skill: str) -> float:
        """Estimate learning rate (improvement per episode)."""
        history = self._skill_history.get(skill, [])
        if len(history) < 10:
            return 0.0
        first_half = np.mean(history[:len(history)//2])
        second_half = np.mean(history[len(history)//2:])
        return float(second_half - first_half)

    def get_features(self) -> np.ndarray:
        """Get competence feature vector for state encoder."""
        features = np.zeros(self.n_skills * 2, dtype=np.float32)
        for i, skill in enumerate(self.skill_names):
            features[i] = self.get_competence(skill)
            features[self.n_skills + i] = self.get_learning_rate(skill)
        return features

    def get_stats(self) -> Dict[str, float]:
        stats = {
            "total_attempts": self._total_attempts,
            "n_mastered": len(self.get_mastered_skills()),
            "avg_competence": float(np.mean([self.get_competence(s) for s in self.skill_names])),
        }
        for skill in self.skill_names:
            stats[f"comp_{skill}"] = self.get_competence(skill)
        return stats
