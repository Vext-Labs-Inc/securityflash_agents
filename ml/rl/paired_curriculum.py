"""
VEXT Brain - PAIRED Curriculum (#83)

Protagonist Antagonist Induced Regret Environment Design.
Adversarial environment generator creates challenging but
solvable scenarios to maximize agent learning.

Depends on: #82 (self_play.py) for adversarial framework.
Integrates with: online_trainer.py — adaptive curriculum.

Usage:
    pc = PAIREDCurriculum(env_param_dim=8, state_dim=205)
    env_config = pc.generate_environment()
    pc.update(protagonist_reward, antagonist_reward)
"""

import logging
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class PAIREDCurriculum:
    """
    PAIRED: adversarial environment design for curriculum learning.

    Antagonist generates environments that maximize regret
    (difference between protagonist and reference agent).
    """

    def __init__(
        self,
        env_param_dim: int = 8,
        state_dim: int = 205,
        hidden_dim: int = 32,
    ):
        self.env_param_dim = env_param_dim
        self.state_dim = state_dim

        s = np.sqrt(2.0 / hidden_dim)

        # Antagonist: generates environment configurations
        self.ant_W1 = np.random.randn(hidden_dim, env_param_dim).astype(np.float32) * np.sqrt(2.0 / env_param_dim)
        self.ant_b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.ant_W2 = np.random.randn(env_param_dim, hidden_dim).astype(np.float32) * s
        self.ant_b2 = np.zeros(env_param_dim, dtype=np.float32)

        # Regret tracking
        self._protagonist_rewards: List[float] = []
        self._reference_rewards: List[float] = []
        self._regrets: List[float] = []

        self._n_environments = 0
        self._current_seed = np.random.randn(env_param_dim).astype(np.float32)

    def generate_environment(self) -> np.ndarray:
        """Generate an environment configuration via antagonist."""
        self._n_environments += 1

        # Antagonist forward
        noise = np.random.randn(self.env_param_dim).astype(np.float32) * 0.3
        h = np.tanh(self.ant_W1 @ (self._current_seed + noise) + self.ant_b1)
        raw = self.ant_W2 @ h + self.ant_b2

        # Sigmoid to bound params in [0, 1]
        env_config = 1.0 / (1.0 + np.exp(-raw))
        return env_config

    def update(
        self,
        protagonist_reward: float,
        reference_reward: float,
        lr: float = 0.001,
    ):
        """Update antagonist to maximize regret."""
        regret = reference_reward - protagonist_reward
        self._protagonist_rewards.append(protagonist_reward)
        self._reference_rewards.append(reference_reward)
        self._regrets.append(regret)

        # Update antagonist to maximize regret
        noise = np.random.randn(*self.ant_W2.shape).astype(np.float32) * 0.01
        self.ant_W2 += lr * regret * noise  # maximize regret
        noise_1 = np.random.randn(*self.ant_W1.shape).astype(np.float32) * 0.01
        self.ant_W1 += lr * regret * noise_1

        # Update seed
        self._current_seed = 0.9 * self._current_seed + 0.1 * np.random.randn(self.env_param_dim).astype(np.float32)

    def get_difficulty_estimate(self) -> float:
        """Estimate current curriculum difficulty."""
        if not self._regrets:
            return 0.5
        recent = self._regrets[-20:]
        return float(np.clip(np.mean(recent) / 2.0 + 0.5, 0, 1))

    def get_stats(self) -> Dict[str, float]:
        return {
            "n_environments": self._n_environments,
            "avg_regret": float(np.mean(self._regrets[-20:])) if self._regrets else 0.0,
            "protagonist_avg": float(np.mean(self._protagonist_rewards[-20:])) if self._protagonist_rewards else 0.0,
            "difficulty": self.get_difficulty_estimate(),
        }

    def save(self, path: str):
        np.savez(path, ant_W1=self.ant_W1, ant_b1=self.ant_b1,
                 ant_W2=self.ant_W2, ant_b2=self.ant_b2,
                 seed=self._current_seed)

    def load(self, path: str):
        d = np.load(path)
        self.ant_W1, self.ant_b1 = d["ant_W1"], d["ant_b1"]
        self.ant_W2, self.ant_b2 = d["ant_W2"], d["ant_b2"]
        self._current_seed = d["seed"]
