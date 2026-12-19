"""
VEXT Brain - Thompson Sampling (#39)

Bayesian bandit for exploration-exploitation in payload
and parameter selection. Maintains Beta posteriors per arm.

Depends on: #37 (bayesian_fuzzer.py) for integration.
Integrates with: bayesian_fuzzer.py — sampling strategy.

Usage:
    ts = ThompsonSampler(n_arms=20)
    arm = ts.select_arm()
    ts.update(arm, reward=1.0)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class ThompsonSampler:
    """
    Thompson Sampling with Beta-Bernoulli model.

    Each arm has a Beta(α, β) posterior. On each round,
    sample from each posterior and select the arm with
    the highest sample.
    """

    def __init__(
        self,
        n_arms: int = 20,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        decay: float = 1.0,
    ):
        self.n_arms = n_arms
        self.decay = decay

        # Beta posterior parameters per arm
        self.alphas = np.full(n_arms, prior_alpha, dtype=np.float32)
        self.betas = np.full(n_arms, prior_beta, dtype=np.float32)

        # Tracking
        self._pulls = np.zeros(n_arms, dtype=np.int64)
        self._total_pulls = 0
        self._cumulative_rewards = np.zeros(n_arms, dtype=np.float32)

    def select_arm(self) -> int:
        """Sample from posteriors and select best arm."""
        samples = np.array([
            np.random.beta(self.alphas[i], self.betas[i])
            for i in range(self.n_arms)
        ])
        return int(np.argmax(samples))

    def select_arm_batch(self, k: int = 1) -> List[int]:
        """Select top-K arms by Thompson sampling."""
        samples = np.array([
            np.random.beta(self.alphas[i], self.betas[i])
            for i in range(self.n_arms)
        ])
        return list(np.argsort(samples)[-k:][::-1])

    def update(self, arm: int, reward: float):
        """
        Update posterior for arm.

        Args:
            arm: Arm index.
            reward: Reward in [0, 1] (1 = success, 0 = failure).
                    Can be continuous; treated as Bernoulli parameter.
        """
        if arm < 0 or arm >= self.n_arms:
            return

        # Apply decay (for non-stationary bandits)
        if self.decay < 1.0:
            self.alphas *= self.decay
            self.betas *= self.decay
            # Ensure minimum prior
            self.alphas = np.maximum(self.alphas, 0.5)
            self.betas = np.maximum(self.betas, 0.5)

        # Update Beta posterior
        self.alphas[arm] += reward
        self.betas[arm] += (1.0 - reward)

        self._pulls[arm] += 1
        self._total_pulls += 1
        self._cumulative_rewards[arm] += reward

    def get_expected_rewards(self) -> np.ndarray:
        """Get posterior mean (expected reward) for each arm."""
        return self.alphas / (self.alphas + self.betas)

    def get_uncertainty(self) -> np.ndarray:
        """Get posterior variance (uncertainty) for each arm."""
        a, b = self.alphas, self.betas
        return (a * b) / ((a + b) ** 2 * (a + b + 1))

    def get_best_arm(self) -> int:
        """Get arm with highest posterior mean."""
        return int(np.argmax(self.get_expected_rewards()))

    def get_arm_stats(self, arm: int) -> Dict[str, float]:
        """Get statistics for a specific arm."""
        return {
            "alpha": float(self.alphas[arm]),
            "beta": float(self.betas[arm]),
            "expected_reward": float(self.alphas[arm] / (self.alphas[arm] + self.betas[arm])),
            "uncertainty": float(self.get_uncertainty()[arm]),
            "pulls": int(self._pulls[arm]),
            "cumulative_reward": float(self._cumulative_rewards[arm]),
        }

    def add_arm(self, prior_alpha: float = 1.0, prior_beta: float = 1.0) -> int:
        """Dynamically add a new arm. Returns new arm index."""
        self.alphas = np.append(self.alphas, prior_alpha)
        self.betas = np.append(self.betas, prior_beta)
        self._pulls = np.append(self._pulls, 0)
        self._cumulative_rewards = np.append(self._cumulative_rewards, 0.0)
        self.n_arms += 1
        return self.n_arms - 1

    def get_stats(self) -> Dict[str, float]:
        expected = self.get_expected_rewards()
        return {
            "n_arms": self.n_arms,
            "total_pulls": self._total_pulls,
            "best_arm": int(np.argmax(expected)),
            "best_expected": float(np.max(expected)),
            "mean_uncertainty": float(np.mean(self.get_uncertainty())),
        }

    def save(self, path: str):
        np.savez(
            path,
            alphas=self.alphas, betas=self.betas,
            pulls=self._pulls, rewards=self._cumulative_rewards,
        )

    def load(self, path: str):
        d = np.load(path)
        self.alphas, self.betas = d["alphas"], d["betas"]
        self._pulls = d["pulls"]
        self._cumulative_rewards = d["rewards"]
        self.n_arms = len(self.alphas)
