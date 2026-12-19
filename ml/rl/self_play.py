"""
VEXT Brain - Self-Play Training (#82)

Attacker vs defender self-play for adversarial skill
improvement. Attacker learns to find vulns, defender
learns to block them. Both improve through competition.

Integrates with: online_trainer.py — self-play training.

Usage:
    sp = SelfPlayTrainer(state_dim=205, action_dim=50)
    attacker_action = sp.attacker_act(state)
    defender_action = sp.defender_act(state)
    sp.step(attacker_action, defender_action, outcome)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class SelfPlayTrainer:
    """
    Self-play training with attacker and defender policies.

    Both policies are simple MLPs that improve adversarially.
    Attacker learns to find vulns; defender learns to block.
    """

    def __init__(
        self,
        state_dim: int = 205,
        action_dim: int = 50,
        hidden_dim: int = 64,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        s = np.sqrt(2.0 / state_dim)
        s_h = np.sqrt(2.0 / hidden_dim)

        # Attacker policy
        self.atk_W1 = np.random.randn(hidden_dim, state_dim).astype(np.float32) * s
        self.atk_b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.atk_W2 = np.random.randn(action_dim, hidden_dim).astype(np.float32) * s_h
        self.atk_b2 = np.zeros(action_dim, dtype=np.float32)

        # Defender policy
        self.def_W1 = np.random.randn(hidden_dim, state_dim).astype(np.float32) * s
        self.def_b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.def_W2 = np.random.randn(action_dim, hidden_dim).astype(np.float32) * s_h
        self.def_b2 = np.zeros(action_dim, dtype=np.float32)

        # Elo ratings
        self._atk_elo = 1000.0
        self._def_elo = 1000.0

        # History
        self._episode_count = 0
        self._atk_wins = 0
        self._def_wins = 0
        self._draws = 0

    def _pad_state(self, state: np.ndarray) -> np.ndarray:
        if len(state) < self.state_dim:
            return np.pad(state, (0, self.state_dim - len(state)))
        return state[:self.state_dim]

    def _policy_forward(self, state: np.ndarray, W1, b1, W2, b2) -> np.ndarray:
        """Forward pass through a policy."""
        h = np.maximum(0, W1 @ state + b1)
        logits = W2 @ h + b2
        exp = np.exp(logits - logits.max())
        return exp / exp.sum()

    def attacker_act(self, state: np.ndarray, temperature: float = 1.0) -> int:
        """Sample attacker action."""
        state = self._pad_state(state)
        probs = self._policy_forward(state, self.atk_W1, self.atk_b1, self.atk_W2, self.atk_b2)
        if temperature != 1.0:
            logits = np.log(probs + 1e-8) / temperature
            exp = np.exp(logits - logits.max())
            probs = exp / exp.sum()
        return int(np.random.choice(self.action_dim, p=probs))

    def defender_act(self, state: np.ndarray, temperature: float = 1.0) -> int:
        """Sample defender action."""
        state = self._pad_state(state)
        probs = self._policy_forward(state, self.def_W1, self.def_b1, self.def_W2, self.def_b2)
        if temperature != 1.0:
            logits = np.log(probs + 1e-8) / temperature
            exp = np.exp(logits - logits.max())
            probs = exp / exp.sum()
        return int(np.random.choice(self.action_dim, p=probs))

    def step(
        self,
        state: np.ndarray,
        atk_action: int,
        def_action: int,
        atk_reward: float,
        lr: float = 0.001,
    ):
        """Update both policies from interaction outcome."""
        state = self._pad_state(state)
        def_reward = -atk_reward  # Zero-sum

        # Update attacker
        atk_probs = self._policy_forward(state, self.atk_W1, self.atk_b1, self.atk_W2, self.atk_b2)
        atk_grad = atk_probs.copy()
        atk_grad[atk_action % self.action_dim] -= 1.0
        atk_grad *= -atk_reward

        h_atk = np.maximum(0, self.atk_W1 @ state + self.atk_b1)
        self.atk_W2 -= lr * np.outer(atk_grad, h_atk)
        self.atk_b2 -= lr * atk_grad

        # Update defender
        def_probs = self._policy_forward(state, self.def_W1, self.def_b1, self.def_W2, self.def_b2)
        def_grad = def_probs.copy()
        def_grad[def_action % self.action_dim] -= 1.0
        def_grad *= -def_reward

        h_def = np.maximum(0, self.def_W1 @ state + self.def_b1)
        self.def_W2 -= lr * np.outer(def_grad, h_def)
        self.def_b2 -= lr * def_grad

    def record_episode(self, atk_total_reward: float):
        """Record episode outcome and update Elo."""
        self._episode_count += 1

        if atk_total_reward > 0:
            self._atk_wins += 1
            atk_score, def_score = 1.0, 0.0
        elif atk_total_reward < 0:
            self._def_wins += 1
            atk_score, def_score = 0.0, 1.0
        else:
            self._draws += 1
            atk_score, def_score = 0.5, 0.5

        # Elo update
        K = 32.0
        atk_expected = 1.0 / (1.0 + 10 ** ((self._def_elo - self._atk_elo) / 400))
        def_expected = 1.0 - atk_expected

        self._atk_elo += K * (atk_score - atk_expected)
        self._def_elo += K * (def_score - def_expected)

    def get_stats(self) -> Dict[str, float]:
        return {
            "episode_count": self._episode_count,
            "atk_elo": self._atk_elo,
            "def_elo": self._def_elo,
            "atk_win_rate": self._atk_wins / max(self._episode_count, 1),
            "def_win_rate": self._def_wins / max(self._episode_count, 1),
        }

    def save(self, path: str):
        np.savez(path, atk_W1=self.atk_W1, atk_b1=self.atk_b1,
                 atk_W2=self.atk_W2, atk_b2=self.atk_b2,
                 def_W1=self.def_W1, def_b1=self.def_b1,
                 def_W2=self.def_W2, def_b2=self.def_b2,
                 elos=np.array([self._atk_elo, self._def_elo]))

    def load(self, path: str):
        d = np.load(path)
        self.atk_W1, self.atk_b1 = d["atk_W1"], d["atk_b1"]
        self.atk_W2, self.atk_b2 = d["atk_W2"], d["atk_b2"]
        self.def_W1, self.def_b1 = d["def_W1"], d["def_b1"]
        self.def_W2, self.def_b2 = d["def_W2"], d["def_b2"]
        self._atk_elo, self._def_elo = d["elos"]
