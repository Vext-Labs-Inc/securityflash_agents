"""
VEXT Brain - Defender Model (#84)

Simulates defensive measures (WAFs, rate limiters, IDS)
for self-play training. Learns to mimic real-world
defensive behavior from execution telemetry.

Depends on: #82 (self_play.py) for self-play framework.
Integrates with: self_play.py — defense simulation.

Usage:
    dm = DefenderModel(state_dim=205)
    response = dm.defend(attack_action, state)
    dm.learn(attack, defense_outcome)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFENSE_TYPES = [
    "allow", "block", "rate_limit", "challenge", "redirect",
    "sanitize", "log_alert", "honeypot", "throttle", "ban",
]


class DefenderModel:
    """
    Learned defender that simulates WAF/IDS behavior.

    Maps (state, attack_action) → defense_response.
    Trained from real execution telemetry.
    """

    def __init__(
        self,
        state_dim: int = 205,
        action_dim: int = 50,
        n_defenses: int = 10,
        hidden_dim: int = 32,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.n_defenses = n_defenses

        input_dim = state_dim + action_dim
        s = np.sqrt(2.0 / input_dim)
        s_h = np.sqrt(2.0 / hidden_dim)

        # Defense policy
        self.W1 = np.random.randn(hidden_dim, input_dim).astype(np.float32) * s
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = np.random.randn(n_defenses, hidden_dim).astype(np.float32) * s_h
        self.b2 = np.zeros(n_defenses, dtype=np.float32)

        # Severity estimator
        self.W_sev = np.random.randn(1, input_dim).astype(np.float32) * s

        # Pattern memory (recent attacks → adaptive defense)
        self._recent_attacks: List[np.ndarray] = []
        self._max_memory = 50

        self._n_defenses = 0

    def _make_input(self, state: np.ndarray, attack_action: np.ndarray) -> np.ndarray:
        """Combine state and action into model input."""
        s = state[:self.state_dim] if len(state) >= self.state_dim else np.pad(state, (0, self.state_dim - len(state)))
        a = attack_action[:self.action_dim] if len(attack_action) >= self.action_dim else np.pad(attack_action, (0, self.action_dim - len(attack_action)))
        return np.concatenate([s, a]).astype(np.float32)

    def defend(
        self,
        attack_action: np.ndarray,
        state: np.ndarray,
    ) -> Tuple[str, float]:
        """
        Choose defensive response to an attack.

        Returns:
            (defense_type, block_probability) tuple.
        """
        self._n_defenses += 1
        inp = self._make_input(state, attack_action)

        # Policy forward
        h = np.maximum(0, self.W1 @ inp + self.b1)
        logits = self.W2 @ h + self.b2

        # Adaptive boost based on recent attack patterns
        if self._recent_attacks:
            recent = np.array(self._recent_attacks[-10:])
            similarity = np.mean([np.dot(attack_action[:min(len(attack_action), len(r))],
                                         r[:min(len(attack_action), len(r))])
                                  for r in recent])
            logits[1] += similarity * 0.5  # Boost "block" if similar attacks seen

        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()
        defense_idx = int(np.random.choice(self.n_defenses, p=probs))

        # Severity
        severity = float(1.0 / (1.0 + np.exp(-self.W_sev @ inp)))

        # Store attack
        self._recent_attacks.append(attack_action.copy())
        if len(self._recent_attacks) > self._max_memory:
            self._recent_attacks.pop(0)

        return DEFENSE_TYPES[defense_idx], severity

    def learn(
        self,
        states: np.ndarray,
        attack_actions: np.ndarray,
        defense_labels: np.ndarray,
        lr: float = 0.001,
    ) -> float:
        """Train defender from observed defense behavior."""
        total_loss = 0.0
        for i in range(len(states)):
            inp = self._make_input(states[i], attack_actions[i])
            h = np.maximum(0, self.W1 @ inp + self.b1)
            logits = self.W2 @ h + self.b2
            exp = np.exp(logits - logits.max())
            probs = exp / exp.sum()

            label = int(defense_labels[i]) % self.n_defenses
            loss = -np.log(probs[label] + 1e-8)
            total_loss += loss

            grad = probs.copy()
            grad[label] -= 1.0
            self.W2 -= lr * np.outer(grad, h)
            self.b2 -= lr * grad

        return total_loss / max(len(states), 1)

    def get_defense_distribution(self, state: np.ndarray, attack: np.ndarray) -> Dict[str, float]:
        """Get probability distribution over defense types."""
        inp = self._make_input(state, attack)
        h = np.maximum(0, self.W1 @ inp + self.b1)
        logits = self.W2 @ h + self.b2
        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()
        return {DEFENSE_TYPES[i]: float(probs[i]) for i in range(self.n_defenses)}

    def get_stats(self) -> Dict[str, float]:
        return {
            "n_defenses": self._n_defenses,
            "memory_size": len(self._recent_attacks),
        }

    def save(self, path: str):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2, W_sev=self.W_sev)

    def load(self, path: str):
        d = np.load(path)
        self.W1, self.b1 = d["W1"], d["b1"]
        self.W2, self.b2 = d["W2"], d["b2"]
        self.W_sev = d["W_sev"]
