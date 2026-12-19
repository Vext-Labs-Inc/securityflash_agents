"""
VEXT Brain - Inverse RL / Reward Shaping (#8)

Learns reward functions from expert demonstrations (successful
pentesting traces). Recovers the implicit reward structure that
explains expert behavior, then uses it to augment hand-crafted rewards.

Integrates with: reward_shaper.py — learned reward bonus.

Usage:
    irl = InverseRL(state_dim=205, num_actions=50)
    irl.fit(expert_states, expert_actions)
    bonus = irl.compute_reward(state, action)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_LR = 1e-3
DEFAULT_HIDDEN_DIM = 128
DEFAULT_BONUS_SCALE = 0.5


class InverseRL:
    """
    Maximum Entropy IRL for reward learning.

    Learns a reward function r(s, a) such that the expert policy
    is approximately optimal under r. Uses the MaxEntIRL framework:
    maximize E_expert[r] - log Z(r).

    Simplified to a linear reward + nonlinear features.
    """

    def __init__(
        self,
        state_dim: int = 205,
        num_actions: int = 50,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        lr: float = DEFAULT_LR,
        bonus_scale: float = DEFAULT_BONUS_SCALE,
        discount: float = 0.99,
    ):
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.bonus_scale = bonus_scale
        self.discount = discount

        # Reward network: (state, action_onehot) → scalar
        input_dim = state_dim + num_actions
        s = np.sqrt(2.0 / input_dim)
        self.W1 = np.random.randn(hidden_dim, input_dim).astype(np.float32) * s
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = np.random.randn(1, hidden_dim).astype(np.float32) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros(1, dtype=np.float32)

        # Feature expectations from expert
        self._expert_features: Optional[np.ndarray] = None
        self._fitted = False
        self._n_updates = 0

    def _encode_sa(self, state: np.ndarray, action: int) -> np.ndarray:
        """Encode (state, action) pair as input vector."""
        action_oh = np.zeros(self.num_actions, dtype=np.float32)
        action_oh[action] = 1.0
        return np.concatenate([state, action_oh])

    def _reward_forward(self, sa: np.ndarray) -> float:
        """Compute reward for a state-action pair."""
        h = np.maximum(0, self.W1 @ sa + self.b1)
        return float((self.W2 @ h + self.b2)[0])

    def _feature_forward(self, sa: np.ndarray) -> np.ndarray:
        """Get hidden features for a state-action pair."""
        return np.maximum(0, self.W1 @ sa + self.b1)

    def compute_reward(self, state: np.ndarray, action: int) -> float:
        """
        Compute learned reward bonus for (state, action).

        Returns:
            Reward bonus scaled by bonus_scale.
        """
        if not self._fitted:
            return 0.0
        sa = self._encode_sa(state, action)
        return self._reward_forward(sa) * self.bonus_scale

    def compute_reward_batch(
        self, states: np.ndarray, actions: np.ndarray
    ) -> np.ndarray:
        """Compute rewards for a batch of (state, action) pairs."""
        n = len(states)
        rewards = np.zeros(n, dtype=np.float32)
        for i in range(n):
            rewards[i] = self.compute_reward(states[i], int(actions[i]))
        return rewards

    def fit(
        self,
        expert_states: np.ndarray,
        expert_actions: np.ndarray,
        n_iterations: int = 200,
        policy_states: Optional[np.ndarray] = None,
        policy_actions: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """
        Learn reward function from expert demonstrations.

        Uses feature matching: minimize ||E_expert[φ] - E_policy[φ]||.
        If policy data not provided, uses uniform random as baseline.
        """
        n_expert = len(expert_states)

        # Compute expert feature expectations
        expert_features = np.zeros(self.hidden_dim, dtype=np.float32)
        for i in range(n_expert):
            sa = self._encode_sa(expert_states[i], int(expert_actions[i]))
            expert_features += self._feature_forward(sa)
        expert_features /= n_expert
        self._expert_features = expert_features

        # Generate policy data if not provided
        if policy_states is None:
            policy_states = expert_states
            policy_actions = np.random.randint(0, self.num_actions, size=n_expert)

        n_policy = len(policy_states)

        best_loss = float("inf")
        for it in range(n_iterations):
            # Compute policy feature expectations
            policy_features = np.zeros(self.hidden_dim, dtype=np.float32)
            for i in range(n_policy):
                sa = self._encode_sa(policy_states[i], int(policy_actions[i]))
                policy_features += self._feature_forward(sa)
            policy_features /= n_policy

            # Feature matching loss
            diff = expert_features - policy_features
            loss = float(np.sum(diff ** 2))

            if loss < best_loss:
                best_loss = loss

            # Gradient: push reward up for expert, down for policy
            dW1 = np.zeros_like(self.W1)
            db1 = np.zeros_like(self.b1)
            dW2 = np.zeros_like(self.W2)
            db2 = np.zeros_like(self.b2)

            # Expert gradient (increase reward)
            for i in range(min(n_expert, 100)):
                sa = self._encode_sa(expert_states[i], int(expert_actions[i]))
                h = np.maximum(0, self.W1 @ sa + self.b1)
                dW2 += h.reshape(1, -1) / n_expert
                db2 += np.ones(1) / n_expert
                dh = self.W2.T.flatten() / n_expert
                dh *= (h > 0).astype(np.float32)
                dW1 += np.outer(dh, sa)
                db1 += dh

            # Policy gradient (decrease reward)
            for i in range(min(n_policy, 100)):
                sa = self._encode_sa(policy_states[i], int(policy_actions[i]))
                h = np.maximum(0, self.W1 @ sa + self.b1)
                dW2 -= h.reshape(1, -1) / n_policy
                db2 -= np.ones(1) / n_policy
                dh = -self.W2.T.flatten() / n_policy
                dh *= (h > 0).astype(np.float32)
                dW1 += np.outer(dh, sa)
                db1 += dh

            # L2 regularization
            dW1 -= 0.001 * self.W1
            dW2 -= 0.001 * self.W2

            self.W1 += self.lr * dW1
            self.b1 += self.lr * db1
            self.W2 += self.lr * dW2
            self.b2 += self.lr * db2

            self._n_updates += 1

        self._fitted = True

        # Compute final stats
        expert_rewards = np.array([
            self._reward_forward(self._encode_sa(expert_states[i], int(expert_actions[i])))
            for i in range(min(n_expert, 200))
        ])
        policy_rewards = np.array([
            self._reward_forward(self._encode_sa(policy_states[i], int(policy_actions[i])))
            for i in range(min(n_policy, 200))
        ])

        metrics = {
            "feature_loss": best_loss,
            "expert_reward_mean": float(expert_rewards.mean()),
            "policy_reward_mean": float(policy_rewards.mean()),
            "reward_gap": float(expert_rewards.mean() - policy_rewards.mean()),
            "n_expert": n_expert,
        }
        logger.info(
            f"IRL fit: gap={metrics['reward_gap']:.4f}, "
            f"expert_r={metrics['expert_reward_mean']:.3f}"
        )
        return metrics

    def get_reward_shaping_bonus(
        self, state: np.ndarray, action: int, next_state: np.ndarray
    ) -> float:
        """
        Potential-based reward shaping (PBRS) bonus.

        F(s, s') = γ Φ(s') - Φ(s), where Φ is the max reward
        over actions. Guarantees optimal policy invariance.
        """
        if not self._fitted:
            return 0.0

        # Φ(s) = max_a r(s, a)
        phi_s = max(
            self._reward_forward(self._encode_sa(state, a))
            for a in range(self.num_actions)
        )
        phi_next = max(
            self._reward_forward(self._encode_sa(next_state, a))
            for a in range(self.num_actions)
        )

        return self.bonus_scale * (self.discount * phi_next - phi_s)

    def get_stats(self) -> Dict[str, float]:
        return {
            "fitted": float(self._fitted),
            "n_updates": self._n_updates,
            "reward_norm": float(np.linalg.norm(self.W2)),
            "bonus_scale": self.bonus_scale,
        }

    def save(self, path: str):
        np.savez(
            path,
            W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
            fitted=np.array([self._fitted]),
        )

    def load(self, path: str):
        d = np.load(path)
        self.W1, self.b1 = d["W1"], d["b1"]
        self.W2, self.b2 = d["W2"], d["b2"]
        self._fitted = bool(d["fitted"][0])
