"""
VEXT Brain - DQN Variants (#1)

Deep Q-Network variants: DQN, Double DQN, Dueling DQN.
Discrete action selection for the operator policy.

Integrates with: operator_policy.py — alternative action selection.

Usage:
    dqn = DuelingDQN(state_dim=205, num_actions=50)
    action = dqn.select_action(state, epsilon=0.1)
    dqn.store(state, action, reward, next_state, done)
    metrics = dqn.update()
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_GAMMA = 0.99
DEFAULT_LR = 1e-3
DEFAULT_BUFFER_SIZE = 50000
DEFAULT_TARGET_UPDATE = 100


class DuelingDQN:
    """
    Dueling Double DQN.

    Architecture:
        state → shared → value stream  → V(s)
                       → advantage stream → A(s, a)
        Q(s, a) = V(s) + A(s, a) - mean(A)

    Uses double Q-learning: select action with online net,
    evaluate with target net.
    """

    def __init__(
        self,
        state_dim: int = 205,
        num_actions: int = 50,
        hidden_dim: int = 256,
        gamma: float = DEFAULT_GAMMA,
        lr: float = DEFAULT_LR,
        buffer_size: int = DEFAULT_BUFFER_SIZE,
        batch_size: int = 64,
        target_update_freq: int = DEFAULT_TARGET_UPDATE,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: int = 10000,
    ):
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        self.gamma = gamma
        self.lr = lr
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # Shared layers
        s = np.sqrt(2.0 / state_dim)
        self.W1 = np.random.randn(hidden_dim, state_dim).astype(np.float32) * s
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)

        sh = np.sqrt(2.0 / hidden_dim)
        # Value stream
        self.W_v1 = np.random.randn(hidden_dim // 2, hidden_dim).astype(np.float32) * sh
        self.b_v1 = np.zeros(hidden_dim // 2, dtype=np.float32)
        self.W_v2 = np.random.randn(1, hidden_dim // 2).astype(np.float32) * np.sqrt(2.0 / (hidden_dim // 2))
        self.b_v2 = np.zeros(1, dtype=np.float32)

        # Advantage stream
        self.W_a1 = np.random.randn(hidden_dim // 2, hidden_dim).astype(np.float32) * sh
        self.b_a1 = np.zeros(hidden_dim // 2, dtype=np.float32)
        self.W_a2 = np.random.randn(num_actions, hidden_dim // 2).astype(np.float32) * np.sqrt(2.0 / (hidden_dim // 2))
        self.b_a2 = np.zeros(num_actions, dtype=np.float32)

        # Target network (copy)
        self._target = self._copy_params()

        # Replay buffer
        self._buffer_states: List[np.ndarray] = []
        self._buffer_actions: List[int] = []
        self._buffer_rewards: List[float] = []
        self._buffer_next: List[np.ndarray] = []
        self._buffer_dones: List[bool] = []
        self._buffer_size = buffer_size
        self._buffer_pos = 0

        self._total_steps = 0
        self._total_updates = 0

    def _get_params(self) -> Dict[str, np.ndarray]:
        return {
            "W1": self.W1, "b1": self.b1,
            "W_v1": self.W_v1, "b_v1": self.b_v1,
            "W_v2": self.W_v2, "b_v2": self.b_v2,
            "W_a1": self.W_a1, "b_a1": self.b_a1,
            "W_a2": self.W_a2, "b_a2": self.b_a2,
        }

    def _copy_params(self) -> Dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self._get_params().items()}

    def _forward(self, state: np.ndarray, params: Optional[Dict] = None) -> np.ndarray:
        """Dueling forward pass. Returns Q(s, a) for all actions."""
        p = params or self._get_params()
        h = np.maximum(0, p["W1"] @ state + p["b1"])

        # Value stream
        hv = np.maximum(0, p["W_v1"] @ h + p["b_v1"])
        value = (p["W_v2"] @ hv + p["b_v2"])[0]

        # Advantage stream
        ha = np.maximum(0, p["W_a1"] @ h + p["b_a1"])
        advantage = p["W_a2"] @ ha + p["b_a2"]

        # Dueling combination: Q = V + A - mean(A)
        return value + advantage - advantage.mean()

    def select_action(self, state: np.ndarray, epsilon: Optional[float] = None) -> int:
        """Epsilon-greedy action selection."""
        if epsilon is None:
            # Decay schedule
            epsilon = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
                np.exp(-self._total_steps / self.epsilon_decay)

        self._total_steps += 1

        if np.random.random() < epsilon:
            return np.random.randint(self.num_actions)

        q_values = self._forward(state)
        return int(np.argmax(q_values))

    def store(self, state, action, reward, next_state, done):
        """Store transition in replay buffer."""
        if len(self._buffer_states) < self._buffer_size:
            self._buffer_states.append(state.copy())
            self._buffer_actions.append(action)
            self._buffer_rewards.append(reward)
            self._buffer_next.append(next_state.copy())
            self._buffer_dones.append(done)
        else:
            idx = self._buffer_pos % self._buffer_size
            self._buffer_states[idx] = state.copy()
            self._buffer_actions[idx] = action
            self._buffer_rewards[idx] = reward
            self._buffer_next[idx] = next_state.copy()
            self._buffer_dones[idx] = done
        self._buffer_pos += 1

    def update(self) -> Dict[str, float]:
        """Run one update step using experience replay."""
        n = len(self._buffer_states)
        if n < self.batch_size:
            return {}

        # Sample batch
        idx = np.random.randint(0, n, size=self.batch_size)
        states = np.array([self._buffer_states[i] for i in idx], dtype=np.float32)
        actions = np.array([self._buffer_actions[i] for i in idx], dtype=np.int64)
        rewards = np.array([self._buffer_rewards[i] for i in idx], dtype=np.float32)
        next_states = np.array([self._buffer_next[i] for i in idx], dtype=np.float32)
        dones = np.array([self._buffer_dones[i] for i in idx], dtype=np.float32)

        total_loss = 0.0

        for i in range(self.batch_size):
            # Double DQN: select action with online, evaluate with target
            q_online_next = self._forward(next_states[i])
            best_action = int(np.argmax(q_online_next))

            q_target_next = self._forward(next_states[i], self._target)
            target = rewards[i] + self.gamma * (1 - dones[i]) * q_target_next[best_action]

            q_current = self._forward(states[i])
            td_error = target - q_current[actions[i]]
            total_loss += td_error ** 2

            # Gradient update (simplified: only on advantage stream for the taken action)
            h = np.maximum(0, self.W1 @ states[i] + self.b1)
            ha = np.maximum(0, self.W_a1 @ h + self.b_a1)

            # d_loss/d_q = -2 * td_error
            d_q = -2.0 * td_error / self.batch_size

            # Advantage head gradient
            d_a = np.zeros(self.num_actions, dtype=np.float32)
            d_a[actions[i]] = d_q * (1.0 - 1.0 / self.num_actions)

            self.W_a2 -= self.lr * np.outer(d_a, ha)
            self.b_a2 -= self.lr * d_a

            # Value head gradient
            self.W_v2 -= self.lr * d_q * np.maximum(0, self.W_v1 @ h + self.b_v1).reshape(1, -1) / self.num_actions

        self._total_updates += 1

        # Update target network
        if self._total_updates % self.target_update_freq == 0:
            self._target = self._copy_params()

        avg_loss = total_loss / self.batch_size
        if self._total_updates % 100 == 0:
            logger.info(f"DQN update #{self._total_updates}: loss={avg_loss:.4f}")

        return {
            "loss": avg_loss,
            "total_updates": self._total_updates,
            "buffer_size": n,
            "epsilon": self.epsilon_end + (self.epsilon_start - self.epsilon_end) * np.exp(-self._total_steps / self.epsilon_decay),
        }

    def get_stats(self) -> Dict[str, float]:
        return {
            "total_steps": self._total_steps,
            "total_updates": self._total_updates,
            "buffer_size": len(self._buffer_states),
        }

    def save(self, path: str):
        np.savez(path, **self._get_params())

    def load(self, path: str):
        d = np.load(path)
        for k in ["W1", "b1", "W_v1", "b_v1", "W_v2", "b_v2", "W_a1", "b_a1", "W_a2", "b_a2"]:
            setattr(self, k, d[k])
        self._target = self._copy_params()
