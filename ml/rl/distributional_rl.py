"""
VEXT Brain - Distributional RL / C51 (#11)

Instead of learning E[Q(s,a)], learns the full distribution
of returns. Better risk-awareness for pentesting decisions.

Integrates with: operator_policy.py — risk-aware action selection.

Usage:
    c51 = C51Network(state_dim=205, num_actions=50)
    action = c51.select_action(state)
    c51.update(state, action, reward, next_state, done)
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_N_ATOMS = 51
DEFAULT_V_MIN = -10.0
DEFAULT_V_MAX = 10.0


class C51Network:
    """
    Categorical DQN (C51).

    Models Q(s,a) as a discrete distribution over N atoms:
    Q(s,a) = Σ z_i * p_i(s,a)
    where z_i are fixed support points and p_i are learned probs.
    """

    def __init__(
        self,
        state_dim: int = 205,
        num_actions: int = 50,
        hidden_dim: int = 256,
        n_atoms: int = DEFAULT_N_ATOMS,
        v_min: float = DEFAULT_V_MIN,
        v_max: float = DEFAULT_V_MAX,
        gamma: float = 0.99,
        lr: float = 1e-3,
        buffer_size: int = 50000,
        batch_size: int = 64,
    ):
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.n_atoms = n_atoms
        self.v_min = v_min
        self.v_max = v_max
        self.gamma = gamma
        self.lr = lr
        self.batch_size = batch_size

        # Support: evenly spaced atoms from v_min to v_max
        self.support = np.linspace(v_min, v_max, n_atoms, dtype=np.float32)
        self.delta_z = (v_max - v_min) / (n_atoms - 1)

        # Network: state → (num_actions * n_atoms) logits
        output_dim = num_actions * n_atoms
        s = np.sqrt(2.0 / state_dim)
        self.W1 = np.random.randn(hidden_dim, state_dim).astype(np.float32) * s
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        sh = np.sqrt(2.0 / hidden_dim)
        self.W2 = np.random.randn(output_dim, hidden_dim).astype(np.float32) * sh
        self.b2 = np.zeros(output_dim, dtype=np.float32)

        # Target network
        self.W1_t = self.W1.copy()
        self.b1_t = self.b1.copy()
        self.W2_t = self.W2.copy()
        self.b2_t = self.b2.copy()

        # Replay buffer
        self._buf = {"s": [], "a": [], "r": [], "ns": [], "d": []}
        self._buf_cap = buffer_size
        self._buf_pos = 0
        self._total_updates = 0

    def _forward(self, state: np.ndarray, target: bool = False) -> np.ndarray:
        """Returns (num_actions, n_atoms) probability distributions."""
        W1 = self.W1_t if target else self.W1
        b1 = self.b1_t if target else self.b1
        W2 = self.W2_t if target else self.W2
        b2 = self.b2_t if target else self.b2

        h = np.maximum(0, W1 @ state + b1)
        logits = (W2 @ h + b2).reshape(self.num_actions, self.n_atoms)

        # Softmax per action
        probs = np.zeros_like(logits)
        for a in range(self.num_actions):
            e = np.exp(logits[a] - logits[a].max())
            probs[a] = e / e.sum()

        return probs

    def _q_values(self, state: np.ndarray) -> np.ndarray:
        """Expected Q-values: Σ z_i * p_i per action."""
        probs = self._forward(state)
        return probs @ self.support  # (num_actions,)

    def select_action(self, state: np.ndarray, epsilon: float = 0.05) -> int:
        """Epsilon-greedy from expected Q-values."""
        if np.random.random() < epsilon:
            return np.random.randint(self.num_actions)
        return int(np.argmax(self._q_values(state)))

    def get_value_distribution(self, state: np.ndarray, action: int) -> Tuple[np.ndarray, np.ndarray]:
        """Get (support, probabilities) for Q(s, a)."""
        probs = self._forward(state)
        return self.support.copy(), probs[action].copy()

    def get_risk_metrics(self, state: np.ndarray, action: int) -> Dict[str, float]:
        """Compute risk metrics from Q distribution."""
        _, probs = self.get_value_distribution(state, action)
        expected = float(probs @ self.support)
        var = float(probs @ (self.support ** 2)) - expected ** 2
        # CVaR at 10%: expected value of bottom 10%
        cum_prob = np.cumsum(probs)
        cvar_idx = np.searchsorted(cum_prob, 0.1)
        cvar = float(self.support[:max(cvar_idx, 1)] @ probs[:max(cvar_idx, 1)] / max(cum_prob[max(cvar_idx-1, 0)], 1e-8))

        return {
            "expected": expected,
            "variance": max(var, 0),
            "std": float(np.sqrt(max(var, 0))),
            "cvar_10": cvar,
        }

    def store(self, state, action, reward, next_state, done):
        buf = self._buf
        if len(buf["s"]) < self._buf_cap:
            buf["s"].append(state.copy())
            buf["a"].append(action)
            buf["r"].append(reward)
            buf["ns"].append(next_state.copy())
            buf["d"].append(done)
        else:
            idx = self._buf_pos % self._buf_cap
            buf["s"][idx] = state.copy()
            buf["a"][idx] = action
            buf["r"][idx] = reward
            buf["ns"][idx] = next_state.copy()
            buf["d"][idx] = done
        self._buf_pos += 1

    def update(self) -> Dict[str, float]:
        """C51 distributional Bellman update."""
        n = len(self._buf["s"])
        if n < self.batch_size:
            return {}

        idx = np.random.randint(0, n, size=self.batch_size)
        total_loss = 0.0

        for i in idx:
            s = self._buf["s"][i]
            a = self._buf["a"][i]
            r = self._buf["r"][i]
            ns = self._buf["ns"][i]
            d = float(self._buf["d"][i])

            # Current distribution
            curr_probs = self._forward(s)
            curr_p = curr_probs[a]  # (n_atoms,)

            # Target distribution
            target_probs = self._forward(ns, target=True)
            # Greedy action from target Q-values
            target_q = target_probs @ self.support
            best_a = int(np.argmax(target_q))
            target_p = target_probs[best_a]

            # Project target distribution onto support
            m = np.zeros(self.n_atoms, dtype=np.float32)
            for j in range(self.n_atoms):
                tz = np.clip(r + self.gamma * (1 - d) * self.support[j], self.v_min, self.v_max)
                b = (tz - self.v_min) / self.delta_z
                lo = int(np.floor(b))
                hi = int(np.ceil(b))
                lo = min(lo, self.n_atoms - 1)
                hi = min(hi, self.n_atoms - 1)

                if lo == hi:
                    m[lo] += target_p[j]
                else:
                    m[lo] += target_p[j] * (hi - b)
                    m[hi] += target_p[j] * (b - lo)

            # Cross-entropy loss gradient: d/d_logits = curr_p - m
            h = np.maximum(0, self.W1 @ s + self.b1)
            d_logits_flat = np.zeros(self.num_actions * self.n_atoms, dtype=np.float32)
            start = a * self.n_atoms
            d_logits_flat[start:start + self.n_atoms] = (curr_p - m) / self.batch_size

            total_loss -= np.sum(m * np.log(curr_p + 1e-10))

            # Backprop
            self.W2 -= self.lr * np.outer(d_logits_flat, h)
            self.b2 -= self.lr * d_logits_flat
            dh = self.W2.T @ d_logits_flat
            dh *= (h > 0).astype(np.float32)
            self.W1 -= self.lr * np.outer(dh, s)
            self.b1 -= self.lr * dh

        self._total_updates += 1

        # Soft update target
        if self._total_updates % 100 == 0:
            self.W1_t = self.W1.copy()
            self.b1_t = self.b1.copy()
            self.W2_t = self.W2.copy()
            self.b2_t = self.b2.copy()

        return {"loss": total_loss / self.batch_size, "updates": self._total_updates}

    def get_stats(self) -> Dict[str, float]:
        return {"total_updates": self._total_updates, "buffer_size": len(self._buf["s"])}

    def save(self, path: str):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    def load(self, path: str):
        d = np.load(path)
        self.W1, self.b1 = d["W1"], d["b1"]
        self.W2, self.b2 = d["W2"], d["b2"]
        self.W1_t, self.b1_t = self.W1.copy(), self.b1.copy()
        self.W2_t, self.b2_t = self.W2.copy(), self.b2.copy()
