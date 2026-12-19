"""
VEXT Brain - Hierarchical Options Framework (#6)

Options = temporally extended actions. Each option is a
sub-policy that runs for multiple steps until termination.

E.g., "SQL injection probing" option runs sqlmap, analyzes
results, and retries — all as one high-level action.

Integrates with: strategist_policy.py — option-level decisions.

Usage:
    of = OptionsFramework(state_dim=205, n_options=10, n_actions=50)
    option = of.select_option(state)
    action = of.get_action(state, option)
    of.update(state, option, action, reward, next_state, done, terminated)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

OPTION_NAMES = [
    "sqli_probe", "xss_probe", "ssrf_probe", "lfi_probe",
    "auth_bypass", "recon_deep", "fuzz_params", "waf_bypass",
    "endpoint_enum", "exploit_chain",
]


class OptionsFramework:
    """
    Option-Critic architecture.

    Components:
    - Inter-option policy π_Ω(o|s): which option to start
    - Intra-option policy π_o(a|s): actions within option o
    - Termination function β_o(s): should option o terminate?
    """

    def __init__(
        self,
        state_dim: int = 205,
        n_options: int = 10,
        n_actions: int = 50,
        hidden_dim: int = 128,
        gamma: float = 0.99,
        lr: float = 1e-3,
        termination_reg: float = 0.01,
    ):
        self.state_dim = state_dim
        self.n_options = n_options
        self.n_actions = n_actions
        self.gamma = gamma
        self.lr = lr
        self.termination_reg = termination_reg

        s = np.sqrt(2.0 / state_dim)
        sh = np.sqrt(2.0 / hidden_dim)

        # Inter-option policy: state → option logits
        self.W_omega = np.random.randn(n_options, state_dim).astype(np.float32) * s
        self.b_omega = np.zeros(n_options, dtype=np.float32)

        # Per-option intra policies: state → action logits
        self.option_policies = []
        for _ in range(n_options):
            self.option_policies.append({
                "W1": np.random.randn(hidden_dim, state_dim).astype(np.float32) * s,
                "b1": np.zeros(hidden_dim, dtype=np.float32),
                "W2": np.random.randn(n_actions, hidden_dim).astype(np.float32) * sh,
                "b2": np.zeros(n_actions, dtype=np.float32),
            })

        # Termination functions: state → P(terminate)
        self.W_beta = np.random.randn(n_options, state_dim).astype(np.float32) * s * 0.1
        self.b_beta = np.ones(n_options, dtype=np.float32) * -1.0  # bias toward not terminating

        # Option-value function Q_Ω(s, o)
        self.W_q = np.random.randn(n_options, state_dim).astype(np.float32) * s
        self.b_q = np.zeros(n_options, dtype=np.float32)

        self._current_option: Optional[int] = None
        self._option_steps = 0
        self._total_updates = 0

    def _inter_option_probs(self, state: np.ndarray) -> np.ndarray:
        """Inter-option policy: softmax over option values."""
        logits = self.W_omega @ state + self.b_omega
        return _softmax(logits)

    def _intra_option_probs(self, state: np.ndarray, option: int) -> np.ndarray:
        """Intra-option policy: action distribution for option o."""
        p = self.option_policies[option]
        h = np.maximum(0, p["W1"] @ state + p["b1"])
        logits = p["W2"] @ h + p["b2"]
        return _softmax(logits)

    def _termination_prob(self, state: np.ndarray, option: int) -> float:
        """Probability that option should terminate."""
        raw = self.W_beta[option] @ state + self.b_beta[option]
        return float(1.0 / (1.0 + np.exp(-raw)))  # sigmoid

    def _option_values(self, state: np.ndarray) -> np.ndarray:
        """Q_Ω(s, o) for all options."""
        return self.W_q @ state + self.b_q

    def select_option(self, state: np.ndarray) -> int:
        """Select option using inter-option policy."""
        if self._current_option is not None:
            # Check termination
            beta = self._termination_prob(state, self._current_option)
            if np.random.random() > beta:
                return self._current_option  # continue current option

        # Select new option
        probs = self._inter_option_probs(state)
        option = int(np.random.choice(self.n_options, p=probs))
        self._current_option = option
        self._option_steps = 0
        return option

    def get_action(self, state: np.ndarray, option: Optional[int] = None) -> int:
        """Get action from intra-option policy."""
        if option is None:
            option = self._current_option or 0
        probs = self._intra_option_probs(state, option)
        self._option_steps += 1
        return int(np.random.choice(self.n_actions, p=probs))

    def should_terminate(self, state: np.ndarray, option: Optional[int] = None) -> bool:
        """Check if current option should terminate."""
        o = option if option is not None else (self._current_option or 0)
        beta = self._termination_prob(state, o)
        return np.random.random() < beta

    def update(
        self,
        state: np.ndarray,
        option: int,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        terminated: bool,
    ) -> Dict[str, float]:
        """Update all components using option-critic gradients."""
        self._total_updates += 1

        # Option values
        q_values = self._option_values(state)
        q_next = self._option_values(next_state)

        # Target value
        if done:
            target = reward
        elif terminated:
            # New option selected at next state
            v_next = float(np.max(q_next))  # greedy over options
            target = reward + self.gamma * v_next
        else:
            target = reward + self.gamma * q_next[option]

        # Update Q_Ω
        td_error = target - q_values[option]
        self.W_q[option] += self.lr * td_error * state
        self.b_q[option] += self.lr * td_error

        # Update intra-option policy (policy gradient)
        p = self.option_policies[option]
        h = np.maximum(0, p["W1"] @ state + p["b1"])
        logits = p["W2"] @ h + p["b2"]
        probs = _softmax(logits)

        advantage = td_error  # use TD error as advantage
        d_logits = -probs.copy()
        d_logits[action] += 1.0
        d_logits *= advantage

        p["W2"] += self.lr * np.outer(d_logits, h)
        p["b2"] += self.lr * d_logits

        # Update termination function
        beta = self._termination_prob(state, option)
        # Advantage of terminating: V_Ω(s) - Q_Ω(s, o)
        v_omega = float(np.dot(self._inter_option_probs(next_state), q_next))
        term_advantage = q_next[option] - v_omega + self.termination_reg

        # Gradient of sigmoid
        d_beta = beta * (1 - beta) * (-term_advantage)
        self.W_beta[option] += self.lr * d_beta * state
        self.b_beta[option] += self.lr * d_beta

        # Update inter-option policy
        d_omega = -self._inter_option_probs(state)
        d_omega[option] += 1.0
        d_omega *= td_error
        self.W_omega += self.lr * np.outer(d_omega, state)
        self.b_omega += self.lr * d_omega

        return {
            "td_error": float(td_error),
            "option": option,
            "beta": beta,
            "option_steps": self._option_steps,
        }

    def get_option_name(self, option: int) -> str:
        if option < len(OPTION_NAMES):
            return OPTION_NAMES[option]
        return f"option_{option}"

    def get_stats(self) -> Dict[str, float]:
        stats = {
            "total_updates": self._total_updates,
            "current_option": self._current_option or -1,
            "option_steps": self._option_steps,
        }
        for o in range(self.n_options):
            name = self.get_option_name(o)
            stats[f"q_{name}"] = float(self.b_q[o])
        return stats

    def save(self, path: str):
        data = {
            "W_omega": self.W_omega, "b_omega": self.b_omega,
            "W_beta": self.W_beta, "b_beta": self.b_beta,
            "W_q": self.W_q, "b_q": self.b_q,
        }
        for o in range(self.n_options):
            for k, v in self.option_policies[o].items():
                data[f"opt_{o}_{k}"] = v
        np.savez(path, **data)

    def load(self, path: str):
        d = np.load(path)
        self.W_omega, self.b_omega = d["W_omega"], d["b_omega"]
        self.W_beta, self.b_beta = d["W_beta"], d["b_beta"]
        self.W_q, self.b_q = d["W_q"], d["b_q"]
        for o in range(self.n_options):
            for k in self.option_policies[o]:
                self.option_policies[o][k] = d[f"opt_{o}_{k}"]


def _softmax(x: np.ndarray) -> np.ndarray:
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()
