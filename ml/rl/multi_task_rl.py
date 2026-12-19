"""
VEXT Brain - Multi-Task RL (#7)

Shared representation with task-specific output heads.
Different vulnerability classes share a common state encoder
but have specialized policy heads.

Integrates with: operator_policy.py — task-specific action selection.

Usage:
    mtrl = MultiTaskRL(state_dim=205, num_actions=50, num_tasks=9)
    logits = mtrl.forward(state, task_id=3)
    mtrl.update(states, actions, returns, task_ids)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Task IDs map to failure/vuln classes
TASK_NAMES = [
    "sqli", "xss", "ssrf", "lfi", "rce",
    "auth_bypass", "idor", "ssti", "generic",
]


class MultiTaskRL:
    """
    Multi-task RL with shared trunk and per-task heads.

    Architecture:
        state → [shared trunk] → shared_repr (hidden_dim)
                                   ├── task_0 head → logits_0
                                   ├── task_1 head → logits_1
                                   └── ...
                                   └── task_N head → logits_N
    """

    def __init__(
        self,
        state_dim: int = 205,
        num_actions: int = 50,
        hidden_dim: int = 256,
        num_tasks: int = 9,
        lr: float = 3e-4,
        grad_norm_coeff: float = 1.0,
    ):
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        self.num_tasks = num_tasks
        self.lr = lr
        self.grad_norm_coeff = grad_norm_coeff

        # Shared trunk: 2-layer MLP
        s = np.sqrt(2.0 / state_dim)
        self.W1 = np.random.randn(hidden_dim, state_dim).astype(np.float32) * s
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = np.random.randn(hidden_dim, hidden_dim).astype(np.float32) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros(hidden_dim, dtype=np.float32)

        # Per-task output heads
        sh = np.sqrt(2.0 / hidden_dim)
        self.task_heads = {}
        for t in range(num_tasks):
            self.task_heads[t] = {
                "W": np.random.randn(num_actions, hidden_dim).astype(np.float32) * sh,
                "b": np.zeros(num_actions, dtype=np.float32),
            }

        # Per-task performance tracking
        self._task_rewards = {t: [] for t in range(num_tasks)}
        self._task_counts = {t: 0 for t in range(num_tasks)}
        self._total_updates = 0

    def _shared_forward(self, state: np.ndarray) -> np.ndarray:
        """Forward through shared trunk."""
        h = np.maximum(0, self.W1 @ state + self.b1)
        h = np.maximum(0, self.W2 @ h + self.b2)
        return h

    def forward(self, state: np.ndarray, task_id: int = 0) -> np.ndarray:
        """Forward pass for a specific task. Returns logits."""
        h = self._shared_forward(state)
        head = self.task_heads[task_id % self.num_tasks]
        return head["W"] @ h + head["b"]

    def get_action(self, state: np.ndarray, task_id: int = 0) -> Tuple[int, float]:
        """Sample action from task-specific policy."""
        logits = self.forward(state, task_id)
        probs = _softmax(logits)
        action = int(np.random.choice(len(probs), p=probs))
        return action, float(np.log(probs[action] + 1e-10))

    def update(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        returns: np.ndarray,
        task_ids: np.ndarray,
        old_log_probs: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """
        Update shared trunk and task heads using REINFORCE.

        Applies GradNorm-style balancing: tasks with higher loss
        get proportionally larger gradient updates.
        """
        n = len(states)
        if n == 0:
            return {}

        # Compute per-task losses for GradNorm balancing
        task_losses = {}
        for t in range(self.num_tasks):
            mask = task_ids == t
            if mask.sum() == 0:
                continue
            t_states = states[mask]
            t_actions = actions[mask]
            t_returns = returns[mask]

            loss = 0.0
            for i in range(len(t_states)):
                logits = self.forward(t_states[i], t)
                probs = _softmax(logits)
                log_prob = np.log(probs[t_actions[i]] + 1e-10)
                loss -= log_prob * t_returns[i]
            task_losses[t] = loss / len(t_states)

        if not task_losses:
            return {}

        # GradNorm weighting
        mean_loss = np.mean(list(task_losses.values()))
        task_weights = {}
        for t, loss in task_losses.items():
            relative = loss / (mean_loss + 1e-8)
            task_weights[t] = float(np.clip(relative ** self.grad_norm_coeff, 0.1, 10.0))

        # Gradient accumulation
        dW1 = np.zeros_like(self.W1)
        db1 = np.zeros_like(self.b1)
        dW2 = np.zeros_like(self.W2)
        db2 = np.zeros_like(self.b2)

        for i in range(n):
            t = int(task_ids[i])
            w = task_weights.get(t, 1.0)

            # Forward
            h1 = np.maximum(0, self.W1 @ states[i] + self.b1)
            h2 = np.maximum(0, self.W2 @ h1 + self.b2)
            head = self.task_heads[t % self.num_tasks]
            logits = head["W"] @ h2 + head["b"]
            probs = _softmax(logits)

            a = int(actions[i])
            advantage = returns[i]

            # Policy gradient
            d_logits = -probs.copy()
            d_logits[a] += 1.0
            d_logits *= advantage * w / n

            # Update task head
            head["W"] += self.lr * np.outer(d_logits, h2)
            head["b"] += self.lr * d_logits

            # Backprop through shared trunk
            dh2 = head["W"].T @ d_logits
            dh2 *= (h2 > 0).astype(np.float32)
            dW2 += np.outer(dh2, h1)
            db2 += dh2

            dh1 = self.W2.T @ dh2
            dh1 *= (h1 > 0).astype(np.float32)
            dW1 += np.outer(dh1, states[i])
            db1 += dh1

            # Track per-task rewards
            self._task_counts[t] += 1

        # Apply shared trunk gradients
        self.W1 += self.lr * dW1
        self.b1 += self.lr * db1
        self.W2 += self.lr * dW2
        self.b2 += self.lr * db2

        self._total_updates += 1

        metrics = {
            "total_updates": self._total_updates,
            "n_samples": n,
            "active_tasks": len(task_losses),
        }
        for t, loss in task_losses.items():
            name = TASK_NAMES[t] if t < len(TASK_NAMES) else f"task_{t}"
            metrics[f"loss_{name}"] = float(loss)

        if self._total_updates % 50 == 0:
            logger.info(f"MultiTask update #{self._total_updates}: {len(task_losses)} active tasks")
        return metrics

    def get_task_id(self, vuln_class: str) -> int:
        """Map vulnerability class name to task ID."""
        vuln_lower = vuln_class.lower()
        for i, name in enumerate(TASK_NAMES):
            if name in vuln_lower or vuln_lower in name:
                return i
        return len(TASK_NAMES) - 1  # generic

    def get_stats(self) -> Dict[str, float]:
        stats = {
            "total_updates": self._total_updates,
            "shared_trunk_norm": float(np.linalg.norm(self.W2)),
        }
        for t in range(self.num_tasks):
            name = TASK_NAMES[t] if t < len(TASK_NAMES) else f"task_{t}"
            stats[f"head_norm_{name}"] = float(np.linalg.norm(self.task_heads[t]["W"]))
            stats[f"count_{name}"] = self._task_counts[t]
        return stats

    def save(self, path: str):
        data = {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}
        for t in range(self.num_tasks):
            data[f"head_{t}_W"] = self.task_heads[t]["W"]
            data[f"head_{t}_b"] = self.task_heads[t]["b"]
        np.savez(path, **data)

    def load(self, path: str):
        d = np.load(path)
        self.W1, self.b1 = d["W1"], d["b1"]
        self.W2, self.b2 = d["W2"], d["b2"]
        for t in range(self.num_tasks):
            self.task_heads[t] = {"W": d[f"head_{t}_W"], "b": d[f"head_{t}_b"]}


def _softmax(x: np.ndarray) -> np.ndarray:
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()
