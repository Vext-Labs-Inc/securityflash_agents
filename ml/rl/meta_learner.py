"""
VEXT Brain - Meta-RL / MAML (#15b)

Model-Agnostic Meta-Learning for fast adaptation to new
target types. Learns initialization that can be fine-tuned
in a few gradient steps.

Integrates with: online_trainer.py — meta-learning loop.

Usage:
    ml = MetaLearner(state_dim=205, action_dim=50)
    adapted = ml.adapt(support_set, n_steps=5)
    action = ml.predict(state, adapted_params)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class MetaLearner:
    """
    MAML-style meta-learner for few-shot adaptation.

    Learns parameter initialization that enables rapid
    adaptation to new target types with few examples.
    """

    def __init__(
        self,
        state_dim: int = 205,
        action_dim: int = 50,
        hidden_dim: int = 64,
        inner_lr: float = 0.01,
        meta_lr: float = 0.001,
        n_inner_steps: int = 5,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.inner_lr = inner_lr
        self.meta_lr = meta_lr
        self.n_inner_steps = n_inner_steps

        s1 = np.sqrt(2.0 / state_dim)
        s2 = np.sqrt(2.0 / hidden_dim)

        # Meta-parameters (shared initialization)
        self.W1 = np.random.randn(hidden_dim, state_dim).astype(np.float32) * s1
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = np.random.randn(action_dim, hidden_dim).astype(np.float32) * s2
        self.b2 = np.zeros(action_dim, dtype=np.float32)

        self._n_meta_updates = 0
        self._n_adaptations = 0

    def _forward(self, state: np.ndarray, W1, b1, W2, b2) -> np.ndarray:
        """Forward pass with given parameters."""
        if len(state) < self.state_dim:
            state = np.pad(state, (0, self.state_dim - len(state)))
        elif len(state) > self.state_dim:
            state = state[:self.state_dim]

        h = np.maximum(0, W1 @ state + b1)  # ReLU
        logits = W2 @ h + b2
        exp = np.exp(logits - logits.max())
        return exp / exp.sum()

    def predict(self, state: np.ndarray, params: Optional[Dict] = None) -> np.ndarray:
        """Predict action probabilities."""
        if params:
            return self._forward(state, params["W1"], params["b1"], params["W2"], params["b2"])
        return self._forward(state, self.W1, self.b1, self.W2, self.b2)

    def adapt(
        self,
        support_states: np.ndarray,
        support_actions: np.ndarray,
        support_rewards: np.ndarray,
        n_steps: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Inner-loop adaptation on support set.

        Returns adapted parameters (does not modify meta-params).
        """
        self._n_adaptations += 1
        n_steps = n_steps or self.n_inner_steps

        # Clone meta-parameters
        W1 = self.W1.copy()
        b1 = self.b1.copy()
        W2 = self.W2.copy()
        b2 = self.b2.copy()

        for step in range(n_steps):
            # Compute loss and gradients on support set
            grad_W1 = np.zeros_like(W1)
            grad_b1 = np.zeros_like(b1)
            grad_W2 = np.zeros_like(W2)
            grad_b2 = np.zeros_like(b2)

            for i in range(len(support_states)):
                state = support_states[i]
                if len(state) < self.state_dim:
                    state = np.pad(state, (0, self.state_dim - len(state)))
                elif len(state) > self.state_dim:
                    state = state[:self.state_dim]

                # Forward
                h = np.maximum(0, W1 @ state + b1)
                logits = W2 @ h + b2
                exp = np.exp(logits - logits.max())
                probs = exp / exp.sum()

                # Policy gradient
                action = int(support_actions[i]) if support_actions[i] < self.action_dim else 0
                advantage = support_rewards[i]

                grad_logits = probs.copy()
                grad_logits[action] -= 1.0
                grad_logits *= -advantage

                # Backprop
                grad_W2 += np.outer(grad_logits, h)
                grad_b2 += grad_logits

                grad_h = W2.T @ grad_logits
                grad_h *= (h > 0).astype(np.float32)  # ReLU grad
                grad_W1 += np.outer(grad_h, state)
                grad_b1 += grad_h

            n = max(len(support_states), 1)
            W1 -= self.inner_lr * grad_W1 / n
            b1 -= self.inner_lr * grad_b1 / n
            W2 -= self.inner_lr * grad_W2 / n
            b2 -= self.inner_lr * grad_b2 / n

        return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}

    def meta_update(
        self,
        tasks: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    ):
        """
        Outer-loop meta-update across tasks.

        Each task: (support_states, support_actions, support_rewards,
                    query_states, query_actions, query_rewards)
        """
        meta_grad_W1 = np.zeros_like(self.W1)
        meta_grad_b1 = np.zeros_like(self.b1)
        meta_grad_W2 = np.zeros_like(self.W2)
        meta_grad_b2 = np.zeros_like(self.b2)

        for task in tasks:
            s_states, s_actions, s_rewards, q_states, q_actions, q_rewards = task

            # Inner loop: adapt on support set
            adapted = self.adapt(s_states, s_actions, s_rewards)

            # Evaluate on query set with adapted params
            for i in range(len(q_states)):
                state = q_states[i]
                if len(state) < self.state_dim:
                    state = np.pad(state, (0, self.state_dim - len(state)))
                elif len(state) > self.state_dim:
                    state = state[:self.state_dim]

                probs = self._forward(state, adapted["W1"], adapted["b1"], adapted["W2"], adapted["b2"])
                action = int(q_actions[i]) if q_actions[i] < self.action_dim else 0
                advantage = q_rewards[i]

                grad_logits = probs.copy()
                grad_logits[action] -= 1.0
                grad_logits *= -advantage

                h = np.maximum(0, adapted["W1"] @ state + adapted["b1"])
                meta_grad_W2 += np.outer(grad_logits, h)
                meta_grad_b2 += grad_logits

        n_tasks = max(len(tasks), 1)
        self.W1 -= self.meta_lr * meta_grad_W1 / n_tasks
        self.b1 -= self.meta_lr * meta_grad_b1 / n_tasks
        self.W2 -= self.meta_lr * meta_grad_W2 / n_tasks
        self.b2 -= self.meta_lr * meta_grad_b2 / n_tasks

        self._n_meta_updates += 1

    def get_stats(self) -> Dict[str, float]:
        return {
            "n_meta_updates": self._n_meta_updates,
            "n_adaptations": self._n_adaptations,
            "param_norm": float(np.linalg.norm(self.W1) + np.linalg.norm(self.W2)),
        }

    def save(self, path: str):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    def load(self, path: str):
        d = np.load(path)
        self.W1, self.b1 = d["W1"], d["b1"]
        self.W2, self.b2 = d["W2"], d["b2"]
