"""
VEXT Brain - Working Memory / LSTM (#63)

Short-term working memory that maintains a recurrent
state across steps within a single episode. Captures
sequential patterns in tool execution.

Integrates with: operator_policy.py — recurrent state.

Usage:
    wm = WorkingMemory(input_dim=205, hidden_dim=128)
    output, hidden = wm.step(observation)
    wm.reset()  # start of new episode
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class WorkingMemory:
    """
    LSTM-based working memory for sequential decision making.

    Maintains hidden state across steps within an episode.
    Provides recurrent context to the policy network.
    """

    def __init__(
        self,
        input_dim: int = 205,
        hidden_dim: int = 128,
        output_dim: int = 128,
    ):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        combined = input_dim + hidden_dim
        s = np.sqrt(2.0 / combined)

        # LSTM gates: input, forget, cell, output
        # Combined weight matrix for efficiency
        self.W_i = np.random.randn(hidden_dim, combined).astype(np.float32) * s
        self.b_i = np.zeros(hidden_dim, dtype=np.float32)

        self.W_f = np.random.randn(hidden_dim, combined).astype(np.float32) * s
        self.b_f = np.ones(hidden_dim, dtype=np.float32)  # bias toward remembering

        self.W_c = np.random.randn(hidden_dim, combined).astype(np.float32) * s
        self.b_c = np.zeros(hidden_dim, dtype=np.float32)

        self.W_o = np.random.randn(hidden_dim, combined).astype(np.float32) * s
        self.b_o = np.zeros(hidden_dim, dtype=np.float32)

        # Output projection
        sh = np.sqrt(2.0 / hidden_dim)
        self.W_out = np.random.randn(output_dim, hidden_dim).astype(np.float32) * sh
        self.b_out = np.zeros(output_dim, dtype=np.float32)

        # State
        self._h = np.zeros(hidden_dim, dtype=np.float32)
        self._c = np.zeros(hidden_dim, dtype=np.float32)
        self._step_count = 0

    def reset(self):
        """Reset working memory for new episode."""
        self._h = np.zeros(self.hidden_dim, dtype=np.float32)
        self._c = np.zeros(self.hidden_dim, dtype=np.float32)
        self._step_count = 0

    def step(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Process one step of input.

        Args:
            x: (input_dim,) observation.

        Returns:
            (output, hidden_state) tuple.
        """
        # Truncate or pad input
        if len(x) < self.input_dim:
            x = np.pad(x, (0, self.input_dim - len(x)))
        elif len(x) > self.input_dim:
            x = x[:self.input_dim]

        # Concatenate input and hidden state
        combined = np.concatenate([x, self._h])

        # LSTM gates
        i_gate = _sigmoid_vec(self.W_i @ combined + self.b_i)
        f_gate = _sigmoid_vec(self.W_f @ combined + self.b_f)
        c_candidate = np.tanh(self.W_c @ combined + self.b_c)
        o_gate = _sigmoid_vec(self.W_o @ combined + self.b_o)

        # Update cell and hidden
        self._c = f_gate * self._c + i_gate * c_candidate
        self._h = o_gate * np.tanh(self._c)

        # Output projection
        output = self.W_out @ self._h + self.b_out

        self._step_count += 1
        return output, self._h.copy()

    def get_hidden(self) -> np.ndarray:
        """Get current hidden state."""
        return self._h.copy()

    def get_cell(self) -> np.ndarray:
        """Get current cell state."""
        return self._c.copy()

    def get_context(self) -> np.ndarray:
        """Get full context (hidden + cell concatenated)."""
        return np.concatenate([self._h, self._c])

    def process_sequence(self, sequence: np.ndarray) -> np.ndarray:
        """Process a full sequence. Returns all outputs."""
        outputs = []
        for t in range(len(sequence)):
            out, _ = self.step(sequence[t])
            outputs.append(out)
        return np.array(outputs)

    def get_gate_activations(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """Get gate activations for debugging."""
        if len(x) < self.input_dim:
            x = np.pad(x, (0, self.input_dim - len(x)))
        combined = np.concatenate([x, self._h])
        return {
            "input_gate": _sigmoid_vec(self.W_i @ combined + self.b_i),
            "forget_gate": _sigmoid_vec(self.W_f @ combined + self.b_f),
            "output_gate": _sigmoid_vec(self.W_o @ combined + self.b_o),
        }

    def get_stats(self) -> Dict[str, float]:
        return {
            "step_count": self._step_count,
            "hidden_norm": float(np.linalg.norm(self._h)),
            "cell_norm": float(np.linalg.norm(self._c)),
            "hidden_mean": float(self._h.mean()),
        }

    def save(self, path: str):
        np.savez(
            path,
            W_i=self.W_i, b_i=self.b_i,
            W_f=self.W_f, b_f=self.b_f,
            W_c=self.W_c, b_c=self.b_c,
            W_o=self.W_o, b_o=self.b_o,
            W_out=self.W_out, b_out=self.b_out,
        )

    def load(self, path: str):
        d = np.load(path)
        self.W_i, self.b_i = d["W_i"], d["b_i"]
        self.W_f, self.b_f = d["W_f"], d["b_f"]
        self.W_c, self.b_c = d["W_c"], d["b_c"]
        self.W_o, self.b_o = d["W_o"], d["b_o"]
        self.W_out, self.b_out = d["W_out"], d["b_out"]


def _sigmoid_vec(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))
