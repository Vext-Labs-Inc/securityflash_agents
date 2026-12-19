"""
VEXT Brain - Memory-Augmented Networks (#64)

Neural Turing Machine-style external memory for the operator
policy. Read/write heads attend to a memory matrix.

Depends on: #63 (working_memory.py) for recurrent state.
Integrates with: operator_policy.py — external memory.

Usage:
    man = MemoryAugmented(input_dim=205, memory_slots=64, memory_dim=32)
    output = man.forward(observation)
    man.reset()
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class MemoryAugmented:
    """
    Memory-augmented network with differentiable read/write.

    External memory matrix with content-based and location-based
    addressing, inspired by Neural Turing Machine.
    """

    def __init__(
        self,
        input_dim: int = 205,
        memory_slots: int = 64,
        memory_dim: int = 32,
        n_heads: int = 2,
        output_dim: int = 128,
    ):
        self.input_dim = input_dim
        self.memory_slots = memory_slots
        self.memory_dim = memory_dim
        self.n_heads = n_heads
        self.output_dim = output_dim

        s_i = np.sqrt(2.0 / input_dim)
        s_m = np.sqrt(2.0 / memory_dim)

        # Controller (input → hidden)
        self.controller_dim = 64
        self.W_ctrl = np.random.randn(self.controller_dim, input_dim).astype(np.float32) * s_i
        self.b_ctrl = np.zeros(self.controller_dim, dtype=np.float32)

        s_c = np.sqrt(2.0 / self.controller_dim)

        # Read heads: key, beta (strength), gate
        self.W_read_key = [np.random.randn(memory_dim, self.controller_dim).astype(np.float32) * s_c for _ in range(n_heads)]
        self.W_read_beta = [np.random.randn(1, self.controller_dim).astype(np.float32) * s_c for _ in range(n_heads)]

        # Write head: key, erase, add
        self.W_write_key = np.random.randn(memory_dim, self.controller_dim).astype(np.float32) * s_c
        self.W_erase = np.random.randn(memory_dim, self.controller_dim).astype(np.float32) * s_c
        self.W_add = np.random.randn(memory_dim, self.controller_dim).astype(np.float32) * s_c

        # Output projection
        self.W_out = np.random.randn(output_dim, self.controller_dim + n_heads * memory_dim).astype(np.float32) * np.sqrt(2.0 / (self.controller_dim + n_heads * memory_dim))
        self.b_out = np.zeros(output_dim, dtype=np.float32)

        # State
        self._memory = np.zeros((memory_slots, memory_dim), dtype=np.float32)
        self._read_weights = [np.ones(memory_slots, dtype=np.float32) / memory_slots for _ in range(n_heads)]
        self._write_weights = np.ones(memory_slots, dtype=np.float32) / memory_slots
        self._step_count = 0

    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

    def _content_addressing(self, key: np.ndarray, beta: float) -> np.ndarray:
        """Content-based attention over memory."""
        # Cosine similarity
        norms = np.linalg.norm(self._memory, axis=1, keepdims=False) + 1e-8
        key_norm = np.linalg.norm(key) + 1e-8
        sims = (self._memory @ key) / (norms * key_norm)

        # Sharpened softmax
        logits = beta * sims
        exp = np.exp(logits - logits.max())
        return exp / (exp.sum() + 1e-8)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass with memory read/write.

        Args:
            x: (input_dim,) observation.

        Returns:
            (output_dim,) output vector.
        """
        if len(x) < self.input_dim:
            x = np.pad(x, (0, self.input_dim - len(x)))
        elif len(x) > self.input_dim:
            x = x[:self.input_dim]

        # Controller
        ctrl = np.tanh(self.W_ctrl @ x + self.b_ctrl)

        # Read from memory
        read_vectors = []
        for i in range(self.n_heads):
            key = self.W_read_key[i] @ ctrl
            beta = float(np.exp(self.W_read_beta[i] @ ctrl))  # positive
            self._read_weights[i] = self._content_addressing(key, beta)
            read_vec = self._read_weights[i] @ self._memory  # (memory_dim,)
            read_vectors.append(read_vec)

        # Write to memory
        write_key = self.W_write_key @ ctrl
        self._write_weights = self._content_addressing(write_key, 1.0)

        erase = self._sigmoid(self.W_erase @ ctrl)
        add = np.tanh(self.W_add @ ctrl)

        # Erase then add
        for slot in range(self.memory_slots):
            self._memory[slot] *= (1.0 - self._write_weights[slot] * erase)
            self._memory[slot] += self._write_weights[slot] * add

        # Combine controller output with read vectors
        combined = np.concatenate([ctrl] + read_vectors)
        output = np.tanh(self.W_out @ combined + self.b_out)

        self._step_count += 1
        return output

    def reset(self):
        """Reset memory for new episode."""
        self._memory = np.zeros((self.memory_slots, self.memory_dim), dtype=np.float32)
        self._read_weights = [np.ones(self.memory_slots, dtype=np.float32) / self.memory_slots for _ in range(self.n_heads)]
        self._write_weights = np.ones(self.memory_slots, dtype=np.float32) / self.memory_slots
        self._step_count = 0

    def get_memory_usage(self) -> float:
        """Fraction of memory slots with non-zero content."""
        norms = np.linalg.norm(self._memory, axis=1)
        return float(np.mean(norms > 0.01))

    def get_attention_map(self) -> Dict[str, np.ndarray]:
        """Get current attention weights for visualization."""
        return {
            **{f"read_head_{i}": w.copy() for i, w in enumerate(self._read_weights)},
            "write_head": self._write_weights.copy(),
        }

    def get_stats(self) -> Dict[str, float]:
        return {
            "step_count": self._step_count,
            "memory_usage": self.get_memory_usage(),
            "memory_norm": float(np.linalg.norm(self._memory)),
        }

    def save(self, path: str):
        data = {"W_ctrl": self.W_ctrl, "b_ctrl": self.b_ctrl,
                "W_write_key": self.W_write_key, "W_erase": self.W_erase,
                "W_add": self.W_add, "W_out": self.W_out, "b_out": self.b_out}
        for i in range(self.n_heads):
            data[f"W_read_key_{i}"] = self.W_read_key[i]
            data[f"W_read_beta_{i}"] = self.W_read_beta[i]
        np.savez(path, **data)

    def load(self, path: str):
        d = np.load(path)
        self.W_ctrl, self.b_ctrl = d["W_ctrl"], d["b_ctrl"]
        self.W_write_key, self.W_erase, self.W_add = d["W_write_key"], d["W_erase"], d["W_add"]
        self.W_out, self.b_out = d["W_out"], d["b_out"]
        for i in range(self.n_heads):
            self.W_read_key[i] = d[f"W_read_key_{i}"]
            self.W_read_beta[i] = d[f"W_read_beta_{i}"]
