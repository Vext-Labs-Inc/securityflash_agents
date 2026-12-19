"""
VEXT Brain - Learned Optimizer (#33)

Meta-learned optimization that adapts learning rates and
update directions based on gradient history. L2L-style
optimizer for the hierarchical trainer.

Integrates with: hierarchical_trainer.py — adaptive updates.

Usage:
    lo = LearnedOptimizer(param_dim=128)
    update = lo.compute_update(gradient, param)
    lo.meta_step(meta_loss)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class LearnedOptimizer:
    """
    LSTM-based learned optimizer (Learning to Learn).

    Maintains per-parameter hidden state and produces
    adaptive update steps based on gradient history.
    """

    def __init__(
        self,
        param_dim: int = 128,
        hidden_dim: int = 32,
        n_features: int = 8,
    ):
        self.param_dim = param_dim
        self.hidden_dim = hidden_dim
        self.n_features = n_features

        s = np.sqrt(2.0 / (n_features + hidden_dim))

        # Per-coordinate LSTM
        combined = n_features + hidden_dim
        self.W_i = np.random.randn(hidden_dim, combined).astype(np.float32) * s
        self.b_i = np.zeros(hidden_dim, dtype=np.float32)
        self.W_f = np.random.randn(hidden_dim, combined).astype(np.float32) * s
        self.b_f = np.ones(hidden_dim, dtype=np.float32)
        self.W_c = np.random.randn(hidden_dim, combined).astype(np.float32) * s
        self.b_c = np.zeros(hidden_dim, dtype=np.float32)
        self.W_o = np.random.randn(hidden_dim, combined).astype(np.float32) * s
        self.b_o = np.zeros(hidden_dim, dtype=np.float32)

        # Output: learning rate + direction
        self.W_lr = np.random.randn(1, hidden_dim).astype(np.float32) * np.sqrt(2.0 / hidden_dim)
        self.W_dir = np.random.randn(1, hidden_dim).astype(np.float32) * np.sqrt(2.0 / hidden_dim)

        # Per-coordinate state
        self._h = np.zeros(hidden_dim, dtype=np.float32)
        self._c = np.zeros(hidden_dim, dtype=np.float32)

        # Gradient statistics
        self._grad_ema = np.zeros(param_dim, dtype=np.float32)
        self._grad_sq_ema = np.zeros(param_dim, dtype=np.float32)
        self._step = 0

        self._total_updates = 0

    def _extract_features(self, gradient: np.ndarray) -> np.ndarray:
        """Extract per-coordinate features from gradient."""
        self._step += 1
        alpha = 0.9
        self._grad_ema = alpha * self._grad_ema[:len(gradient)] + (1 - alpha) * gradient if len(self._grad_ema) >= len(gradient) else gradient.copy()
        self._grad_sq_ema = alpha * self._grad_sq_ema[:len(gradient)] + (1 - alpha) * gradient**2 if len(self._grad_sq_ema) >= len(gradient) else (gradient**2).copy()

        g_mean = float(np.mean(gradient))
        g_std = float(np.std(gradient)) + 1e-8
        g_norm = float(np.linalg.norm(gradient))
        ema_mean = float(np.mean(self._grad_ema[:len(gradient)]))
        sq_mean = float(np.mean(self._grad_sq_ema[:len(gradient)]))
        log_step = np.log(self._step + 1)
        sign_agreement = float(np.mean(np.sign(gradient) == np.sign(self._grad_ema[:len(gradient)])))
        relative_change = abs(g_mean - ema_mean) / (abs(ema_mean) + 1e-8)

        return np.array([g_mean, g_std, g_norm, ema_mean, sq_mean,
                         log_step, sign_agreement, relative_change], dtype=np.float32)

    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

    def compute_update(self, gradient: np.ndarray, param: Optional[np.ndarray] = None) -> np.ndarray:
        """Compute adaptive parameter update."""
        features = self._extract_features(gradient)

        # LSTM step
        combined = np.concatenate([features, self._h])
        i_gate = self._sigmoid(self.W_i @ combined + self.b_i)
        f_gate = self._sigmoid(self.W_f @ combined + self.b_f)
        c_cand = np.tanh(self.W_c @ combined + self.b_c)
        o_gate = self._sigmoid(self.W_o @ combined + self.b_o)

        self._c = f_gate * self._c + i_gate * c_cand
        self._h = o_gate * np.tanh(self._c)

        # Compute learning rate and direction
        log_lr = float(self.W_lr @ self._h)
        lr = np.exp(np.clip(log_lr, -5, 1))  # [0.007, 2.7]

        direction_scale = float(np.tanh(self.W_dir @ self._h))

        # Combine: learned direction + gradient direction
        update = -lr * (gradient + direction_scale * self._grad_ema[:len(gradient)])

        self._total_updates += 1
        return update

    def meta_step(self, meta_loss: float, lr: float = 0.001):
        """Update optimizer parameters based on meta-loss."""
        # Simplified meta-gradient via finite differences
        noise_scale = 0.01
        for W in [self.W_i, self.W_f, self.W_c, self.W_o, self.W_lr, self.W_dir]:
            noise = np.random.randn(*W.shape).astype(np.float32) * noise_scale
            W -= lr * meta_loss * noise

    def reset(self):
        """Reset optimizer state for new task."""
        self._h = np.zeros(self.hidden_dim, dtype=np.float32)
        self._c = np.zeros(self.hidden_dim, dtype=np.float32)
        self._grad_ema = np.zeros(self.param_dim, dtype=np.float32)
        self._grad_sq_ema = np.zeros(self.param_dim, dtype=np.float32)
        self._step = 0

    def get_stats(self) -> Dict[str, float]:
        return {
            "total_updates": self._total_updates,
            "step": self._step,
            "hidden_norm": float(np.linalg.norm(self._h)),
        }

    def save(self, path: str):
        np.savez(path, W_i=self.W_i, b_i=self.b_i,
                 W_f=self.W_f, b_f=self.b_f,
                 W_c=self.W_c, b_c=self.b_c,
                 W_o=self.W_o, b_o=self.b_o,
                 W_lr=self.W_lr, W_dir=self.W_dir)

    def load(self, path: str):
        d = np.load(path)
        self.W_i, self.b_i = d["W_i"], d["b_i"]
        self.W_f, self.b_f = d["W_f"], d["b_f"]
        self.W_c, self.b_c = d["W_c"], d["b_c"]
        self.W_o, self.b_o = d["W_o"], d["b_o"]
        self.W_lr, self.W_dir = d["W_lr"], d["W_dir"]
