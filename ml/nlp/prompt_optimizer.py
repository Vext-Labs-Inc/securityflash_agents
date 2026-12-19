"""
VEXT Brain - Prompt Optimization (#49)

Optimizes prompts for the LLM-based hybrid decider.
Uses bandit-style selection over prompt templates and
automatic prompt rewriting based on outcome feedback.

Integrates with: hybrid_decider.py — optimized prompts.

Usage:
    po = PromptOptimizer()
    po.register_template("aggressive", template_text)
    best = po.select_template(context)
    po.update("aggressive", reward=1.0)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class PromptOptimizer:
    """
    Prompt template optimization via Thompson Sampling.

    Maintains a portfolio of prompt templates and learns
    which works best in different contexts.
    """

    def __init__(self, context_dim: int = 32):
        self.context_dim = context_dim

        self._templates: Dict[str, str] = {}
        self._alphas: Dict[str, float] = {}
        self._betas: Dict[str, float] = {}

        # Context-dependent: linear model per template
        self._context_weights: Dict[str, np.ndarray] = {}

        self._total_selections = 0
        self._selection_history: List[Tuple[str, float]] = []

    def register_template(self, name: str, template: str, prior_alpha: float = 1.0, prior_beta: float = 1.0):
        """Register a prompt template."""
        self._templates[name] = template
        self._alphas[name] = prior_alpha
        self._betas[name] = prior_beta
        self._context_weights[name] = np.zeros(self.context_dim, dtype=np.float32)

    def select_template(
        self, context: Optional[np.ndarray] = None
    ) -> str:
        """Select best template using Thompson Sampling."""
        if not self._templates:
            return ""

        self._total_selections += 1
        best_name = None
        best_sample = -float("inf")

        for name in self._templates:
            # Base: Thompson sample from Beta
            base = np.random.beta(self._alphas[name], self._betas[name])

            # Context bonus
            if context is not None and name in self._context_weights:
                w = self._context_weights[name]
                ctx = context[:len(w)] if len(context) >= len(w) else np.pad(context, (0, len(w) - len(context)))
                bonus = float(np.dot(w, ctx)) * 0.1
            else:
                bonus = 0.0

            sample = base + bonus
            if sample > best_sample:
                best_sample = sample
                best_name = name

        return best_name or list(self._templates.keys())[0]

    def get_template_text(self, name: str) -> str:
        return self._templates.get(name, "")

    def update(self, name: str, reward: float, context: Optional[np.ndarray] = None):
        """Update template score based on outcome."""
        if name not in self._alphas:
            return

        # Update Beta posterior
        self._alphas[name] += reward
        self._betas[name] += (1.0 - reward)

        # Update context weights
        if context is not None and name in self._context_weights:
            w = self._context_weights[name]
            ctx = context[:len(w)] if len(context) >= len(w) else np.pad(context, (0, len(w) - len(context)))
            # Simple gradient: push weight toward rewarding contexts
            self._context_weights[name] += 0.01 * reward * ctx

        self._selection_history.append((name, reward))

    def get_rankings(self) -> List[Tuple[str, float]]:
        """Rank templates by expected reward."""
        rankings = []
        for name in self._templates:
            expected = self._alphas[name] / (self._alphas[name] + self._betas[name])
            rankings.append((name, expected))
        rankings.sort(key=lambda x: x[1], reverse=True)
        return rankings

    def get_stats(self) -> Dict[str, float]:
        stats = {"total_selections": self._total_selections, "n_templates": len(self._templates)}
        for name in self._templates:
            exp = self._alphas[name] / (self._alphas[name] + self._betas[name])
            stats[f"expected_{name}"] = exp
        return stats
