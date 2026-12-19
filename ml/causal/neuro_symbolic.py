"""
VEXT Brain - Neuro-Symbolic Integration (#76)

Combines neural network predictions with symbolic reasoning
for safe, explainable pentesting decisions. Neural provides
scores, symbolic provides constraints and logic.

Depends on: #75 (symbolic_engine.py) for rule engine.
Integrates with: operator_policy.py — constrained decisions.

Usage:
    ns = NeuroSymbolic(state_dim=205, action_dim=50)
    action, explanation = ns.decide(state, context)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class NeuroSymbolic:
    """
    Neuro-symbolic decision system.

    Neural network produces action scores, symbolic engine
    filters/constrains/overrides based on rules and knowledge.
    """

    def __init__(
        self,
        state_dim: int = 205,
        action_dim: int = 50,
        hidden_dim: int = 64,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim

        s = np.sqrt(2.0 / state_dim)
        s_h = np.sqrt(2.0 / hidden_dim)

        # Neural scorer
        self.W1 = np.random.randn(hidden_dim, state_dim).astype(np.float32) * s
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = np.random.randn(action_dim, hidden_dim).astype(np.float32) * s_h
        self.b2 = np.zeros(action_dim, dtype=np.float32)

        # Symbolic constraint weights (learned scaling)
        self._constraint_penalties = np.ones(action_dim, dtype=np.float32)

        # Action masks from symbolic reasoning
        self._blocked_actions: Dict[int, str] = {}  # action_idx → reason

        # Rules registry
        self._rules: List[Tuple[str, callable]] = []

        self._n_decisions = 0
        self._n_overrides = 0

    def add_rule(self, name: str, rule_fn: callable):
        """Add a symbolic rule that can block/modify actions."""
        self._rules.append((name, rule_fn))

    def _neural_scores(self, state: np.ndarray) -> np.ndarray:
        """Get raw neural network action scores."""
        if len(state) < self.state_dim:
            state = np.pad(state, (0, self.state_dim - len(state)))
        elif len(state) > self.state_dim:
            state = state[:self.state_dim]

        h = np.maximum(0, self.W1 @ state + self.b1)
        return self.W2 @ h + self.b2

    def _apply_symbolic_constraints(
        self,
        scores: np.ndarray,
        context: Dict,
    ) -> Tuple[np.ndarray, List[str]]:
        """Apply symbolic rules to modify scores."""
        modified = scores.copy()
        explanations = []

        # Apply registered rules
        for name, rule_fn in self._rules:
            try:
                result = rule_fn(context, modified)
                if isinstance(result, dict):
                    for action_idx, penalty in result.get("penalties", {}).items():
                        if 0 <= action_idx < len(modified):
                            modified[action_idx] -= penalty
                            explanations.append(f"Rule '{name}': penalized action {action_idx}")
                    for action_idx in result.get("blocked", []):
                        if 0 <= action_idx < len(modified):
                            modified[action_idx] = -float("inf")
                            explanations.append(f"Rule '{name}': blocked action {action_idx}")
            except Exception:
                continue

        # Apply blocked actions
        for idx, reason in self._blocked_actions.items():
            if 0 <= idx < len(modified):
                modified[idx] = -float("inf")
                explanations.append(f"Blocked: {reason}")

        return modified, explanations

    def decide(
        self,
        state: np.ndarray,
        context: Optional[Dict] = None,
    ) -> Tuple[int, Dict]:
        """
        Make a constrained decision.

        Returns:
            (action_index, explanation_dict)
        """
        self._n_decisions += 1
        context = context or {}

        # Neural scores
        raw_scores = self._neural_scores(state)

        # Symbolic constraints
        constrained_scores, explanations = self._apply_symbolic_constraints(raw_scores, context)

        # Check if symbolic overrode neural choice
        neural_action = int(np.argmax(raw_scores))
        final_action = int(np.argmax(constrained_scores))

        if neural_action != final_action:
            self._n_overrides += 1
            explanations.append(f"Override: neural={neural_action} → symbolic={final_action}")

        # Softmax for probabilities
        valid = constrained_scores > -float("inf")
        probs = np.zeros_like(constrained_scores)
        if valid.any():
            valid_scores = constrained_scores[valid]
            exp = np.exp(valid_scores - valid_scores.max())
            probs[valid] = exp / exp.sum()

        return final_action, {
            "action": final_action,
            "neural_action": neural_action,
            "overridden": neural_action != final_action,
            "confidence": float(probs[final_action]) if probs[final_action] > 0 else 0.0,
            "explanations": explanations,
            "n_blocked": int(np.sum(constrained_scores == -float("inf"))),
        }

    def block_action(self, action_idx: int, reason: str):
        """Permanently block an action."""
        self._blocked_actions[action_idx] = reason

    def unblock_action(self, action_idx: int):
        """Unblock a previously blocked action."""
        self._blocked_actions.pop(action_idx, None)

    def get_explanation(self, state: np.ndarray, context: Optional[Dict] = None) -> str:
        """Get human-readable explanation of decision."""
        _, info = self.decide(state, context)
        lines = [f"Action: {info['action']} (confidence: {info['confidence']:.2f})"]
        if info["overridden"]:
            lines.append(f"Neural suggested: {info['neural_action']} (overridden by symbolic)")
        for exp in info["explanations"]:
            lines.append(f"  - {exp}")
        return "\n".join(lines)

    def get_stats(self) -> Dict[str, float]:
        return {
            "n_decisions": self._n_decisions,
            "n_overrides": self._n_overrides,
            "override_rate": self._n_overrides / max(self._n_decisions, 1),
            "n_rules": len(self._rules),
            "n_blocked": len(self._blocked_actions),
        }

    def save(self, path: str):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
                 constraint_penalties=self._constraint_penalties)

    def load(self, path: str):
        d = np.load(path)
        self.W1, self.b1 = d["W1"], d["b1"]
        self.W2, self.b2 = d["W2"], d["b2"]
        self._constraint_penalties = d["constraint_penalties"]
