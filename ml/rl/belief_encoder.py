"""
VEXT Brain - POMDP Belief Tracker (#102)

Maintains a belief state over partially observable states.
Pentesting is inherently a POMDP — we observe responses
but don't know the full server state.

Integrates with: state_encoder.py — belief state features.

Usage:
    bt = BeliefTracker(obs_dim=205, belief_dim=64, n_hypotheses=8)
    bt.update(observation, action)
    belief = bt.get_belief()
    entropy = bt.get_entropy()
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Hypotheses about hidden server state
HYPOTHESIS_NAMES = [
    "vulnerable_sqli", "vulnerable_xss", "vulnerable_ssrf",
    "hardened_waf", "rate_limited", "honeypot",
    "standard_config", "custom_framework",
]


class BeliefTracker:
    """
    Bayesian belief tracker for POMDP pentesting.

    Maintains probability distribution over hidden states
    (hypotheses) and updates with each observation.
    """

    def __init__(
        self,
        obs_dim: int = 205,
        belief_dim: int = 64,
        n_hypotheses: int = 8,
    ):
        self.obs_dim = obs_dim
        self.belief_dim = belief_dim
        self.n_hypotheses = n_hypotheses

        # Belief state: probability over hypotheses
        self._belief = np.ones(n_hypotheses, dtype=np.float32) / n_hypotheses

        # Observation model: P(obs | hypothesis)
        s = np.sqrt(2.0 / obs_dim)
        self.W_obs = [np.random.randn(1, obs_dim).astype(np.float32) * s for _ in range(n_hypotheses)]

        # Transition model: P(h' | h, action)
        s_a = np.sqrt(2.0 / (n_hypotheses + 50))
        self.W_trans = np.random.randn(n_hypotheses, n_hypotheses + 50).astype(np.float32) * s_a

        # Belief encoder: belief → feature vector
        s_b = np.sqrt(2.0 / n_hypotheses)
        self.W_encode = np.random.randn(belief_dim, n_hypotheses).astype(np.float32) * s_b
        self.b_encode = np.zeros(belief_dim, dtype=np.float32)

        self._step_count = 0
        self._belief_history: List[np.ndarray] = []

    def update(self, observation: np.ndarray, action: Optional[np.ndarray] = None):
        """
        Update belief with new observation.

        Implements Bayesian filtering:
        1. Predict: propagate belief through transition model
        2. Update: condition on observation
        """
        self._step_count += 1

        if len(observation) < self.obs_dim:
            observation = np.pad(observation, (0, self.obs_dim - len(observation)))
        elif len(observation) > self.obs_dim:
            observation = observation[:self.obs_dim]

        # Predict step (if action available)
        if action is not None:
            action_vec = action[:50] if len(action) >= 50 else np.pad(action, (0, 50 - len(action)))
            for h in range(self.n_hypotheses):
                combined = np.concatenate([self._belief, action_vec])
                trans_logits = self.W_trans @ combined
                trans_probs = np.exp(trans_logits - trans_logits.max())
                trans_probs /= trans_probs.sum()
                self._belief = 0.9 * self._belief + 0.1 * trans_probs

        # Update step: P(h | obs) ∝ P(obs | h) * P(h)
        likelihoods = np.zeros(self.n_hypotheses, dtype=np.float32)
        for h in range(self.n_hypotheses):
            log_like = float(self.W_obs[h] @ observation)
            likelihoods[h] = np.exp(np.clip(log_like, -20, 20))

        # Bayes rule
        posterior = self._belief * likelihoods
        posterior_sum = posterior.sum()
        if posterior_sum > 1e-10:
            self._belief = posterior / posterior_sum
        else:
            # Fallback: uniform
            self._belief = np.ones(self.n_hypotheses, dtype=np.float32) / self.n_hypotheses

        self._belief_history.append(self._belief.copy())

    def get_belief(self) -> np.ndarray:
        """Get current belief state."""
        return self._belief.copy()

    def get_belief_features(self) -> np.ndarray:
        """Get encoded belief for state encoder."""
        return np.tanh(self.W_encode @ self._belief + self.b_encode)

    def get_entropy(self) -> float:
        """Belief entropy (uncertainty measure)."""
        p = self._belief + 1e-10
        return float(-np.sum(p * np.log(p)))

    def get_max_hypothesis(self) -> Tuple[int, str, float]:
        """Get most likely hypothesis."""
        idx = int(np.argmax(self._belief))
        name = HYPOTHESIS_NAMES[idx] if idx < len(HYPOTHESIS_NAMES) else f"hypothesis_{idx}"
        return idx, name, float(self._belief[idx])

    def get_hypothesis_ranking(self) -> List[Tuple[str, float]]:
        """Rank hypotheses by probability."""
        ranking = []
        for i in range(self.n_hypotheses):
            name = HYPOTHESIS_NAMES[i] if i < len(HYPOTHESIS_NAMES) else f"hypothesis_{i}"
            ranking.append((name, float(self._belief[i])))
        ranking.sort(key=lambda x: x[1], reverse=True)
        return ranking

    def reset(self):
        """Reset to uniform belief."""
        self._belief = np.ones(self.n_hypotheses, dtype=np.float32) / self.n_hypotheses
        self._step_count = 0
        self._belief_history = []

    def get_belief_change(self) -> float:
        """How much did belief change in last step?"""
        if len(self._belief_history) < 2:
            return 0.0
        return float(np.linalg.norm(self._belief_history[-1] - self._belief_history[-2]))

    def get_stats(self) -> Dict[str, float]:
        idx, name, prob = self.get_max_hypothesis()
        return {
            "step_count": self._step_count,
            "entropy": self.get_entropy(),
            "max_hypothesis": idx,
            "max_prob": prob,
            "belief_change": self.get_belief_change(),
        }

    def save(self, path: str):
        data = {"W_encode": self.W_encode, "b_encode": self.b_encode,
                "W_trans": self.W_trans, "belief": self._belief}
        for i in range(self.n_hypotheses):
            data[f"W_obs_{i}"] = self.W_obs[i]
        np.savez(path, **data)

    def load(self, path: str):
        d = np.load(path)
        self.W_encode, self.b_encode = d["W_encode"], d["b_encode"]
        self.W_trans = d["W_trans"]
        self._belief = d["belief"]
        for i in range(self.n_hypotheses):
            self.W_obs[i] = d[f"W_obs_{i}"]
