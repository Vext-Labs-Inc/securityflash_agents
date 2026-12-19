"""
VEXT Brain - Counterfactual Reasoning (#74)

Answers "what if" questions about pentesting decisions:
"What would have happened if we used SQLi instead of XSS?"
Uses structural causal models for counterfactual inference.

Depends on: #9 (world_model.py) for dynamics prediction.
Integrates with: world_model.py — counterfactual rollouts.

Usage:
    cf = CounterfactualReasoner(state_dim=205, action_dim=50)
    result = cf.query(observed_state, actual_action, counterfactual_action)
    gain = cf.estimate_regret(trajectory, alternative_actions)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class CounterfactualReasoner:
    """
    Structural counterfactual reasoning for pentesting decisions.

    Given observed outcomes, infers what would have happened
    under different actions.
    """

    def __init__(
        self,
        state_dim: int = 205,
        action_dim: int = 50,
        hidden_dim: int = 64,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        s = np.sqrt(2.0 / (state_dim + action_dim))

        # Structural equations: state × action → next_state
        self.W_struct = np.random.randn(state_dim, state_dim + action_dim).astype(np.float32) * s
        self.b_struct = np.zeros(state_dim, dtype=np.float32)

        # Noise inference: given (state, action, next_state) → noise
        s2 = np.sqrt(2.0 / (2 * state_dim + action_dim))
        self.W_noise = np.random.randn(state_dim, 2 * state_dim + action_dim).astype(np.float32) * s2
        self.b_noise = np.zeros(state_dim, dtype=np.float32)

        # Reward predictor
        self.W_reward = np.random.randn(1, state_dim).astype(np.float32) * np.sqrt(2.0 / state_dim)
        self.b_reward = np.zeros(1, dtype=np.float32)

        self._n_queries = 0

    def _pad_action(self, action: np.ndarray) -> np.ndarray:
        if len(action) < self.action_dim:
            return np.pad(action, (0, self.action_dim - len(action)))
        return action[:self.action_dim]

    def _pad_state(self, state: np.ndarray) -> np.ndarray:
        if len(state) < self.state_dim:
            return np.pad(state, (0, self.state_dim - len(state)))
        return state[:self.state_dim]

    def _infer_noise(
        self,
        state: np.ndarray,
        action: np.ndarray,
        next_state: np.ndarray,
    ) -> np.ndarray:
        """Infer exogenous noise from observed transition."""
        combined = np.concatenate([
            self._pad_state(state),
            self._pad_action(action),
            self._pad_state(next_state),
        ])
        return np.tanh(self.W_noise @ combined + self.b_noise)

    def _predict_next(
        self,
        state: np.ndarray,
        action: np.ndarray,
        noise: np.ndarray,
    ) -> np.ndarray:
        """Predict next state using structural equation + noise."""
        combined = np.concatenate([self._pad_state(state), self._pad_action(action)])
        deterministic = np.tanh(self.W_struct @ combined + self.b_struct)
        return deterministic + 0.1 * noise  # noise adds stochasticity

    def _predict_reward(self, state: np.ndarray) -> float:
        """Predict reward from state."""
        return float(self.W_reward @ self._pad_state(state) + self.b_reward)

    def query(
        self,
        observed_state: np.ndarray,
        actual_action: np.ndarray,
        observed_next_state: np.ndarray,
        counterfactual_action: np.ndarray,
    ) -> Dict[str, float]:
        """
        Counterfactual query: what if we took a different action?

        Args:
            observed_state: State before action.
            actual_action: Action that was actually taken.
            observed_next_state: Observed outcome.
            counterfactual_action: Alternative action to evaluate.

        Returns:
            Dict with counterfactual next state features and reward.
        """
        self._n_queries += 1

        # Step 1: Infer exogenous noise (abduction)
        noise = self._infer_noise(observed_state, actual_action, observed_next_state)

        # Step 2: Predict counterfactual outcome (action)
        cf_next_state = self._predict_next(observed_state, counterfactual_action, noise)

        # Step 3: Compare rewards
        actual_reward = self._predict_reward(observed_next_state)
        cf_reward = self._predict_reward(cf_next_state)

        return {
            "actual_reward": actual_reward,
            "counterfactual_reward": cf_reward,
            "advantage": cf_reward - actual_reward,
            "state_distance": float(np.linalg.norm(
                self._pad_state(observed_next_state) - cf_next_state
            )),
        }

    def estimate_regret(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        next_states: np.ndarray,
        alternative_actions: np.ndarray,
    ) -> float:
        """
        Estimate total regret over a trajectory.

        Compares actual trajectory to counterfactual alternatives.
        """
        total_regret = 0.0
        n = min(len(states), len(actions), len(next_states), len(alternative_actions))

        for t in range(n):
            result = self.query(states[t], actions[t], next_states[t], alternative_actions[t])
            total_regret += max(0, result["advantage"])

        return total_regret

    def best_counterfactual(
        self,
        state: np.ndarray,
        actual_action: np.ndarray,
        next_state: np.ndarray,
        candidate_actions: np.ndarray,
    ) -> Tuple[int, float]:
        """Find the best alternative action."""
        best_idx, best_advantage = -1, -float("inf")

        for i, cf_action in enumerate(candidate_actions):
            result = self.query(state, actual_action, next_state, cf_action)
            if result["advantage"] > best_advantage:
                best_advantage = result["advantage"]
                best_idx = i

        return best_idx, best_advantage

    def fit(
        self,
        transitions: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]],
        epochs: int = 50,
        lr: float = 0.001,
    ):
        """Train structural equations on observed transitions."""
        for epoch in range(epochs):
            total_loss = 0.0
            for state, action, next_state, reward in transitions:
                # Predict next state
                combined = np.concatenate([self._pad_state(state), self._pad_action(action)])
                pred = np.tanh(self.W_struct @ combined + self.b_struct)
                target = self._pad_state(next_state)

                # State prediction loss
                error = pred - target
                self.W_struct -= lr * np.outer(error, combined)
                self.b_struct -= lr * error

                # Reward prediction loss
                pred_r = float(self.W_reward @ target + self.b_reward)
                r_error = pred_r - reward
                self.W_reward -= lr * r_error * target.reshape(1, -1)
                self.b_reward -= lr * r_error

                total_loss += float(np.mean(error ** 2)) + r_error ** 2

            if epoch % 10 == 0:
                logger.debug(f"Counterfactual epoch {epoch}: loss={total_loss:.4f}")

    def get_stats(self) -> Dict[str, float]:
        return {
            "n_queries": self._n_queries,
            "struct_weight_norm": float(np.linalg.norm(self.W_struct)),
        }

    def save(self, path: str):
        np.savez(path, W_struct=self.W_struct, b_struct=self.b_struct,
                 W_noise=self.W_noise, b_noise=self.b_noise,
                 W_reward=self.W_reward, b_reward=self.b_reward)

    def load(self, path: str):
        d = np.load(path)
        self.W_struct, self.b_struct = d["W_struct"], d["b_struct"]
        self.W_noise, self.b_noise = d["W_noise"], d["b_noise"]
        self.W_reward, self.b_reward = d["W_reward"], d["b_reward"]
