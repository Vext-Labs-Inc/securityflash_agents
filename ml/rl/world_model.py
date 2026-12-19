"""
VEXT Brain - World Model / Dreamer (#9)

Learned dynamics model: predicts next state and reward
given current state and action. Enables planning via
imagined rollouts ("dreaming").

Integrates with: online_trainer.py — model-based RL.

Usage:
    wm = WorldModel(state_dim=205, num_actions=50)
    wm.fit(states, actions, next_states, rewards)
    next_state_pred, reward_pred = wm.predict(state, action)
    trajectory = wm.dream(state, policy_fn, horizon=10)
"""

import logging
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class WorldModel:
    """
    Deterministic world model with ensemble for uncertainty.

    Architecture per ensemble member:
        (state, action_onehot) → MLP → (next_state_delta, reward)

    Uses ensemble disagreement as epistemic uncertainty.
    """

    def __init__(
        self,
        state_dim: int = 205,
        num_actions: int = 50,
        hidden_dim: int = 256,
        n_ensemble: int = 5,
        lr: float = 1e-3,
    ):
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        self.n_ensemble = n_ensemble
        self.lr = lr

        input_dim = state_dim + num_actions
        output_dim = state_dim + 1  # delta_state + reward

        # Ensemble of MLPs
        self.models = []
        for _ in range(n_ensemble):
            s = np.sqrt(2.0 / input_dim)
            sh = np.sqrt(2.0 / hidden_dim)
            self.models.append({
                "W1": np.random.randn(hidden_dim, input_dim).astype(np.float32) * s,
                "b1": np.zeros(hidden_dim, dtype=np.float32),
                "W2": np.random.randn(hidden_dim, hidden_dim).astype(np.float32) * sh,
                "b2": np.zeros(hidden_dim, dtype=np.float32),
                "W3": np.random.randn(output_dim, hidden_dim).astype(np.float32) * sh,
                "b3": np.zeros(output_dim, dtype=np.float32),
            })

        # State normalization
        self._state_mean = np.zeros(state_dim, dtype=np.float32)
        self._state_std = np.ones(state_dim, dtype=np.float32)
        self._fitted = False
        self._n_updates = 0

    def _encode_input(self, state: np.ndarray, action: int) -> np.ndarray:
        """Encode (state, action) as model input."""
        s_norm = (state - self._state_mean) / (self._state_std + 1e-8)
        a_oh = np.zeros(self.num_actions, dtype=np.float32)
        a_oh[action] = 1.0
        return np.concatenate([s_norm, a_oh])

    def _model_forward(self, model: Dict, x: np.ndarray) -> np.ndarray:
        """Forward pass through one ensemble member."""
        h = np.maximum(0, model["W1"] @ x + model["b1"])
        h = np.maximum(0, model["W2"] @ h + model["b2"])
        return model["W3"] @ h + model["b3"]

    def predict(
        self, state: np.ndarray, action: int
    ) -> Tuple[np.ndarray, float]:
        """
        Predict next state and reward (ensemble mean).

        Returns:
            (next_state, reward) predictions.
        """
        x = self._encode_input(state, action)
        predictions = [self._model_forward(m, x) for m in self.models]
        mean_pred = np.mean(predictions, axis=0)

        delta_state = mean_pred[:self.state_dim]
        reward = float(mean_pred[self.state_dim])

        # Denormalize state delta
        next_state = state + delta_state * (self._state_std + 1e-8)
        return next_state, reward

    def predict_with_uncertainty(
        self, state: np.ndarray, action: int
    ) -> Tuple[np.ndarray, float, float]:
        """
        Predict with uncertainty from ensemble disagreement.

        Returns:
            (next_state, reward, uncertainty)
        """
        x = self._encode_input(state, action)
        predictions = np.array([self._model_forward(m, x) for m in self.models])
        mean_pred = predictions.mean(axis=0)
        var_pred = predictions.var(axis=0)

        delta_state = mean_pred[:self.state_dim]
        reward = float(mean_pred[self.state_dim])
        uncertainty = float(var_pred.mean())

        next_state = state + delta_state * (self._state_std + 1e-8)
        return next_state, reward, uncertainty

    def dream(
        self,
        start_state: np.ndarray,
        policy_fn: Callable[[np.ndarray], int],
        horizon: int = 10,
    ) -> List[Tuple[np.ndarray, int, float]]:
        """
        Imagine a trajectory using the world model.

        Args:
            start_state: Initial state.
            policy_fn: Maps state → action.
            horizon: Number of steps to dream.

        Returns:
            List of (state, action, reward) tuples.
        """
        trajectory = []
        state = start_state.copy()

        for _ in range(horizon):
            action = policy_fn(state)
            next_state, reward = self.predict(state, action)
            trajectory.append((state.copy(), action, reward))
            state = next_state

        return trajectory

    def dream_with_branching(
        self,
        start_state: np.ndarray,
        policy_fn: Callable[[np.ndarray], int],
        horizon: int = 10,
        n_branches: int = 3,
    ) -> List[List[Tuple[np.ndarray, int, float]]]:
        """Dream multiple trajectories using different ensemble members."""
        trajectories = []
        for mi in range(min(n_branches, self.n_ensemble)):
            traj = []
            state = start_state.copy()
            for _ in range(horizon):
                action = policy_fn(state)
                x = self._encode_input(state, action)
                pred = self._model_forward(self.models[mi], x)
                delta = pred[:self.state_dim]
                reward = float(pred[self.state_dim])
                next_state = state + delta * (self._state_std + 1e-8)
                traj.append((state.copy(), action, reward))
                state = next_state
            trajectories.append(traj)
        return trajectories

    def fit(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        next_states: np.ndarray,
        rewards: np.ndarray,
        n_epochs: int = 50,
        batch_size: int = 64,
    ) -> Dict[str, float]:
        """Train world model on observed transitions."""
        n = len(states)

        # Compute normalization
        self._state_mean = states.mean(axis=0).astype(np.float32)
        self._state_std = states.std(axis=0).astype(np.float32)
        self._state_std = np.maximum(self._state_std, 1e-6)

        # Targets: normalized state deltas + reward
        deltas = (next_states - states) / (self._state_std + 1e-8)
        targets = np.concatenate([deltas, rewards.reshape(-1, 1)], axis=1).astype(np.float32)

        best_loss = float("inf")

        for epoch in range(n_epochs):
            for mi, model in enumerate(self.models):
                # Bootstrap: each model sees random 80% of data
                mask = np.random.random(n) < 0.8
                idx = np.where(mask)[0]
                if len(idx) == 0:
                    continue

                np.random.shuffle(idx)
                total_loss = 0.0

                for start in range(0, len(idx), batch_size):
                    end = min(start + batch_size, len(idx))
                    batch_idx = idx[start:end]

                    for i in batch_idx:
                        x = self._encode_input(states[i], int(actions[i]))
                        pred = self._model_forward(model, x)
                        err = pred - targets[i]
                        loss = np.sum(err ** 2)
                        total_loss += loss

                        # Backprop
                        h1 = np.maximum(0, model["W1"] @ x + model["b1"])
                        h2 = np.maximum(0, model["W2"] @ h1 + model["b2"])

                        d_out = 2.0 * err / len(batch_idx)
                        model["W3"] -= self.lr * np.outer(d_out, h2)
                        model["b3"] -= self.lr * d_out

                        dh2 = model["W3"].T @ d_out
                        dh2 *= (h2 > 0).astype(np.float32)
                        model["W2"] -= self.lr * np.outer(dh2, h1)
                        model["b2"] -= self.lr * dh2

                        dh1 = model["W2"].T @ dh2
                        dh1 *= (h1 > 0).astype(np.float32)
                        model["W1"] -= self.lr * np.outer(dh1, x)
                        model["b1"] -= self.lr * dh1

                avg = total_loss / max(len(idx), 1)
                if avg < best_loss:
                    best_loss = avg

            self._n_updates += 1

        self._fitted = True
        logger.info(f"World model fit: loss={best_loss:.4f}, ensemble={self.n_ensemble}")
        return {"loss": best_loss, "n_samples": n}

    def get_stats(self) -> Dict[str, float]:
        return {
            "fitted": float(self._fitted),
            "n_updates": self._n_updates,
            "n_ensemble": self.n_ensemble,
        }

    def save(self, path: str):
        data = {"state_mean": self._state_mean, "state_std": self._state_std}
        for mi, m in enumerate(self.models):
            for k, v in m.items():
                data[f"m{mi}_{k}"] = v
        np.savez(path, **data)

    def load(self, path: str):
        d = np.load(path)
        self._state_mean = d["state_mean"]
        self._state_std = d["state_std"]
        for mi in range(self.n_ensemble):
            for k in self.models[mi]:
                self.models[mi][k] = d[f"m{mi}_{k}"]
        self._fitted = True
