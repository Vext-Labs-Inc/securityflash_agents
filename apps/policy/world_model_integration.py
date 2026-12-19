"""
VEXT Brain - World Model Integration

Wires the WorldModel (5-member ensemble, state_dim=205, num_actions=50)
into the agent runtime for model-based action selection. The world model
simulates short rollouts ("dreams") for candidate actions proposed by
the policy network, picking the action with highest cumulative reward.

Integration point: Called from PolicyIntegration.try_policy_action() —
policy proposes top-3 actions, world model simulates 5-step rollout
for each, picks highest cumulative reward. If all simulated rewards
< -0.5, fall through to LLM.

Feature flag: VEXT_WORLD_MODEL_ENABLED (default false)

Latency target: ~7.5ms for 3 actions x 5 steps x 5 ensemble members.
The WorldModel uses pure numpy MLP forward passes — no GPU needed.
"""

import io
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np
from apps.policy.runtime_config import WORLD_MODEL_ENABLED

logger = logging.getLogger(__name__)

# S3 checkpoint location
_S3_BUCKET = "vext-ml-artifacts"
_S3_KEY = "models/vext-brain-v1/world_model.npz"
_LOCAL_PATH = "models/vext-brain-v1/world_model.npz"

# Rollout parameters
_DEFAULT_HORIZON = 5
_REWARD_FLOOR = -0.5  # If all rollouts below this, fall through to LLM


@dataclass
class SimulatedRollout:
    """Result of a single simulated rollout from the world model."""

    initial_action: int
    cumulative_reward: float
    uncertainty: float  # Mean ensemble disagreement across rollout steps
    trajectory: List[Tuple[int, float]] = field(default_factory=list)  # (action, reward) pairs


class WorldModelRuntime:
    """
    Runtime wrapper for the WorldModel ensemble.

    Lazy-loads the checkpoint on first use. Provides action simulation
    and selection methods for the policy integration layer.
    """

    def __init__(self):
        self._model = None
        self._loaded = False
        self._load_attempted = False
        self._enabled = WORLD_MODEL_ENABLED

    def _load_checkpoint(self) -> bool:
        """
        Load world model weights from S3 or local path.

        Tries S3 first (production), falls back to local path (dev/testing).
        Returns True if loaded successfully, False otherwise.
        """
        if self._load_attempted:
            return self._loaded
        self._load_attempted = True

        if not self._enabled:
            logger.debug("World model disabled via feature flag")
            return False

        try:
            from ml.rl.world_model import WorldModel
        except ImportError:
            logger.warning("WorldModel import failed — world model disabled")
            return False

        self._model = WorldModel(state_dim=205, num_actions=50, n_ensemble=5)

        # Try S3 first
        try:
            import boto3

            s3 = boto3.client("s3", region_name="us-east-1")
            buf = io.BytesIO()
            s3.download_fileobj(_S3_BUCKET, _S3_KEY, buf)
            buf.seek(0)
            self._model.load(buf)
            self._loaded = True
            logger.info(
                "World model loaded from s3://%s/%s (ensemble=%d)",
                _S3_BUCKET, _S3_KEY, self._model.n_ensemble,
            )
            return True
        except Exception as e:
            logger.debug("S3 world model load failed: %s — trying local", e)

        # Fall back to local path
        try:
            if os.path.exists(_LOCAL_PATH):
                self._model.load(_LOCAL_PATH)
                self._loaded = True
                logger.info("World model loaded from %s", _LOCAL_PATH)
                return True
            else:
                logger.info("No world model checkpoint found at %s", _LOCAL_PATH)
        except Exception as e:
            logger.warning("Local world model load failed: %s", e)

        self._model = None
        return False

    @property
    def is_loaded(self) -> bool:
        """Whether the world model is loaded and ready for inference."""
        if not self._load_attempted:
            self._load_checkpoint()
        return self._loaded

    def simulate_actions(
        self,
        state: np.ndarray,
        candidate_actions: List[int],
        horizon: int = _DEFAULT_HORIZON,
        policy_fn: Optional[Callable[[np.ndarray], int]] = None,
    ) -> List[SimulatedRollout]:
        """
        Simulate rollouts for each candidate action.

        For each candidate, the first step uses the candidate action.
        Subsequent steps use policy_fn (or random action selection if None).
        Returns rollouts sorted by cumulative reward (descending).

        Args:
            state: Current state vector (dim=205).
            candidate_actions: List of action indices to evaluate.
            horizon: Number of steps to simulate per rollout.
            policy_fn: Policy function for steps 2..horizon. Maps state -> action.
                       If None, uses uniform random over num_actions.

        Returns:
            List of SimulatedRollout, sorted by cumulative_reward descending.
        """
        if not self.is_loaded:
            return []

        num_actions = self._model.num_actions

        def _random_policy(s: np.ndarray) -> int:
            return int(np.random.randint(0, num_actions))

        effective_policy = policy_fn if policy_fn is not None else _random_policy

        rollouts = []
        t0 = time.monotonic()

        for action in candidate_actions:
            # Build a policy_fn that forces the first action, then defers
            step_counter = [0]
            first_action = action

            def _rollout_policy(s: np.ndarray, _first=first_action, _ctr=step_counter) -> int:
                _ctr[0] += 1
                if _ctr[0] == 1:
                    return _first
                return effective_policy(s)

            # Dream using the world model
            trajectory_raw = self._model.dream(
                start_state=state.copy(),
                policy_fn=_rollout_policy,
                horizon=horizon,
            )

            # Compute cumulative reward and uncertainty
            cumulative_reward = 0.0
            total_uncertainty = 0.0
            trajectory_pairs = []

            for step_state, step_action, step_reward in trajectory_raw:
                cumulative_reward += step_reward
                trajectory_pairs.append((step_action, step_reward))

                # Get uncertainty for this step
                _, _, unc = self._model.predict_with_uncertainty(step_state, step_action)
                total_uncertainty += unc

            mean_uncertainty = total_uncertainty / max(len(trajectory_raw), 1)

            rollouts.append(SimulatedRollout(
                initial_action=action,
                cumulative_reward=cumulative_reward,
                uncertainty=mean_uncertainty,
                trajectory=trajectory_pairs,
            ))

        # Sort by cumulative reward, descending
        rollouts.sort(key=lambda r: r.cumulative_reward, reverse=True)

        elapsed_ms = (time.monotonic() - t0) * 1000
        logger.debug(
            "World model simulated %d actions x %d steps in %.1fms (best=%.3f, worst=%.3f)",
            len(candidate_actions), horizon, elapsed_ms,
            rollouts[0].cumulative_reward if rollouts else 0.0,
            rollouts[-1].cumulative_reward if rollouts else 0.0,
        )

        return rollouts

    def get_best_action(
        self,
        state: np.ndarray,
        candidate_actions: List[int],
        policy_fn: Optional[Callable[[np.ndarray], int]] = None,
    ) -> Tuple[int, float]:
        """
        Select the best action from candidates via world model simulation.

        Returns:
            (best_action, expected_return) tuple. If no rollouts exceed
            the reward floor, returns the least-bad action anyway — the
            caller (PolicyIntegration) checks against REWARD_FLOOR to
            decide whether to fall through to LLM.
        """
        rollouts = self.simulate_actions(
            state=state,
            candidate_actions=candidate_actions,
            policy_fn=policy_fn,
        )

        if not rollouts:
            # No rollouts (model not loaded or empty candidates)
            if candidate_actions:
                return candidate_actions[0], 0.0
            return 0, 0.0

        best = rollouts[0]
        return best.initial_action, best.cumulative_reward

    def get_uncertainty(self, state: np.ndarray, action: int) -> float:
        """
        Get ensemble disagreement for a single (state, action) pair.

        Returns 0.0 if the model is not loaded. Higher values indicate
        the ensemble members disagree more — the model is less certain
        about this region of state-action space.
        """
        if not self.is_loaded:
            return 0.0

        try:
            _, _, uncertainty = self._model.predict_with_uncertainty(state, action)
            return uncertainty
        except Exception as e:
            logger.debug("World model uncertainty error: %s", e)
            return 0.0

    def should_defer_to_llm(self, rollouts: List[SimulatedRollout]) -> bool:
        """
        Check if all simulated rollouts are below the reward floor.

        When every candidate action leads to poor predicted outcomes,
        the world model isn't confident in any action — defer to LLM
        for creative reasoning.
        """
        if not rollouts:
            return True
        return all(r.cumulative_reward < _REWARD_FLOOR for r in rollouts)
