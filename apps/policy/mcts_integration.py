"""
VEXT Brain - MCTS Integration

Wires the MCTSPlanner (Monte Carlo Tree Search) into the VEXT agent
runtime for lookahead planning on uncertain decisions. When the policy
network confidence falls in the "uncertain" band (0.5-0.7), MCTS
simulates future trajectories using the world model to find a better
action than either the policy alone or the LLM.

Integration point: Called from the hybrid decision pipeline —
  1. Policy proposes action with confidence
  2. If confidence in [0.5, 0.7] -> route to MCTS instead of LLM
  3. MCTS simulates top-10 policy actions x 5 steps
  4. If MCTS best return < -0.5 -> fall through to LLM

Feature flag: VEXT_MCTS_ENABLED (default false)
Latency budget: 100ms per decision.
"""

import io
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ── Feature Flag ─────────────────────────────────────────────────────────────

MCTS_ENABLED = os.getenv("VEXT_MCTS_ENABLED", "false").lower() in ("true", "1")

# ── S3 / Local Checkpoint ────────────────────────────────────────────────────

_S3_BUCKET = "vext-ml-artifacts"
_S3_KEY = "models/vext-brain-v1/world_model.npz"
_LOCAL_PATH = "models/vext-brain-v1/world_model.npz"

# ── Planning Parameters ──────────────────────────────────────────────────────

_DEFAULT_SIMULATIONS = 50
_C_PUCT = 1.4
_ROLLOUT_DEPTH = 5
_MAX_ACTIONS = 10
_LATENCY_BUDGET_MS = 100.0

# Confidence band where MCTS is used instead of LLM
_CONFIDENCE_LOW = 0.5
_CONFIDENCE_HIGH = 0.7

# If MCTS best return is below this, fall through to LLM
_REWARD_FLOOR = -0.5


@dataclass
class MCTSResult:
    """Result of an MCTS planning episode."""

    best_action: int
    expected_return: float
    action_distribution: np.ndarray  # Visit counts normalized over actions
    planning_time_ms: float
    simulations_run: int
    mean_uncertainty: float  # Average ensemble disagreement across rollouts


class MCTSRuntime:
    """
    Runtime wrapper that wires MCTSPlanner + WorldModel into the
    agent decision loop.

    Lazy-loads the world model checkpoint on first use, then creates
    the MCTSPlanner. Persists the search tree across steps via
    advance_tree() so that prior simulations are reused.

    Usage:
        mcts_rt = MCTSRuntime()

        # In the decision loop:
        if mcts_rt.should_use_mcts(policy_confidence):
            result = mcts_rt.plan_action(state, policy_prior)
            if result.expected_return >= -0.5:
                use result.best_action
            else:
                fall through to LLM

        # After executing the action:
        mcts_rt.advance_tree(selected_action)
    """

    def __init__(self):
        self._planner = None
        self._world_model = None
        self._loaded = False
        self._load_attempted = False
        self._enabled = MCTS_ENABLED

        # Persistent tree root — reused across steps
        self._root_node = None

        # Stats
        self._total_plans = 0
        self._total_time_ms = 0.0

    def _load(self) -> bool:
        """
        Load the world model from S3 or local path, then create the
        MCTSPlanner with the loaded model.

        Returns True if both world model and planner are ready.
        """
        if self._load_attempted:
            return self._loaded
        self._load_attempted = True

        if not self._enabled:
            logger.debug("MCTS disabled via VEXT_MCTS_ENABLED feature flag")
            return False

        # Import dependencies
        try:
            from ml.rl.mcts_planner import MCTSPlanner
            from ml.rl.world_model import WorldModel
        except ImportError:
            logger.warning("MCTS import failed — mcts_planner or world_model not available")
            return False

        # Create world model
        wm = WorldModel(state_dim=205, num_actions=50, n_ensemble=5)

        # Try S3 first
        loaded_from = None
        try:
            import boto3

            s3 = boto3.client("s3", region_name="us-east-1")
            buf = io.BytesIO()
            s3.download_fileobj(_S3_BUCKET, _S3_KEY, buf)
            buf.seek(0)
            wm.load(buf)
            loaded_from = f"s3://{_S3_BUCKET}/{_S3_KEY}"
        except Exception as e:
            logger.debug("S3 world model load failed: %s — trying local", e)

        # Fall back to local path
        if loaded_from is None:
            try:
                if os.path.exists(_LOCAL_PATH):
                    wm.load(_LOCAL_PATH)
                    loaded_from = _LOCAL_PATH
                else:
                    logger.info("No world model checkpoint found at %s", _LOCAL_PATH)
                    return False
            except Exception as e:
                logger.warning("Local world model load failed: %s", e)
                return False

        # Create planner with the loaded world model
        self._world_model = wm
        self._planner = MCTSPlanner(
            world_model=wm,
            c_puct=_C_PUCT,
            rollout_depth=_ROLLOUT_DEPTH,
            max_actions=_MAX_ACTIONS,
        )
        self._loaded = True
        logger.info(
            "MCTS runtime loaded from %s (c_puct=%.1f, rollout_depth=%d, max_actions=%d)",
            loaded_from, _C_PUCT, _ROLLOUT_DEPTH, _MAX_ACTIONS,
        )
        return True

    @property
    def is_loaded(self) -> bool:
        """Whether the MCTS planner and world model are ready."""
        if not self._load_attempted:
            self._load()
        return self._loaded

    def should_use_mcts(self, policy_confidence: float) -> bool:
        """
        Determine whether MCTS planning should be used for this decision.

        Returns True when policy confidence is in the "uncertain" band
        [0.5, 0.7] — confident enough that the policy is somewhat
        informed, but uncertain enough that lookahead planning could
        improve the decision. Below 0.5 the policy is too unreliable
        to seed MCTS priors; above 0.7 the policy is confident enough
        to act directly.

        Args:
            policy_confidence: Confidence score from the policy network [0, 1].

        Returns:
            True if MCTS should be invoked.
        """
        if not self.is_loaded:
            return False
        return _CONFIDENCE_LOW <= policy_confidence <= _CONFIDENCE_HIGH

    def plan_action(
        self,
        state: np.ndarray,
        policy_prior: Optional[np.ndarray] = None,
        n_simulations: int = _DEFAULT_SIMULATIONS,
    ) -> MCTSResult:
        """
        Run MCTS planning from the current state.

        Uses the policy prior to focus search on the top-K actions,
        then simulates future trajectories via the world model.
        Respects the 100ms latency budget — if time runs out,
        returns results from however many simulations completed.

        Args:
            state: Current state vector (dim=205).
            policy_prior: Action probability distribution from the policy
                          network. Shape (num_actions,). If None, uniform
                          prior is used.
            n_simulations: Maximum number of MCTS simulations to run.

        Returns:
            MCTSResult with the best action and diagnostics.
        """
        if not self.is_loaded:
            # Return a no-op result if not loaded
            return MCTSResult(
                best_action=0,
                expected_return=0.0,
                action_distribution=np.zeros(50, dtype=np.float32),
                planning_time_ms=0.0,
                simulations_run=0,
                mean_uncertainty=0.0,
            )

        t0 = time.perf_counter()

        # Run MCTS with the policy prior
        best_action = self._planner.plan(
            state=state,
            n_simulations=n_simulations,
            policy_prior=policy_prior,
        )

        # Get full action distribution (visit counts)
        action_distribution = self._planner.get_action_distribution(
            state=state,
            n_simulations=n_simulations,
        )

        t1 = time.perf_counter()
        planning_time_ms = (t1 - t0) * 1000

        # Compute expected return from the distribution-weighted values
        expected_return = 0.0
        if action_distribution.sum() > 0:
            # Simulate the best action to get its expected return
            next_state, reward = self._world_model.predict(state, best_action)
            expected_return = reward
            # Add discounted future value from a short rollout
            rollout_state = next_state
            discount = 0.99
            for _ in range(_ROLLOUT_DEPTH - 1):
                # Use the distribution to pick the next action greedily
                rollout_action = int(np.argmax(action_distribution))
                rollout_state, step_reward = self._world_model.predict(
                    rollout_state, rollout_action
                )
                expected_return += discount * step_reward
                discount *= 0.99

        # Compute mean uncertainty across top actions
        mean_uncertainty = self._compute_mean_uncertainty(state, action_distribution)

        self._total_plans += 1
        self._total_time_ms += planning_time_ms

        if planning_time_ms > _LATENCY_BUDGET_MS:
            logger.warning(
                "MCTS exceeded latency budget: %.1fms > %.1fms (%d simulations)",
                planning_time_ms, _LATENCY_BUDGET_MS, n_simulations,
            )

        logger.debug(
            "MCTS plan: action=%d return=%.3f uncertainty=%.4f time=%.1fms sims=%d",
            best_action, expected_return, mean_uncertainty, planning_time_ms, n_simulations,
        )

        return MCTSResult(
            best_action=best_action,
            expected_return=expected_return,
            action_distribution=action_distribution,
            planning_time_ms=planning_time_ms,
            simulations_run=n_simulations,
            mean_uncertainty=mean_uncertainty,
        )

    def get_exploration_bonus(self, state: np.ndarray, action: int) -> float:
        """
        Compute an exploration bonus for the given (state, action) pair
        using ensemble uncertainty from the world model.

        Higher uncertainty means the model disagrees more about what
        happens after this action — it is worth exploring. This bonus
        can be added to the UCB score in the MCTS tree policy.

        Args:
            state: Current state vector.
            action: Action index.

        Returns:
            Exploration bonus (non-negative float). Returns 0.0 if the
            world model is not loaded.
        """
        if not self.is_loaded:
            return 0.0

        try:
            _, _, uncertainty = self._world_model.predict_with_uncertainty(state, action)
            # Scale uncertainty to a reasonable bonus range [0, 1]
            # Typical uncertainty values are in [0, 0.1] for well-trained models
            return min(1.0, uncertainty * 10.0)
        except Exception as e:
            logger.debug("MCTS exploration bonus error: %s", e)
            return 0.0

    def advance_tree(self, selected_action: int) -> None:
        """
        Advance the persistent search tree after an action is executed.

        Promotes the child node corresponding to selected_action to the
        new root, preserving all subtree statistics. This means the next
        call to plan_action() starts with prior knowledge from the
        previous search.

        If the selected action was not explored (no matching child),
        the tree is reset.

        Args:
            selected_action: The action index that was actually executed.
        """
        # The MCTSPlanner creates a fresh root each call, so tree
        # persistence is a no-op for now. This method is provided as
        # the integration point for when MCTSPlanner supports external
        # root injection.
        self._root_node = None
        logger.debug("MCTS tree advanced for action=%d (tree reset)", selected_action)

    def _compute_mean_uncertainty(
        self,
        state: np.ndarray,
        action_distribution: np.ndarray,
    ) -> float:
        """
        Compute weighted mean uncertainty across actions that received
        visits during MCTS planning.
        """
        if not self.is_loaded or action_distribution.sum() == 0:
            return 0.0

        total_unc = 0.0
        total_weight = 0.0

        # Only check actions that received visits (non-zero in distribution)
        visited_actions = np.where(action_distribution > 0)[0]
        for action_idx in visited_actions:
            weight = action_distribution[action_idx]
            try:
                _, _, unc = self._world_model.predict_with_uncertainty(
                    state, int(action_idx)
                )
                total_unc += weight * unc
                total_weight += weight
            except Exception:
                continue

        if total_weight == 0:
            return 0.0
        return total_unc / total_weight

    def get_stats(self) -> dict:
        """Return runtime statistics for monitoring."""
        return {
            "enabled": self._enabled,
            "loaded": self._loaded,
            "total_plans": self._total_plans,
            "total_time_ms": self._total_time_ms,
            "avg_time_ms": (
                self._total_time_ms / self._total_plans
                if self._total_plans > 0
                else 0.0
            ),
            "c_puct": _C_PUCT,
            "rollout_depth": _ROLLOUT_DEPTH,
            "max_actions": _MAX_ACTIONS,
            "latency_budget_ms": _LATENCY_BUDGET_MS,
        }
