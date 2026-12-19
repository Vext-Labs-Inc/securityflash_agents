"""
VEXT Brain - Options Framework Integration

Wires the hierarchical Options Framework (Option-Critic architecture) into the
VEXT agent runtime.  Two-level hierarchy:

  1. **Inter-option policy** selects a macro-action (e.g. "sqli_probe",
     "auth_bypass") that persists for multiple timesteps.
  2. **Intra-option policy** drives individual tool choices within the
     selected macro-action.
  3. **Termination function** fires when the sub-goal is achieved, max steps
     reached (20), or no progress detected for 3 consecutive steps.

Option composition via OPTION_CHAINS allows sequential macro-actions
(e.g. auth_bypass → sqli_probe).  Cross-target transfer boosts initiation
probabilities for options that succeeded on targets with similar tech stacks.

Feature flag: VEXT_OPTIONS_ENABLED (default false)
"""

import io
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ── Feature Flag ─────────────────────────────────────────────────────────────

OPTIONS_ENABLED = os.getenv("VEXT_OPTIONS_ENABLED", "false").lower() in ("true", "1")

# ── S3 / Local Checkpoint ────────────────────────────────────────────────────

_S3_BUCKET = "vext-ml-artifacts"
_S3_KEY = "models/vext-brain-v1/options_framework.npz"
_LOCAL_PATH = "models/vext-brain-v1/options_framework.npz"

# ── Option Execution Limits ──────────────────────────────────────────────────

_MAX_STEPS_PER_OPTION = 20
_NO_PROGRESS_LIMIT = 3

# ── Option Chains ────────────────────────────────────────────────────────────
# Sequential macro-action compositions.  Keys are chain names, values are
# ordered lists of option indices (matching OPTION_NAMES in options_framework).

OPTION_CHAINS: Dict[str, List[int]] = {
    "auth_then_sqli": [4, 0],       # auth_bypass → sqli_probe
    "recon_then_fuzz": [5, 6],      # recon_deep  → fuzz_params
    "waf_then_exploit": [7, 9],     # waf_bypass  → exploit_chain
}

# Reverse lookup: option_id → list of (chain_name, position) entries
_OPTION_TO_CHAINS: Dict[int, List[Tuple[str, int]]] = {}
for _chain_name, _chain_ids in OPTION_CHAINS.items():
    for _pos, _oid in enumerate(_chain_ids):
        _OPTION_TO_CHAINS.setdefault(_oid, []).append((_chain_name, _pos))

# Outcome labels that count as "success" for chain advancement
_SUCCESS_OUTCOMES = {"success", "finding", "bypass", "confirmed"}


# ── Data Classes ─────────────────────────────────────────────────────────────

@dataclass
class OptionSelection:
    """Result of the inter-option policy."""

    option_id: int
    option_name: str
    is_new: bool          # True if a fresh option was just selected
    steps_in_option: int  # steps executed so far in this option


@dataclass
class _OptionRunState:
    """Internal bookkeeping for the currently executing option."""

    option_id: int = -1
    steps: int = 0
    cumulative_reward: float = 0.0
    last_rewards: List[float] = field(default_factory=list)
    started_at: float = 0.0


# ── Transfer Prior Parameters ────────────────────────────────────────────────

_TRANSFER_ALPHA = 0.3       # blend weight toward prior
_MIN_SIMILARITY = 0.1       # below this, no transfer applied
_DEFAULT_SUCCESS_RATE = 0.5  # neutral prior per option


# ── OptionsRuntime ───────────────────────────────────────────────────────────

class OptionsRuntime:
    """
    Runtime wrapper around ``ml.rl.options_framework.OptionsFramework``.

    Manages lazy loading, feature-flag gating, option lifecycle (selection,
    action, termination), chain composition, cross-target transfer, and
    online updates.
    """

    def __init__(self) -> None:
        self._framework = None  # type: ignore[assignment]
        self._loaded = False
        self._enabled = OPTIONS_ENABLED
        self._run_state = _OptionRunState()

        # Per-option success counts for transfer priors
        self._option_successes: np.ndarray = np.zeros(10, dtype=np.float32)
        self._option_attempts: np.ndarray = np.zeros(10, dtype=np.float32)

        # Telemetry
        self._total_selections = 0
        self._total_terminations = 0
        self._load_time_ms: float = 0.0

    # ── Loading ──────────────────────────────────────────────────────────

    def _load(self) -> None:
        """Load OptionsFramework checkpoint from S3, falling back to local."""
        if self._loaded:
            return

        from ml.rl.options_framework import OptionsFramework, OPTION_NAMES  # noqa: F811

        t0 = time.monotonic()
        self._framework = OptionsFramework()

        checkpoint_loaded = False

        # Try S3 first
        try:
            import boto3
            s3 = boto3.client("s3", region_name="us-east-1")
            resp = s3.get_object(Bucket=_S3_BUCKET, Key=_S3_KEY)
            buf = io.BytesIO(resp["Body"].read())
            self._framework.load(buf)  # type: ignore[arg-type]
            checkpoint_loaded = True
            logger.info("Options framework loaded from s3://%s/%s", _S3_BUCKET, _S3_KEY)
        except Exception as exc:
            logger.debug("S3 load failed (%s), trying local path", exc)

        # Fallback to local file
        if not checkpoint_loaded and os.path.isfile(_LOCAL_PATH):
            try:
                self._framework.load(_LOCAL_PATH)
                checkpoint_loaded = True
                logger.info("Options framework loaded from %s", _LOCAL_PATH)
            except Exception as exc:
                logger.warning("Local checkpoint load failed: %s", exc)

        if not checkpoint_loaded:
            logger.info(
                "No options checkpoint found — using randomly initialised weights"
            )

        self._loaded = True
        self._load_time_ms = (time.monotonic() - t0) * 1000
        logger.info("Options framework ready (%.1f ms)", self._load_time_ms)

    # ── Inter-Option Policy ──────────────────────────────────────────────

    def select_option(self, state: np.ndarray) -> OptionSelection:
        """
        Select a macro-action using the inter-option policy.

        If a current option is still active and has not terminated, this
        returns the same option (``is_new=False``).  Otherwise a new option
        is sampled from the inter-option distribution.
        """
        if not self._enabled:
            return OptionSelection(
                option_id=0, option_name="sqli_probe",
                is_new=True, steps_in_option=0,
            )

        self._ensure_loaded()

        from ml.rl.options_framework import OPTION_NAMES

        previous_option = self._run_state.option_id

        # Delegate to framework (handles continuation vs. new selection)
        option_id = self._framework.select_option(state)

        is_new = option_id != previous_option or self._run_state.option_id == -1
        if is_new:
            self._run_state = _OptionRunState(
                option_id=option_id,
                steps=0,
                cumulative_reward=0.0,
                last_rewards=[],
                started_at=time.monotonic(),
            )
            self._total_selections += 1
            logger.info(
                "Selected NEW option %d (%s)",
                option_id,
                OPTION_NAMES[option_id] if option_id < len(OPTION_NAMES) else f"option_{option_id}",
            )

        return OptionSelection(
            option_id=option_id,
            option_name=(
                OPTION_NAMES[option_id]
                if option_id < len(OPTION_NAMES)
                else f"option_{option_id}"
            ),
            is_new=is_new,
            steps_in_option=self._run_state.steps,
        )

    # ── Intra-Option Policy ──────────────────────────────────────────────

    def get_action_for_option(self, state: np.ndarray, option_id: int) -> int:
        """
        Get the next low-level action from the intra-option policy.

        Increments the step counter for the active option.
        """
        if not self._enabled:
            return 0

        self._ensure_loaded()

        action = self._framework.get_action(state, option_id)
        self._run_state.steps += 1
        return action

    # ── Termination ──────────────────────────────────────────────────────

    def should_terminate_option(self, state: np.ndarray) -> bool:
        """
        Check whether the current option should terminate.

        Termination fires when ANY of:
        - The framework's learned termination function says yes
        - Max steps per option reached (20)
        - No progress for 3 consecutive steps (all recent rewards <= 0)
        """
        if not self._enabled:
            return True

        self._ensure_loaded()

        option_id = self._run_state.option_id
        if option_id < 0:
            return True

        # Hard cap on steps
        if self._run_state.steps >= _MAX_STEPS_PER_OPTION:
            logger.info(
                "Option %d terminated: max steps (%d) reached",
                option_id, _MAX_STEPS_PER_OPTION,
            )
            self._total_terminations += 1
            return True

        # No-progress check: last N rewards all <= 0
        recent = self._run_state.last_rewards[-_NO_PROGRESS_LIMIT:]
        if (
            len(recent) >= _NO_PROGRESS_LIMIT
            and all(r <= 0.0 for r in recent)
        ):
            logger.info(
                "Option %d terminated: no progress for %d steps",
                option_id, _NO_PROGRESS_LIMIT,
            )
            self._total_terminations += 1
            return True

        # Learned termination function
        should_term = self._framework.should_terminate(state, option_id)
        if should_term:
            logger.info("Option %d terminated: learned termination fired", option_id)
            self._total_terminations += 1
        return should_term

    # ── Online Update ────────────────────────────────────────────────────

    def update_from_execution(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """
        Feed an (s, a, r, s', done) transition into the framework for
        online learning.  Also tracks cumulative reward and per-option
        success rates for transfer priors.
        """
        if not self._enabled or not self._loaded:
            return

        option_id = self._run_state.option_id
        if option_id < 0:
            return

        # Track reward history for no-progress detection
        self._run_state.last_rewards.append(reward)
        self._run_state.cumulative_reward += reward

        # Check if option terminates on this transition
        terminated = self.should_terminate_option(next_state)

        self._framework.update(
            state, option_id, action, reward, next_state, done, terminated,
        )

        # Update success tracking when option completes
        if terminated or done:
            self._option_attempts[option_id] += 1
            if self._run_state.cumulative_reward > 0:
                self._option_successes[option_id] += 1

    # ── Option Chains ────────────────────────────────────────────────────

    def get_chain_recommendation(
        self, current_option: int, outcome: str
    ) -> Optional[int]:
        """
        Given the current option and its outcome, suggest the next option
        in any matching chain.

        Returns ``None`` if the current option is not part of a chain, the
        chain is already complete, or the outcome does not warrant
        advancement (i.e. outcome not in success set).
        """
        if outcome.lower() not in _SUCCESS_OUTCOMES:
            return None

        entries = _OPTION_TO_CHAINS.get(current_option, [])
        for chain_name, position in entries:
            chain = OPTION_CHAINS[chain_name]
            next_pos = position + 1
            if next_pos < len(chain):
                next_option = chain[next_pos]
                logger.info(
                    "Chain '%s' recommends option %d after option %d (outcome=%s)",
                    chain_name, next_option, current_option, outcome,
                )
                return next_option

        return None

    # ── Cross-Target Transfer ────────────────────────────────────────────

    def compute_transfer_prior(
        self, tech_stack_similarity: float
    ) -> np.ndarray:
        """
        Compute modified option initiation probabilities based on past
        success rates and target similarity.

        When ``tech_stack_similarity`` is high, the prior is strongly shaped
        by historical success rates on similar targets.  When low (below
        ``_MIN_SIMILARITY``), returns a uniform distribution.

        Returns:
            ndarray of shape (n_options,) summing to 1.0
        """
        n = len(self._option_successes)

        if tech_stack_similarity < _MIN_SIMILARITY:
            return np.ones(n, dtype=np.float32) / n

        # Empirical success rates (Laplace-smoothed)
        success_rates = (self._option_successes + 1.0) / (
            self._option_attempts + 2.0
        )

        # Blend toward empirical rates based on similarity
        blend = _TRANSFER_ALPHA * min(tech_stack_similarity, 1.0)
        uniform = np.ones(n, dtype=np.float32) / n
        prior = (1.0 - blend) * uniform + blend * success_rates

        # Normalise to valid probability distribution
        prior = np.maximum(prior, 1e-6)
        prior /= prior.sum()

        return prior

    # ── Accessors ────────────────────────────────────────────────────────

    def get_current_option_name(self) -> Optional[str]:
        """Return the name of the currently active option, or None."""
        if self._run_state.option_id < 0:
            return None

        from ml.rl.options_framework import OPTION_NAMES

        oid = self._run_state.option_id
        if oid < len(OPTION_NAMES):
            return OPTION_NAMES[oid]
        return f"option_{oid}"

    def is_loaded(self) -> bool:
        """True if the framework checkpoint has been loaded."""
        return self._loaded

    def get_stats(self) -> Dict:
        """Aggregate runtime statistics."""
        stats: Dict = {
            "enabled": self._enabled,
            "loaded": self._loaded,
            "load_time_ms": round(self._load_time_ms, 1),
            "total_selections": self._total_selections,
            "total_terminations": self._total_terminations,
            "current_option": self._run_state.option_id,
            "current_option_name": self.get_current_option_name(),
            "steps_in_option": self._run_state.steps,
            "cumulative_reward": round(self._run_state.cumulative_reward, 4),
        }

        # Per-option success rates
        from ml.rl.options_framework import OPTION_NAMES

        for i, name in enumerate(OPTION_NAMES):
            attempts = int(self._option_attempts[i])
            successes = int(self._option_successes[i])
            stats[f"option_{name}_attempts"] = attempts
            stats[f"option_{name}_successes"] = successes
            stats[f"option_{name}_rate"] = (
                round(successes / attempts, 3) if attempts > 0 else 0.0
            )

        # Merge framework-level stats if loaded
        if self._loaded and self._framework is not None:
            fw_stats = self._framework.get_stats()
            stats["framework"] = fw_stats

        return stats

    # ── Internals ────────────────────────────────────────────────────────

    def _ensure_loaded(self) -> None:
        """Lazy-load the framework on first real call."""
        if not self._loaded:
            self._load()
