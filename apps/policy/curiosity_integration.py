"""
VEXT Brain - Curiosity Integration

Wires ICM (Intrinsic Curiosity Module) and RND v2 (Random Network
Distillation) into the agent runtime to provide exploration bonuses.

The CuriosityEngine blends both modules adaptively: ICM captures
action-dependent novelty while RND captures state-visit novelty.
An EMA-based alpha adapts the blend toward whichever module is
contributing more to actual finding discovery.

Feeds into:
  - hybrid_decider.py UtilityScorer (novelty term)
  - meta-strategist dispatch priority

Feature flags:
  VEXT_CURIOSITY_ENABLED:  Master switch (default false)
  VEXT_CURIOSITY_TYPE:     "blend" (default), "rnd", "icm"
  VEXT_CURIOSITY_ALPHA:    Initial blend weight for ICM (default 0.5)
  VEXT_CURIOSITY_CHECKPOINT_PATH: Local or S3 path for saved weights

Usage:
    engine = CuriosityEngine()
    bonus = engine.compute_bonus(state, action=3, next_state=next_s)
    novelty = engine.get_novelty_score(state)
"""

import logging
import os
import tempfile
from typing import Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ── Feature Flags ────────────────────────────────────────────────────────────

CURIOSITY_ENABLED = os.getenv("VEXT_CURIOSITY_ENABLED", "false").lower() in ("true", "1")
CURIOSITY_TYPE = os.getenv("VEXT_CURIOSITY_TYPE", "blend").lower()
INITIAL_ALPHA = float(os.getenv("VEXT_CURIOSITY_ALPHA", "0.5"))
CHECKPOINT_PATH = os.getenv("VEXT_CURIOSITY_CHECKPOINT_PATH", "")

# Phase-aligned decay constants
TOTAL_PHASES = 15
FULL_BONUS_PHASES = 5      # phases 1-5 get full bonus
HALF_BONUS_PHASES = 10     # phases 6-10 get ~50%
# phases 11-15 taper to ~20%

# EMA smoothing for alpha adaptation
ALPHA_EMA_RATE = 0.05
ALPHA_MIN = 0.1
ALPHA_MAX = 0.9

# State/action dimensions matching existing modules
STATE_DIM = 205
NUM_ACTIONS = 50


class CuriosityEngine:
    """
    Blended curiosity engine combining ICM and RND exploration bonuses.

    Lazy-loads both modules on first use. Adapts the blend ratio based
    on which module's high-bonus actions lead to actual findings.
    """

    def __init__(self) -> None:
        self._icm = None
        self._rnd = None
        self._loaded = False
        self._alpha = INITIAL_ALPHA

        # Finding attribution counters for adaptive alpha
        self._icm_findings = 0
        self._rnd_findings = 0

        # Stats tracking
        self._total_bonuses = 0
        self._total_updates = 0
        self._cumulative_icm_bonus = 0.0
        self._cumulative_rnd_bonus = 0.0

    # ── Lazy Loading ─────────────────────────────────────────────────────

    def _load(self) -> None:
        """Create ICM and RND modules, optionally loading checkpoints."""
        if self._loaded:
            return

        if not CURIOSITY_ENABLED:
            logger.debug("Curiosity engine disabled via VEXT_CURIOSITY_ENABLED")
            return

        try:
            from ml.rl.icm_curiosity import ICMCuriosity
            from ml.rl.rnd_v2 import RNDv2

            need_icm = CURIOSITY_TYPE in ("blend", "icm")
            need_rnd = CURIOSITY_TYPE in ("blend", "rnd")

            if need_icm:
                self._icm = ICMCuriosity(state_dim=STATE_DIM, num_actions=NUM_ACTIONS)
                logger.info("ICM module initialized (state_dim=%d, actions=%d)", STATE_DIM, NUM_ACTIONS)

            if need_rnd:
                self._rnd = RNDv2(state_dim=STATE_DIM)
                logger.info("RND v2 module initialized (state_dim=%d)", STATE_DIM)

            self._maybe_load_checkpoint()
            self._loaded = True
            logger.info(
                "CuriosityEngine loaded: type=%s, alpha=%.2f",
                CURIOSITY_TYPE, self._alpha,
            )

        except ImportError as exc:
            logger.warning("Could not import curiosity modules: %s", exc)
            self._loaded = False
        except Exception:
            logger.exception("Failed to initialize curiosity engine")
            self._loaded = False

    def _maybe_load_checkpoint(self) -> None:
        """Load saved weights from local path or S3."""
        if not CHECKPOINT_PATH:
            return

        try:
            if CHECKPOINT_PATH.startswith("s3://"):
                self._load_from_s3(CHECKPOINT_PATH)
            else:
                self._load_from_local(CHECKPOINT_PATH)
            logger.info("Loaded curiosity checkpoint from %s", CHECKPOINT_PATH)
        except FileNotFoundError:
            logger.info("No checkpoint found at %s, using random init", CHECKPOINT_PATH)
        except Exception:
            logger.exception("Failed to load checkpoint from %s", CHECKPOINT_PATH)

    def _load_from_s3(self, s3_uri: str) -> None:
        """Download checkpoint from S3 and load weights."""
        import boto3

        parts = s3_uri.replace("s3://", "").split("/", 1)
        bucket, key_prefix = parts[0], parts[1]
        s3 = boto3.client("s3", region_name="us-east-1")

        with tempfile.TemporaryDirectory() as tmpdir:
            if self._icm is not None:
                icm_key = f"{key_prefix}/icm_weights.npz"
                icm_path = os.path.join(tmpdir, "icm_weights.npz")
                try:
                    s3.download_file(bucket, icm_key, icm_path)
                    self._icm.load(icm_path)
                except s3.exceptions.ClientError:
                    logger.debug("No ICM checkpoint at s3://%s/%s", bucket, icm_key)

            if self._rnd is not None:
                rnd_key = f"{key_prefix}/rnd_weights.npz"
                rnd_path = os.path.join(tmpdir, "rnd_weights.npz")
                try:
                    s3.download_file(bucket, rnd_key, rnd_path)
                    self._rnd.load(rnd_path)
                except s3.exceptions.ClientError:
                    logger.debug("No RND checkpoint at s3://%s/%s", bucket, rnd_key)

    def _load_from_local(self, base_path: str) -> None:
        """Load weights from local filesystem."""
        if self._icm is not None:
            icm_path = os.path.join(base_path, "icm_weights.npz")
            if os.path.exists(icm_path):
                self._icm.load(icm_path)

        if self._rnd is not None:
            rnd_path = os.path.join(base_path, "rnd_weights.npz")
            if os.path.exists(rnd_path):
                self._rnd.load(rnd_path)

    # ── Core API ─────────────────────────────────────────────────────────

    def compute_bonus(
        self,
        state: np.ndarray,
        action: Optional[int] = None,
        next_state: Optional[np.ndarray] = None,
    ) -> float:
        """
        Compute blended curiosity bonus.

        For ICM, action and next_state are required. If not provided,
        falls back to RND-only bonus regardless of CURIOSITY_TYPE.

        Returns:
            Curiosity bonus in [0, inf). 0.0 if engine is disabled.
        """
        self._load()
        if not self._loaded:
            return 0.0

        icm_bonus = 0.0
        rnd_bonus = 0.0
        alpha = self.get_alpha()

        # ICM bonus (needs action + next_state)
        if self._icm is not None and action is not None and next_state is not None:
            try:
                icm_bonus = self._icm.compute_intrinsic_reward(state, action, next_state)
            except Exception:
                logger.debug("ICM bonus computation failed", exc_info=True)
                icm_bonus = 0.0

        # RND bonus (state-only)
        if self._rnd is not None:
            try:
                rnd_bonus = self._rnd.compute_bonus(state)
            except Exception:
                logger.debug("RND bonus computation failed", exc_info=True)
                rnd_bonus = 0.0

        # Blend according to type
        if CURIOSITY_TYPE == "icm":
            bonus = icm_bonus
        elif CURIOSITY_TYPE == "rnd":
            bonus = rnd_bonus
        else:
            # If ICM inputs are missing, use RND only
            if action is None or next_state is None:
                bonus = rnd_bonus
            else:
                bonus = alpha * icm_bonus + (1.0 - alpha) * rnd_bonus

        # Track stats
        self._total_bonuses += 1
        self._cumulative_icm_bonus += icm_bonus
        self._cumulative_rnd_bonus += rnd_bonus

        return float(max(0.0, bonus))

    def get_novelty_score(self, state: np.ndarray) -> float:
        """
        RND-only novelty score. No action needed, suitable for
        state-level novelty ranking (e.g., dispatch priority).

        Returns:
            Novelty score >= 0. 0.0 if engine is disabled.
        """
        self._load()
        if not self._loaded or self._rnd is None:
            return 0.0

        try:
            return float(max(0.0, self._rnd.compute_bonus(state)))
        except Exception:
            logger.debug("RND novelty computation failed", exc_info=True)
            return 0.0

    def update(
        self,
        state: np.ndarray,
        action: int,
        next_state: np.ndarray,
    ) -> None:
        """
        Update both ICM and RND models with a new transition.

        ICM updates happen inside compute_intrinsic_reward, so we
        only need to explicitly update RND here.
        """
        self._load()
        if not self._loaded:
            return

        try:
            # RND predictor update (batch of 1)
            if self._rnd is not None:
                self._rnd.update(np.array([state, next_state]))

            # ICM updates implicitly during compute_intrinsic_reward,
            # but if compute_bonus was not called, force an update
            if self._icm is not None:
                self._icm.compute_intrinsic_reward(state, action, next_state)

            self._total_updates += 1
        except Exception:
            logger.debug("Curiosity model update failed", exc_info=True)

    # ── Phase-Aligned Decay ──────────────────────────────────────────────

    def get_phase_decay(self, phase_index: int) -> float:
        """
        Return a multiplicative decay factor for the curiosity bonus
        based on the current pentest phase.

        Phases 1-5  (recon/enum):       full bonus (1.0 - 0.67)
        Phases 6-10 (scan/exploit):     ~50% bonus (0.60 - 0.33)
        Phases 11-15 (validate/report): ~20% bonus (0.27 - 0.0)

        The decay is linear: factor = max(0.0, 1.0 - phase_index / 15)
        with phase_index clamped to [0, 14].
        """
        clamped = max(0, min(phase_index, TOTAL_PHASES - 1))
        return max(0.0, 1.0 - clamped / TOTAL_PHASES)

    # ── Adaptive Alpha ───────────────────────────────────────────────────

    def get_alpha(self) -> float:
        """
        Return current ICM blend weight, adapted via finding attribution.

        Alpha represents the fraction of the blended bonus attributed
        to ICM. Moves toward whichever module is producing more findings
        via exponential moving average.
        """
        return self._alpha

    def record_finding_source(self, source: str) -> None:
        """
        Record that a finding was discovered while a particular module
        had the dominant bonus. Call with "icm" or "rnd".

        Adapts alpha via EMA so future blends favor the productive module.
        """
        source = source.lower().strip()
        if source == "icm":
            self._icm_findings += 1
            # Nudge alpha toward 1.0 (more ICM)
            self._alpha = self._alpha + ALPHA_EMA_RATE * (1.0 - self._alpha)
        elif source == "rnd":
            self._rnd_findings += 1
            # Nudge alpha toward 0.0 (more RND)
            self._alpha = self._alpha - ALPHA_EMA_RATE * self._alpha
        else:
            logger.warning("Unknown curiosity source: %s (expected 'icm' or 'rnd')", source)
            return

        # Clamp to avoid degenerate blend
        self._alpha = max(ALPHA_MIN, min(ALPHA_MAX, self._alpha))
        logger.debug(
            "Curiosity alpha adapted: %.3f (icm_findings=%d, rnd_findings=%d)",
            self._alpha, self._icm_findings, self._rnd_findings,
        )

    # ── Status ───────────────────────────────────────────────────────────

    def is_loaded(self) -> bool:
        """Return True if curiosity modules are initialized and ready."""
        return self._loaded

    def get_stats(self) -> Dict:
        """Return diagnostic stats for logging and telemetry."""
        stats: Dict = {
            "enabled": CURIOSITY_ENABLED,
            "loaded": self._loaded,
            "type": CURIOSITY_TYPE,
            "alpha": round(self._alpha, 4),
            "icm_findings": self._icm_findings,
            "rnd_findings": self._rnd_findings,
            "total_bonuses": self._total_bonuses,
            "total_updates": self._total_updates,
            "avg_icm_bonus": round(
                self._cumulative_icm_bonus / max(self._total_bonuses, 1), 6
            ),
            "avg_rnd_bonus": round(
                self._cumulative_rnd_bonus / max(self._total_bonuses, 1), 6
            ),
        }

        if self._icm is not None:
            stats["icm"] = self._icm.get_stats()
        if self._rnd is not None:
            stats["rnd"] = self._rnd.get_stats()

        return stats
