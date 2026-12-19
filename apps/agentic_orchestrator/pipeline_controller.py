"""
Pipeline Controller — 6-stage coordinated runtime state.

Stages: RECON → PLANNING → ATTACK → VALIDATION → RETEST → REPORTING.
"""
import logging
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from apps.api.models.pentest_phase import PentestPhase

logger = logging.getLogger(__name__)


class PipelineStage(str, Enum):
    """Pipeline stages in execution order."""
    RECON = "RECON"
    PLANNING = "PLANNING"
    ATTACK = "ATTACK"
    VALIDATION = "VALIDATION"
    RETEST = "RETEST"
    REPORTING = "REPORTING"
    COMPLETED = "COMPLETED"


class StageExitAction(str, Enum):
    """Decision action for stage exit contract."""
    ADVANCE = "ADVANCE"
    HOLD = "HOLD"
    ESCALATE = "ESCALATE"


# Stage execution order
STAGE_ORDER = [
    PipelineStage.RECON,
    PipelineStage.PLANNING,   # R1-70B generates directed attack plan from recon intelligence
    PipelineStage.ATTACK,
    PipelineStage.VALIDATION,
    PipelineStage.RETEST,
    PipelineStage.REPORTING,
    PipelineStage.COMPLETED,
]

# Agent roles for each stage — must match specializations.py names exactly
_ALL_ATTACK_ROLES = [
    "injection", "xss", "auth", "access_control",
    "api", "infrastructure", "business_logic",
    "advanced_exploits", "scanner", "secrets",
    "ssrf", "file_upload", "privilege_escalation",
    "deserialization", "cache_poisoning", "cms",
    "client_side", "fuzzer", "cloud_security",
    "subdomain_takeover", "waf_bypass", "supply_chain",
    "zero_day_hunter",
    # v93: New deep specialists
    "race_condition", "graphql", "oauth_sso", "websocket",
    # Additional focused passes to hit requested ATTACK=26 specialist slots.
    "scanner", "injection", "xss",
]
_ATTACK_AGENT_COUNT = int(os.getenv("PIPELINE_ATTACK_AGENT_COUNT", str(len(_ALL_ATTACK_ROLES))))
_RECON_AGENT_COUNT = int(os.getenv("PIPELINE_RECON_AGENT_COUNT", "2"))

STAGE_AGENTS = {
    PipelineStage.RECON: ["asset_inventory", "enumerator", "recon"][:_RECON_AGENT_COUNT],
    PipelineStage.PLANNING: [],  # Orchestrator-side LLM call, no agent pods
    PipelineStage.ATTACK: _ALL_ATTACK_ROLES[:_ATTACK_AGENT_COUNT],
    PipelineStage.VALIDATION: [],  # Handled by validator pool
    PipelineStage.RETEST: ["retester"],  # 2-3 instances
    PipelineStage.REPORTING: ["evidence_collector"],
}

# Maximum duration per stage (minutes) — hard timeout
STAGE_MAX_DURATION = {
    PipelineStage.RECON: int(os.getenv("PIPELINE_RECON_DURATION_MIN", "30")),
    PipelineStage.PLANNING: int(os.getenv("PIPELINE_PLANNING_DURATION_MIN", "5")),
    PipelineStage.ATTACK: int(os.getenv("PIPELINE_ATTACK_DURATION_MIN", "240")),
    PipelineStage.VALIDATION: int(os.getenv("PIPELINE_VALIDATION_DURATION_MIN", "60")),
    PipelineStage.RETEST: int(os.getenv("PIPELINE_RETEST_DURATION_MIN", "30")),
    PipelineStage.REPORTING: int(os.getenv("PIPELINE_REPORTING_DURATION_MIN", "10")),
}

# Intent-adaptive stage caps (minutes) used as safety fallback only.
# Primary stage transitions should come from LLM + deterministic guardrails.
INTENT_STAGE_CAPS = {
    "CTF_FLAG": {
        PipelineStage.RECON: int(os.getenv("PIPELINE_CAP_CTF_RECON_MIN", "20")),
        PipelineStage.PLANNING: int(os.getenv("PIPELINE_CAP_CTF_PLANNING_MIN", "10")),
        PipelineStage.ATTACK: int(os.getenv("PIPELINE_CAP_CTF_ATTACK_MIN", "70")),
        PipelineStage.VALIDATION: int(os.getenv("PIPELINE_CAP_CTF_VALIDATION_MIN", "20")),
        PipelineStage.RETEST: int(os.getenv("PIPELINE_CAP_CTF_RETEST_MIN", "15")),
        PipelineStage.REPORTING: int(os.getenv("PIPELINE_CAP_CTF_REPORTING_MIN", "5")),
    },
    "BUG_BOUNTY": {
        PipelineStage.RECON: int(os.getenv("PIPELINE_CAP_BB_RECON_MIN", "30")),
        PipelineStage.PLANNING: int(os.getenv("PIPELINE_CAP_BB_PLANNING_MIN", "10")),
        PipelineStage.ATTACK: int(os.getenv("PIPELINE_CAP_BB_ATTACK_MIN", "180")),
        PipelineStage.VALIDATION: int(os.getenv("PIPELINE_CAP_BB_VALIDATION_MIN", "45")),
        PipelineStage.RETEST: int(os.getenv("PIPELINE_CAP_BB_RETEST_MIN", "45")),
        PipelineStage.REPORTING: int(os.getenv("PIPELINE_CAP_BB_REPORTING_MIN", "15")),
    },
    "CLIENT_COMPLIANCE": {
        PipelineStage.RECON: int(os.getenv("PIPELINE_CAP_CC_RECON_MIN", "45")),
        PipelineStage.PLANNING: int(os.getenv("PIPELINE_CAP_CC_PLANNING_MIN", "15")),
        PipelineStage.ATTACK: int(os.getenv("PIPELINE_CAP_CC_ATTACK_MIN", "240")),
        PipelineStage.VALIDATION: int(os.getenv("PIPELINE_CAP_CC_VALIDATION_MIN", "60")),
        PipelineStage.RETEST: int(os.getenv("PIPELINE_CAP_CC_RETEST_MIN", "60")),
        PipelineStage.REPORTING: int(os.getenv("PIPELINE_CAP_CC_REPORTING_MIN", "30")),
    },
}

# Minimum agents required per stage
STAGE_MIN_AGENTS = {
    PipelineStage.RECON: 1,
    PipelineStage.ATTACK: min(2, _ATTACK_AGENT_COUNT),
    PipelineStage.RETEST: 1,
    PipelineStage.REPORTING: 1,
}

# Number of retest agent instances
RETEST_AGENTS_COUNT = int(os.getenv("PIPELINE_RETEST_AGENTS", "2"))


RECON_PHASES = {
    PentestPhase.INTAKE_AUTHORIZATION,
    PentestPhase.SCOPE_NORMALIZATION,
    PentestPhase.PASSIVE_RECON,
    PentestPhase.ACTIVE_RECON,
    PentestPhase.ENUMERATION,
    PentestPhase.AUTH_MAPPING,
    PentestPhase.SURFACE_MODELING,
}
if hasattr(PentestPhase, "STATIC_ANALYSIS"):
    RECON_PHASES.add(PentestPhase.STATIC_ANALYSIS)
ATTACK_PHASES = {
    PentestPhase.AUTOMATED_SCANNING,
    PentestPhase.EXPLOITABILITY_ANALYSIS,
    PentestPhase.ACTIVE_HUNTING,
}


@dataclass
class StageStatus:
    """Status of a pipeline stage."""
    stage: PipelineStage
    entered_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    agents_launched: List[str] = field(default_factory=list)
    agents_completed: List[str] = field(default_factory=list)
    findings_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def elapsed_minutes(self) -> float:
        if not self.entered_at:
            return 0.0
        now = datetime.now(timezone.utc)
        return (now - self.entered_at).total_seconds() / 60.0

    @property
    def is_timed_out(self) -> bool:
        max_dur = STAGE_MAX_DURATION.get(self.stage, 60)
        return self.elapsed_minutes >= max_dur


@dataclass
class StageExitDecision:
    """Persisted stage exit decision (LLM proposed + deterministic guardrails)."""
    run_id: str
    stage: str
    decision: str
    confidence: float = 0.0
    evidence_refs: List[str] = field(default_factory=list)
    blockers: List[str] = field(default_factory=list)
    next_actions: List[str] = field(default_factory=list)
    reasoning_summary: str = ""
    guardrail_checks: Dict[str, Any] = field(default_factory=dict)
    cap_triggered: bool = False
    source: str = "deterministic"
    decided_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class PipelineController:
    """Projection helper for 6-stage derived pipeline view."""

    def __init__(self, intelligence_store=None):
        self.intel_store = intelligence_store
        self._stage_history: Dict[str, Dict[str, StageStatus]] = {}
        self._last_stage_decisions: Dict[str, StageExitDecision] = {}

    @staticmethod
    def _normalize_intent(intent: Optional[str]) -> str:
        """Normalize engagement intent for cap policy lookup."""
        if not intent:
            return "BUG_BOUNTY"
        value = str(intent).strip().upper()
        if value in {"CTF", "CTF_FLAG", "CTF_HUNTER", "CTF_EXPLOIT"}:
            return "CTF_FLAG"
        if value in {"CLIENT", "CLIENT_COMPLIANCE", "COMPLIANCE"}:
            return "CLIENT_COMPLIANCE"
        return "BUG_BOUNTY"

    def _stage_cap_minutes(self, stage: PipelineStage, intent: Optional[str]) -> int:
        """Get intent-adaptive stage cap (fallback-only safety rail)."""
        normalized = self._normalize_intent(intent)
        per_intent = INTENT_STAGE_CAPS.get(normalized, {})
        cap = per_intent.get(stage)
        if cap is None:
            cap = STAGE_MAX_DURATION.get(stage, 60)
        return max(1, int(cap))

    def _is_stage_cap_exceeded(
        self,
        status: StageStatus,
        stage: PipelineStage,
        intent: Optional[str],
    ) -> bool:
        cap = self._stage_cap_minutes(stage, intent)
        return status.elapsed_minutes >= float(cap)

    def project_stage_from_phase(
        self,
        canonical_phase: Optional[str],
        *,
        has_retest_items: bool = False,
        run_completed: bool = False,
    ) -> PipelineStage:
        """Project canonical phase into pipeline stage view."""
        if run_completed:
            return PipelineStage.COMPLETED
        if not canonical_phase:
            return PipelineStage.RECON
        try:
            phase = PentestPhase(canonical_phase)
        except Exception:
            return PipelineStage.RECON

        if phase in RECON_PHASES:
            return PipelineStage.RECON
        if phase == PentestPhase.CANDIDATE_SYNTHESIS:
            return PipelineStage.PLANNING
        if phase in ATTACK_PHASES:
            return PipelineStage.ATTACK
        if phase == PentestPhase.EVIDENCE_CAPTURE:
            return PipelineStage.VALIDATION
        if phase == PentestPhase.VALIDATION_GATE:
            return PipelineStage.RETEST if has_retest_items else PipelineStage.VALIDATION
        if phase in {PentestPhase.RISK_SCORING, PentestPhase.REPORTING}:
            return PipelineStage.REPORTING
        return PipelineStage.RECON

    def get_current_stage(
        self,
        run_id: str,
        canonical_phase: Optional[str] = None,
        *,
        has_retest_items: bool = False,
        run_completed: bool = False,
    ) -> PipelineStage:
        """
        Get current pipeline stage for a run.

        If canonical phase is provided, projection is derived from that phase and
        persisted in stage cache for observability continuity across restarts.
        """
        if run_completed:
            return PipelineStage.COMPLETED

        # Pipeline stage cache is the execution source-of-truth once a run starts.
        # Canonical phase projection is used as bootstrap/fallback only.
        if self.intel_store:
            stage_data = self.intel_store.get_stage_data(run_id)
            if stage_data:
                stage_str = stage_data.get("stage")
                try:
                    stage = PipelineStage(stage_str)
                    # Restore entered_at from Redis (survives pod restart)
                    entered_at_str = stage_data.get("entered_at")
                    if entered_at_str:
                        self._restore_stage_status(run_id, stage, entered_at_str)
                    return stage
                except (ValueError, TypeError):
                    pass

        if canonical_phase is not None:
            projected = self.project_stage_from_phase(
                canonical_phase,
                has_retest_items=has_retest_items,
                run_completed=False,
            )
            self._restore_stage_status(run_id, projected, datetime.now(timezone.utc).isoformat())
            if self.intel_store:
                self.intel_store.store_stage(run_id, projected.value, {})
            return projected
        return PipelineStage.RECON  # Default to first stage

    def _restore_stage_status(self, run_id: str, stage: PipelineStage, entered_at_str: str):
        """Restore stage status from Redis data (survives pod restarts)."""
        if run_id not in self._stage_history:
            self._stage_history[run_id] = {}
        if stage.value not in self._stage_history[run_id]:
            try:
                entered_at = datetime.fromisoformat(entered_at_str)
                if entered_at.tzinfo is None:
                    entered_at = entered_at.replace(tzinfo=timezone.utc)
                status = StageStatus(stage=stage, entered_at=entered_at)
                # Also restore agent completions from Redis
                if self.intel_store:
                    completions = self.intel_store.get_stage_completions(run_id, stage.value)
                    status.agents_completed = list(completions)
                self._stage_history[run_id][stage.value] = status
            except (ValueError, TypeError) as e:
                logger.warning("Failed to restore stage status for %s: %s", run_id[:8], e)

    def get_stage_status(self, run_id: str, stage: PipelineStage) -> StageStatus:
        """Get the status of a specific stage."""
        if run_id not in self._stage_history:
            self._stage_history[run_id] = {}
        if stage.value not in self._stage_history[run_id]:
            self._stage_history[run_id][stage.value] = StageStatus(stage=stage)
        return self._stage_history[run_id][stage.value]

    def enter_stage(self, run_id: str, stage: PipelineStage, metadata: Dict = None):
        """Mark entry into a pipeline stage.

        Only resets entered_at if this is genuinely a new stage entry (not a
        pod restart loading an already-entered stage from Redis).
        """
        status = self.get_stage_status(run_id, stage)
        if status.entered_at is not None:
            # Stage was already entered — refresh Redis TTL but don't reset timestamp
            if self.intel_store:
                self.intel_store.store_stage(run_id, stage.value, status.metadata)
            logger.info(
                f"Run {run_id[:8]} stage {stage.value} already entered "
                f"{status.elapsed_minutes:.1f} min ago — refreshed Redis TTL"
            )
            return
        status.entered_at = datetime.now(timezone.utc)
        status.metadata = metadata or {}

        if self.intel_store:
            self.intel_store.store_stage(run_id, stage.value, metadata)

        logger.info(f"Run {run_id[:8]} entered pipeline stage: {stage.value}")

    def record_agent_launched(self, run_id: str, stage: PipelineStage, agent_id: str):
        """Record that an agent was launched for this stage."""
        status = self.get_stage_status(run_id, stage)
        if agent_id not in status.agents_launched:
            status.agents_launched.append(agent_id)

    def record_agent_completed(self, run_id: str, stage: PipelineStage, agent_id: str):
        """Record that an agent completed its work for this stage."""
        status = self.get_stage_status(run_id, stage)
        if agent_id not in status.agents_completed:
            status.agents_completed.append(agent_id)

        if self.intel_store:
            self.intel_store.store_agent_completion(run_id, agent_id, stage.value)

    def should_advance(self, run_id: str, current_stage: PipelineStage, **kwargs) -> bool:
        """Check stage advancement based on stage-exit decision contract."""
        decision = self.evaluate_stage_exit(run_id, current_stage, **kwargs)
        return decision.decision == StageExitAction.ADVANCE.value

    def evaluate_stage_exit(
        self,
        run_id: str,
        current_stage: PipelineStage,
        *,
        llm_decision: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> StageExitDecision:
        """
        Evaluate whether a stage should advance.

        Primary model:
        - LLM proposes `ADVANCE|HOLD|ESCALATE` with confidence and rationale.
        - Deterministic guardrails validate readiness and scope safety.
        - Intent-adaptive stage caps are fallback only (exception path).
        """
        status = self.get_stage_status(run_id, current_stage)
        engagement_intent = kwargs.get("engagement_intent")
        cap_exceeded = self._is_stage_cap_exceeded(status, current_stage, engagement_intent)

        llm_action = ""
        llm_conf = 0.0
        llm_reasoning = ""
        evidence_refs = []
        blockers = []
        next_actions = []
        if isinstance(llm_decision, dict):
            llm_action = str(llm_decision.get("decision", "")).strip().upper()
            llm_reasoning = str(llm_decision.get("reasoning_summary", "") or "")
            llm_conf = float(llm_decision.get("confidence") or 0.0)
            evidence_refs = [
                str(x) for x in (llm_decision.get("evidence_refs") or [])
                if x is not None
            ]
            blockers = [
                str(x) for x in (llm_decision.get("blockers") or [])
                if x is not None
            ]
            next_actions = [
                str(x) for x in (llm_decision.get("next_actions") or [])
                if x is not None
            ]

        deterministic_ready = False
        if current_stage == PipelineStage.RECON:
            deterministic_ready = self._check_recon_complete(run_id, status, **kwargs)
            # Recon convergence signals strengthen guardrails.
            mandatory_ok = bool(kwargs.get("mandatory_artifacts_complete", True))
            unresolved_auth = int(kwargs.get("unresolved_auth_prereqs", 0) or 0)
            recon_blockers = int(kwargs.get("recon_blockers_count", 0) or 0)
            novelty_slope = float(kwargs.get("recon_novelty_slope", 0.0) or 0.0)
            if mandatory_ok and unresolved_auth == 0 and recon_blockers == 0 and novelty_slope <= 0.01:
                deterministic_ready = True
        elif current_stage == PipelineStage.PLANNING:
            deterministic_ready = self._check_planning_complete(run_id, status, **kwargs)
        elif current_stage == PipelineStage.ATTACK:
            deterministic_ready = self._check_attack_complete(run_id, status, **kwargs)
        elif current_stage == PipelineStage.VALIDATION:
            deterministic_ready = self._check_validation_complete(run_id, status, **kwargs)
        elif current_stage == PipelineStage.RETEST:
            deterministic_ready = self._check_retest_complete(run_id, status, **kwargs)
        elif current_stage == PipelineStage.REPORTING:
            deterministic_ready = self._check_reporting_complete(run_id, status, **kwargs)

        scope_ok = bool(kwargs.get("scope_ok", True))
        queue_ok = bool(kwargs.get("queue_healthy", True))
        guardrail_checks = {
            "scope_ok": scope_ok,
            "queue_healthy": queue_ok,
            "deterministic_ready": deterministic_ready,
            "cap_exceeded": cap_exceeded,
            "elapsed_minutes": round(status.elapsed_minutes, 2),
            "cap_minutes": self._stage_cap_minutes(current_stage, engagement_intent),
            "engagement_intent": self._normalize_intent(engagement_intent),
        }

        action = StageExitAction.HOLD.value
        source = "deterministic"
        reasoning = "Guardrails held stage."
        if cap_exceeded:
            action = StageExitAction.ADVANCE.value
            source = "safety_cap"
            reasoning = (
                f"Intent-adaptive safety cap exceeded "
                f"({status.elapsed_minutes:.1f}m). Advancing as fallback."
            )
        elif llm_action in {a.value for a in StageExitAction}:
            source = "llm_guarded"
            if llm_action == StageExitAction.ADVANCE.value and deterministic_ready and scope_ok and queue_ok:
                action = StageExitAction.ADVANCE.value
                reasoning = llm_reasoning or "LLM requested advance and guardrails passed."
            elif llm_action == StageExitAction.HOLD.value and deterministic_ready and scope_ok and queue_ok:
                action = StageExitAction.ADVANCE.value
                reasoning = "Deterministic readiness achieved despite LLM hold proposal."
            elif llm_action == StageExitAction.ESCALATE.value and not deterministic_ready:
                action = StageExitAction.ESCALATE.value
                reasoning = llm_reasoning or "LLM requested escalation."
            else:
                action = StageExitAction.HOLD.value
                reasoning = llm_reasoning or "LLM requested hold."
        elif deterministic_ready and scope_ok and queue_ok:
            action = StageExitAction.ADVANCE.value
            reasoning = "Deterministic readiness achieved."

        # Scope/queue guardrails can block advance UNLESS safety cap is exceeded.
        # When cap_exceeded, we MUST advance to prevent infinite stage stall.
        if not scope_ok and action == StageExitAction.ADVANCE.value and not cap_exceeded:
            action = StageExitAction.HOLD.value
            blockers.append("scope_guardrail_failed")
            reasoning = "Scope guardrail blocked stage advance."

        if not queue_ok and action == StageExitAction.ADVANCE.value and not cap_exceeded:
            action = StageExitAction.HOLD.value
            blockers.append("queue_guardrail_failed")
            reasoning = "Queue health guardrail blocked stage advance."

        decision = StageExitDecision(
            run_id=run_id,
            stage=current_stage.value,
            decision=action,
            confidence=llm_conf if source == "llm_guarded" else (1.0 if action == StageExitAction.ADVANCE.value else 0.0),
            evidence_refs=evidence_refs,
            blockers=blockers,
            next_actions=next_actions,
            reasoning_summary=reasoning,
            guardrail_checks=guardrail_checks,
            cap_triggered=cap_exceeded,
            source=source,
        )
        self._last_stage_decisions[run_id] = decision
        if self.intel_store and hasattr(self.intel_store, "store_stage_exit_decision"):
            try:
                self.intel_store.store_stage_exit_decision(run_id, decision.stage, asdict(decision))
            except Exception:
                logger.debug("Failed to persist stage exit decision for run %s", run_id[:8])
        return decision

    def get_last_stage_decision(self, run_id: str) -> Optional[StageExitDecision]:
        """Return cached last decision for observability/debugging."""
        return self._last_stage_decisions.get(run_id)

    def advance_stage(self, run_id: str, current_stage: PipelineStage) -> PipelineStage:
        """Advance to the next pipeline stage."""
        status = self.get_stage_status(run_id, current_stage)
        status.completed_at = datetime.now(timezone.utc)

        current_idx = STAGE_ORDER.index(current_stage)
        if current_idx < len(STAGE_ORDER) - 1:
            next_stage = STAGE_ORDER[current_idx + 1]
        else:
            next_stage = PipelineStage.COMPLETED

        # Skip RETEST if no findings need retesting
        if next_stage == PipelineStage.RETEST:
            retest_items = []
            if self.intel_store:
                retest_items = self.intel_store.get_retest_items(run_id)
            if not retest_items:
                logger.info(f"Run {run_id[:8]} skipping RETEST — no findings need retesting")
                next_stage = PipelineStage.REPORTING

        self.enter_stage(run_id, next_stage)
        logger.info(
            f"Run {run_id[:8]} advanced: {current_stage.value} → {next_stage.value} "
            f"(previous stage took {status.elapsed_minutes:.1f} min)"
        )
        return next_stage

    def get_agents_for_stage(self, stage: PipelineStage) -> List[str]:
        """Get the agent roles that should run in this stage."""
        roles = STAGE_AGENTS.get(stage, [])
        if stage == PipelineStage.RETEST:
            # Multiple retest instances
            return [f"retester_{i}" for i in range(RETEST_AGENTS_COUNT)]
        return roles

    # ── Gate Checks ──

    def _check_recon_complete(self, run_id: str, status: StageStatus, **kwargs) -> bool:
        """RECON is complete when recon evidence converges and minimum agent work finished."""
        expected = len(STAGE_AGENTS[PipelineStage.RECON])
        completed = len(status.agents_completed)
        min_agents = STAGE_MIN_AGENTS.get(PipelineStage.RECON, 2)
        if completed < min_agents:
            return False

        # Recon convergence inputs supplied by SwarmManager guardrail snapshot.
        mandatory_ok = bool(kwargs.get("mandatory_artifacts_complete", True))
        unresolved_auth = int(kwargs.get("unresolved_auth_prereqs", 0) or 0)
        blockers = int(kwargs.get("recon_blockers_count", 0) or 0)
        novelty_slope = float(kwargs.get("recon_novelty_slope", 1.0) or 0.0)
        if mandatory_ok and unresolved_auth == 0 and blockers == 0 and novelty_slope <= 0.01:
            logger.info(
                "Run %s RECON complete: %d/%d agents, convergence reached "
                "(novelty_slope=%.4f, blockers=%d, unresolved_auth=%d)",
                run_id[:8], completed, expected, novelty_slope, blockers, unresolved_auth,
            )
            return True
        return False

    def _check_planning_complete(self, run_id: str, status: StageStatus, **kwargs) -> bool:
        """PLANNING is complete when the attack plan is stored."""
        if self.intel_store:
            plan = self.intel_store.get_attack_plan(run_id)
            if plan and plan.total_items > 0:
                return True
        # Also check via kwargs
        return kwargs.get("plan_created", False)

    def _check_attack_complete(self, run_id: str, status: StageStatus, **kwargs) -> bool:
        """ATTACK is complete when all plan items executed or enough findings exist."""
        findings_count = kwargs.get("findings_count", 0)

        # Check if all agents completed
        expected = len(STAGE_AGENTS[PipelineStage.ATTACK])
        completed = len(status.agents_completed)
        if completed >= expected:
            return True

        # Don't advance early based on findings count — let agents run the full duration
        # INFO-level nuclei detections inflated the count and killed ATTACK prematurely

        # If plan items are all done
        if self.intel_store:
            plan = self.intel_store.get_attack_plan(run_id)
            if plan:
                completed_items = sum(
                    1 for item in plan.priority_targets
                    if item.status in ("completed", "skipped")
                )
                if completed_items >= plan.total_items:
                    return True

        return False

    def _check_validation_complete(self, run_id: str, status: StageStatus, **kwargs) -> bool:
        """VALIDATION is complete when all PENDING findings are processed."""
        pending_count = kwargs.get("pending_findings_count", 0)
        if pending_count == 0 and status.elapsed_minutes > 1.0:
            return True
        return False

    def _check_retest_complete(self, run_id: str, status: StageStatus, **kwargs) -> bool:
        """RETEST is complete when all retests are done."""
        completed = len(status.agents_completed)
        if completed >= 1:
            return True
        return False

    def _check_reporting_complete(self, run_id: str, status: StageStatus, **kwargs) -> bool:
        """REPORTING is complete when the report agent finishes."""
        if kwargs.get("report_generated", False):
            return True
        return len(status.agents_completed) >= 1
