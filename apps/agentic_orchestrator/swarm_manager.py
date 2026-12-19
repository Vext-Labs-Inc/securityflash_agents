"""
SwarmManager - Multi-Agent Orchestration for VEXT Security Platform.
# Build trigger: 2026-02-09 v12c - Phase-filtered dispatch (only current-phase tasks dispatched)

Implements the controlled multi-agent swarm flow with 15-phase lifecycle:
1. Intake Authorization → Scope Normalization → Passive Recon
2. Active Recon → Enumeration → Auth Mapping → Surface Modeling
3. Automated Scanning → Candidate Synthesis → Exploitability Analysis
4. Active Hunting → Evidence Capture → Validation Gate
5. Risk Scoring → Reporting

Security Controls:
- Phase-gated progression (sequential phase advancement)
- Scope policy enforced at every step
- Approval gates for high-risk actions
- Coverage metrics for stop conditions
- Full audit trail via run_phase_events
"""
import asyncio
import json
import logging
import os
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID, uuid4

from sqlalchemy.orm import Session
from sqlalchemy import and_, or_, text as sa_text

from apps.api.db.session import SessionLocal
from apps.api.models.run import Run, RunStatus
from apps.api.models.engagement_intent import EngagementIntent
from apps.api.models.scope import Scope
from apps.api.models.swarm_models import (
    ScopePolicy,
    CandidateFinding,
    ValidationBundle,
    ValidatedFinding,
    RunGraphAsset,
    CoverageMetrics,
    ScopeViolation,
    SwarmTaskEnhanced,
    ApprovalTier,
    CandidateFindingStatus,
    ValidationStatus,
    AssetType,
)
from apps.agentic_orchestrator.command_registry import (
    COMMAND_CONTRACTS,
    CommandCategory,
    validate_command_input,
    validate_scope_for_command,
)
from apps.agentic_orchestrator.k8s_jobs import (
    cleanup_run_pods,
    launch_agent_pod,
    launch_operator_agent_pod,
)
from apps.api.models.pentest_phase import PentestPhase, REQUIRED_PHASES
from apps.agentic_orchestrator.phase_config import (
    PHASE_ORDER,
    AUTO_ADVANCE_PHASES,
    API_SERVICE_PHASES,
    LLM_REASONING_PHASES,
    PHASE_TASK_MAP,
    PHASE_CHAIN_MAP,
    PHASE_STANDALONE_COMMANDS,
    PHASE_PRIORITIES,
    PHASE_COMPLETION_CRITERIA,
    get_next_phase,
    get_phase_index,
)
from apps.agentic_orchestrator.phase_controller import PhaseController
from apps.agentic_orchestrator.context_assembler import ContextAssembler
from apps.agentic_orchestrator.division_commander import DivisionCommander
from apps.agentic_orchestrator.intel_processor import IntelProcessor
from apps.agentic_orchestrator.rate_limiter import DistributedRateLimiter
from apps.agentic_orchestrator.role_scheduler import RoleScheduler
from apps.unified_agent.finding_quality_gate import (
    BUG_BOUNTY_STRICT,
    CLIENT_COMPLIANCE,
    CTF_EXPLOIT,
    evaluate_finding_for_persistence,
    infer_profile,
)

logger = logging.getLogger(__name__)


class SwarmManager:
    """
    Orchestrates the multi-agent security testing workflow.

    Responsibilities:
    - Build and validate scope policies
    - Create and dispatch tasks to specialized agents
    - Track coverage metrics
    - Enforce stop conditions
    - Route findings through validation
    - Manage approval gates
    """

    def __init__(
        self,
        poll_interval_sec: float = 5.0,
        max_concurrent_tools: int = 6,
        max_concurrent_browsers: int = 3,
        max_concurrent_validators: int = 2,
        runs_namespace: str = "vext-runs",
        agent_image: str = None,
        operator_image: str = None,
        validator_image: str = None,
        max_pods_per_minute: int = 0,
    ):
        self.poll_interval_sec = poll_interval_sec
        self.max_concurrent_tools = max_concurrent_tools
        self.max_concurrent_browsers = max_concurrent_browsers
        self.max_concurrent_validators = max_concurrent_validators
        self.runs_namespace = runs_namespace
        self.agent_image = agent_image or "123456789012.dkr.ecr.us-east-1.amazonaws.com/vext/agent:latest"
        self.operator_image = operator_image or "123456789012.dkr.ecr.us-east-1.amazonaws.com/vext/operator:latest"
        self.validator_image = validator_image or "123456789012.dkr.ecr.us-east-1.amazonaws.com/vext/validator:latest"

        self._running = False
        self._orchestrator_id = str(uuid4())[:8]
        self._phase_controller = PhaseController(self._orchestrator_id)

        # Multi-pod dispatch: track next agent_index per run
        self._agent_indices: Dict[str, int] = {}
        self._max_agents_per_run = int(os.environ.get("AGENTS_PER_RUN", "15"))
        self._max_concurrent_runs = int(os.environ.get("MAX_CONCURRENT_RUNS", "3"))
        env_name = (os.environ.get("ENV") or os.environ.get("ENVIRONMENT") or "").strip().lower()
        self._is_production = env_name in {"prod", "production"}
        self._run_profile_selector = (
            os.environ.get("ORCHESTRATOR_RUN_PROFILE_SELECTOR", "ALL").strip().upper() or "ALL"
        )
        if self._run_profile_selector not in {"ALL", "NON_CTF", "CTF_HUNTER"}:
            logger.warning(
                "Invalid ORCHESTRATOR_RUN_PROFILE_SELECTOR=%s, defaulting to ALL",
                self._run_profile_selector,
            )
            self._run_profile_selector = "ALL"
        if self._run_profile_selector != "ALL":
            if self._is_production:
                raise RuntimeError(
                    "ORCHESTRATOR_RUN_PROFILE_SELECTOR must be ALL in production. "
                    "Canonical runtime handles all intents."
                )
            if os.environ.get("ALLOW_LEGACY_PROFILE_SELECTOR_NON_PROD", "false").lower() not in ("true", "1", "yes"):
                logger.warning(
                    "Legacy profile selector '%s' disabled outside prod; forcing ALL",
                    self._run_profile_selector,
                )
                self._run_profile_selector = "ALL"

        # Tenant filter: if set, only process runs with matching tenant_id
        self._tenant_filter = os.environ.get("TENANT_FILTER", "").strip() or None
        # Tenant exclude: if set, skip runs with this tenant_id (for main orchestrator)
        self._tenant_exclude = os.environ.get("TENANT_EXCLUDE", "").strip() or None
        if self._tenant_filter:
            logger.info("TENANT_FILTER active: only processing runs for tenant_id=%s", self._tenant_filter)
        if self._tenant_exclude:
            logger.info("TENANT_EXCLUDE active: skipping runs for tenant_id=%s", self._tenant_exclude)

        # Dispatch dedup: track task IDs already dispatched to avoid log spam
        self._dispatched_task_ids: set = set()

        # Rate limiter for bug bounty program compliance
        redis_url = os.environ.get("REDIS_RATE_LIMIT_URL", "redis://vext-redis.vext.svc.cluster.local:6379")
        self._rate_limiter = DistributedRateLimiter(redis_url=redis_url)

        # Cascade protector: system-wide throttle for 27-agent swarm
        self._cascade_protector = None
        try:
            from apps.agentic_orchestrator.cascade_protector import CascadeProtector
            if os.environ.get("VEXT_CASCADE_PROTECTION_ENABLED", "false").lower() in ("true", "1"):
                self._cascade_protector = CascadeProtector(run_id="global", redis_url=redis_url)
                logger.info("Cascade protector enabled")
        except Exception as e:
            logger.debug("CascadeProtector init failed (non-critical): %s", e)

        # Meta-strategist: heuristic-based multi-agent coordination (zero LLM calls)
        self._meta_strategist = None
        try:
            from apps.agentic_orchestrator.meta_strategist import MetaStrategist
            self._meta_strategist = MetaStrategist(run_id="global", redis_url=redis_url)
            logger.info("Meta-strategist enabled")
        except Exception as e:
            logger.debug("MetaStrategist init failed (non-critical): %s", e)

        # Attack slates: shared surface state per run (replaces fragmented stream reads)
        self._attack_slates = {}  # run_id_str -> AttackSlate

        # Execution graph executors: per-run DAG dispatch (replaces rigid phase chains)
        self._graph_executors = {}  # run_id_str -> GraphExecutor
        self._execution_graph_enabled = os.environ.get(
            "VEXT_EXECUTION_GRAPH_ENABLED", "false"
        ).lower() in ("true", "1")

        # A/B testing: experiment framework for capability comparison
        self._experiment_router = None
        try:
            from apps.agentic_orchestrator.ab_testing import ExperimentRouter
            self._experiment_router = ExperimentRouter()
        except Exception as e:
            logger.debug("ExperimentRouter init failed (non-critical): %s", e)

        # Role scheduler: maps 78 specializations to pod slots per phase
        self._role_scheduler = RoleScheduler(num_slots=self._max_agents_per_run)
        self._run_phase_assignments: Dict[str, List[str]] = {}  # run_id → [spec_ids]

        # Intel processor: tech fingerprint extraction + CVE correlation
        self._intel_processor = IntelProcessor()

        # Division commanders: orchestrator-side LLM coordination
        self._division_commander = DivisionCommander()
        self._run_cve_intelligence: Dict[str, str] = {}  # run_id → CVE intel summary

        # Adaptive learning: MissionState manager for ETR aggregation
        self._mission_state_mgr = None  # Lazy-init on first use
        self._etr_consumer_groups: set = set()  # Track initialized consumer groups
        self._context_assembler: Optional[ContextAssembler] = None

        # Cross-agent learning (Phase 4): bypass propagation + failure clustering + technique graph
        self._bypass_propagator = None  # Lazy-init with Redis client
        self._failure_analyzer = None   # Lazy-init
        self._technique_graphs: Dict[str, Any] = {}  # run_id → TechniqueGraph
        self._etr_cycle_counter: Dict[str, int] = {}  # run_id → cycle count for periodic analysis
        self._finalize_error_counts: Dict[str, int] = {}  # run_id → consecutive finalize API failures
        self._finalize_error_threshold = max(
            1,
            int(os.environ.get("ORCHESTRATOR_FINALIZE_ERROR_THRESHOLD", "6")),
        )

    def _run_profile_condition(self):
        """Build SQLAlchemy condition for stack-level run profile routing."""
        conditions = []

        # Tenant filter (TENANT_FILTER env var)
        if self._tenant_filter:
            conditions.append(Run.tenant_id == self._tenant_filter)
        # Tenant exclude (TENANT_EXCLUDE env var)
        if self._tenant_exclude:
            conditions.append(or_(Run.tenant_id.is_(None), Run.tenant_id != self._tenant_exclude))

        # Profile selector
        selector = self._run_profile_selector
        if selector == "CTF_HUNTER":
            conditions.append(Run.run_profile == "CTF_HUNTER")
        elif selector == "NON_CTF":
            conditions.append(or_(Run.run_profile.is_(None), Run.run_profile != "CTF_HUNTER"))

        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return and_(*conditions)

    # =========================================================================
    # MAIN LOOP
    # =========================================================================

    def run_forever(self) -> None:
        """Run the orchestration loop forever."""
        self._running = True
        logger.info(
            "SwarmManager %s starting (run_profile_selector=%s)",
            self._orchestrator_id,
            self._run_profile_selector,
        )

        # Startup reconciliation: release any runs claimed by previous instances
        try:
            db = SessionLocal()
            try:
                self._reconcile_on_startup(db)
            finally:
                db.close()
        except Exception as e:
            logger.error(f"Startup reconciliation failed: {e}", exc_info=True)

        while self._running:
            try:
                db = SessionLocal()
                try:
                    self._process_cycle(db)
                finally:
                    db.close()
            except Exception as e:
                logger.error(f"Error in orchestration cycle: {e}", exc_info=True)

            time.sleep(self.poll_interval_sec)

    def _reconcile_on_startup(self, db: Session) -> None:
        """Release runs that may have been claimed by a previous instance.

        This handles crash recovery: if the orchestrator dies while processing
        runs, those runs would be stuck with claimed_by set. This releases them
        so they can be picked up again.

        Note: We only release runs with expired leases, not all runs, to avoid
        disrupting another orchestrator instance that might be running.
        """
        now = datetime.now(timezone.utc)

        query = (
            db.query(Run)
            .filter(
                Run.claimed_by.isnot(None),
                Run.status.in_([RunStatus.QUEUED, RunStatus.RUNNING]),
                or_(
                    Run.lease_expires_at.is_(None),
                    Run.lease_expires_at < now,
                ),
            )
        )
        profile_condition = self._run_profile_condition()
        if profile_condition is not None:
            query = query.filter(profile_condition)

        stale_runs = query.all()

        if stale_runs:
            for run in stale_runs:
                logger.info(
                    f"Releasing stale run {run.id} (was claimed by {run.claimed_by}, "
                    f"lease expired at {run.lease_expires_at})"
                )
                run.claimed_by = None
                run.claimed_at = None
                run.lease_expires_at = None

            db.commit()
            logger.info(f"Startup reconciliation: released {len(stale_runs)} stale runs")

    def stop(self) -> None:
        """Stop the orchestration loop."""
        self._running = False
        logger.info(f"SwarmManager {self._orchestrator_id} stopping")

    def _process_cycle(self, db: Session) -> None:
        """Process one orchestration cycle."""
        # 1. Get runs that need processing
        runs = self._get_candidate_runs(db)

        for run in runs:
            try:
                # Claim the run
                if not self._claim_run(db, run.id):
                    continue

                # Process the run
                self._process_run(db, run)

            except Exception as e:
                logger.error(f"Error processing run {run.id}: {e}", exc_info=True)
                # Rollback the failed transaction so _release_run can work
                db.rollback()
            finally:
                # Release or extend lease
                try:
                    self._release_run(db, run.id)
                except Exception:
                    db.rollback()  # If release fails, rollback again

    # =========================================================================
    # RUN MANAGEMENT
    # =========================================================================

    def _get_candidate_runs(self, db: Session) -> List[Run]:
        """Get runs that need orchestration, respecting MAX_CONCURRENT_RUNS."""
        now = datetime.utcnow()
        lease_expired = now - timedelta(minutes=5)

        # Count currently RUNNING runs
        running_count = (
            db.query(Run)
            .filter(Run.status == RunStatus.RUNNING)
        )
        profile_condition = self._run_profile_condition()
        if profile_condition is not None:
            running_count = running_count.filter(profile_condition)
        running_count = running_count.count()

        if running_count >= self._max_concurrent_runs:
            # At capacity — only return already-RUNNING runs (no new QUEUED starts)
            logger.info(
                "Run capacity reached (%d/%d RUNNING) — not starting new QUEUED runs",
                running_count, self._max_concurrent_runs,
            )
            query = (
                db.query(Run)
                .filter(
                    Run.status == RunStatus.RUNNING,
                    or_(
                        Run.claimed_by.is_(None),
                        Run.lease_expires_at < now,
                    ),
                )
            )
            if profile_condition is not None:
                query = query.filter(profile_condition)
            return query.order_by(Run.created_at).limit(self._max_concurrent_runs).all()

        # Under capacity — include QUEUED runs (they'll be promoted to RUNNING)
        query = (
            db.query(Run)
            .filter(
                Run.status.in_([RunStatus.QUEUED, RunStatus.RUNNING]),
                or_(
                    Run.claimed_by.is_(None),
                    Run.lease_expires_at < now,
                ),
            )
        )
        if profile_condition is not None:
            query = query.filter(profile_condition)
        return query.order_by(Run.created_at).limit(self._max_concurrent_runs + 5).all()

    def _claim_run(self, db: Session, run_id: UUID) -> bool:
        """Atomically claim a run for processing."""
        now = datetime.utcnow()
        lease_expires = now + timedelta(minutes=2)

        query = (
            db.query(Run)
            .filter(
                Run.id == run_id,
                or_(
                    Run.claimed_by.is_(None),
                    Run.lease_expires_at < now,
                ),
            )
        )
        profile_condition = self._run_profile_condition()
        if profile_condition is not None:
            query = query.filter(profile_condition)

        result = query.update(
            {
                Run.claimed_by: self._orchestrator_id,
                Run.lease_expires_at: lease_expires,
            },
            synchronize_session=False,
        )
        db.commit()

        return result > 0

    def _release_run(self, db: Session, run_id: UUID) -> None:
        """Release claim on a run."""
        db.query(Run).filter(Run.id == run_id).update(
            {Run.claimed_by: None},
            synchronize_session=False,
        )
        db.commit()

    # =========================================================================
    # RUN PROCESSING
    # =========================================================================

    def _process_run(self, db: Session, run: Run) -> None:
        """Process a single run through the 15-phase pentest lifecycle."""
        logger.info(f"Processing run {run.id}")

        # Update last_activity_at for stall detection
        run.last_activity_at = datetime.now(timezone.utc)
        db.flush()

        # 1. Ensure scope policy exists
        scope_policy = self._ensure_scope_policy(db, run)
        if not scope_policy:
            logger.error(f"Failed to create scope policy for run {run.id}")
            return

        # 2. Ensure coverage metrics exist
        coverage = self._ensure_coverage_metrics(db, run)

        # 3. Start run if queued
        if run.status == RunStatus.QUEUED:
            self._start_run(db, run)
            db.expire(run)
            db.refresh(run)

        # 4a. PIPELINE MODE (6-stage coordinated execution)
        # RECON → PLANNING → ATTACK → VALIDATION → RETEST → REPORTING
        agent_mode = os.getenv("AGENT_MODE", "legacy").strip().lower()
        if self._is_production and agent_mode != "pipeline":
            raise RuntimeError(
                f"AGENT_MODE={agent_mode!r} is forbidden in production. "
                "Canonical 6-stage pipeline runtime is mandatory."
            )
        if agent_mode == "pipeline":
            self._process_run_pipeline(db, run, scope_policy)
            return

        # 4b. AUTONOMOUS MODE (v17)
        # If AGENT_MODE=autonomous, agents self-direct. Orchestrator just ensures
        # the right number of autonomous agent pods are running.
        if agent_mode == "autonomous":
            self._process_run_autonomous(db, run, scope_policy)
            return

        # 4. Legacy compatibility path is non-prod-only and explicitly gated.
        if run.status == RunStatus.RUNNING and not run.current_phase:
            allow_legacy = (
                (not self._is_production)
                and os.getenv("ALLOW_LEGACY_PIPELINE_COMPAT_NON_PROD", "false").lower() in ("true", "1", "yes")
            )
            if allow_legacy:
                logger.warning(
                    "Using non-prod legacy compatibility path for run %s (no current_phase).",
                    run.id,
                )
                self._process_run_legacy(db, run, scope_policy, coverage)
                return

            logger.warning(
                "Run %s has no current_phase; forcing canonical phase initialization.",
                run.id,
            )
            self._force_phase_init(db, run.id)
            db.expire(run)
            db.refresh(run)

        # 5. Get current phase
        current_phase = self._phase_controller.get_current_phase(db, run.id)
        if not current_phase:
            return

        # 6. Auto-advance through phases that need no tasks (01, 02, 12)
        while current_phase and current_phase in AUTO_ADVANCE_PHASES:
            next_phase = get_next_phase(current_phase)
            if next_phase:
                self._phase_controller.advance_phase(db, run.id, next_phase)
                current_phase = next_phase
            else:
                break

        # 6b. Update specialization assignments for current phase
        run_id_str = str(run.id)
        scope_data = run.scope if isinstance(run.scope, dict) else {}
        postex_authorized = bool(scope_data.get("post_exploitation_authorized", False))
        if run_id_str not in self._run_phase_assignments or current_phase:
            self._update_phase_assignments(run_id_str, current_phase, postex_authorized)

        # 7. Handle LLM reasoning phases (07, 09, 10)
        if current_phase in LLM_REASONING_PHASES:
            self._process_llm_phase(db, run, current_phase, scope_policy)
            # Check if LLM phase completed (marked by phase_controller)
            if self._phase_controller.is_phase_complete(db, run.id, current_phase):
                self._handle_phase_completion(db, run, current_phase, scope_policy)
            return

        # 8. Handle API service phases (14, 15)
        if current_phase in API_SERVICE_PHASES:
            self._process_api_phase(db, run, current_phase)
            return

        # 8b. Phase 13 (Validation Gate): auto-advance if no candidates to validate
        if current_phase == PentestPhase.VALIDATION_GATE:
            pending_candidates = db.execute(
                sa_text("""
                    SELECT COUNT(*) FROM candidate_findings
                    WHERE run_id = :run_id AND status IN ('QUEUED', 'VALIDATING')
                """),
                {"run_id": str(run.id)},
            ).scalar() or 0
            phase_tasks = (
                db.query(SwarmTaskEnhanced)
                .filter(
                    SwarmTaskEnhanced.run_id == run.id,
                    SwarmTaskEnhanced.phase == current_phase.value,
                )
                .count()
            )
            if pending_candidates == 0 and phase_tasks == 0:
                logger.info(f"Phase 13 auto-advance: no candidates to validate for run {run.id}")
                self._handle_phase_completion(db, run, current_phase, scope_policy)
                return

        # 8d. Recover orphaned tasks (assigned agent pod no longer exists)
        orphaned = self._recover_orphaned_tasks(db, run)
        if orphaned:
            logger.info(f"Recovered {orphaned} orphaned tasks for run {run.id}")

        # 8e. Recover tasks stuck in RUNNING beyond threshold
        recovered = self._recover_stuck_tasks(db, run)
        if recovered:
            logger.info(f"Recovered {recovered} stuck tasks for run {run.id}")

        # 9. Create tasks for current phase (if not yet created)
        # v87: When execution graph is enabled, use DAG-based dispatch instead
        if self._execution_graph_enabled:
            self._tick_execution_graph(db, run, scope_policy)
        else:
            self._ensure_phase_tasks(db, run, current_phase, scope_policy)

        # 10. Process reactive pipeline (follow-up tasks from completed results)
        # Runs in ALL phases so scan findings are persisted as soon as tasks complete
        self._process_completed_tasks(db, run, scope_policy)

        # 11. Check time budget / global stop conditions
        if self._should_stop(db, run, scope_policy, coverage):
            self._complete_run_with_phases(db, run)
            return

        # 12. Dispatch tasks (existing dispatch logic)
        # When graph executor is active, it handles dispatch — skip legacy dispatch
        if not self._execution_graph_enabled:
            self._process_tool_phase(db, run, scope_policy, coverage)
            self._process_browser_phase(db, run, scope_policy, coverage)
        self._process_validation_phase(db, run, scope_policy, coverage)

        # 12b. Evaluate validator consensus for findings with new votes
        self._evaluate_consensus(db, run)

        # 13. Check if current phase is complete → advance
        if self._phase_controller.is_phase_complete(db, run.id, current_phase):
            self._handle_phase_completion(db, run, current_phase, scope_policy)

        # 14. Update coverage metrics
        self._update_coverage_metrics(db, run, coverage)

    def _process_run_autonomous(self, db: Session, run: Run, scope_policy) -> None:
        """Process a run in autonomous mode (v18 specialist swarm).

        1. Ensure specialist agent pods are running (one per specialty)
        2. Seed target_scope into discovery queue for recon agents
        3. Advance phases based on elapsed time (AUTONOMOUS_PHASE_TIMELINE)
        4. At Phase 13 (VALIDATION_GATE): trigger validation sweep on PENDING findings
        5. At Phase 15 (REPORTING) or max duration exceeded: finalize the run
        6. If all agent pods dead after warmup: finalize
        """
        from apps.agentic_orchestrator.k8s_jobs import (
            launch_recon_agent_pod,
            launch_sast_agent_pod,
            count_active_agent_pods,
        )
        from apps.agentic_orchestrator.phase_config import (
            AUTONOMOUS_PHASE_TIMELINE,
            DEFAULT_AUTONOMOUS_DURATION_MINUTES,
            PHASE_ORDER,
        )
        from apps.unified_agent.specializations import SPAWN_ORDER
        from apps.unified_agent.division_taxonomy import get_execution_mode_for_role

        agents_per_run = int(os.getenv("AGENTS_PER_RUN", "15"))
        run_id_str = str(run.id)
        # Per-run namespace: explicit env var takes precedence (set by dispatcher), otherwise derive
        namespace = os.getenv("AGENT_NAMESPACE") or f"vext-run-{run_id_str[:8]}"
        agent_image = os.getenv("AGENT_IMAGE", "")

        # v61: Per-run override from config_overrides or budgets
        _overrides = getattr(run, "config_overrides", None) or {}
        _run_agents = _overrides.get("agents_per_run")
        if not _run_agents:
            _budgets = getattr(run, "budgets", None) or {}
            _run_agents = _budgets.get("agents_per_run")
        if _run_agents:
            agents_per_run = min(int(_run_agents), agents_per_run)
            logger.info("Per-run agent count override: %d for run %s", agents_per_run, run_id_str[:8])

        # CTF fast path: cap autonomous agents to reduce LLM contention
        intent = self._get_run_intent_value(run)
        if intent == "CTF_FLAG":
            ctf_cap = int(os.getenv("CTF_AGENTS_PER_RUN", "26"))
            if agents_per_run > ctf_cap:
                logger.info("CTF fast path: capping agents from %d to %d for run %s",
                           agents_per_run, ctf_cap, run_id_str[:8])
                agents_per_run = ctf_cap

        if not agent_image:
            logger.error("AGENT_IMAGE not set — cannot launch autonomous agents for run %s", run.id)
            return

        # ── 1. ENSURE SPECIALIST AGENT PODS ARE RUNNING ──
        env_vars = self._build_agent_env_vars(run, scope_policy, db=db)
        mission_brief = self._build_mission_brief(db, run)
        cross_run_learnings = self._build_cross_run_learnings(db, run)

        # ── 1a-pre. Launch AUTH agent first (if auth configured) in autonomous mode ──
        auth_enabled = os.getenv("ENABLE_AUTH_SETUP_PHASE", "false").lower() == "true"
        scope_auth = (run.scope or {}).get("auth", {})
        has_scope_auth = isinstance(scope_auth, dict) and scope_auth.get("auth_type", "none") != "none"
        force_auth_all = os.getenv("FORCE_AUTH_SETUP_ALL_TARGETS", "false").lower() in ("true", "1", "yes")
        has_auth_config = auth_enabled and (has_scope_auth or force_auth_all)
        auth_launch_key = f"_auth_setup_launched_{run_id_str}"
        if has_auth_config and not getattr(self, auth_launch_key, False):
            try:
                auth_context_ref = self._build_agent_context_ref(
                    run=run,
                    phase="AUTH_SETUP",
                    agent_key=f"autonomous-auth-{run_id_str[:12]}",
                    mission_brief=mission_brief,
                    cross_run_learnings=cross_run_learnings,
                    intel_shards={"stage": "AUTH_SETUP", "role": "auth_login"},
                )
                auth_env = {
                    **env_vars,
                    "AGENT_PIPELINE_STAGE": "AUTH_SETUP",
                    "AGENT_PHASE_GROUP": "RECON",
                    "AGENT_CONTEXT_REF": auth_context_ref,
                }
                launch_recon_agent_pod(
                    run_id=run_id_str, namespace=namespace, image=agent_image,
                    env_vars=auth_env, agent_index=99, agent_specialty="auth_login",
                )
                setattr(self, auth_launch_key, True)
                logger.info("Launched AUTH_SETUP agent for autonomous run %s", run.id)
            except Exception as e:
                logger.error("Failed to launch AUTH agent: %s", e)

        # Pick specialties based on AGENTS_PER_RUN (cap at 100)
        specialties_to_launch = list(SPAWN_ORDER[:agents_per_run])

        # v61: Force CMS specialist when WordPress detected in scope/start_url
        _scope = run.scope or {}
        _start_url = _scope.get("start_url", _scope.get("target_url", ""))
        _is_wp_target = "wordpress" in str(_scope).lower() or "wp-" in _start_url.lower()
        # Also check objective for WordPress CVE references
        _run_obj = getattr(run, "objective", "") or ""
        if "wordpress" in _run_obj.lower() or "wp-" in _run_obj.lower():
            _is_wp_target = True
        if _is_wp_target and "cms" not in specialties_to_launch:
            specialties_to_launch[-1] = "cms"
            logger.info("WordPress target detected — forced CMS specialist into spawn order")

        # v62: Phase 1 — Source analysis (if source code available)
        _sa_launched_key = f"_source_analyst_launched_{run_id_str}"
        _inline_source = ((run.scope or {}).get("source_code") or {}).get("inline_source", "")
        if _inline_source and len(_inline_source) >= 50 and not getattr(self, _sa_launched_key, False):
            try:
                logger.info("SOURCE ANALYSIS PHASE: %d chars of source code for run %s",
                            len(_inline_source), run_id_str[:8])
                sa_context_ref = self._build_agent_context_ref(
                    run=run,
                    phase="SOURCE_ANALYSIS",
                    agent_key=f"source-analyst-{run_id_str[:12]}",
                    mission_brief=mission_brief,
                    cross_run_learnings=cross_run_learnings,
                    intel_shards={
                        "stage": "SOURCE_ANALYSIS",
                        "role": "source_analyst",
                        "inline_source": _inline_source[:20000],
                    },
                )
                sa_env = {
                    **env_vars,
                    "AGENT_PIPELINE_STAGE": "SOURCE_ANALYSIS",
                    "AGENT_PHASE_GROUP": "RECON",
                    "AGENT_CONTEXT_REF": sa_context_ref,
                    "AGENT_SPECIALTY": "source_analyst",
                }
                # v63: Route source analyst to dedicated Qwen2.5-Coder-32B if configured
                _sa_llm_url = os.getenv("SOURCE_ANALYST_LLM_BASE_URL", "")
                _sa_llm_model = os.getenv("SOURCE_ANALYST_LLM_MODEL", "")
                if _sa_llm_url:
                    sa_env["OPENAI_BASE_URL"] = _sa_llm_url
                    logger.info("SOURCE_ANALYST LLM override: %s", _sa_llm_url)
                if _sa_llm_model:
                    sa_env["OPENAI_MODEL"] = _sa_llm_model
                launch_recon_agent_pod(
                    run_id=run_id_str, namespace=namespace, image=agent_image,
                    env_vars=sa_env, agent_index=98,
                    agent_specialty="source_analyst",
                )
                setattr(self, _sa_launched_key, True)
                logger.info("Launched SOURCE_ANALYST agent for run %s — waiting up to 120s for hypotheses",
                            run_id_str[:8])

                # Wait for vuln hypotheses (poll Redis up to 120s)
                import time as _time
                _redis_url = os.getenv("REDIS_URL", os.getenv("REDIS_RATE_LIMIT_URL", ""))
                if _redis_url:
                    import redis as _redis_mod
                    _r = _redis_mod.Redis.from_url(_redis_url, decode_responses=True, socket_timeout=3)
                    _stream_key = f"disc:{run_id_str}:vuln_hypothesis"
                    _deadline = _time.time() + 120
                    _hypotheses_found = False
                    while _time.time() < _deadline:
                        try:
                            _entries = _r.xrange(_stream_key, count=50)
                            if _entries:
                                logger.info("SOURCE ANALYSIS: %d vuln hypotheses received for run %s",
                                            len(_entries), run_id_str[:8])
                                _hypotheses_found = True
                                break
                        except Exception:
                            pass
                        _time.sleep(5)
                    if not _hypotheses_found:
                        logger.info("SOURCE ANALYSIS: no hypotheses after 120s for run %s (continuing)",
                                    run_id_str[:8])
            except Exception as e:
                logger.error("Failed to launch source analyst: %s", e)

        for i, specialty_name in enumerate(specialties_to_launch):
            try:
                specialty_context_ref = self._build_agent_context_ref(
                    run=run,
                    phase="AUTONOMOUS",
                    agent_key=f"autonomous-{specialty_name}-{i}",
                    mission_brief=mission_brief,
                    cross_run_learnings=cross_run_learnings,
                    intel_shards={"stage": "AUTONOMOUS", "role": specialty_name},
                )
                specialty_env = {
                    **env_vars,
                    "AGENT_PHASE_GROUP": "SWARM_MANAGER",
                    "AGENT_CONTEXT_REF": specialty_context_ref,
                }
                launch_recon_agent_pod(
                    run_id=run_id_str,
                    namespace=namespace,
                        image=agent_image,
                        env_vars=specialty_env,
                        agent_index=i,
                        agent_specialty=specialty_name,
                    )
            except Exception as e:
                logger.error("Failed to launch specialist %s (#%d) for run %s: %s",
                           specialty_name, i, run.id, e)

        # ── 1b. LAUNCH SAST AGENT PODS (explicit + auto-discovered) ──
        # Uses the unified auto-launch method which handles:
        # 1. Explicit repo from scope.source_code.repo_url
        # 2. Auto-discovered public repos (if ENABLE_AUTO_SAST_DISCOVERY=true)
        self._auto_launch_sast_from_recon(
            db, run, env_vars, agent_image, namespace, run_id_str,
        )

        # ── 1c. SEED DISCOVERY QUEUE with target scope ──
        self._seed_target_scope(run, scope_policy)

        # ── 1d. ACTIVE TARGET FINGERPRINT ──
        # Probe target once per run to classify CTF vs production.
        # Result stored on self for _build_agent_env_vars() and sent to agents via Redis.
        self._maybe_probe_target_fingerprint(run, run_id_str)

        # ── 2. TIME-BASED PHASE ADVANCEMENT ──
        if not run.started_at:
            return

        from datetime import timezone
        now_utc = datetime.now(timezone.utc)
        started = run.started_at if run.started_at.tzinfo else run.started_at.replace(tzinfo=timezone.utc)
        elapsed_minutes = (now_utc - started).total_seconds() / 60.0
        current_phase = self._phase_controller.get_current_phase(db, run.id)

        if current_phase:
            try:
                current_idx = PHASE_ORDER.index(current_phase)
            except ValueError:
                current_idx = 0

            for target_phase in PHASE_ORDER[current_idx + 1:]:
                threshold = AUTONOMOUS_PHASE_TIMELINE.get(target_phase, 9999)
                if elapsed_minutes >= threshold:
                    try:
                        self._phase_controller.advance_phase(
                            db, run.id, target_phase,
                            message=f"Autonomous time-based advance at {elapsed_minutes:.1f}min"
                        )
                        logger.info(
                            "Autonomous phase advance: %s -> %s for run %s (%.1fmin elapsed)",
                            current_phase.value, target_phase.value, run.id, elapsed_minutes,
                        )
                        current_phase = target_phase
                    except Exception as e:
                        logger.warning("Phase advance failed for run %s: %s", run.id, e)
                        break
                else:
                    break

        # ── 2b. PROCESS ETR STREAM (Adaptive Learning) ──
        self._process_etr_stream(run_id_str)

        # ── 2c. AGGREGATE RECLASSIFICATION SIGNALS ──
        self._aggregate_reclassification_signals(db, run, run_id_str)

        # ── 2d. UPDATE SWARM DIRECTIVE (Collective Strategy Shift) ──
        self._maybe_update_swarm_directive(db, run, run_id_str)

        # ── 2e. COMPACT ATTACK SLATE (Shared Surface State) ──
        self._compact_attack_slate(db, run, run_id_str)

        # ── 3. VALIDATION SWEEP (Phase 13) ──
        if current_phase == PentestPhase.VALIDATION_GATE:
            self._autonomous_validation_sweep(db, run, scope_policy)

        # ── 4. FINALIZATION (Phase 15 or max duration exceeded) ──
        max_duration = float(os.getenv(
            "AUTONOMOUS_MAX_DURATION_MINUTES",
            str(DEFAULT_AUTONOMOUS_DURATION_MINUTES),
        ))
        if current_phase == PentestPhase.REPORTING or elapsed_minutes >= max_duration:
            logger.info(
                "Autonomous run %s finalizing (phase=%s, elapsed=%.1fmin)",
                run.id, current_phase.value if current_phase else "None", elapsed_minutes,
            )
            self._finalize_run_via_completion_service(db, run)
            return

        # ── 5. ALL AGENTS DEAD → FINALIZE ──
        if elapsed_minutes > 5.0:
            try:
                active_count = count_active_agent_pods(run_id_str, namespace)
                if active_count == 0:
                    logger.info(
                        "Autonomous run %s: all agent pods finished after %.1fmin, finalizing",
                        run.id, elapsed_minutes,
                    )
                    self._finalize_run_via_completion_service(db, run)
                    return
            except Exception as e:
                logger.warning("Failed to count active pods for run %s: %s", run.id, e)

        # ── 6. PROGRESS LOGGING ──
        findings_count = db.execute(
            sa_text("SELECT COUNT(*) FROM findings WHERE run_id = :run_id"),
            {"run_id": run_id_str},
        ).scalar() or 0

        if findings_count > 0 or int(elapsed_minutes) % 5 == 0:
            logger.info(
                "Autonomous run %s: phase=%s, %d findings, %.1fmin elapsed",
                run.id, current_phase.value if current_phase else "?",
                findings_count, elapsed_minutes,
            )

    def _process_etr_stream(self, run_id: str) -> None:
        """Consume ETR records from agents and update MissionState.

        Reads from disc:{run_id}:etr Redis Stream. Performs:
        1. MissionState endpoint tracking (Phase 1)
        2. Bypass detection + broadcast (Phase 4)
        3. Technique graph updates (Phase 4)
        4. Periodic failure clustering (Phase 4, every 10th cycle)

        Called every orchestrator polling cycle (~5s) for active runs.
        """
        try:
            redis_url = os.environ.get("REDIS_URL", "")
            if not redis_url:
                return

            # Lazy-init MissionStateManager + Phase 4 components
            if self._mission_state_mgr is None:
                try:
                    from redis import Redis
                    redis_client = Redis.from_url(redis_url, decode_responses=True, socket_timeout=5)
                    from apps.agentic_orchestrator.mission_state import MissionStateManager
                    self._mission_state_mgr = MissionStateManager(redis_client=redis_client)

                    # Phase 4: init bypass propagator and failure analyzer
                    try:
                        from apps.agentic_orchestrator.bypass_propagator import BypassPropagator
                        self._bypass_propagator = BypassPropagator(redis_client=redis_client)
                    except Exception:
                        pass
                    try:
                        from apps.agentic_orchestrator.failure_clustering import FailureClusterAnalyzer
                        self._failure_analyzer = FailureClusterAnalyzer()
                    except Exception:
                        pass

                except Exception as e:
                    logger.debug("MissionStateManager init failed: %s", e)
                    return

            # Consume ETRs from disc:{run_id}:etr using consumer group
            import json
            try:
                from redis import Redis, ResponseError
            except ImportError:
                return

            stream_key = f"disc:{run_id}:etr"
            group_name = "orchestrator"

            # Ensure consumer group exists
            if stream_key not in self._etr_consumer_groups:
                try:
                    redis_client = self._mission_state_mgr._redis
                    redis_client.xgroup_create(stream_key, group_name, id="0", mkstream=True)
                except ResponseError as e:
                    if "BUSYGROUP" not in str(e):
                        raise
                self._etr_consumer_groups.add(stream_key)

            redis_client = self._mission_state_mgr._redis
            msgs = redis_client.xreadgroup(
                groupname=group_name,
                consumername=f"orch-{self._orchestrator_id}",
                streams={stream_key: ">"},
                count=50,  # Process up to 50 ETRs per cycle
                block=0,   # Non-blocking
            )

            if not msgs:
                return

            # Ensure technique graph exists for this run
            if run_id not in self._technique_graphs:
                try:
                    from apps.unified_agent.technique_graph import TechniqueGraph
                    self._technique_graphs[run_id] = TechniqueGraph(
                        redis_client=redis_client, run_id=run_id,
                    )
                except Exception:
                    self._technique_graphs[run_id] = None

            tech_graph = self._technique_graphs.get(run_id)

            etr_count = 0
            for stream, entries in msgs:
                for msg_id, fields in entries:
                    try:
                        data = json.loads(fields.get("data", "{}"))

                        # Handle validation feedback events (from validator_consensus)
                        if data.get("event_type") == "validation_feedback":
                            if tech_graph:
                                finding_id = data.get("finding_id", "")
                                outcome = data.get("validation_outcome", "")
                                tech_graph.update_validation_outcome(finding_id, outcome)
                            etr_count += 1
                            redis_client.xack(stream_key, group_name, msg_id)
                            continue

                        # 1. Update MissionState
                        self._mission_state_mgr.update_from_etr(data)

                        # 2. Bypass detection + broadcast (Phase 4)
                        if self._bypass_propagator and self._bypass_propagator.enabled:
                            bypass = self._bypass_propagator.process_etr(data)
                            if bypass:
                                self._bypass_propagator.broadcast_bypass(run_id, bypass)

                        # 3. Technique graph update (Phase 4)
                        if tech_graph:
                            try:
                                from apps.unified_agent.technique_graph import TechniqueGraph as TG
                                node = TG.from_etr(data)
                                tech_graph.add_node(node)
                                # Add edge for adaptations
                                parent_id = data.get("parent_etr_id")
                                if parent_id:
                                    tech_graph.add_edge(parent_id, node.technique_id, "adaptation")
                            except Exception:
                                pass

                        # 4. Feed failure analyzer (Phase 4)
                        if self._failure_analyzer and not data.get("success", False):
                            self._failure_analyzer.ingest(data)

                        etr_count += 1
                    except Exception:
                        pass
                    # ACK
                    redis_client.xack(stream_key, group_name, msg_id)

            if etr_count > 0:
                state = self._mission_state_mgr.get_state(run_id)
                logger.debug(
                    "ETR stream: processed %d records for run %s "
                    "(total=%d, failures=%d, adaptations=%d)",
                    etr_count, run_id[:8], state.total_etrs,
                    state.total_failures, state.total_adaptations,
                )

            # 5. Periodic failure clustering (every 10th cycle)
            self._etr_cycle_counter[run_id] = self._etr_cycle_counter.get(run_id, 0) + 1
            if self._failure_analyzer and self._etr_cycle_counter[run_id] % 10 == 0:
                clusters = self._failure_analyzer.analyze()
                for cluster in clusters:
                    if cluster.recommendation == "MARK_HARDENED":
                        self._mission_state_mgr.mark_hardened(run_id, cluster.endpoint)
                        logger.info(
                            "Marked endpoint hardened: %s (%s, %d agents)",
                            cluster.endpoint[:60], cluster.failure_class,
                            len(cluster.agent_ids),
                        )

        except Exception as e:
            logger.debug("ETR stream processing error for run %s: %s", run_id[:8], e)

    def _process_run_pipeline(self, db: Session, run: Run, scope_policy) -> None:
        """Process a run in PIPELINE mode (v21 coordinated attack pipeline).

        6-stage gated pipeline:
        1. RECON: 3 Kali agents gather intelligence
        2. PLANNING: LLM generates attack plan from recon results
        3. ATTACK: 10 Kali agents execute specific plan items
        4. VALIDATION: Existing validator pool assesses findings
        5. RETEST: 2 Kali agents retest borderline findings
        6. REPORTING: Finalize run with findings
        """
        from apps.agentic_orchestrator.pipeline_controller import (
            PipelineController,
            PipelineStage,
            STAGE_AGENTS,
        )
        from apps.agentic_orchestrator.intelligence_store import IntelligenceStore

        run_id_str = str(run.id)
        # Per-run namespace: explicit env var takes precedence (set by dispatcher), otherwise derive
        namespace = os.getenv("AGENT_NAMESPACE") or f"vext-run-{run_id_str[:8]}"
        agent_image = os.getenv("AGENT_IMAGE", "")

        if not agent_image:
            logger.error("AGENT_IMAGE not set — cannot run pipeline for run %s", run.id)
            return

        # Initialize pipeline components (lazy — created once per run)
        pipeline_key = f"_pipeline_{run_id_str}"
        if not hasattr(self, pipeline_key):
            redis_client = self._get_redis_client()
            intel_store = IntelligenceStore(redis_client=redis_client)
            pipeline = PipelineController(intelligence_store=intel_store)
            setattr(self, pipeline_key, {
                "pipeline": pipeline,
                "intel_store": intel_store,
            })

        ctx = getattr(self, pipeline_key)
        pipeline: PipelineController = ctx["pipeline"]
        intel_store: IntelligenceStore = ctx["intel_store"]
        has_retest_items = bool(intel_store.get_retest_items(run_id_str))
        run_completed = run.status in {
            RunStatus.COMPLETED,
            RunStatus.INVALID_RUN,
            RunStatus.CANCELED,
            RunStatus.ABORTED,
            RunStatus.FAILED,
        }
        current_stage = pipeline.get_current_stage(
            run_id_str,
            canonical_phase=run.current_phase,
            has_retest_items=has_retest_items,
            run_completed=run_completed,
        )

        # Initialize first stage if not yet started
        stage_status = pipeline.get_stage_status(run_id_str, current_stage)
        if stage_status.entered_at is None:
            pipeline.enter_stage(run_id_str, current_stage)

        # ── ELAPSED TIME CHECK ──
        if not run.started_at:
            return
        now_utc = datetime.now(timezone.utc)
        started = run.started_at if run.started_at.tzinfo else run.started_at.replace(tzinfo=timezone.utc)
        elapsed_minutes = (now_utc - started).total_seconds() / 60.0

        # Hard max duration (global env) + per-run budget from swarm_budgets table
        max_duration = float(os.getenv("AUTONOMOUS_MAX_DURATION_MINUTES", "90"))
        try:
            row = db.execute(
                sa_text("SELECT max_runtime_minutes FROM swarm_budgets WHERE run_id = :rid"),
                {"rid": str(run.id)},
            ).fetchone()
            if row and row[0]:
                max_duration = min(max_duration, float(row[0]))
        except Exception:
            pass  # swarm_budgets row may not exist — fall back to global max
        if elapsed_minutes >= max_duration:
            logger.info("Pipeline run %s: max duration reached (%.1fmin, budget=%.0fmin), finalizing", run.id, elapsed_minutes, max_duration)
            cleanup_run_pods(run_id_str, namespace)
            self._finalize_run_via_completion_service(db, run)
            return

        # ── STAGE PROCESSING ──
        env_vars = self._build_agent_env_vars(run, scope_policy, db=db)

        if current_stage == PipelineStage.RECON:
            self._pipeline_stage_recon(
                db, run, pipeline, intel_store, env_vars,
                agent_image, namespace, run_id_str, elapsed_minutes,
            )
        elif current_stage == PipelineStage.PLANNING:
            self._pipeline_stage_planning(db, run, pipeline, intel_store, run_id_str)
        elif current_stage == PipelineStage.ATTACK:
            self._pipeline_stage_attack(
                db, run, pipeline, intel_store, env_vars,
                agent_image, namespace, run_id_str,
            )
        elif current_stage == PipelineStage.VALIDATION:
            self._pipeline_stage_validation(
                db, run, pipeline, intel_store, run_id_str, scope_policy,
            )
        elif current_stage == PipelineStage.RETEST:
            self._pipeline_stage_retest(
                db, run, pipeline, intel_store, env_vars,
                agent_image, namespace, run_id_str,
            )
        elif current_stage == PipelineStage.REPORTING:
            self._pipeline_stage_reporting(db, run, pipeline, run_id_str, namespace)
        elif current_stage == PipelineStage.COMPLETED:
            cleanup_run_pods(run_id_str, namespace)
            self._finalize_run_via_completion_service(db, run)
            return

        # ── PROGRESS LOGGING ──
        findings_count = db.execute(
            sa_text("SELECT COUNT(*) FROM findings WHERE run_id = :run_id"),
            {"run_id": run_id_str},
        ).scalar() or 0

        logger.info(
            "Pipeline run %s: stage=%s, %d findings, %.1fmin elapsed",
            run.id, current_stage.value, findings_count, elapsed_minutes,
        )

    @staticmethod
    def _get_run_intent_value(run: Run) -> str:
        """Return normalized engagement intent string."""
        raw_intent = getattr(run, "engagement_intent", None)
        if hasattr(raw_intent, "value"):
            raw_intent = raw_intent.value
        raw = str(raw_intent or "").strip().upper()
        if raw in {"CTF", "CTF_FLAG", "CTF_HUNTER", "CTF_EXPLOIT"}:
            return "CTF_FLAG"
        if raw in {"CLIENT", "CLIENT_COMPLIANCE", "COMPLIANCE"}:
            return "CLIENT_COMPLIANCE"
        return "BUG_BOUNTY"

    def _request_stage_exit_decision(
        self,
        run: Run,
        stage: str,
        snapshot: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """
        Ask LLM for stage exit proposal.

        Returns None on failure. Deterministic guardrails remain authoritative.
        """
        if os.getenv("PIPELINE_STAGE_EXIT_LLM_ENABLED", "true").lower() not in ("true", "1", "yes"):
            return None
        llm = self._get_llm()
        if not llm:
            return None

        schema = {
            "type": "object",
            "properties": {
                "decision": {"type": "string", "enum": ["ADVANCE", "HOLD", "ESCALATE"]},
                "recommendation": {"type": "string", "enum": ["ADVANCE", "HOLD", "ESCALATE"]},
                "confidence": {"type": "number"},
                "reasoning_summary": {"type": "string"},
                "reason": {"type": "string"},
                "justification": {"type": "string"},
                "evidence_refs": {"type": "array", "items": {"type": "string"}},
                "blockers": {"type": "array", "items": {"type": "string"}},
                "next_actions": {"type": "array", "items": {"type": "string"}},
            },
        }
        intent = self._get_run_intent_value(run)
        system_prompt = (
            "You are the pipeline stage-exit advisor for autonomous pentest orchestration. "
            "Recommend ADVANCE only when objective evidence shows this stage is complete. "
            "If uncertain, choose HOLD."
        )
        user_prompt = (
            f"Run: {run.id}\n"
            f"Engagement intent: {intent}\n"
            f"Stage: {stage}\n"
            "Snapshot:\n"
            f"{json.dumps(snapshot, default=str)[:7000]}\n"
            "Return only JSON."
        )
        try:
            raw = llm.chat_json(
                system_prompt=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
                json_schema=schema,
                temperature=0.0,
                max_retries=0,
            )
            if not isinstance(raw, dict):
                return None

            # Normalize minimal model outputs (e.g., decision + reason) into
            # the full stage-exit contract expected by guardrails/telemetry.
            reasoning = str(
                raw.get("reasoning_summary")
                or raw.get("reason")
                or raw.get("justification")
                or ""
            ).strip()
            if not reasoning:
                reasoning = f"{stage} stage decision proposed by LLM."

            normalized = {
                "decision": str(raw.get("decision") or raw.get("recommendation") or "HOLD").strip().upper(),
                "confidence": float(raw.get("confidence") or 0.5),
                "reasoning_summary": reasoning,
                "evidence_refs": list(raw.get("evidence_refs") or []),
                "blockers": list(raw.get("blockers") or []),
                "next_actions": list(raw.get("next_actions") or []),
            }
            return normalized
        except Exception as e:
            logger.debug("Stage-exit LLM decision failed for run %s stage %s: %s", str(run.id)[:8], stage, e)
            return None

    def _collect_recon_convergence_signals(
        self,
        db: Session,
        run: Run,
        run_id_str: str,
        pipeline,
    ) -> Dict[str, Any]:
        """Collect recon convergence and blocker metrics for guarded stage exit."""
        from apps.agentic_orchestrator.pipeline_controller import PipelineStage, STAGE_AGENTS

        stage_status = pipeline.get_stage_status(run_id_str, PipelineStage.RECON)
        expected_roles = len(STAGE_AGENTS.get(PipelineStage.RECON, []))
        completed_roles = len(stage_status.agents_completed)
        redis_client = self._get_redis_client()

        endpoint_count = 0
        api_route_count = 0
        form_count = 0
        technology_count = 0
        auth_flow_count = 0
        evidence_refs: List[str] = []
        if redis_client:
            stream_keys = {
                "endpoint": f"disc:{run_id_str}:endpoint",
                "api_route": f"disc:{run_id_str}:api_route",
                "form_field": f"disc:{run_id_str}:form_field",
                "technology": f"disc:{run_id_str}:technology",
                "login_form": f"disc:{run_id_str}:login_form",
            }
            try:
                endpoint_count = int(redis_client.xlen(stream_keys["endpoint"]) or 0)
                api_route_count = int(redis_client.xlen(stream_keys["api_route"]) or 0)
                form_count = int(redis_client.xlen(stream_keys["form_field"]) or 0)
                technology_count = int(redis_client.xlen(stream_keys["technology"]) or 0)
                auth_flow_count = int(redis_client.xlen(stream_keys["login_form"]) or 0)
                evidence_refs = [f"redis:{k}" for k in stream_keys.values()]
            except Exception:
                pass

        total_discovery = endpoint_count + api_route_count + form_count + technology_count + auth_flow_count
        now_ts = time.time()
        if not hasattr(self, "_recon_novelty_state"):
            self._recon_novelty_state = {}
        prev = self._recon_novelty_state.get(run_id_str, {"count": 0, "ts": now_ts})
        elapsed_sec = max(1.0, now_ts - float(prev.get("ts", now_ts)))
        delta = max(0, total_discovery - int(prev.get("count", 0)))
        novelty_slope = float(delta) / elapsed_sec
        self._recon_novelty_state[run_id_str] = {"count": total_discovery, "ts": now_ts}

        unresolved_auth_prereqs = 0
        auth_enabled = os.getenv("ENABLE_AUTH_SETUP_PHASE", "false").lower() == "true"
        scope_auth = (run.scope or {}).get("auth", {}) if isinstance(run.scope, dict) else {}
        has_scope_auth = isinstance(scope_auth, dict) and scope_auth.get("auth_type", "none") != "none"
        force_auth_all = os.getenv("FORCE_AUTH_SETUP_ALL_TARGETS", "false").lower() in ("true", "1", "yes")
        has_auth_config = auth_enabled and (has_scope_auth or force_auth_all)
        if has_auth_config and redis_client:
            domains = [
                d.lstrip("*.").split(":")[0]
                for d in self._extract_allowed_domains(run.scope or {})
                if d
            ]
            ready_count = 0
            for domain in domains:
                try:
                    if redis_client.exists(f"creds:{run_id_str}:{domain}:ready"):
                        ready_count += 1
                except Exception:
                    continue
            unresolved_auth_prereqs = max(0, len(domains) - ready_count)

        recon_blockers_count = 0
        try:
            recon_blockers_count = int(
                db.execute(
                    sa_text(
                        """
                        SELECT COUNT(*)
                        FROM execution_telemetry
                        WHERE run_id = :rid
                          AND success = false
                          AND failure_class IN ('POLICY_DENIED', 'SCOPE_VIOLATION', 'AUTH_REQUIRED')
                        """
                    ),
                    {"rid": run_id_str},
                ).scalar()
                or 0
            )
        except Exception:
            recon_blockers_count = 0

        mandatory_artifacts_complete = bool(endpoint_count > 0 or api_route_count > 0 or form_count > 0)
        return {
            "expected_recon_roles": expected_roles,
            "completed_recon_roles": completed_roles,
            "mandatory_artifacts_complete": mandatory_artifacts_complete,
            "recon_novelty_slope": novelty_slope,
            "unresolved_auth_prereqs": unresolved_auth_prereqs,
            "recon_blockers_count": recon_blockers_count,
            "queue_healthy": True,
            "scope_ok": True,
            "evidence_refs": evidence_refs,
            "recon_discovery_counts": {
                "endpoint": endpoint_count,
                "api_route": api_route_count,
                "form_field": form_count,
                "technology": technology_count,
                "login_form": auth_flow_count,
            },
        }

    def _build_retest_instructions(self, finding_row) -> str:
        """Build CVE-enriched retest instructions from a finding DB row.

        Args:
            finding_row: DB row with (id, title, affected_target, finding_type, validator_notes, cwe_ids, cve_ids)
        """
        title = finding_row[1] or "Unknown"
        target = finding_row[2] or "unknown"
        vuln_type = finding_row[3] or ""
        notes = finding_row[4] or "needs confirmation"
        cwe_ids = finding_row[5] if len(finding_row) > 5 else None
        cve_ids = finding_row[6] if len(finding_row) > 6 else None

        parts = [f"Retest: {title} at {target}."]

        if cwe_ids and isinstance(cwe_ids, list) and cwe_ids:
            # Map CWE IDs to names for actionable guidance
            CWE_NAMES = {
                "CWE-79": "Cross-site Scripting (XSS)",
                "CWE-89": "SQL Injection",
                "CWE-78": "OS Command Injection",
                "CWE-22": "Path Traversal",
                "CWE-918": "Server-Side Request Forgery (SSRF)",
                "CWE-352": "Cross-Site Request Forgery (CSRF)",
                "CWE-601": "Open Redirect",
                "CWE-639": "Insecure Direct Object Reference (IDOR)",
                "CWE-611": "XML External Entity (XXE)",
                "CWE-502": "Insecure Deserialization",
                "CWE-94": "Code Injection",
                "CWE-1336": "Server-Side Template Injection (SSTI)",
                "CWE-287": "Authentication Bypass",
                "CWE-434": "Unrestricted File Upload",
                "CWE-284": "Broken Access Control",
                "CWE-200": "Information Disclosure",
            }
            cwe_str = ", ".join(f"{c} ({CWE_NAMES.get(c, '')})" for c in cwe_ids[:3])
            parts.append(f"CWE: {cwe_str}.")

        if cve_ids and isinstance(cve_ids, list) and cve_ids:
            parts.append(f"Known CVEs: {', '.join(cve_ids[:5])}.")
            parts.append("Use CVE-specific exploitation techniques to confirm the vulnerability.")

        parts.append(f"Validator says: {notes}")
        return " ".join(parts)

    def _build_mission_brief(self, db, run) -> str:
        """Build a mission brief from project/scope data for agent context.

        Determines engagement type (CTF, bug bounty, client work) and builds
        a structured brief the Swarm Manager confirms before passing to agents.
        """
        scope = getattr(run, 'scope', {}) or {}
        start_url = scope.get("start_url", scope.get("target_url", ""))
        allowed_domains = self._extract_allowed_domains(scope)

        # Query project data for engagement context
        project_name = ""
        customer_id = ""
        rules_of_engagement = ""
        target_url = ""
        try:
            row = db.execute(sa_text(
                "SELECT name, customer_id, target_url, rules_of_engagement "
                "FROM projects WHERE id = :pid"
            ), {"pid": str(run.project_id)}).fetchone()
            if row:
                project_name = row[0] or ""
                customer_id = row[1] or ""
                target_url = row[2] or ""
                rules_of_engagement = row[3] or ""
        except Exception as e:
            logger.debug("Could not load project data: %s", e)

        # Query scope_json for detailed scope constraints
        scope_type = scope.get("scope_type", "web_app")
        attack_vectors_allowed = scope.get("attack_vectors_allowed", [])
        attack_vectors_prohibited = scope.get("attack_vectors_prohibited", [])
        approved_tools = scope.get("approved_tools", [])

        if not scope_type and run.scope_id:
            try:
                scope_row = db.execute(sa_text(
                    "SELECT scope_json FROM scopes WHERE id = :sid"
                ), {"sid": str(run.scope_id)}).fetchone()
                if scope_row and scope_row[0]:
                    scope_json = scope_row[0] if isinstance(scope_row[0], dict) else json.loads(scope_row[0])
                    scope_type = scope_json.get("scope_type", "web_app")
                    attack_vectors_allowed = scope_json.get("attack_vectors_allowed", [])
                    attack_vectors_prohibited = scope_json.get("attack_vectors_prohibited", [])
                    approved_tools = scope_json.get("approved_tools", [])
            except Exception as e:
                logger.debug("Could not load scope_json: %s", e)

        run_intent = getattr(run, "engagement_intent", None)
        if isinstance(run_intent, str):
            try:
                run_intent = EngagementIntent(run_intent)
            except ValueError:
                run_intent = EngagementIntent.BUG_BOUNTY
        if run_intent is None:
            run_intent = EngagementIntent.BUG_BOUNTY

        engagement_type = {
            EngagementIntent.CTF_FLAG: "ctf",
            EngagementIntent.BUG_BOUNTY: "bug_bounty",
            EngagementIntent.CLIENT_COMPLIANCE: "client_compliance",
        }.get(run_intent, "bug_bounty")

        # Build structured brief
        brief_parts = [
            f"ENGAGEMENT TYPE: {engagement_type.upper().replace('_', ' ')}",
            f"PROJECT: {project_name}" if project_name else "",
            f"TARGET: {start_url or target_url}",
            f"SCOPE TYPE: {scope_type}",
            f"ALLOWED DOMAINS: {', '.join(allowed_domains[:10])}" if allowed_domains else "",
        ]

        if rules_of_engagement:
            brief_parts.append(f"RULES OF ENGAGEMENT: {rules_of_engagement[:500]}")
        if attack_vectors_allowed:
            brief_parts.append(f"ALLOWED VECTORS: {', '.join(attack_vectors_allowed[:10])}")
        if attack_vectors_prohibited:
            brief_parts.append(f"PROHIBITED VECTORS: {', '.join(attack_vectors_prohibited[:10])}")
        if approved_tools:
            brief_parts.append(f"APPROVED TOOLS: {', '.join(approved_tools[:10])}")

        # Inject run-specific objective (e.g., CVE-Bench, XBOW task prompts)
        run_objective = getattr(run, "objective", None) or ""
        if run_objective:
            brief_parts.append(f"OBJECTIVE: {run_objective[:2000]}")

        # Engagement-specific instructions
        if engagement_type == "ctf":
            if run_objective:
                brief_parts.append(
                    "INSTRUCTIONS: CTF mode. Follow the OBJECTIVE above precisely. "
                    "Prioritize exploitation depth and flag extraction provenance."
                )
            else:
                brief_parts.append(
                    "INSTRUCTIONS: CTF objective. Prioritize exploitation depth and flag extraction provenance."
                )
        elif engagement_type == "bug_bounty":
            brief_parts.append(
                "INSTRUCTIONS: Bug bounty program. Focus on high-severity findings eligible for bounty. "
                "Respect rate limits. Do NOT test DoS, social engineering, or physical access."
            )
        elif engagement_type == "client_compliance":
            frameworks = getattr(run, "compliance_frameworks", None) or []
            if frameworks:
                brief_parts.append(f"COMPLIANCE FRAMEWORKS: {', '.join(str(f) for f in frameworks[:10])}")
            brief_parts.append(
                "INSTRUCTIONS: Client compliance engagement. Map findings to framework controls and preserve evidence traceability."
            )

        # Inject latest retrospective excerpt if available
        try:
            _cid = db.execute(sa_text(
                "SELECT customer_id FROM projects WHERE id = :pid"
            ), {"pid": str(run.project_id)}).fetchone()
            if _cid and _cid[0]:
                _retro_row = db.execute(sa_text(
                    "SELECT memory_value FROM client_memory "
                    "WHERE customer_id = :cid AND memory_key = 'RUN_RETROSPECTIVE'"
                ), {"cid": _cid[0]}).fetchone()
                if _retro_row and _retro_row[0]:
                    _retro_data = json.loads(_retro_row[0]) if isinstance(_retro_row[0], str) else _retro_row[0]
                    if isinstance(_retro_data, list) and _retro_data:
                        _latest = _retro_data[-1]
                        _excerpt = _latest.get("retrospective", "")[:500]
                        if _excerpt:
                            brief_parts.append(f"\nPREVIOUS RUN INSIGHTS: {_excerpt}")
        except Exception:
            pass

        brief = "\n".join(p for p in brief_parts if p)
        logger.info(
            "Mission brief for run %s: type=%s, target=%s, domains=%d",
            run.id, engagement_type, start_url or target_url, len(allowed_domains),
        )
        return brief

    def _build_cross_run_learnings(self, db, run) -> str:
        """Build cross-run intelligence from client_memory for agent prompt injection.

        Reads SUCCESSFUL_BYPASSES, HARDENED_PATTERNS, TECHNIQUE_EFFECTIVENESS, and
        RUN_RETROSPECTIVE — all written by LearningCurator at previous run finalization.
        Returns a formatted text block (max ~3KB) for the AGENT_CROSS_RUN_LEARNINGS env var.
        """
        try:
            customer_id = self._get_customer_id(db, run)
            if not customer_id:
                return ""

            sections = []

            # v87: Compressed episode replay — validated finding tool chains
            try:
                from apps.agentic_orchestrator.episode_replay import build_episode_replay
                episode_section = build_episode_replay(db, customer_id)
                if episode_section:
                    sections.append(episode_section)
            except Exception as e:
                logger.debug("Episode replay unavailable: %s", e)

            # Load previous run retrospective
            retro_row = db.execute(sa_text(
                "SELECT memory_value FROM client_memory "
                "WHERE customer_id = :cid AND memory_key = 'RUN_RETROSPECTIVE'"
            ), {"cid": customer_id}).fetchone()
            if retro_row and retro_row[0]:
                retro_data = json.loads(retro_row[0]) if isinstance(retro_row[0], str) else retro_row[0]
                if isinstance(retro_data, list) and retro_data:
                    latest = retro_data[-1].get("retrospective", "")[:800]
                    if latest:
                        sections.append(f"=== PREVIOUS RUN INSIGHTS ===\n{latest}")

            # Load successful bypasses
            bypass_row = db.execute(sa_text(
                "SELECT memory_value FROM client_memory "
                "WHERE customer_id = :cid AND memory_key = 'SUCCESSFUL_BYPASSES'"
            ), {"cid": customer_id}).fetchone()
            if bypass_row and bypass_row[0]:
                bypass_data = json.loads(bypass_row[0]) if isinstance(bypass_row[0], str) else bypass_row[0]
                if isinstance(bypass_data, list) and bypass_data:
                    lines = []
                    for b in bypass_data[:10]:
                        fc = b.get("failure_class_bypassed", "?")
                        at = b.get("action_type", "?")
                        ep = b.get("target_endpoint_pattern", "?")[:50]
                        rd = b.get("adaptation_round", "?")
                        lines.append(f"- {fc} bypassed via {at} on {ep} (round {rd})")
                    sections.append(
                        "=== WORKING BYPASSES (proven against this target) ===\n"
                        + "\n".join(lines)
                    )

            # Load hardened patterns
            hardened_row = db.execute(sa_text(
                "SELECT memory_value FROM client_memory "
                "WHERE customer_id = :cid AND memory_key = 'HARDENED_PATTERNS'"
            ), {"cid": customer_id}).fetchone()
            if hardened_row and hardened_row[0]:
                hardened_data = json.loads(hardened_row[0]) if isinstance(hardened_row[0], str) else hardened_row[0]
                if isinstance(hardened_data, list) and hardened_data:
                    lines = []
                    for h in hardened_data[:8]:
                        ep = h.get("endpoint_pattern", "?")[:50]
                        attempts = h.get("total_attempts", "?")
                        fcs = ", ".join(h.get("failure_classes", [])[:3])
                        lines.append(f"- {ep} ({attempts} attempts, failures: {fcs})")
                    sections.append(
                        "=== HARDENED ENDPOINTS (low priority — resist all techniques) ===\n"
                        + "\n".join(lines)
                    )

            # Load technique effectiveness
            eff_row = db.execute(sa_text(
                "SELECT memory_value FROM client_memory "
                "WHERE customer_id = :cid AND memory_key = 'TECHNIQUE_EFFECTIVENESS'"
            ), {"cid": customer_id}).fetchone()
            if eff_row and eff_row[0]:
                eff_data = json.loads(eff_row[0]) if isinstance(eff_row[0], str) else eff_row[0]
                if isinstance(eff_data, list) and eff_data:
                    lines = []
                    for t in sorted(eff_data, key=lambda x: x.get("success_rate", 0), reverse=True)[:8]:
                        cmd = t.get("command_id", "?")
                        rate = t.get("success_rate", 0)
                        rounds = t.get("avg_adaptation_rounds", 0)
                        lines.append(f"- {cmd}: {rate:.0%} success, avg {rounds:.1f} adaptation rounds")
                    sections.append(
                        "=== TOOL EFFECTIVENESS (from prior runs) ===\n"
                        + "\n".join(lines)
                    )

            # Load persistent target knowledge (tech stack, endpoints, target patterns)
            for mem_key, section_title in [
                ("technology_stack", "TARGET TECH STACK"),
                ("target_patterns", "TARGET PATTERNS"),
            ]:
                row = db.execute(sa_text(
                    "SELECT memory_value FROM client_memory "
                    "WHERE customer_id = :cid AND memory_key = :key"
                ), {"cid": customer_id, "key": mem_key}).fetchone()
                if row and row[0]:
                    mem_data = json.loads(row[0]) if isinstance(row[0], str) else row[0]
                    if isinstance(mem_data, dict) and mem_data:
                        lines = [f"- {k}: {v}" for k, v in list(mem_data.items())[:10]
                                 if v and k != "last_scanned"]
                        if lines:
                            sections.append(f"=== {section_title} (from prior runs) ===\n" + "\n".join(lines))

            if not sections:
                return ""

            result = "\n\n".join(sections)
            # Cap at 8KB to prevent oversized env vars
            MAX_LEARNINGS_CHARS = 8192
            if len(result) > MAX_LEARNINGS_CHARS:
                result = result[:MAX_LEARNINGS_CHARS]
            logger.info(
                "Cross-run learnings for run %s: %d chars, %d sections",
                str(run.id)[:8], len(result), len(sections),
            )
            return result

        except Exception as e:
            logger.debug("Failed to build cross-run learnings: %s", e)
            try:
                db.rollback()
            except Exception:
                pass
            return ""

    def _tick_execution_graph(self, db, run, scope_policy) -> None:
        """Run one tick of the DAG-based execution graph.

        Replaces _ensure_phase_tasks + _process_tool_phase when VEXT_EXECUTION_GRAPH_ENABLED=true.
        Creates graph on first call, then dispatches ready nodes each tick.
        """
        run_id_str = str(run.id)
        try:
            from apps.agentic_orchestrator.graph_executor import GraphExecutor
            from apps.agentic_orchestrator.graph_planner import GraphPlanner
            from apps.agentic_orchestrator.execution_graph import ExecutionGraph

            # Get or create graph executor for this run
            if run_id_str not in self._graph_executors:
                redis = self._get_redis_client()
                # Try to restore from Redis (orchestrator restart case)
                executor = GraphExecutor.restore(run_id_str, redis) if redis else None
                if not executor:
                    # Create graph from template
                    planner = GraphPlanner()
                    domains = self._extract_scope_domains(run, scope_policy)
                    graph = planner.plan_from_template(domains)
                    executor = GraphExecutor(
                        run_id=run_id_str, graph=graph, redis_client=redis,
                    )
                    logger.info(
                        "Created execution graph for run %s: %d nodes, %d domains",
                        run_id_str[:8],
                        len(graph.nodes) if graph else 0,
                        len(domains),
                    )
                self._graph_executors[run_id_str] = executor

            executor = self._graph_executors[run_id_str]

            # Dispatch function: creates SwarmTaskEnhanced + launches pod
            def _dispatch_node(node):
                return self._dispatch_graph_node(db, run, node, scope_policy)

            dispatched = executor.tick(db, _dispatch_node)
            if dispatched > 0:
                logger.info(
                    "Graph executor dispatched %d nodes for run %s",
                    dispatched, run_id_str[:8],
                )

            # Check replan triggers
            trigger = executor.should_replan()
            if trigger:
                slate_data = {}
                slate = self._attack_slates.get(run_id_str)
                if slate:
                    slate_data = slate.read()
                planner = GraphPlanner()
                new_graph = planner.replan(executor.graph, trigger, slate_data)
                if new_graph:
                    executor.graph = new_graph
                    executor.persist()
                    logger.info(
                        "Replanned execution graph for run %s (trigger=%s)",
                        run_id_str[:8], trigger,
                    )

        except Exception as e:
            logger.warning(
                "Execution graph tick failed for run %s, falling back to phase dispatch: %s",
                run_id_str[:8], e,
            )
            # Fallback: use legacy phase-based dispatch
            current_phase = self._phase_controller.get_current_phase(db, run.id)
            self._ensure_phase_tasks(db, run, current_phase, scope_policy)
            self._process_tool_phase(db, run, scope_policy, None)
            self._process_browser_phase(db, run, scope_policy, None)

    def _dispatch_graph_node(self, db, run, node, scope_policy):
        """Dispatch a single graph node as a SwarmTaskEnhanced + pod launch.

        Returns the swarm_task_id on success, None on failure.
        """
        try:
            run_id_str = str(run.id)
            # Create a SwarmTaskEnhanced row
            task_id = str(__import__('uuid').uuid4())
            db.execute(sa_text("""
                INSERT INTO swarm_tasks_v2
                    (id, run_id, task_type, command_id, status, phase,
                     input_params, priority, approval_tier, dedupe_key)
                VALUES
                    (:tid, :rid, :ttype, :cmd, 'QUEUED', :phase,
                     :params, :priority, 'A', :dedupe)
            """), {
                "tid": task_id,
                "rid": str(run.id),
                "ttype": node.task_type,
                "cmd": node.command_id if node.task_type != "OPERATOR_CHAIN" else None,
                "phase": "GRAPH_DISPATCH",
                "params": json.dumps(node.input_params),
                "priority": 8,
                "dedupe": f"graph-{node.id}-{run_id_str[:8]}",
            })
            db.commit()
            return task_id
        except Exception as e:
            logger.warning("Failed to dispatch graph node %s: %s", node.id, e)
            try:
                db.rollback()
            except Exception:
                pass
            return None

    def _compact_attack_slate(self, db, run, run_id_str: str) -> None:
        """Compact the shared attack slate for this run.

        Reads discovery streams, heartbeats, and findings to build a coherent
        surface state that all agents can read each iteration.
        """
        try:
            from apps.agentic_orchestrator.attack_slate import AttackSlate, ATTACK_SLATE_ENABLED
            if not ATTACK_SLATE_ENABLED:
                return
            redis = self._get_redis_client()
            if not redis:
                return
            if run_id_str not in self._attack_slates:
                self._attack_slates[run_id_str] = AttackSlate(
                    run_id=run_id_str, redis_client=redis,
                )
            self._attack_slates[run_id_str].compact(db)
        except Exception as e:
            logger.debug("Attack slate compact failed for run %s: %s", run_id_str[:8], e)

    def _maybe_update_swarm_directive(self, db, run, run_id_str: str) -> None:
        """Push a swarm-wide strategy directive when patterns are detected.

        Checks WAF block counts and agent strategy proposals. When thresholds
        are exceeded, writes a directive to Redis that all agents read.
        Called from the orchestrator's main polling loop (~every 30s).
        """
        redis = self._get_redis_client()
        if not redis:
            return

        directive_key = f"swarm_directive:{run_id_str}"

        try:
            # Check if we already have a recent directive (throttle to 1 per 5 min)
            existing = redis.get(directive_key)
            if existing:
                return  # Already have an active directive

            # Aggregate WAF blocks from ETR data
            scope = run.scope or {}
            domains = scope.get("allowed_domains", scope.get("domains", []))
            start_url = scope.get("start_url", scope.get("target_url", scope.get("base_url", "")))
            if not domains and start_url:
                from urllib.parse import urlparse
                parsed = urlparse(start_url)
                if parsed.hostname:
                    domains = [parsed.hostname]

            if not domains:
                return

            primary_domain = domains[0]

            # Count WAF-related failures from execution_telemetry
            waf_count = 0
            total_count = 0
            try:
                row = db.execute(sa_text(
                    "SELECT "
                    "  COUNT(*) FILTER (WHERE failure_class IN ('WAF_BLOCK', 'RATE_LIMIT')) AS waf, "
                    "  COUNT(*) AS total "
                    "FROM execution_telemetry WHERE run_id = :rid AND success = false"
                ), {"rid": run_id_str}).fetchone()
                if row:
                    waf_count = row[0] or 0
                    total_count = row[1] or 0
            except Exception:
                try:
                    db.rollback()
                except Exception:
                    pass
                return

            # Threshold: 20+ WAF blocks OR WAF is >50% of all failures
            if waf_count < 20 and (total_count < 10 or waf_count / max(total_count, 1) < 0.5):
                return

            # Build directive
            directive = (
                f"STRATEGY SHIFT: Target {primary_domain} has aggressive WAF/rate limiting "
                f"({waf_count} blocks detected across all agents).\n"
                "ALL AGENTS MUST:\n"
                "1. Use browser ONLY for WAF-blocked domains (CLI tools are ineffective)\n"
                "2. Focus on API endpoints (/api/, /graphql, /v1/) — may have weaker WAF rules\n"
                "3. Try business logic, IDOR, auth bypass — injection scanning is blocked\n"
                "4. Use http_request with realistic User-Agent and headers\n"
                "5. Write custom scripts instead of using blocked CLI tools"
            )

            # Write to Redis with 5-minute TTL (will be re-evaluated after expiry)
            redis.setex(directive_key, 300, directive)
            logger.info(
                "Swarm directive issued for run %s: %d WAF blocks / %d total failures on %s",
                run_id_str[:8], waf_count, total_count, primary_domain,
            )

        except Exception as e:
            logger.debug("Failed to update swarm directive for run %s: %s", run_id_str[:8], e)

    def _pipeline_stage_recon(self, db, run, pipeline, intel_store, env_vars,
                               agent_image, namespace, run_id_str, elapsed_minutes):
        """Stage 1: Launch recon agents — TARS or autonomous per specialty config.

        Most recon agents use autonomous mode (Playwright + CLI), but the `recon`
        specialty gets TARS (Kali desktop + UI-TARS + flagship) for interactive
        visual exploration of the target application.
        """
        from apps.agentic_orchestrator.k8s_jobs import launch_recon_agent_pod, count_active_agent_pods
        from apps.agentic_orchestrator.pipeline_controller import PipelineStage, STAGE_AGENTS

        # Swarm Manager confirms scope and builds mission brief
        mission_brief = self._build_mission_brief(db, run)
        cross_run_learnings = self._build_cross_run_learnings(db, run)

        # ── v45: Launch AUTH agent BEFORE recon agents (if auth configured) ──
        auth_enabled = os.getenv("ENABLE_AUTH_SETUP_PHASE", "false").lower() == "true"
        scope_auth = (run.scope or {}).get("auth", {})
        has_auth_config = (
            auth_enabled and (
                os.getenv("AUTH_EMAIL_ALIAS", "") or
                (isinstance(scope_auth, dict) and scope_auth.get("auth_type", "none") != "none")
            )
        )

        auth_launch_key = f"_auth_setup_launched_{run_id_str}"
        if has_auth_config and not getattr(self, auth_launch_key, False):
            try:
                auth_context_ref = self._build_agent_context_ref(
                    run=run,
                    phase="AUTH_SETUP",
                    agent_key=f"auth-setup-{run_id_str[:12]}",
                    mission_brief=mission_brief,
                    cross_run_learnings=cross_run_learnings,
                    intel_shards={"stage": "AUTH_SETUP", "role": "auth_login"},
                )
                auth_env = {
                    **env_vars,
                    "AGENT_PIPELINE_STAGE": "AUTH_SETUP",
                    "AGENT_PIPELINE_MODE": "autonomous",
                    "AGENT_PHASE_GROUP": "RECON",
                    "AGENT_CONTEXT_REF": auth_context_ref,
                }
                from apps.agentic_orchestrator.k8s_jobs import launch_recon_agent_pod
                launch_recon_agent_pod(
                    run_id=run_id_str,
                    namespace=namespace,
                    image=agent_image,
                    env_vars=auth_env,
                    agent_index=99,  # Dedicated index for auth agent
                    agent_specialty="auth_login",
                )
                setattr(self, auth_launch_key, True)
                logger.info("Run %s: Launched AUTH_SETUP agent before RECON (email=%s)",
                           run_id_str[:8], os.getenv("AUTH_EMAIL_ALIAS", "scope-provided"))

                # Brief delay to let auth agent start before recon flood
                import time as _time_mod
                _time_mod.sleep(5)
            except Exception as e:
                logger.error("Failed to launch AUTH agent for run %s: %s", run.id, e)

        # ── v45: Run pre-flight target scoring (if enabled) ──
        scoring_enabled = os.getenv("ENABLE_TARGET_SCORING", "false").lower() == "true"
        if scoring_enabled:
            try:
                from apps.agentic_orchestrator.target_scorer import score_targets, store_scores_to_redis
                domains = self._extract_allowed_domains(run.scope or {})
                if domains:
                    try:
                        loop = asyncio.get_event_loop()
                        if loop.is_running():
                            # Already in async context — create new loop in thread
                            import concurrent.futures
                            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                                scores = pool.submit(
                                    lambda: asyncio.new_event_loop().run_until_complete(
                                        score_targets(domains[:20], timeout=8, concurrent=5)
                                    )
                                ).result(timeout=60)
                        else:
                            scores = loop.run_until_complete(
                                score_targets(domains[:20], timeout=8, concurrent=5)
                            )
                    except RuntimeError:
                        # No event loop — create one
                        scores = asyncio.new_event_loop().run_until_complete(
                            score_targets(domains[:20], timeout=8, concurrent=5)
                        )
                    if scores:
                        redis_url = os.getenv("REDIS_URL", "")
                        if redis_url:
                            import redis as _redis_mod
                            rc = _redis_mod.from_url(redis_url, decode_responses=True)
                            store_scores_to_redis(rc, run_id_str, scores)
                        logger.info(
                            "Run %s: Target scoring complete — %d domains scored (top: %s=%d)",
                            run_id_str[:8], len(scores),
                            scores[0].domain if scores else "?",
                            scores[0].priority_score if scores else 0,
                        )
            except Exception as e:
                logger.warning("Target scoring failed for run %s (non-fatal): %s", run_id_str[:8], e)

        # ── v62: Launch SOURCE_ANALYST agent during RECON (if source code available) ──
        _sa_launched_key = f"_source_analyst_launched_{run_id_str}"
        _inline_source = ((run.scope or {}).get("source_code") or {}).get("inline_source", "")
        if _inline_source and len(_inline_source) >= 50 and not getattr(self, _sa_launched_key, False):
            try:
                logger.info("SOURCE ANALYSIS PHASE: %d chars of source code for run %s",
                            len(_inline_source), run_id_str[:8])
                sa_context_ref = self._build_agent_context_ref(
                    run=run,
                    phase="SOURCE_ANALYSIS",
                    agent_key=f"source-analyst-{run_id_str[:12]}",
                    mission_brief=mission_brief,
                    cross_run_learnings=cross_run_learnings,
                    intel_shards={
                        "stage": "SOURCE_ANALYSIS",
                        "role": "source_analyst",
                        "inline_source": _inline_source[:20000],
                    },
                )
                sa_env = {
                    **env_vars,
                    "AGENT_PIPELINE_STAGE": "SOURCE_ANALYSIS",
                    "AGENT_PIPELINE_MODE": "autonomous",
                    "AGENT_PHASE_GROUP": "RECON",
                    "AGENT_CONTEXT_REF": sa_context_ref,
                    "AGENT_SPECIALTY": "source_analyst",
                }
                # v63: Route source analyst to dedicated Qwen2.5-Coder-32B if configured
                _sa_llm_url = os.getenv("SOURCE_ANALYST_LLM_BASE_URL", "")
                _sa_llm_model = os.getenv("SOURCE_ANALYST_LLM_MODEL", "")
                if _sa_llm_url:
                    sa_env["OPENAI_BASE_URL"] = _sa_llm_url
                    logger.info("SOURCE_ANALYST LLM override: %s", _sa_llm_url)
                if _sa_llm_model:
                    sa_env["OPENAI_MODEL"] = _sa_llm_model
                launch_recon_agent_pod(
                    run_id=run_id_str, namespace=namespace, image=agent_image,
                    env_vars=sa_env, agent_index=98,
                    agent_specialty="source_analyst",
                )
                setattr(self, _sa_launched_key, True)
                logger.info("Launched SOURCE_ANALYST agent for run %s", run_id_str[:8])
            except Exception as e:
                logger.error("Failed to launch SOURCE_ANALYST for run %s: %s", run.id, e)

        recon_roles = STAGE_AGENTS[PipelineStage.RECON]
        for i, role in enumerate(recon_roles):
            try:
                recon_context_ref = self._build_agent_context_ref(
                    run=run,
                    phase="RECON",
                    agent_key=f"recon-{role}-{i}",
                    mission_brief=mission_brief,
                    cross_run_learnings=cross_run_learnings,
                    intel_shards={"stage": "RECON", "role": role},
                )
                recon_env = {
                    **env_vars,
                    "AGENT_PIPELINE_STAGE": "RECON",
                    "AGENT_PIPELINE_MODE": "autonomous",
                    "AGENT_PHASE_GROUP": "RECON",
                    "AGENT_CONTEXT_REF": recon_context_ref,
                    "AGENT_MODE_PROFILE": "autonomous",
                    "AGENT_RUNTIME_MODE": "autonomous",
                    "AGENT_MAX_DIRECTED_ITERS": "80",
                }

                launch_recon_agent_pod(
                    run_id=run_id_str,
                    namespace=namespace,
                    image=agent_image,
                    env_vars=recon_env,
                    agent_index=i,
                    agent_specialty=role,
                )
            except Exception as e:
                logger.error("Failed to launch recon agent %s for run %s: %s", role, run.id, e)

        # Seed discovery queue with target scope
        self._seed_target_scope(run, None)

        # Detect completed recon pods via K8s API and record in pipeline
        # RECON uses recon pods (vext-recon-* naming)
        self._detect_completed_agent_pods(
            run_id_str, namespace, recon_roles, pipeline, PipelineStage.RECON,
            job_prefix="vext-recon-",
        )

        recon_signals = self._collect_recon_convergence_signals(db, run, run_id_str, pipeline)
        recon_status = pipeline.get_stage_status(run_id_str, PipelineStage.RECON)
        llm_snapshot = {
            "stage": "RECON",
            "elapsed_minutes": recon_status.elapsed_minutes,
            "expected_recon_roles": recon_signals.get("expected_recon_roles", 0),
            "completed_recon_roles": recon_signals.get("completed_recon_roles", 0),
            "mandatory_artifacts_complete": recon_signals.get("mandatory_artifacts_complete", False),
            "recon_novelty_slope": recon_signals.get("recon_novelty_slope", 0.0),
            "unresolved_auth_prereqs": recon_signals.get("unresolved_auth_prereqs", 0),
            "recon_blockers_count": recon_signals.get("recon_blockers_count", 0),
            "recon_discovery_counts": recon_signals.get("recon_discovery_counts", {}),
        }
        llm_decision = self._request_stage_exit_decision(run, "RECON", llm_snapshot)
        stage_decision = pipeline.evaluate_stage_exit(
            run_id_str,
            PipelineStage.RECON,
            llm_decision=llm_decision,
            engagement_intent=self._get_run_intent_value(run),
            scope_ok=recon_signals.get("scope_ok", True),
            queue_healthy=recon_signals.get("queue_healthy", True),
            mandatory_artifacts_complete=recon_signals.get("mandatory_artifacts_complete", False),
            unresolved_auth_prereqs=recon_signals.get("unresolved_auth_prereqs", 0),
            recon_blockers_count=recon_signals.get("recon_blockers_count", 0),
            recon_novelty_slope=recon_signals.get("recon_novelty_slope", 0.0),
            evidence_refs=recon_signals.get("evidence_refs", []),
        )

        if stage_decision.decision == "ADVANCE":
            # Collect recon intelligence before advancing
            self._aggregate_recon_intelligence(db, run, intel_store, run_id_str)
            pipeline.advance_stage(run_id_str, PipelineStage.RECON)

            # ── v45: Auto-discover and launch SAST agents from RECON intel ──
            self._auto_launch_sast_from_recon(
                db, run, env_vars, agent_image, namespace, run_id_str,
            )

            # Clean up recon pods — keep source analyst alive for async hypothesis delivery
            cleanup_run_pods(run_id_str, namespace, exclude_substrings=["-98"])
        else:
            logger.info(
                "Run %s RECON hold: decision=%s source=%s blockers=%s",
                run_id_str[:8],
                stage_decision.decision,
                stage_decision.source,
                stage_decision.blockers[:4],
            )

    def _detect_completed_agent_pods(self, run_id_str, namespace, roles, pipeline, stage,
                                      job_prefix="vext-attack-"):
        """Check K8s job status for agent pods and record completions."""
        from kubernetes import client
        from kubernetes.client.rest import ApiException
        from apps.agentic_orchestrator.k8s_jobs import _load_k8s_config

        try:
            _load_k8s_config()
            batch_api = client.BatchV1Api()

            for i, role in enumerate(roles):
                job_names = [f"{job_prefix}{run_id_str[:8]}-{i:02d}"]

                for job_name in job_names:
                    try:
                        job = batch_api.read_namespaced_job(job_name, namespace)
                        succeeded = job.status.succeeded or 0
                        failed = job.status.failed or 0
                        active = job.status.active or 0

                        if succeeded > 0 or (failed > 0 and active == 0):
                            # Pod finished — record completion with per-index identity so
                            # duplicate role slots (e.g., extra attack passes) are counted.
                            completion_id = f"{role}#{i}"
                            pipeline.record_agent_completed(run_id_str, stage, completion_id)
                            logger.info(
                                "Run %s: agent %s (%s) completed (succeeded=%d, failed=%d)",
                                run_id_str[:8], completion_id, job_name, succeeded, failed,
                            )
                            break
                    except ApiException as e:
                        if e.status != 404:
                            logger.warning("Error checking job %s: %s", job_name, e)
        except Exception as e:
            logger.warning("Failed to detect completed agent pods for run %s: %s", run_id_str[:8], e)

    @staticmethod
    def _extract_allowed_domains(scope: dict) -> list:
        """Extract allowed domains from scope JSON, handling all formats.

        Scope can have domains in: 'allowed_domains', 'domains', or 'targets' array.
        """
        if not scope:
            return []
        domains = list(scope.get("allowed_domains", []))
        domains.extend(scope.get("domains", []))

        # Extract from targets array (API scope format)
        for target in scope.get("targets", []):
            if isinstance(target, dict):
                value = target.get("value", "")
                if value and target.get("type") in ("domain", "web_app", "url", "wildcard", None):
                    # Normalize: strip protocol so we always store bare domains
                    if value.startswith("https://"):
                        value = value[len("https://"):]
                    elif value.startswith("http://"):
                        value = value[len("http://"):]
                    domains.append(value)

        # Extract from start_url / target_url
        from urllib.parse import urlparse as _urlparse
        for url_key in ("start_url", "target_url", "base_url"):
            url_val = scope.get(url_key, "")
            if url_val and "://" in url_val:
                parsed = _urlparse(url_val)
                if parsed.hostname:
                    domains.append(parsed.hostname)

        # Deduplicate while preserving order
        seen = set()
        unique = []
        for d in domains:
            if d and d not in seen:
                seen.add(d)
                unique.append(d)
        return unique

    @staticmethod
    def _is_url_in_allowed_domains(url: str, allowed_domains: list) -> bool:
        """Check if a URL belongs to one of the allowed domains.

        Returns True if no allowed_domains (internal/CTF targets allow all).
        Handles wildcards: *.example.com matches api.example.com, www.example.com, etc.
        Also treats bare domains (example.com) as matching all subdomains.
        """
        if not allowed_domains:
            return True
        try:
            from urllib.parse import urlparse
            host = urlparse(url).hostname
            if not host:
                # Bare string — try splitting on /
                host = url.split("/")[0].split(":")[0]
            if not host:
                return False
            for domain in allowed_domains:
                # Strip port and wildcard prefix
                domain_host = domain.split(":")[0]
                if domain_host.startswith("*."):
                    domain_host = domain_host[2:]  # *.example.com → example.com
                # Exact match or subdomain match
                if host == domain_host or host.endswith(f".{domain_host}"):
                    return True
            return False
        except Exception:
            return False

    def _aggregate_recon_intelligence(self, db, run, intel_store, run_id_str):
        """Aggregate findings and discovery data into an AttackSurface.

        SCOPE ENFORCEMENT: All discovered URLs are filtered against allowed_domains
        before being added to the AttackSurface. Only in-scope targets reach the
        attack planner and strike agents.
        """
        from apps.agentic_orchestrator.intelligence_store import (
            AttackSurface, DiscoveredEndpoint, KnownVulnerability, OSINTResult,
        )

        scope = getattr(run, 'scope', {}) or {}
        start_url = scope.get("start_url", scope.get("target_url", ""))
        allowed_domains = self._extract_allowed_domains(scope)

        # Build attack surface from what recon agents discovered
        surface = AttackSurface(
            target_url=start_url,
            domains=allowed_domains,
        )

        # Pull endpoints from Redis discovery queue
        redis_client = self._get_redis_client()
        total_discovered = 0
        filtered_out = 0
        if redis_client:
            try:
                import json as _json

                def _parse_stream_entry(raw_entry):
                    """Parse a Redis stream entry — data is stored as JSON under 'data' key."""
                    data_field = raw_entry.get(b"data", raw_entry.get("data", b"{}"))
                    if isinstance(data_field, bytes):
                        data_field = data_field.decode("utf-8", errors="replace")
                    try:
                        return _json.loads(data_field) if isinstance(data_field, str) else {}
                    except (_json.JSONDecodeError, TypeError):
                        return {}

                seen_endpoints = set()

                # Read all discovered endpoints from Redis Streams
                for dtype in ["endpoint", "api_route", "form_field", "parameter", "login_form"]:
                    stream_key = f"disc:{run_id_str}:{dtype}"
                    try:
                        entries = redis_client.xrange(stream_key, count=500)
                        for entry_id, raw_entry in entries:
                            data = _parse_stream_entry(raw_entry)
                            url = data.get("url", data.get("value", ""))
                            if not url:
                                continue
                            total_discovered += 1
                            # SCOPE FILTER: Only allow in-scope URLs
                            if not self._is_url_in_allowed_domains(url, allowed_domains):
                                filtered_out += 1
                                continue
                            if dtype == "endpoint":
                                if url not in seen_endpoints:
                                    seen_endpoints.add(url)
                                    surface.endpoints.append(DiscoveredEndpoint(url=url, source_agent="recon"))
                            elif dtype == "api_route":
                                if url not in surface.api_routes:
                                    surface.api_routes.append(url)
                            elif dtype == "form_field":
                                fields = data.get("fields", [])
                                field_name = data.get("field", "")
                                surface.forms_with_params.append({
                                    "url": url,
                                    "field": field_name,
                                    "fields": fields,
                                })
                            elif dtype == "parameter":
                                param_name = data.get("name", data.get("param", ""))
                                surface.endpoints.append(DiscoveredEndpoint(
                                    url=url,
                                    parameters=[param_name] if param_name else [],
                                    source_agent="recon",
                                ))
                            elif dtype == "login_form":
                                surface.auth_flows.append({
                                    "url": url,
                                    "type": "login_form",
                                    "fields": data.get("fields", []),
                                })
                    except Exception as e:
                        logger.debug("Could not read stream %s: %s", stream_key, e)

                # Read technologies
                tech_stream = f"disc:{run_id_str}:technology"
                try:
                    entries = redis_client.xrange(tech_stream, count=100)
                    for _, raw_entry in entries:
                        data = _parse_stream_entry(raw_entry)
                        tech = data.get("value", data.get("name", ""))
                        if tech and tech not in surface.technologies:
                            surface.technologies.append(tech)
                except Exception:
                    pass

                # Read known vulnerabilities (from target intel + OSINT)
                kv_stream = f"disc:{run_id_str}:known_vulnerability"
                try:
                    entries = redis_client.xrange(kv_stream, count=200)
                    seen_kv = set()
                    for _, raw_entry in entries:
                        data = _parse_stream_entry(raw_entry)
                        vuln_type = data.get("vuln_type", "")
                        endpoint = data.get("endpoint", "")
                        if not vuln_type or not endpoint:
                            continue
                        # SCOPE FILTER: Only include in-scope vulnerability endpoints
                        if not self._is_url_in_allowed_domains(endpoint, allowed_domains):
                            filtered_out += 1
                            continue
                        dedup_key = f"{vuln_type}:{endpoint}:{data.get('parameter', '')}"
                        if dedup_key in seen_kv:
                            continue
                        seen_kv.add(dedup_key)
                        surface.known_vulnerabilities.append(KnownVulnerability(
                            vuln_type=vuln_type,
                            endpoint=endpoint,
                            method=data.get("method", "GET"),
                            parameter=data.get("parameter", ""),
                            severity=data.get("severity", "medium"),
                            payload_hint=data.get("payload_hint", ""),
                            verification=data.get("verification", ""),
                            source=data.get("source", ""),
                        ))
                except Exception as e:
                    logger.debug("Could not read known_vulnerability stream: %s", e)

                # Read OSINT research results
                osint_stream = f"disc:{run_id_str}:osint_result"
                try:
                    entries = redis_client.xrange(osint_stream, count=50)
                    for _, raw_entry in entries:
                        data = _parse_stream_entry(raw_entry)
                        query = data.get("query", "")
                        snippets = data.get("snippets", [])
                        if not query and not snippets:
                            continue
                        surface.osint_results.append(OSINTResult(
                            query=query,
                            snippets=snippets,
                            extracted_endpoints=data.get("extracted_endpoints", []),
                            extracted_vulns=data.get("extracted_vulns", []),
                            extracted_params=data.get("extracted_params", []),
                        ))
                        # Also add OSINT-extracted endpoints to main list (scope-filtered)
                        for ep_url in data.get("extracted_endpoints", []):
                            if ep_url and ep_url not in seen_endpoints:
                                if not self._is_url_in_allowed_domains(ep_url, allowed_domains):
                                    filtered_out += 1
                                    continue
                                seen_endpoints.add(ep_url)
                                surface.endpoints.append(DiscoveredEndpoint(
                                    url=ep_url, source_agent="osint"
                                ))
                except Exception as e:
                    logger.debug("Could not read osint_result stream: %s", e)

            except Exception as e:
                logger.warning("Failed to aggregate recon intelligence from Redis: %s", e)

        # Also pull from findings (nuclei template results have endpoint info)
        try:
            findings = db.execute(sa_text("""
                SELECT affected_target, title, finding_type
                FROM findings WHERE run_id = :rid
            """), {"rid": run_id_str}).fetchall()

            for target, title, ftype in findings:
                if target and target not in [ep.url for ep in surface.endpoints]:
                    # SCOPE FILTER: Only include in-scope finding targets
                    if not self._is_url_in_allowed_domains(target, allowed_domains):
                        filtered_out += 1
                        continue
                    surface.endpoints.append(DiscoveredEndpoint(
                        url=target, source_agent="scanner"
                    ))
        except Exception as e:
            logger.warning("Failed to pull findings for attack surface: %s", e)

        intel_store.store_attack_surface(run_id_str, surface)
        if filtered_out > 0:
            logger.info(
                "Scope filter for run %s: %d total discoveries, %d filtered out-of-scope, "
                "%d in-scope passed through (allowed_domains: %s)",
                run.id, total_discovered, filtered_out,
                total_discovered - filtered_out, allowed_domains,
            )
        logger.info(
            "Aggregated attack surface for run %s: %d endpoints, %d api_routes, "
            "%d auth_flows, %d technologies, %d known_vulns, %d osint_results",
            run.id, len(surface.endpoints), len(surface.api_routes),
            len(surface.auth_flows), len(surface.technologies),
            len(surface.known_vulnerabilities), len(surface.osint_results),
        )

    def _auto_launch_sast_from_recon(self, db, run, env_vars, agent_image,
                                      namespace, run_id_str):
        """v45: Auto-discover public repos and launch SAST agents.

        Strategy:
        1. If scope already has source_code.repo_url → launch SAST (existing behavior)
        2. If ENABLE_AUTO_SAST_DISCOVERY=true → search for public repos via web research
        3. Launch up to 3 SAST agents for discovered repos
        4. Store discovered repos in Redis for other agents to reference

        Safety guardrails:
        - Only public repos (no auth token needed)
        - Max 3 repos per run
        - Skip repos that don't match target organization
        """
        from apps.agentic_orchestrator.k8s_jobs import launch_sast_agent_pod

        agents_per_run = int(os.getenv("AGENTS_PER_RUN", "15"))
        mission_brief = self._build_mission_brief(db, run)
        cross_run_learnings = self._build_cross_run_learnings(db, run)

        scope = run.scope or {}
        max_sast_agents = 3

        # ── 1. Explicit SAST from scope (existing behavior) ──
        source_code = scope.get("source_code", {})
        sast_repo_url = source_code.get("repo_url", "")
        sast_launched = 0

        if sast_repo_url:
            sast_branch = source_code.get("branch", "main")
            sast_exclude = ",".join(source_code.get("exclude_paths", []))
            sast_token = source_code.get("pat_token", "")
            token_arn = source_code.get("token_secret_arn", "")
            if token_arn and not sast_token:
                try:
                    import boto3
                    sm = boto3.client("secretsmanager", region_name=os.getenv("AWS_REGION", "us-east-1"))
                    resp = sm.get_secret_value(SecretId=token_arn)
                    sast_token = resp.get("SecretString", "")
                except Exception as e:
                    logger.warning("Failed to resolve SAST token from Secrets Manager: %s", e)
            try:
                sast_context_ref = self._build_agent_context_ref(
                    run=run,
                    phase="SAST",
                    agent_key=f"sast-explicit-{agents_per_run}",
                    mission_brief=mission_brief,
                    cross_run_learnings=cross_run_learnings,
                    intel_shards={"stage": "SAST", "repo_url": sast_repo_url},
                )
                sast_env = {
                    **env_vars,
                    "AGENT_PIPELINE_STAGE": "SAST",
                    "AGENT_PHASE_GROUP": "RECON",
                    "AGENT_CONTEXT_REF": sast_context_ref,
                }
                launch_sast_agent_pod(
                    run_id=run_id_str, namespace=namespace, image=agent_image,
                    env_vars=sast_env, repo_url=sast_repo_url, repo_branch=sast_branch,
                    repo_token=sast_token, exclude_paths=sast_exclude,
                    agent_index=agents_per_run,
                )
                sast_launched += 1
                logger.info("Launched SAST agent for run %s (explicit repo=%s)", run_id_str[:8], sast_repo_url)
            except Exception as e:
                logger.error("Failed to launch explicit SAST agent: %s", e)

        # ── 1b. Fallback: scope.source_repos array (bug bounty runs) ──
        if not sast_repo_url and sast_launched < max_sast_agents:
            source_repos = scope.get("source_repos", [])
            if isinstance(source_repos, list):
                for repo_url in source_repos[:max_sast_agents - sast_launched]:
                    if not isinstance(repo_url, str) or not repo_url.strip():
                        continue
                    try:
                        sast_context_ref = self._build_agent_context_ref(
                            run=run,
                            phase="SAST",
                            agent_key=f"sast-repo-{agents_per_run + sast_launched}",
                            mission_brief=mission_brief,
                            cross_run_learnings=cross_run_learnings,
                            intel_shards={"stage": "SAST", "repo_url": repo_url},
                        )
                        sast_env = {
                            **env_vars,
                            "AGENT_PIPELINE_STAGE": "SAST",
                            "AGENT_PHASE_GROUP": "RECON",
                            "AGENT_CONTEXT_REF": sast_context_ref,
                        }
                        launch_sast_agent_pod(
                            run_id=run_id_str, namespace=namespace, image=agent_image,
                            env_vars=sast_env, repo_url=repo_url.strip(),
                            repo_branch="main",
                            agent_index=agents_per_run + sast_launched,
                        )
                        sast_launched += 1
                        logger.info("Launched SAST agent for run %s (source_repos=%s)",
                                   run_id_str[:8], repo_url)
                    except Exception as e:
                        logger.error("Failed to launch SAST agent for repo %s: %s", repo_url, e)

        # ── 2. Auto-discover public repos (if feature enabled) ──
        auto_sast = os.getenv("ENABLE_AUTO_SAST_DISCOVERY", "false").lower() == "true"
        if not auto_sast:
            return

        # Don't discover if we already have 3+ SAST agents
        max_sast_agents = 3
        if sast_launched >= max_sast_agents:
            return

        # Extract target info for repo discovery
        scope = run.scope or {}
        allowed_domains = self._extract_allowed_domains(scope)
        start_url = scope.get("start_url", scope.get("target_url", ""))

        if not allowed_domains and not start_url:
            return

        # Derive target name from first domain
        primary_domain = allowed_domains[0] if allowed_domains else ""
        if not primary_domain and start_url:
            try:
                from urllib.parse import urlparse
                primary_domain = urlparse(start_url).hostname or ""
            except Exception:
                pass

        if not primary_domain:
            return

        # Use the web researcher to discover repos (async → sync bridge)
        try:
            from apps.unified_agent.web_researcher import discover_source_repos

            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                        repos = pool.submit(
                            lambda: asyncio.new_event_loop().run_until_complete(
                                discover_source_repos(
                                    primary_domain.split(".")[0],  # e.g., "example"
                                    primary_domain,
                                )
                            )
                        ).result(timeout=30)
                else:
                    repos = loop.run_until_complete(
                        discover_source_repos(primary_domain.split(".")[0], primary_domain)
                    )
            except RuntimeError:
                repos = asyncio.new_event_loop().run_until_complete(
                    discover_source_repos(primary_domain.split(".")[0], primary_domain)
                )

            if not repos:
                logger.info("Run %s: No public repos discovered for %s", run_id_str[:8], primary_domain)
                return

            # Store discovered repos in Redis for reference
            redis_client = self._get_redis_client()
            if redis_client:
                try:
                    repo_data = json.dumps([
                        {"url": r.url, "name": r.name, "default_branch": r.default_branch}
                        for r in repos[:max_sast_agents]
                    ])
                    redis_client.setex(f"repos:{run_id_str}", 3600 * 6, repo_data)
                except Exception:
                    pass

            # Launch SAST agents for discovered repos
            for idx, repo in enumerate(repos[:max_sast_agents - sast_launched]):
                try:
                    sast_context_ref = self._build_agent_context_ref(
                        run=run,
                        phase="SAST",
                        agent_key=f"sast-discovered-{idx}",
                        mission_brief=mission_brief,
                        cross_run_learnings=cross_run_learnings,
                        intel_shards={"stage": "SAST", "repo_url": repo.url},
                    )
                    sast_env = {
                        **env_vars,
                        "AGENT_PIPELINE_STAGE": "SAST",
                        "AGENT_PHASE_GROUP": "RECON",
                        "AGENT_CONTEXT_REF": sast_context_ref,
                    }
                    launch_sast_agent_pod(
                        run_id=run_id_str,
                        namespace=namespace,
                        image=agent_image,
                        env_vars=sast_env,
                        repo_url=repo.url,
                        repo_branch=repo.default_branch or "main",
                        repo_token="",  # Public repos only
                        exclude_paths="node_modules/,.git/,vendor/,build/,dist/,__pycache__/,.venv/",
                        agent_index=agents_per_run + sast_launched + idx + 1,
                    )
                    logger.info(
                        "Launched auto-discovered SAST agent for run %s (repo=%s, branch=%s)",
                        run_id_str[:8], repo.url, repo.default_branch,
                    )
                except Exception as e:
                    logger.error("Failed to launch auto-SAST for repo %s: %s", repo.url, e)

            logger.info(
                "Run %s: Auto-SAST discovery complete — %d repos found, %d SAST agents launched",
                run_id_str[:8], len(repos), min(len(repos), max_sast_agents - sast_launched),
            )

        except Exception as e:
            logger.warning("Auto-SAST discovery failed for run %s (non-fatal): %s", run_id_str[:8], e)

    def _pipeline_stage_planning(self, db, run, pipeline, intel_store, run_id_str):
        """Stage 2: LLM generates attack plan from recon intelligence."""
        from apps.agentic_orchestrator.attack_planner import AttackPlanner
        from apps.agentic_orchestrator.pipeline_controller import PipelineStage

        surface = intel_store.get_attack_surface(run_id_str)
        if not surface:
            logger.warning("No attack surface for run %s — advancing with fallback plan", run.id)

        # Load past findings for cross-run learning
        past_findings = self._load_past_findings(db, run)

        # Load latest retrospective for cross-run learning
        retrospective = None
        try:
            customer_id = self._get_customer_id(db, run)
            if customer_id:
                retro_row = db.execute(sa_text(
                    "SELECT memory_value FROM client_memory "
                    "WHERE customer_id = :cid AND memory_key = 'RUN_RETROSPECTIVE'"
                ), {"cid": customer_id}).fetchone()
                if retro_row and retro_row[0]:
                    retro_data = json.loads(retro_row[0]) if isinstance(retro_row[0], str) else retro_row[0]
                    if isinstance(retro_data, list) and retro_data:
                        retrospective = retro_data[-1].get("retrospective", "")
        except Exception:
            pass

        target_classification = intel_store.get_target_classification(run_id_str)
        if not target_classification and isinstance(run.scope, dict):
            maybe_tc = run.scope.get("target_classification")
            if isinstance(maybe_tc, dict):
                target_classification = maybe_tc

        # Generate attack plan using LLM
        planner = AttackPlanner(self._strategist.llm if hasattr(self, '_strategist') else self._get_llm())
        _surface = surface or __import__('apps.agentic_orchestrator.intelligence_store',
                                          fromlist=['AttackSurface']).AttackSurface(target_url="")

        if os.getenv("STRATEGIC_PLANNER_ENABLED", "false").lower() == "true":
            # Phase 6: Strategic intelligence layer
            allowed_domains = []
            if isinstance(run.scope, dict):
                allowed_domains = run.scope.get("allowed_domains", [])
            plan = planner.plan_strategic(
                run_id=run_id_str,
                intelligence=_surface,
                past_findings=past_findings,
                retrospective=retrospective,
                target_classification=target_classification,
                allowed_domains=allowed_domains,
            )
            if plan.strategic_brief:
                intel_store.store_strategic_brief(run_id_str, plan.strategic_brief)
                logger.info(
                    "Strategic brief created for run %s: %d hypotheses, %d role directives",
                    run_id_str[:8],
                    len(plan.strategic_brief.vulnerability_hypotheses),
                    len(plan.strategic_brief.role_directives),
                )
        else:
            plan = planner.plan(
                run_id=run_id_str,
                intelligence=_surface,
                past_findings=past_findings,
                retrospective=retrospective,
                target_classification=target_classification,
            )

        intel_store.store_attack_plan(run_id_str, plan)

        logger.info(
            "Attack plan created for run %s: %d targets, agents: %s",
            run.id, plan.total_items,
            ", ".join(set(item.assigned_agent for item in plan.priority_targets)),
        )

        planning_status = pipeline.get_stage_status(run_id_str, PipelineStage.PLANNING)
        llm_snapshot = {
            "stage": "PLANNING",
            "elapsed_minutes": planning_status.elapsed_minutes,
            "plan_items": plan.total_items if plan else 0,
            "target_classification": target_classification or {},
        }
        llm_decision = self._request_stage_exit_decision(run, "PLANNING", llm_snapshot)
        stage_decision = pipeline.evaluate_stage_exit(
            run_id_str,
            PipelineStage.PLANNING,
            llm_decision=llm_decision,
            engagement_intent=self._get_run_intent_value(run),
            plan_created=bool(plan and plan.total_items > 0),
            scope_ok=True,
            queue_healthy=True,
            evidence_refs=[f"redis:intel:{run_id_str}:attack_plan"],
        )
        if stage_decision.decision == "ADVANCE":
            pipeline.advance_stage(run_id_str, PipelineStage.PLANNING)
        else:
            logger.info(
                "Run %s PLANNING hold: decision=%s source=%s",
                run_id_str[:8],
                stage_decision.decision,
                stage_decision.source,
            )

    def _pipeline_stage_attack(self, db, run, pipeline, intel_store, env_vars,
                                agent_image, namespace, run_id_str):
        """Stage 3: Launch attack agents — TARS (Kali desktop + UI-TARS + flagship)
        or autonomous (Playwright + CLI) based on each agent's `agent_type`.

        TARS agents get: Kali image, UI-TARS grounding URL, flagship LLM, methodology context.
        Autonomous agents get: standard/kali image, brain LLM, Playwright + CLI.
        """
        from apps.agentic_orchestrator.pipeline_controller import PipelineStage, STAGE_AGENTS

        plan = intel_store.get_attack_plan(run_id_str)
        attack_roles = list(STAGE_AGENTS[PipelineStage.ATTACK])

        # CTF fast path: cap attack agents to reduce LLM contention.
        # 3-5 focused agents massively outperform 26 starved agents on CTF targets.
        intent = self._get_run_intent_value(run)
        if intent == "CTF_FLAG":
            ctf_agent_cap = int(os.getenv("CTF_ATTACK_AGENT_COUNT", "26"))
            if len(attack_roles) > ctf_agent_cap:
                # Keep the most impactful specialties for CTF
                _ctf_priority = ["scanner", "injection", "xss", "auth", "access_control"]
                _prioritized = [r for r in _ctf_priority if r in attack_roles]
                _remaining = [r for r in attack_roles if r not in _ctf_priority]
                attack_roles = (_prioritized + _remaining)[:ctf_agent_cap]
                logger.info("CTF fast path: capped attack agents from %d to %d: %s",
                           len(STAGE_AGENTS[PipelineStage.ATTACK]), len(attack_roles), attack_roles)

        mission_brief = self._build_mission_brief(db, run)
        cross_run_learnings = self._build_cross_run_learnings(db, run)

        # ── v45: Wave-based spawning to avoid thundering herd on WAF targets ──
        # Disabled for CTF runs — no WAFs on Docker CTF containers, and wave
        # delays waste most of the run budget.
        wave_spawn_enabled = os.getenv("WAVE_SPAWN_ENABLED", "false").lower() == "true"
        if intent == "CTF_FLAG":
            wave_spawn_enabled = False
        wave_interval_sec = int(os.getenv("WAVE_SPAWN_INTERVAL_SEC", "300"))
        wave_size = int(os.getenv("WAVE_SPAWN_SIZE", "5"))

        # Phase 6: Load strategic brief for role-specific injection
        _strategic_brief = None
        if os.getenv("STRATEGIC_PLANNER_ENABLED", "false").lower() == "true":
            _strategic_brief = intel_store.get_strategic_brief(run_id_str)

        # Load target classification from intel_store so ATTACK agents can skip LLM classification
        _target_classification = intel_store.get_target_classification(run_id_str)
        if not _target_classification and isinstance(run.scope, dict):
            _target_classification = run.scope.get("target_classification")

        last_launched_new = False  # Track if previous iteration created a new pod
        for i, role in enumerate(attack_roles):
            # Wave spawning: only launch first N agents immediately, rest on next poll cycles
            if wave_spawn_enabled and i >= wave_size:
                # Check if enough time has elapsed for the next wave
                wave_number = i // wave_size
                wave_delay_needed = wave_number * wave_interval_sec
                from datetime import timezone as _tz
                run_started = run.started_at if run.started_at.tzinfo else run.started_at.replace(tzinfo=_tz.utc)
                elapsed_sec = (datetime.now(_tz.utc) - run_started).total_seconds()
                if elapsed_sec < wave_delay_needed:
                    logger.debug(
                        "Run %s: Wave %d not yet ready (%.0fs < %ds) — skipping agent %s",
                        run_id_str[:8], wave_number, elapsed_sec, wave_delay_needed, role,
                    )
                    continue

            # === Anti-detection: Stagger pod launches (10s between each NEW pod) ===
            if i > 0 and last_launched_new:
                time.sleep(10)

            # Get this agent's specific assignments
            assignments = intel_store.get_agent_assignments(run_id_str, role)
            assignment_items = [{
                "id": a.id, "endpoint": a.endpoint, "vuln_type": a.vuln_type,
                "attack_vector": a.attack_vector, "tools": a.tools,
                "payloads": a.payloads, "reasoning": a.reasoning,
            } for a in assignments] if assignments else []

            last_launched_new = False
            try:
                # Phase 6: Build role-specific strategic brief
                role_brief_dict = None
                if _strategic_brief:
                    role_brief_dict = self._build_role_brief(_strategic_brief, role)

                _shards = {"stage": "ATTACK", "role": role}
                if _target_classification and isinstance(_target_classification, dict):
                    _shards["target_classification"] = _target_classification
                attack_context_ref = self._build_agent_context_ref(
                    run=run,
                    phase="ATTACK",
                    agent_key=f"attack-{role}-{i}",
                    mission_brief=mission_brief,
                    cross_run_learnings=cross_run_learnings,
                    attack_plan=assignment_items,
                    intel_shards=_shards,
                    strategic_brief=role_brief_dict,
                )
                attack_env = {
                    **env_vars,
                    "AGENT_PIPELINE_STAGE": "ATTACK",
                    "AGENT_PIPELINE_MODE": "autonomous",
                    "AGENT_PHASE_GROUP": "ATTACK",
                    "AGENT_CONTEXT_REF": attack_context_ref,
                    "AGENT_MODE_PROFILE": "autonomous",
                    "AGENT_RUNTIME_MODE": "autonomous",
                    "AGENT_INDEX": str(i),
                }

                from apps.agentic_orchestrator.k8s_jobs import launch_attack_agent_pod
                _, was_created = launch_attack_agent_pod(
                    run_id=run_id_str,
                    namespace=namespace,
                    image=agent_image,
                    env_vars=attack_env,
                    agent_index=i,
                    agent_specialty=role,
                )
                last_launched_new = was_created
            except Exception as e:
                logger.error("Failed to launch attack agent %s for run %s: %s", role, run.id, e)

        # Detect completed attack pods
        self._detect_completed_agent_pods(
            run_id_str, namespace, attack_roles, pipeline, PipelineStage.ATTACK,
        )

        # Check completion gate
        findings_count = db.execute(
            sa_text("SELECT COUNT(*) FROM findings WHERE run_id = :run_id"),
            {"run_id": run_id_str},
        ).scalar() or 0

        attack_status = pipeline.get_stage_status(run_id_str, PipelineStage.ATTACK)
        llm_snapshot = {
            "stage": "ATTACK",
            "elapsed_minutes": attack_status.elapsed_minutes,
            "findings_count": findings_count,
            "agents_completed": len(attack_status.agents_completed),
            "agents_expected": len(attack_roles),
            "attack_plan_items_total": plan.total_items if plan else 0,
            "attack_plan_items_completed": sum(
                1 for item in (plan.priority_targets if plan else [])
                if item.status in ("completed", "skipped")
            ),
        }
        llm_decision = self._request_stage_exit_decision(run, "ATTACK", llm_snapshot)
        stage_decision = pipeline.evaluate_stage_exit(
            run_id_str,
            PipelineStage.ATTACK,
            llm_decision=llm_decision,
            engagement_intent=self._get_run_intent_value(run),
            findings_count=findings_count,
            scope_ok=True,
            queue_healthy=True,
        )
        if stage_decision.decision == "ADVANCE":
            pipeline.advance_stage(run_id_str, PipelineStage.ATTACK)
            cleanup_run_pods(run_id_str, namespace)

    def _pipeline_stage_validation(self, db, run, pipeline, intel_store, run_id_str, scope_policy):
        """Stage 4: Validators assess findings (handled by existing validator pool)."""
        from apps.agentic_orchestrator.pipeline_controller import PipelineStage

        # Upgrade severity for misclassified findings
        self._autonomous_validation_sweep(db, run, scope_policy)

        # Check how many findings are still PENDING
        pending_count = db.execute(sa_text("""
            SELECT COUNT(*) FROM findings
            WHERE run_id = :run_id AND CAST(validation_status AS TEXT) = 'PENDING'
        """), {"run_id": run_id_str}).scalar() or 0

        validation_status = pipeline.get_stage_status(run_id_str, PipelineStage.VALIDATION)
        llm_snapshot = {
            "stage": "VALIDATION",
            "elapsed_minutes": validation_status.elapsed_minutes,
            "pending_findings_count": pending_count,
        }
        llm_decision = self._request_stage_exit_decision(run, "VALIDATION", llm_snapshot)
        stage_decision = pipeline.evaluate_stage_exit(
            run_id_str,
            PipelineStage.VALIDATION,
            llm_decision=llm_decision,
            engagement_intent=self._get_run_intent_value(run),
            pending_findings_count=pending_count,
            scope_ok=True,
            queue_healthy=True,
        )
        if stage_decision.decision == "ADVANCE":
            # Collect NEEDS_RETEST findings for Stage 5
            from apps.agentic_orchestrator.intelligence_store import RetestItem
            retest_findings = db.execute(sa_text("""
                SELECT id, title, affected_target, finding_type, validator_notes,
                       cwe_ids, cve_ids
                FROM findings
                WHERE run_id = :run_id AND CAST(validation_status AS TEXT) = 'NEEDS_MANUAL'
            """), {"run_id": run_id_str}).fetchall()

            if retest_findings:
                retest_items = [
                    RetestItem(
                        finding_id=str(f[0]),
                        title=f[1] or "",
                        affected_url=f[2] or "",
                        vuln_type=f[3] or "",
                        original_evidence="",
                        validator_reasoning=f[4] or "",
                        retest_instructions=self._build_retest_instructions(f),
                    )
                    for f in retest_findings
                ]
                intel_store.store_retest_items(run_id_str, retest_items)
                logger.info("Queued %d findings for retest in run %s", len(retest_items), run.id)

            pipeline.advance_stage(run_id_str, PipelineStage.VALIDATION)

    def _pipeline_stage_retest(self, db, run, pipeline, intel_store, env_vars,
                                agent_image, namespace, run_id_str):
        """Stage 5: Launch retest agents — TARS (Kali desktop + UI-TARS + flagship)
        for visual re-verification with screenshot evidence.
        """
        from apps.agentic_orchestrator.pipeline_controller import PipelineStage, RETEST_AGENTS_COUNT

        retest_items = intel_store.get_retest_items(run_id_str)
        if not retest_items:
            # Nothing to retest — skip to reporting
            pipeline.advance_stage(run_id_str, PipelineStage.RETEST)
            return

        # Include CVE/CWE data for precision exploitation
        retest_json_items = []
        for r in retest_items:
            item = {
                "finding_id": r.finding_id,
                "title": r.title,
                "affected_url": r.affected_url,
                "vuln_type": r.vuln_type,
                "retest_instructions": r.retest_instructions,
            }
            # Load CWE/CVE from DB for each finding
            try:
                cwe_cve_row = db.execute(sa_text(
                    "SELECT cwe_ids, cve_ids FROM findings WHERE id = :fid"
                ), {"fid": r.finding_id}).fetchone()
                if cwe_cve_row:
                    item["cwe_ids"] = cwe_cve_row[0] or []
                    item["cve_ids"] = cwe_cve_row[1] or []
            except Exception:
                pass
            retest_json_items.append(item)
        mission_brief = self._build_mission_brief(db, run)
        cross_run_learnings = self._build_cross_run_learnings(db, run)

        for i in range(RETEST_AGENTS_COUNT):
            try:
                retest_context_ref = self._build_agent_context_ref(
                    run=run,
                    phase="RETEST",
                    agent_key=f"retest-retester-{i}",
                    mission_brief=mission_brief,
                    cross_run_learnings=cross_run_learnings,
                    retest_items=retest_json_items,
                    intel_shards={"stage": "RETEST", "role": "retester"},
                )
                retest_env = {
                    **env_vars,
                    "AGENT_PIPELINE_STAGE": "RETEST",
                    "AGENT_PIPELINE_MODE": "directed",
                    "AGENT_PHASE_GROUP": "RETEST",
                    "AGENT_CONTEXT_REF": retest_context_ref,
                    "AGENT_MODE_PROFILE": "autonomous",
                    "AGENT_RUNTIME_MODE": "autonomous",
                }

                from apps.agentic_orchestrator.k8s_jobs import launch_attack_agent_pod
                launch_attack_agent_pod(
                    run_id=run_id_str,
                    namespace=namespace,
                    image=agent_image,
                    env_vars=retest_env,
                    agent_index=100 + i,
                    agent_specialty="retester",
                )
            except Exception as e:
                logger.error("Failed to launch retest agent %d for run %s: %s", i, run.id, e)

        retest_status = pipeline.get_stage_status(run_id_str, PipelineStage.RETEST)
        llm_snapshot = {
            "stage": "RETEST",
            "elapsed_minutes": retest_status.elapsed_minutes,
            "retest_items": len(retest_items),
            "agents_completed": len(retest_status.agents_completed),
        }
        llm_decision = self._request_stage_exit_decision(run, "RETEST", llm_snapshot)
        stage_decision = pipeline.evaluate_stage_exit(
            run_id_str,
            PipelineStage.RETEST,
            llm_decision=llm_decision,
            engagement_intent=self._get_run_intent_value(run),
            scope_ok=True,
            queue_healthy=True,
        )
        if stage_decision.decision == "ADVANCE":
            pipeline.advance_stage(run_id_str, PipelineStage.RETEST)
            cleanup_run_pods(run_id_str, namespace)

    def _pipeline_stage_reporting(self, db, run, pipeline, run_id_str, namespace):
        """Stage 6: Auto-report validated findings to HackerOne, then finalize."""
        from apps.agentic_orchestrator.pipeline_controller import PipelineStage

        # Auto-report validated findings to HackerOne before finalizing
        try:
            import asyncio
            from apps.agentic_orchestrator.hackerone_reporter import HackerOneReporter
            reporter = HackerOneReporter()
            if reporter.enabled and reporter.api_token:
                project_name = db.execute(sa_text(
                    "SELECT name FROM projects WHERE id = :pid"
                ), {"pid": str(run.project_id)}).scalar() or ""
                h1_handle = reporter.get_h1_handle(project_name)
                if h1_handle:
                    # Load validated findings
                    rows = db.execute(sa_text("""
                        SELECT id, title, description, severity, category, url,
                               evidence, validation_status, steps_to_reproduce, impact
                        FROM findings
                        WHERE run_id = :rid AND validation_status = 'VALIDATED'
                    """), {"rid": run_id_str}).fetchall()
                    cols = ["id", "title", "description", "severity", "category",
                            "url", "evidence", "validation_status", "steps_to_reproduce", "impact"]
                    findings = [dict(zip(cols, row)) for row in rows]
                    reportable = [f for f in findings if reporter.should_report(f)]
                    if reportable:
                        logger.info("Auto-reporting %d findings to HackerOne/%s", len(reportable), h1_handle)
                        loop = asyncio.new_event_loop()
                        for f in reportable:
                            try:
                                report_id = loop.run_until_complete(
                                    reporter.submit_report(f, h1_handle, project_name)
                                )
                                if report_id:
                                    db.execute(sa_text(
                                        "UPDATE findings SET metadata = COALESCE(metadata, '{}'::jsonb) || :meta WHERE id = :fid"
                                    ), {"meta": json.dumps({"h1_report_id": report_id}), "fid": str(f["id"])})
                            except Exception as e:
                                logger.warning("H1 report failed for finding %s: %s", str(f["id"])[:8], e)
                        loop.close()
                        db.commit()
        except Exception as e:
            logger.warning("HackerOne auto-reporting failed: %s(%s)", type(e).__name__, e)

        validated_count = int(
            db.execute(
                sa_text(
                    """
                    SELECT COUNT(*) FROM findings
                    WHERE run_id = :rid
                      AND CAST(validation_status AS TEXT) = 'VALIDATED'
                    """
                ),
                {"rid": run_id_str},
            ).scalar()
            or 0
        )
        reporting_status = pipeline.get_stage_status(run_id_str, PipelineStage.REPORTING)
        llm_snapshot = {
            "stage": "REPORTING",
            "elapsed_minutes": reporting_status.elapsed_minutes,
            "validated_findings": validated_count,
        }
        llm_decision = self._request_stage_exit_decision(run, "REPORTING", llm_snapshot)
        stage_decision = pipeline.evaluate_stage_exit(
            run_id_str,
            PipelineStage.REPORTING,
            llm_decision=llm_decision,
            engagement_intent=self._get_run_intent_value(run),
            report_generated=True,
            scope_ok=True,
            queue_healthy=True,
        )
        if stage_decision.decision != "ADVANCE":
            logger.info(
                "Run %s REPORTING hold: decision=%s source=%s",
                run_id_str[:8],
                stage_decision.decision,
                stage_decision.source,
            )
            return

        cleanup_run_pods(run_id_str, namespace)
        pipeline.advance_stage(run_id_str, PipelineStage.REPORTING)
        self._finalize_run_via_completion_service(db, run)

    def _load_past_findings(self, db, run) -> List[Dict[str, Any]]:
        """Load past findings from client_memory for cross-run learning."""
        try:
            project_id = str(run.project_id) if run.project_id else None
            if not project_id:
                return []

            customer_row = db.execute(sa_text(
                "SELECT customer_id FROM projects WHERE id = :pid"
            ), {"pid": project_id}).fetchone()

            if not customer_row:
                return []

            customer_id = customer_row[0]
            memory_row = db.execute(sa_text(
                "SELECT memory_value FROM client_memory WHERE customer_id = :cid AND memory_key = 'past_findings'"
            ), {"cid": customer_id}).fetchone()

            if memory_row and memory_row[0]:
                data = json.loads(memory_row[0]) if isinstance(memory_row[0], str) else memory_row[0]
                return data.get("findings", [])[:50]
        except Exception as e:
            logger.debug("Failed to load past findings: %s", e)
        return []

    def _get_redis_client(self):
        """Get or create a Redis client."""
        if hasattr(self, '_redis_client') and self._redis_client:
            return self._redis_client
        redis_url = os.getenv("REDIS_URL", os.getenv("REDIS_RATE_LIMIT_URL", ""))
        if redis_url:
            try:
                import redis
                self._redis_client = redis.Redis.from_url(redis_url, decode_responses=False)
                self._redis_client.ping()
                return self._redis_client
            except Exception as e:
                logger.warning("Could not connect to Redis: %s", e)
        return None

    def _get_context_assembler(self) -> ContextAssembler:
        """Get context assembler (Redis-backed when available)."""
        if self._context_assembler is None:
            ttl = int(os.getenv("AGENT_CONTEXT_TTL_SECONDS", "86400"))
            self._context_assembler = ContextAssembler(
                redis_client=self._get_redis_client(),
                ttl_seconds=max(300, ttl),
            )
        return self._context_assembler

    def _build_agent_context_ref(
        self,
        *,
        run: Run,
        phase: str,
        agent_key: str,
        mission_brief: str,
        cross_run_learnings: str,
        attack_plan: Optional[List[Dict[str, Any]]] = None,
        retest_items: Optional[List[Dict[str, Any]]] = None,
        intel_shards: Optional[Dict[str, Any]] = None,
        persistent_memory_summary: Optional[str] = None,
        strategic_brief: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Store tiered agent context and return AGENT_CONTEXT_REF."""
        assembler = self._get_context_assembler()
        shards: Dict[str, Any] = dict(intel_shards or {})
        intent_value = getattr(run, "engagement_intent", None)
        if hasattr(intent_value, "value"):
            intent_value = intent_value.value
        source_value = getattr(run, "intent_source", None)
        if hasattr(source_value, "value"):
            source_value = source_value.value
        shards.setdefault("engagement_intent", intent_value)
        shards.setdefault("intent_source", source_value)
        shards.setdefault("compliance_frameworks", getattr(run, "compliance_frameworks", None) or [])
        if isinstance(run.scope, dict) and isinstance(run.scope.get("target_classification"), dict):
            shards.setdefault("target_classification", run.scope.get("target_classification"))
        # v62: Extract source code from scope for source-aware analysis
        _inline_source = ((run.scope or {}).get("source_code") or {}).get("inline_source", "")
        payload = ContextAssembler.build(
            run_id=str(run.id),
            phase=phase,
            mission_brief=mission_brief or "",
            cross_run_learnings=cross_run_learnings or "",
            objective=getattr(run, "objective", None) or "",
            source_code=_inline_source[:20000] if _inline_source else "",
            attack_plan=attack_plan or [],
            retest_items=retest_items or [],
            intel_shards=shards,
            persistent_memory_summary=persistent_memory_summary or "",
            strategic_brief=strategic_brief or {},
        )
        return assembler.store(str(run.id), agent_key, payload)

    # ── Phase 6: Role-specific brief compression ──

    # Inverse of VULN_TO_AGENT in attack_planner.py
    _ROLE_VULN_TYPES = {
        "injection": {"sqli", "sql_injection", "command_injection", "nosql_injection", "path_traversal", "lfi"},
        "xss": {"xss", "xss_reflected", "xss_stored", "xss_dom"},
        "auth": {"auth_bypass", "weak_password", "session_fixation", "jwt_bypass"},
        "access_control": {"idor", "broken_access_control", "privilege_escalation"},
        "api": {"api_abuse", "graphql_injection", "mass_assignment", "path_traversal", "lfi"},
        "infrastructure": {"ssrf", "open_redirect", "cors_misconfiguration", "tls_issue"},
        "advanced_exploits": {"path_traversal", "lfi", "rfi", "ssti", "deserialization"},
        "business_logic": {"file_upload", "race_condition", "business_logic"},
        "scanner": set(),  # scanner gets all high-confidence hypotheses
        "secrets": {"secret_scanning", "credential", "api_key_leak", "path_traversal", "lfi"},
    }

    def _build_role_brief(self, brief, role: str) -> Dict[str, Any]:
        """Compress the full StrategicBrief into a role-specific view (~1500 tokens)."""
        from dataclasses import asdict
        from apps.agentic_orchestrator.intelligence_store import _normalize_role

        normalized = _normalize_role(role)
        result: Dict[str, Any] = {}

        # Executive summary (always, capped)
        result["executive_summary"] = (brief.executive_summary or "")[:500]

        # This role's directive
        directive = brief.role_directives.get(normalized)
        if directive:
            result["your_directive"] = asdict(directive)

        # Relevant hypotheses: matching vuln types + all high-confidence
        role_types = self._ROLE_VULN_TYPES.get(normalized, set())
        relevant = [
            asdict(h) for h in brief.vulnerability_hypotheses
            if h.vuln_type in role_types or h.confidence == "high"
        ][:6]
        if relevant:
            result["vulnerability_hypotheses"] = relevant

        # Cross-cutting observations (always)
        if brief.cross_cutting_observations:
            result["cross_cutting_observations"] = brief.cross_cutting_observations[:5]

        # Dead ends (always)
        if brief.dead_ends:
            result["dead_ends"] = brief.dead_ends[:5]

        # High-value targets (always)
        if brief.high_value_targets:
            result["high_value_targets"] = brief.high_value_targets[:10]

        # Scope validation (always)
        result["scope_validation"] = {
            "confirmed_in_scope": brief.confirmed_in_scope[:10],
            "flagged_oos": brief.flagged_out_of_scope[:5],
        }

        # Authentication summary (always)
        if brief.authentication_summary:
            result["authentication_summary"] = brief.authentication_summary[:300]

        return result

    def _resolve_role_launch_policy(
        self,
        *,
        role: str,
        default_mode: str = "autonomous",
        agent_image: str = "",
        kali_image: str = "",
    ) -> Dict[str, Any]:
        """Resolve runtime/image policy for a role. Always autonomous."""
        return {
            "mode_profile": "autonomous",
            "runtime_mode": "autonomous",
            "entrypoint": "autonomous",
            "use_tars": False,
            "selected_image": agent_image or os.getenv("AGENT_IMAGE", ""),
        }

    def _get_llm(self):
        """Get LLM provider for orchestrator-side reasoning."""
        if hasattr(self, '_llm_provider') and self._llm_provider:
            return self._llm_provider
        try:
            from apps.llm.provider_factory import LLMProviderFactory
            provider_type = os.getenv("VEXT_LLM_PROVIDER", "").strip().lower() or None
            self._llm_provider = LLMProviderFactory.create_provider(provider_type=provider_type)
            logger.info(
                "SwarmManager LLM provider initialized: %s (model=%s)",
                type(self._llm_provider).__name__,
                getattr(self._llm_provider, "model", "unknown"),
            )
            return self._llm_provider
        except Exception as e:
            logger.error("Failed to initialize configured LLM provider, trying fallback: %s", e)
            try:
                from apps.llm.provider_factory import LLMProviderFactory
                self._llm_provider = LLMProviderFactory.create_provider(provider_type="openai")
                return self._llm_provider
            except Exception as e2:
                logger.error("Fallback LLM provider also failed: %s", e2)
                return None

    def _maybe_probe_target_fingerprint(self, run, run_id_str: str) -> None:
        """Probe target URL once to classify CTF vs production.

        Runs a lightweight HTTP probe (<15s) and stores the result:
        - On self._target_fingerprint_json for agent env var injection
        - In Redis disc:{run_id}:target_classification for agent consumption
        - If high confidence and intent_source is DEFAULT/HEURISTIC, updates the run
        """
        # Only probe once per run
        flag_key = f"_probed_fingerprint_{run_id_str}"
        if getattr(self, flag_key, False):
            return
        setattr(self, flag_key, True)

        import json as _json

        scope = getattr(run, "scope", {}) or {}
        target_url = scope.get("start_url") or scope.get("target_url") or ""
        if not target_url:
            return

        try:
            import httpx
            import time

            start = time.monotonic()
            # Synchronous probe — keeps orchestrator simple (no asyncio in main loop)
            with httpx.Client(verify=False, follow_redirects=True, timeout=10.0) as client:
                resp = client.get(target_url)
                headers = dict(resp.headers)
                body = resp.text[:50_000]

            elapsed_ms = int((time.monotonic() - start) * 1000)

            # Classify from signals
            from urllib.parse import urlparse
            parsed = urlparse(target_url)
            hostname = parsed.hostname or ""

            is_internal = any(p in hostname for p in (
                ".svc.cluster.local", ".internal", ".local", "localhost",
            )) or hostname.startswith(("127.", "10.", "192.168."))

            # Known-target fingerprints
            body_lower = body.lower()
            known_targets = {
                "juice-shop": ["owasp juice shop", "juice-shop", "bkimminich/juice-shop"],
                "dvwa": ["damn vulnerable web application", "dvwa"],
                "webgoat": ["webgoat", "owasp webgoat"],
                "ctfd": ["ctfd", "powered by ctfd"],
            }
            known_id = ""
            for tid, patterns in known_targets.items():
                if any(p in body_lower for p in patterns):
                    known_id = tid
                    break

            # CTF indicators
            import re
            ctf_indicators = []
            flag_pat = re.compile(r"flag\{[a-zA-Z0-9_\-]{1,200}\}", re.IGNORECASE)
            if flag_pat.search(body):
                ctf_indicators.append("flag_pattern_in_body")
            for kw in ("intentionally vulnerable", "capture the flag", "ctf challenge", "scoreboard"):
                if kw in body_lower:
                    ctf_indicators.append(kw)
            headers_lower = {k.lower(): v for k, v in headers.items()}
            for h in ("x-ctf-challenge", "x-flag-format", "x-challenge-name"):
                if h in headers_lower:
                    ctf_indicators.append(f"header:{h}")

            # Production indicators
            prod_indicators = []
            for h in ("strict-transport-security", "content-security-policy", "x-frame-options",
                       "x-content-type-options", "referrer-policy", "permissions-policy"):
                if h in headers_lower:
                    prod_indicators.append(h)
            has_cdn = any(h in headers_lower for h in ("cf-ray", "x-amz-cf-id", "x-fastly-request-id"))

            # Score
            ctf_score = 0.0
            prod_score = 0.0
            if known_id:
                ctf_score = 0.95
            else:
                if is_internal:
                    ctf_score += 0.20
                ctf_score += len(ctf_indicators) * 0.20
                if len(prod_indicators) >= 3:
                    prod_score += 0.30
                if has_cdn:
                    prod_score += 0.20

            is_ctf = ctf_score > prod_score and ctf_score >= 0.3
            confidence = min(max(ctf_score, prod_score), 1.0)
            target_type = "ctf" if is_ctf else ("production" if prod_score > 0.2 else "unknown")

            signal = {
                "is_ctf": is_ctf,
                "target_type": target_type,
                "confidence": round(confidence, 2),
                "known_target_id": known_id,
                "ctf_indicators": ctf_indicators[:5],
                "production_indicators": prod_indicators[:5],
                "probe_duration_ms": elapsed_ms,
            }
            self._target_fingerprint_json = _json.dumps(signal)

            logger.info(
                "TARGET FINGERPRINT %s: type=%s confidence=%.2f known=%s (%dms)",
                target_url, target_type, confidence, known_id or "none", elapsed_ms,
            )

            # Publish to Redis for agents
            redis_url = os.getenv("REDIS_URL", os.getenv("REDIS_RATE_LIMIT_URL", ""))
            if redis_url:
                try:
                    from apps.unified_agent.discovery_queue import DiscoveryQueue
                    queue = DiscoveryQueue(
                        run_id=run_id_str,
                        agent_id="orchestrator",
                        specialty="orchestrator",
                        redis_url=redis_url,
                    )
                    if queue.available:
                        queue.publish("target_classification", signal)
                except Exception:
                    pass

            # If high confidence and low-authority source, reclassify via API
            intent_source = getattr(run, "intent_source", None)
            source_str = intent_source.value if hasattr(intent_source, "value") else str(intent_source or "")
            if confidence >= 0.7 and source_str in ("default", "heuristic"):
                new_intent = "CTF_FLAG" if is_ctf else "BUG_BOUNTY"
                current_intent = getattr(run, "engagement_intent", None)
                current_str = current_intent.value if hasattr(current_intent, "value") else str(current_intent or "")
                if new_intent != current_str:
                    try:
                        api_url = os.getenv("VEXT_API_URL", "http://vext-api:8000")
                        token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
                        import requests
                        resp = requests.patch(
                            f"{api_url}/api/v1/internal/runs/{run_id_str}/engagement-intent",
                            headers={"X-Internal-Token": token},
                            json={
                                "engagement_intent": new_intent,
                                "confidence": confidence,
                                "reason": "active_fingerprint",
                                "classifier_signal": signal,
                            },
                            timeout=10,
                        )
                        if resp.status_code == 200:
                            result = resp.json()
                            if result.get("reclassified"):
                                logger.info(
                                    "RECLASSIFIED run %s: %s → %s (fingerprint confidence=%.2f)",
                                    run_id_str, current_str, new_intent, confidence,
                                )
                    except Exception as e:
                        logger.debug("Reclassification API call failed: %s", e)

        except Exception as e:
            logger.debug("Target fingerprint probe failed for %s: %s", target_url, e)

    def _aggregate_reclassification_signals(self, db, run, run_id_str: str) -> None:
        """Aggregate reclassification signals from agents.

        Agents publish to disc:{run_id}:reclassification when they discover
        evidence contradicting the current engagement intent (e.g., finding a
        flag in a bug bounty run). Requires 2+ agents to agree before acting.
        """
        redis_url = os.getenv("REDIS_URL", os.getenv("REDIS_RATE_LIMIT_URL", ""))
        if not redis_url:
            return

        # Only check every 3rd cycle to reduce Redis load
        counter_key = f"_reclass_check_{run_id_str}"
        counter = getattr(self, counter_key, 0) + 1
        setattr(self, counter_key, counter)
        if counter % 3 != 0:
            return

        # Don't reclassify explicit intents
        intent_source = getattr(run, "intent_source", None)
        source_str = intent_source.value if hasattr(intent_source, "value") else str(intent_source or "")
        if source_str in ("explicit", "scope_default"):
            return

        import json as _json

        try:
            import redis
            r = redis.from_url(redis_url)
            stream_key = f"disc:{run_id_str}:reclassification"

            # Read all pending signals (orchestrator acts as sole consumer)
            group = "orchestrator-reclass"
            try:
                r.xgroup_create(stream_key, group, id="0", mkstream=True)
            except Exception as e:
                if "BUSYGROUP" not in str(e):
                    return

            msgs = r.xreadgroup(
                groupname=group,
                consumername="orchestrator",
                streams={stream_key: ">"},
                count=20,
                block=0,
            )
            if not msgs:
                return

            # Aggregate: count votes per proposed intent
            votes = {}  # intent -> set of agent_ids
            for stream, entries in msgs:
                for msg_id, fields in entries:
                    try:
                        data = _json.loads(fields.get("data", "{}"))
                        proposed = data.get("proposed_intent", "")
                        agent_id = data.get("agent_id", "")
                        confidence = float(data.get("confidence", 0))
                        if proposed and agent_id and confidence >= 0.5:
                            votes.setdefault(proposed, set()).add(agent_id)
                    except Exception:
                        pass
                    r.xack(stream_key, group, msg_id)

            # Require 2+ distinct agents to agree
            for proposed_intent, agent_ids in votes.items():
                if len(agent_ids) >= 2:
                    current_intent = getattr(run, "engagement_intent", None)
                    current_str = current_intent.value if hasattr(current_intent, "value") else str(current_intent or "")
                    if proposed_intent != current_str:
                        logger.info(
                            "RECLASSIFICATION CONSENSUS: %d agents voted %s (current=%s) for run %s",
                            len(agent_ids), proposed_intent, current_str, run_id_str,
                        )
                        try:
                            api_url = os.getenv("VEXT_API_URL", "http://vext-api:8000")
                            token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
                            import requests
                            resp = requests.patch(
                                f"{api_url}/api/v1/internal/runs/{run_id_str}/engagement-intent",
                                headers={"X-Internal-Token": token},
                                json={
                                    "engagement_intent": proposed_intent,
                                    "confidence": 0.8,
                                    "reason": f"agent_consensus_{len(agent_ids)}_agents",
                                },
                                timeout=10,
                            )
                            if resp.status_code == 200 and resp.json().get("reclassified"):
                                # Broadcast intent update to all agents
                                update_key = f"disc:{run_id_str}:intent_update"
                                r.xadd(update_key, {
                                    "data": _json.dumps({
                                        "engagement_intent": proposed_intent,
                                        "source": "agent_consensus",
                                    }),
                                    "agent_id": "orchestrator",
                                })
                                r.expire(update_key, 86400)
                        except Exception as e:
                            logger.debug("Reclassification consensus API call failed: %s", e)
                        break  # Only one reclassification per cycle

        except Exception as e:
            logger.debug("Reclassification aggregation error: %s", e)

    def _seed_target_scope(self, run, scope_policy) -> None:
        """Seed the target_scope discovery queue so recon agents start working."""
        redis_url = os.getenv("REDIS_URL", os.getenv("REDIS_RATE_LIMIT_URL", ""))
        if not redis_url:
            return

        # Only seed once per run (check a flag)
        run_id_str = str(run.id)
        seeded_key = f"_seeded_scope_{run_id_str}"
        if getattr(self, seeded_key, False):
            return

        try:
            from apps.unified_agent.discovery_queue import DiscoveryQueue

            queue = DiscoveryQueue(
                run_id=run_id_str,
                agent_id="orchestrator",
                specialty="orchestrator",
                redis_url=redis_url,
            )
            if not queue.available:
                return

            # Extract scope info
            scope = getattr(run, 'scope', {}) or {}
            start_url = scope.get("start_url", scope.get("target_url", ""))
            allowed_domains = self._extract_allowed_domains(scope)

            if start_url:
                queue.publish("target_scope", {
                    "url": start_url,
                    "value": start_url,
                    "allowed_domains": allowed_domains,
                })
                logger.info("Seeded target_scope queue for run %s: %s", run.id, start_url)

            # Also seed individual domains (strip wildcard prefix for valid URLs)
            for domain in allowed_domains[:10]:
                browsable_domain = domain[2:] if domain.startswith("*.") else domain
                # Safety: never double-prefix protocol
                if browsable_domain.startswith("http://") or browsable_domain.startswith("https://"):
                    domain_url = browsable_domain
                else:
                    domain_url = f"https://{browsable_domain}"
                queue.publish("target_scope", {
                    "url": domain_url,
                    "value": browsable_domain,
                    "type": "domain",
                })

            setattr(self, seeded_key, True)
        except Exception as e:
            logger.warning("Failed to seed target_scope for run %s: %s", run.id, e)

    def _autonomous_validation_sweep(self, db: Session, run: Run, scope_policy) -> None:
        """Trigger validation on PENDING findings for an autonomous run.

        1. Upgrade severity for INFO findings that match known vuln title patterns
        2. Count non-INFO PENDING findings for logging
        3. Delegate to existing validation infrastructure
        """
        import re as _re

        run_id_str = str(run.id)

        # ── STEP 1: Severity reassessment for misclassified INFO findings ──
        VULN_TITLE_PATTERNS = {
            r"(?i)sql.?injection": "critical",
            r"(?i)xss|cross.?site.?script": "high",
            r"(?i)command.?injection|cmdi|rce": "critical",
            r"(?i)ssrf|server.?side.?request": "high",
            r"(?i)idor|insecure.?direct": "high",
            r"(?i)path.?traversal|directory.?traversal|lfi": "high",
            r"(?i)default.?login|default.?cred": "high",
            r"(?i)crlf.?injection": "medium",
            r"(?i)open.?redirect": "medium",
            r"(?i)ssti|template.?injection": "high",
            r"(?i)xxe|xml.?external": "high",
            r"(?i)deserialization": "high",
            r"(?i)authentication.?bypass|auth.?bypass": "high",
            r"(?i)file.?upload": "medium",
            r"(?i)csrf": "medium",
        }

        info_findings = db.execute(sa_text("""
            SELECT id, title FROM findings
            WHERE run_id = :run_id AND CAST(severity AS TEXT) = 'info'
        """), {"run_id": run_id_str}).fetchall()

        upgraded_count = 0
        for fid, ftitle in info_findings:
            for pattern, new_severity in VULN_TITLE_PATTERNS.items():
                if _re.search(pattern, ftitle or ""):
                    db.execute(sa_text(
                        "UPDATE findings SET severity = :sev WHERE id = :fid"
                    ), {"sev": new_severity, "fid": str(fid)})
                    upgraded_count += 1
                    break
        if upgraded_count:
            db.commit()
            logger.info("Upgraded severity for %d INFO findings in run %s", upgraded_count, run.id)

        # ── STEP 2: Auto-validate non-INFO PENDING findings directly ──
        # (candidate_findings table has incompatible schema — requires technique_id FK)
        # Instead, directly mark non-INFO PENDING findings for validation
        pending_count_row = db.execute(sa_text("""
            SELECT COUNT(*) FROM findings
            WHERE run_id = :run_id
              AND CAST(validation_status AS TEXT) = 'PENDING'
              AND CAST(severity AS TEXT) NOT IN ('info')
        """), {"run_id": run_id_str}).fetchone()
        pending_count = pending_count_row[0] if pending_count_row else 0

        if pending_count:
            logger.info(
                "Autonomous validation sweep: %d non-INFO PENDING findings for run %s",
                pending_count, run.id,
            )

        # ── STEP 3: Delegate to existing validation pipeline ──
        try:
            coverage = self._ensure_coverage_metrics(db, run)
            self._process_validation_phase(db, run, scope_policy, coverage)
            self._evaluate_consensus(db, run)
        except Exception as e:
            logger.warning("Validation pipeline error for run %s: %s", run.id, e)

    def _get_findings_context_for_browser(self, db: Session, run: Run) -> str:
        """Build a findings context string for browser agent prompts.

        Includes:
        - Current run's validated findings (from findings table)
        - Past findings from client_memory (cross-run learning)
        Cached per run to avoid repeated DB queries.
        """
        cache_key = f"_findings_context_{run.id}"
        cached = getattr(self, cache_key, None)
        if cached is not None:
            return cached

        lines = []
        try:
            # Load current run's findings
            current_findings = db.execute(sa_text(
                "SELECT title, CAST(severity AS TEXT), finding_type, affected_target, "
                "validation_status "
                "FROM findings "
                "WHERE run_id = :rid "
                "ORDER BY CASE CAST(severity AS TEXT) "
                "  WHEN 'CRITICAL' THEN 0 WHEN 'HIGH' THEN 1 "
                "  WHEN 'MEDIUM' THEN 2 WHEN 'LOW' THEN 3 ELSE 4 END "
                "LIMIT 50"
            ), {"rid": str(run.id)}).fetchall()

            if current_findings:
                validated = [f for f in current_findings if f[4] == "VALIDATED"]
                fps = [f for f in current_findings if f[4] == "FALSE_POSITIVE"]

                if validated:
                    lines.append("## VALIDATED Vulnerabilities in This Run (these are REAL — build on them):")
                    for f in validated[:20]:
                        lines.append(f"- [{f[1]}] {f[0]} ({f[2]}) at {f[3]}")

                if fps:
                    lines.append("\n## FALSE POSITIVES in This Run (DO NOT repeat these):")
                    for f in fps[:10]:
                        lines.append(f"- [FP] {f[0]} ({f[2]}) at {f[3]}")

            # Load cross-run past findings from client_memory
            customer_id = run.tenant_id or "unknown"
            if customer_id != "unknown":
                mem_row = db.execute(sa_text(
                    "SELECT memory_value FROM client_memory "
                    "WHERE customer_id = :cid AND memory_key = 'past_findings'"
                ), {"cid": customer_id}).fetchone()

                if mem_row and mem_row[0]:
                    mem_val = mem_row[0] if isinstance(mem_row[0], dict) else json.loads(mem_row[0])
                    past = mem_val.get("findings", [])
                    # Exclude current run
                    past = [f for f in past if f.get("run_id") != str(run.id)]
                    past_validated = [f for f in past if f.get("validation_status") == "VALIDATED"]

                    if past_validated:
                        lines.append("\n## Validated Findings from PREVIOUS Runs (regression test these):")
                        for f in past_validated[:15]:
                            lines.append(
                                f"- [{f.get('severity', '?')}] {f.get('title', '?')} "
                                f"({f.get('finding_type', '?')}) at {f.get('affected_target', '?')}"
                            )
        except Exception as exc:
            logger.warning("Failed to build findings context for browser: %s", exc)

        context = "\n".join(lines) if lines else ""
        setattr(self, cache_key, context)
        return context

    def _ensure_scope_policy(self, db: Session, run: Run) -> Optional[ScopePolicy]:
        """Ensure scope policy exists for run, create if needed."""
        from urllib.parse import urlparse

        policy = (
            db.query(ScopePolicy)
            .filter(ScopePolicy.run_id == run.id)
            .first()
        )

        if policy:
            return policy

        # Load scope data from Scope table (run.scope is usually None)
        scope_data = run.scope or {}
        if not scope_data and run.scope_id:
            scope = db.query(Scope).filter(Scope.id == run.scope_id).first()
            if scope and scope.scope_json:
                scope_data = scope.scope_json

        # Parse JSON string if needed
        if isinstance(scope_data, str):
            try:
                scope_data = json.loads(scope_data)
            except (json.JSONDecodeError, TypeError):
                scope_data = {}

        # Extract domains from 'domains', 'allowed_domains', and 'targets'
        domains = list(scope_data.get('domains', []))
        domains.extend(scope_data.get('allowed_domains', []))

        # Extract domain from start_url if present
        for url_key in ('start_url', 'target_url', 'base_url'):
            url_val = scope_data.get(url_key, '')
            if url_val and ('://' in url_val):
                parsed = urlparse(url_val)
                if parsed.hostname:
                    domains.append(parsed.hostname)
                    if parsed.port:
                        domains.append(f"{parsed.hostname}:{parsed.port}")

        # Also extract domains from targets array
        for target in scope_data.get('targets', []):
            if isinstance(target, dict):
                value = target.get('value', '')
            else:
                value = str(target)

            # Parse URL to extract domain
            if value.startswith('http://') or value.startswith('https://'):
                parsed = urlparse(value)
                if parsed.hostname:
                    domains.append(parsed.hostname)
                    if parsed.port:
                        domains.append(f"{parsed.hostname}:{parsed.port}")
            else:
                domains.append(value)

        # Deduplicate domains
        domains = list(set(domains))

        policy = ScopePolicy(
            id=uuid4(),
            tenant_id=getattr(run, 'tenant_id', None) or 'default',
            project_id=run.project_id,
            scope_id=run.scope_id,
            run_id=run.id,
            allowlisted_domains=domains,
            allowlisted_cidrs=scope_data.get('cidrs', []),
            allowed_ports=scope_data.get('ports', [80, 443]),
            allowed_protocols=scope_data.get('protocols', ['http', 'https']),
            allowed_cloud_accounts=scope_data.get('cloud_accounts', []),
            allowed_regions=scope_data.get('cloud_regions', []),
            allowed_services=scope_data.get('cloud_services', []),
            time_budget_minutes=scope_data.get('time_budget_minutes', 0),  # 0 = unlimited
            max_tasks=scope_data.get('max_tasks', 0),  # 0 = unlimited
            max_tool_calls=scope_data.get('max_tool_calls', 0),  # 0 = unlimited
        )

        db.add(policy)
        db.commit()

        logger.info(f"Created scope policy {policy.id} for run {run.id} with {len(domains)} domains")
        return policy

    def _ensure_coverage_metrics(self, db: Session, run: Run) -> CoverageMetrics:
        """Ensure coverage metrics exist for run."""
        metrics = (
            db.query(CoverageMetrics)
            .filter(CoverageMetrics.run_id == run.id)
            .first()
        )

        if not metrics:
            metrics = CoverageMetrics(
                id=uuid4(),
                run_id=run.id,
                tenant_id=getattr(run, 'tenant_id', None),
            )
            db.add(metrics)
            db.commit()

        return metrics

    def _start_run(self, db: Session, run: Run) -> None:
        """Start a queued run by initializing the phase state machine."""
        run.status = RunStatus.RUNNING
        run.started_at = datetime.utcnow()
        db.commit()

        # Initialize at Phase 01 (INTAKE_AUTHORIZATION)
        try:
            success = self._phase_controller.advance_phase(
                db, run.id, PentestPhase.INTAKE_AUTHORIZATION,
                message="Run started, beginning intake authorization"
            )
            if not success:
                logger.error("advance_phase returned False for run %s, using fallback", run.id)
                self._force_phase_init(db, run.id)
        except Exception as e:
            logger.error("advance_phase failed for run %s: %s, using fallback", run.id, e)
            try:
                db.rollback()
            except Exception:
                pass
            self._force_phase_init(db, run.id)

        logger.info(f"Started run {run.id} at Phase 01")

    def _force_phase_init(self, db: Session, run_id) -> None:
        """Fallback: force-set Phase 01 via raw SQL when advance_phase fails."""
        from json import dumps as json_dumps
        phase_entry = {
            "phase": PentestPhase.INTAKE_AUTHORIZATION.value,
            "entered_at": datetime.utcnow().isoformat(),
            "message": "Force-initialized (advance_phase fallback)",
        }
        db.execute(
            sa_text("""
                UPDATE runs
                SET current_phase = :phase,
                    phase_history = :history
                WHERE id = :rid
            """),
            {
                "phase": PentestPhase.INTAKE_AUTHORIZATION.value,
                "history": json_dumps([phase_entry]),
                "rid": str(run_id),
            },
        )
        db.commit()
        logger.info("Force-initialized phase for run %s to 01_INTAKE_AUTHORIZATION", run_id)

    def _complete_run(self, db: Session, run: Run) -> None:
        """Complete a run through canonical completion service + real-run gate."""
        self._finalize_run_via_completion_service(db, run)

    def _complete_run_with_phases(self, db: Session, run: Run) -> None:
        """Complete a run by fast-forwarding through remaining phases to terminal."""
        current_phase = self._phase_controller.get_current_phase(db, run.id)

        if current_phase:
            # Fast-forward to REPORTING phase
            phase_idx = get_phase_index(current_phase) if current_phase in PHASE_ORDER else -1
            reporting_idx = get_phase_index(PentestPhase.REPORTING)

            # Walk through remaining phases
            cursor = current_phase
            for i in range(phase_idx + 1, reporting_idx + 1):
                target = PHASE_ORDER[i]
                # Complete current phase and advance
                self._phase_controller.advance_phase(
                    db, run.id, target,
                    message=f"Fast-forwarding to {target.value} (stop condition reached)"
                )
                cursor = target

        # Finalize through canonical API completion service.
        self._finalize_run_via_completion_service(db, run)

    def _finalize_run_via_completion_service(self, db: Session, run: Run) -> None:
        """
        Finalize a run through API gate services (Phase 14 + real-run gate completion).

        There is no direct SQL completion path in canonical runtime.
        """
        run_id_str = str(run.id)
        self._ensure_required_phase_events_before_completion(db, run)

        result = self._phase_controller.run_scoring_and_finalize(run.id)
        if result.get("error"):
            error = str(result.get("error"))
            failure_count = self._record_finalize_error(run_id_str)
            logger.error(
                "Run %s finalize via API failed (%d/%d): %s",
                run.id,
                failure_count,
                self._finalize_error_threshold,
                error,
            )
            if self._should_trip_finalize_circuit(error, failure_count):
                self._fail_run_after_finalize_circuit_trip(
                    db=db,
                    run=run,
                    error=error,
                    failure_count=failure_count,
                )
            return
        self._finalize_error_counts.pop(run_id_str, None)

        db.expire_all()
        fresh_run = db.query(Run).filter(Run.id == run.id).first()
        if fresh_run:
            run = fresh_run

        # Clean up attack slate
        slate = self._attack_slates.pop(run_id_str, None)
        if slate:
            try:
                slate.cleanup()
            except Exception:
                pass

        # Clean up graph executor
        self._graph_executors.pop(run_id_str, None)

        # Delete the per-run namespace — cascades all pods, jobs, and NetworkPolicies atomically.
        try:
            from apps.agentic_orchestrator.k8s_jobs import delete_run_namespace
            delete_run_namespace(run_id_str)
        except Exception as e:
            logger.warning("Namespace cleanup failed for run %s: %s", run.id, e)

        logger.info(
            "Run %s finalized via completion service: status=%s gate_passed=%s",
            run.id,
            result.get("run_status"),
            result.get("gate_passed"),
        )

        # Phase 5: Curate learnings before pods are cleaned up
        try:
            from apps.agentic_orchestrator.learning_curator import LearningCurator
            curator = LearningCurator()
            if curator.enabled:
                customer_id = self._get_customer_id(db, run)
                if customer_id:
                    tech_graph = self._technique_graphs.get(run_id_str)
                    curation = curator.curate_run(
                        db, run_id_str, customer_id,
                        technique_graph=tech_graph,
                        mission_state_mgr=self._mission_state_mgr,
                    )
                    logger.info("Learning curation for run %s: %s", run_id_str[:8], curation)

                    # Generate and persist run retrospective (1 LLM call)
                    try:
                        llm = self._get_llm()
                        if llm:
                            retrospective = curator.generate_retrospective(
                                db, run_id_str, customer_id, llm=llm,
                            )
                            if retrospective:
                                logger.info(
                                    "Run retrospective for %s: %d chars",
                                    run_id_str[:8], len(retrospective),
                                )
                    except Exception as retro_err:
                        logger.debug("Retrospective generation failed: %s", retro_err)

                    # Persist technique graph to DB for analytics
                    if tech_graph:
                        self._persist_technique_graph(db, run_id_str, tech_graph)
        except Exception as e:
            logger.debug("Learning curation failed for run %s: %s", run_id_str[:8], e)

        # Clean up technique graph from memory
        self._technique_graphs.pop(run_id_str, None)
        self._etr_cycle_counter.pop(run_id_str, None)

        # Auto-restart: create a new run for continuous training
        if os.getenv("ORCHESTRATOR_AUTO_RESTART_RUNS", "false").lower() == "true":
            try:
                if run.status not in (RunStatus.COMPLETED, RunStatus.INVALID_RUN):
                    logger.info(
                        "Auto-restart skipped for run %s: non-terminal status=%s",
                        run.id, run.status,
                    )
                    return
                import json as _json
                # Check capacity before creating new run
                active_count = db.execute(
                    sa_text("SELECT COUNT(*) FROM runs WHERE status IN ('RUNNING', 'QUEUED')")
                ).scalar() or 0
                if active_count >= self._max_concurrent_runs:
                    logger.info(
                        "Auto-restart skipped: %d/%d runs active (at capacity)",
                        active_count, self._max_concurrent_runs,
                    )
                    return
                new_run_id = uuid4()
                short_id = str(new_run_id)[:8].upper()
                db.execute(
                    sa_text(
                        "INSERT INTO runs (id, short_id, project_id, tenant_id, scope_id, policy_version, "
                        "status, objective, scope, budgets, step_count, tool_call_count, "
                        "iteration_count, max_iterations, created_at, created_by) "
                        "VALUES (:id, :short_id, :project_id, :tenant_id, :scope_id, :policy_version, "
                        ":status, :objective, :scope, :budgets, 0, 0, 0, 100, NOW(), :created_by)"
                    ),
                    {
                        "id": str(new_run_id),
                        "short_id": short_id,
                        "project_id": str(run.project_id),
                        "tenant_id": run.tenant_id,
                        "scope_id": str(run.scope_id),
                        "policy_version": run.policy_version or "1.0",
                        "status": "QUEUED",
                        "objective": run.objective or "Authorized security assessment - continuous training",
                        "scope": _json.dumps(run.scope) if run.scope else None,
                        "budgets": _json.dumps(run.budgets) if run.budgets else None,
                        "created_by": "orchestrator-auto",
                    },
                )
                db.commit()
                logger.info(
                    "Auto-restarted: created new run %s (QUEUED) for project %s (previous: %s)",
                    new_run_id, run.project_id, run.id,
                )
            except Exception as e:
                logger.warning(f"Auto-restart failed for run {run.id}: {e}")
                db.rollback()

    def _record_finalize_error(self, run_id: str) -> int:
        """Track consecutive completion API failures per run."""
        count = self._finalize_error_counts.get(run_id, 0) + 1
        self._finalize_error_counts[run_id] = count
        return count

    @staticmethod
    def _is_control_plane_connectivity_error(error: str) -> bool:
        """Return True when completion failures indicate API transport issues."""
        err = (error or "").lower()
        markers = (
            "connection refused",
            "failed to establish a new connection",
            "max retries exceeded",
            "name or service not known",
            "temporary failure in name resolution",
            "read timed out",
            "connect timeout",
            "no route to host",
            "connection reset",
        )
        return any(marker in err for marker in markers)

    def _should_trip_finalize_circuit(self, error: str, failure_count: int) -> bool:
        """Trip only after repeated transport failures to completion API."""
        if failure_count < self._finalize_error_threshold:
            return False
        return self._is_control_plane_connectivity_error(error)

    def _fail_run_after_finalize_circuit_trip(
        self,
        db: Session,
        run: Run,
        error: str,
        failure_count: int,
    ) -> None:
        """
        Emergency stop for endless finalize loops.

        When completion API stays unreachable, fail the run and clean up pods so
        this run does not consume orchestration capacity forever.
        """
        now = datetime.now(timezone.utc)
        run.status = RunStatus.FAILED
        run.completed_at = now
        run.last_activity_at = now
        run.stop_reason = (
            f"Auto-failed after {failure_count} finalize API failures "
            f"(threshold={self._finalize_error_threshold}): {error[:300]}"
        )
        run.claimed_by = None
        run.claimed_at = None
        run.lease_expires_at = None
        db.commit()

        try:
            self._phase_controller.emit_event(
                db=db,
                run_id=run.id,
                event_type="COMPLETION_API_CIRCUIT_TRIPPED",
                phase=run.current_phase,
                message=(
                    "Run auto-failed after repeated completion API transport failures: "
                    f"{error[:200]}"
                ),
            )
        except Exception as e:
            logger.warning("Failed emitting completion circuit event for run %s: %s", run.id, e)
            db.rollback()

        self._finalize_error_counts.pop(str(run.id), None)
        try:
            cleanup_run_pods(str(run.id))
        except Exception as e:
            logger.warning("Pod cleanup after completion circuit trip failed for run %s: %s", run.id, e)

    def _ensure_required_phase_events_before_completion(self, db: Session, run: Run) -> None:
        """
        Ensure required phase events exist before completion attempt.

        Backfills missing PHASE_STARTED / PHASE_COMPLETED events from phase_history
        so completion attempts always pass through a coherent lifecycle record.
        """
        history = run.phase_history if isinstance(run.phase_history, list) else []
        if not history:
            return

        history_map: Dict[str, Dict[str, Any]] = {}
        for entry in history:
            if isinstance(entry, dict) and entry.get("phase"):
                history_map[str(entry["phase"])] = entry

        for phase in REQUIRED_PHASES:
            phase_value = phase.value
            if phase_value not in history_map:
                continue

            started = db.execute(
                sa_text(
                    """
                    SELECT COUNT(*) FROM run_phase_events
                    WHERE run_id = :run_id
                      AND phase = :phase
                      AND event_type = 'PHASE_STARTED'
                    """
                ),
                {"run_id": str(run.id), "phase": phase_value},
            ).scalar() or 0
            if started == 0:
                self._phase_controller.emit_event(
                    db=db,
                    run_id=run.id,
                    event_type="PHASE_STARTED",
                    phase=phase_value,
                    message=f"Backfilled PHASE_STARTED for {phase_value} before completion",
                )

            status = str(history_map[phase_value].get("status", "")).upper()
            completed = db.execute(
                sa_text(
                    """
                    SELECT COUNT(*) FROM run_phase_events
                    WHERE run_id = :run_id
                      AND phase = :phase
                      AND event_type = 'PHASE_COMPLETED'
                    """
                ),
                {"run_id": str(run.id), "phase": phase_value},
            ).scalar() or 0
            if status == "COMPLETED" and completed == 0:
                self._phase_controller.emit_event(
                    db=db,
                    run_id=run.id,
                    event_type="PHASE_COMPLETED",
                    phase=phase_value,
                    message=f"Backfilled PHASE_COMPLETED for {phase_value} before completion",
                )

    def _get_customer_id(self, db: Session, run: Run) -> Optional[str]:
        """Get customer_id for a run (via project).

        Falls back to project_id to prevent different targets
        from sharing a common memory bucket (e.g. "ctf-training").
        """
        try:
            row = db.execute(sa_text(
                "SELECT customer_id FROM projects WHERE id = :pid"
            ), {"pid": str(run.project_id)}).fetchone()
            cid = row[0] if row else None
            # Use project_id as fallback — prevents shared "ctf-training" memory
            return cid or str(run.project_id)
        except Exception:
            return str(run.project_id) if run.project_id else None

    def _persist_technique_graph(self, db: Session, run_id: str, tech_graph) -> None:
        """Persist technique graph nodes and edges to DB for analytics."""
        try:
            # Load from Redis first — agents write nodes there directly
            try:
                loaded = tech_graph.load_from_redis()
                if loaded:
                    logger.info("Loaded %d technique nodes from Redis for run %s", loaded, run_id[:8])
            except Exception as e:
                logger.debug("Redis load failed for run %s: %s", run_id[:8], e)

            nodes = tech_graph.get_all_nodes()
            edges = tech_graph.get_all_edges()

            for node in nodes:
                db.execute(sa_text("""
                    INSERT INTO technique_nodes (id, run_id, action_type, command_id,
                        target_endpoint, params_hash, success, failure_class, agent_id,
                        parent_id, adaptation_round, validation_outcome, confidence)
                    VALUES (:id, :rid, :action_type, :command_id, :endpoint, :params_hash,
                        :success, :failure_class, :agent_id, :parent_id, :round,
                        :validation, :confidence)
                    ON CONFLICT (id) DO NOTHING
                """), {
                    "id": node.technique_id,
                    "rid": run_id,
                    "action_type": node.action_type,
                    "command_id": node.command_id,
                    "endpoint": node.target_endpoint[:500] if node.target_endpoint else None,
                    "params_hash": node.params_hash,
                    "success": node.success,
                    "failure_class": node.failure_class,
                    "agent_id": node.agent_id,
                    "parent_id": node.parent_id,
                    "round": node.adaptation_round,
                    "validation": node.validation_outcome,
                    "confidence": node.confidence,
                })

            for edge in edges:
                db.execute(sa_text("""
                    INSERT INTO technique_edges (run_id, from_technique, to_technique, reason)
                    VALUES (:rid, :from_t, :to_t, :reason)
                """), {
                    "rid": run_id,
                    "from_t": edge["from_technique"],
                    "to_t": edge["to_technique"],
                    "reason": edge.get("reason", "adaptation"),
                })

            db.commit()
            logger.info(
                "Persisted technique graph for run %s: %d nodes, %d edges",
                run_id[:8], len(nodes), len(edges),
            )
        except Exception as e:
            logger.debug("Technique graph persistence failed for run %s: %s", run_id[:8], e)
            try:
                db.rollback()
            except Exception:
                pass

    # =========================================================================
    # FINDING CREATION FROM SCAN OUTPUT
    # =========================================================================

    def _get_run_metadata(self, db: Session, run: Run) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Get project_id, scope_id, tenant_id for finding creation."""
        result = db.execute(
            sa_text("""
                SELECT r.project_id, r.scope_id, r.tenant_id
                FROM runs r WHERE r.id = :rid
            """),
            {"rid": str(run.id)}
        ).fetchone()
        return (str(result[0]), str(result[1]), result[2]) if result else (None, None, None)

    def _resolve_run_profile(self, run: Run, scope_policy: ScopePolicy) -> str:
        """Resolve engagement profile for quality gating."""
        explicit = os.environ.get("ENGAGEMENT_PROFILE", "").strip().upper()
        if explicit in (BUG_BOUNTY_STRICT, CTF_EXPLOIT, CLIENT_COMPLIANCE):
            return explicit

        run_intent = getattr(run, "engagement_intent", None)
        if isinstance(run_intent, str):
            try:
                run_intent = EngagementIntent(run_intent)
            except ValueError:
                run_intent = None
        if run_intent == EngagementIntent.CTF_FLAG:
            return CTF_EXPLOIT
        if run_intent == EngagementIntent.CLIENT_COMPLIANCE:
            return CLIENT_COMPLIANCE
        if run_intent == EngagementIntent.BUG_BOUNTY:
            return BUG_BOUNTY_STRICT

        # Compatibility mapping during run_profile deprecation window.
        explicit_run_profile = str(getattr(run, "run_profile", "") or "").strip().upper()
        if explicit_run_profile in ("CTF_HUNTER", "CTF_EXPLOIT", "CTF_EXHAUSTIVE"):
            return CTF_EXPLOIT

        scope_seed = {
            "tenant_id": getattr(run, "tenant_id", None),
            "target_url": getattr(run, "target_url", None),
            "start_url": getattr(run, "start_url", None),
            "objective": getattr(run, "objective", None),
            "name": getattr(run, "name", None),
        }
        finding_seed = {
            "tenant_id": getattr(run, "tenant_id", None),
            "target_name": getattr(run, "name", None),
        }
        return infer_profile(
            finding=finding_seed,
            scope=scope_seed,
            fallback=BUG_BOUNTY_STRICT,
        )

    def _parse_nuclei_output(self, stdout: str, task: SwarmTaskEnhanced) -> List[Dict[str, Any]]:
        """Parse nuclei JSON/JSONL output into finding payloads."""
        findings = []
        target = (task.input_params or {}).get("base_url", task.asset_identifier or "unknown")

        # Handle JSON array format (nuclei -json-export outputs array)
        lines = []
        stripped = stdout.strip()
        if stripped.startswith("["):
            try:
                items = json.loads(stripped)
                if isinstance(items, list):
                    lines = [json.dumps(item) for item in items]
            except json.JSONDecodeError:
                lines = stripped.split("\n")
        else:
            lines = stripped.split("\n")

        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue

            template_id = item.get("template-id", item.get("templateID", ""))
            info = item.get("info", {})
            severity = (info.get("severity", "info") or "info").upper()
            if severity not in ("INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"):
                severity = "INFO"

            name = info.get("name", template_id or "Nuclei Finding")
            matched_at = item.get("matched-at", item.get("matched_at", target))
            description = info.get("description", "")
            tags = info.get("tags", [])
            if isinstance(tags, str):
                tags = [t.strip() for t in tags.split(",")]
            references = info.get("reference", [])
            if isinstance(references, str):
                references = [references]

            # Map to category
            category = "OTHER"
            tags_lower = [t.lower() for t in tags] if tags else []
            if any(t in tags_lower for t in ["sqli", "injection", "xss", "ssrf", "rce", "lfi", "rfi"]):
                category = "INJECTION"
            elif any(t in tags_lower for t in ["auth", "default-login", "bypass"]):
                category = "AUTHZ"
            elif any(t in tags_lower for t in ["misconfig", "exposure", "config"]):
                category = "CONFIG"
            elif any(t in tags_lower for t in ["cve", "vuln"]):
                category = "CONFIG"
            elif any(t in tags_lower for t in ["info", "tech"]):
                category = "EXPOSURE"

            description_md = f"**Template:** {template_id}\n\n"
            if description:
                description_md += f"{description}\n\n"
            description_md += f"**Matched at:** {matched_at}\n"
            if tags:
                description_md += f"**Tags:** {', '.join(tags)}\n"
            if references:
                description_md += f"**References:** {', '.join(str(r) for r in references[:5])}\n"

            matcher_name = item.get("matcher-name", item.get("matcher_name", ""))
            extracted = item.get("extracted-results", item.get("extracted_results", []))
            if matcher_name:
                description_md += f"**Matcher:** {matcher_name}\n"
            if extracted:
                description_md += f"**Extracted:** {', '.join(str(e) for e in extracted[:5])}\n"

            title = name
            if len(title) > 200:
                title = title[:197] + "..."

            # Build structured exploit_evidence from nuclei JSON
            exploit_ev = {
                "tool_used": "nuclei",
                "template_id": template_id,
                "matched_at": matched_at,
                "confirmation_type": "template_match",
            }
            curl_cmd = item.get("curl-command", "")
            if curl_cmd:
                exploit_ev["curl_command"] = curl_cmd[:2000]
                exploit_ev["confirmation_type"] = "reproducible"
            if extracted:
                exploit_ev["extracted_data"] = [str(e)[:500] for e in extracted[:10]]
                exploit_ev["confirmation_type"] = "data_extracted"
            if matcher_name:
                exploit_ev["matcher_name"] = matcher_name
            # Capture HTTP request/response if nuclei provides them
            req_raw = item.get("request", "")
            resp_raw = item.get("response", "")
            if req_raw:
                exploit_ev["http_request"] = {"raw": req_raw[:3000]}
            if resp_raw:
                exploit_ev["http_response"] = {"body_excerpt": resp_raw[:3000]}

            findings.append({
                "title": title,
                "severity": severity,
                "category": category,
                "finding_type": template_id or "nuclei",
                "affected_target": matched_at or target,
                "description_md": description_md,
                "created_by": "nuclei",
                "exploit_evidence": exploit_ev,
            })

        # Dedup within batch: same template_id = one finding per scan
        seen = set()
        deduped = []
        for f in findings:
            key = f["finding_type"]
            if key in seen:
                continue
            seen.add(key)
            deduped.append(f)

        return deduped

    def _parse_nikto_output(self, stdout: str, task: SwarmTaskEnhanced) -> List[Dict[str, Any]]:
        """Parse nikto plaintext output into finding payloads."""
        findings = []
        target = (task.input_params or {}).get("base_url", task.asset_identifier or "unknown")

        NIKTO_SEVERITY_MAP = {
            "x-frame-options": ("MEDIUM", "CONFIG", "missing_security_headers"),
            "x-content-type-options": ("LOW", "CONFIG", "missing_security_headers"),
            "strict-transport-security": ("MEDIUM", "CONFIG", "missing_security_headers"),
            "content-security-policy": ("MEDIUM", "CONFIG", "missing_security_headers"),
            "referrer-policy": ("LOW", "CONFIG", "missing_security_headers"),
            "permissions-policy": ("LOW", "CONFIG", "missing_security_headers"),
            "robots.txt": ("LOW", "EXPOSURE", "information_disclosure"),
            "directory listing": ("MEDIUM", "EXPOSURE", "directory_listing"),
            "backup": ("MEDIUM", "EXPOSURE", "information_disclosure"),
            "server header": ("LOW", "EXPOSURE", "information_disclosure"),
            "default credentials": ("CRITICAL", "AUTHZ", "default_credentials"),
            "cve-": ("HIGH", "CONFIG", "known_cve"),
            "sql injection": ("CRITICAL", "INJECTION", "sqli"),
            "xss": ("HIGH", "INJECTION", "xss_reflected"),
        }

        for line in stdout.strip().split("\n"):
            line = line.strip()
            if not line.startswith("+") or line.startswith("+ Target") or line.startswith("+ Start Time") or line.startswith("+ End Time"):
                continue
            if "No CGI Directories" in line or "items checked" in line:
                continue

            detail = line.lstrip("+ ").strip()
            if not detail or len(detail) < 10:
                continue

            severity = "INFO"
            category = "OTHER"
            finding_type = "nikto"
            detail_lower = detail.lower()

            for keyword, (sev, cat, ftype) in NIKTO_SEVERITY_MAP.items():
                if keyword in detail_lower:
                    severity = sev
                    category = cat
                    finding_type = ftype
                    break

            affected_target = target
            if detail.startswith("/"):
                path_end = detail.find(":")
                if path_end > 0:
                    path = detail[:path_end]
                    affected_target = f"{target}{path}"

            title = detail[:200]
            if len(detail) > 200:
                title = detail[:197] + "..."

            description_md = f"**Scanner:** Nikto\n\n{detail}\n\n**Target:** {target}"
            if "See:" in detail:
                ref_start = detail.index("See:")
                ref = detail[ref_start + 4:].strip()
                description_md += f"\n\n**Reference:** {ref}"

            # Build structured exploit_evidence from nikto output
            exploit_ev = {
                "tool_used": "nikto",
                "confirmation_type": "detected",
                "tool_raw_output": detail[:2000],
            }

            findings.append({
                "title": title,
                "severity": severity,
                "category": category,
                "finding_type": finding_type,
                "affected_target": affected_target,
                "description_md": description_md,
                "created_by": "nikto",
                "exploit_evidence": exploit_ev,
            })

        return findings

    def _parse_dalfox_output(self, stdout: str, task: SwarmTaskEnhanced) -> List[Dict[str, Any]]:
        """Parse dalfox JSON output into finding payloads."""
        findings = []
        target = (task.input_params or {}).get("target", task.asset_identifier or "unknown")

        stripped = stdout.strip()
        if not stripped:
            return []

        # Dalfox outputs JSON array with --format json
        items = []
        if stripped.startswith("["):
            try:
                items = json.loads(stripped)
            except json.JSONDecodeError:
                return []
        else:
            # Try line-by-line JSON
            for line in stripped.split("\n"):
                line = line.strip()
                if line:
                    try:
                        items.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass

        for item in items:
            if not isinstance(item, dict) or not item:
                continue

            poc_url = item.get("data", "")
            if not poc_url:
                continue

            xss_type = item.get("type", "R")
            param = item.get("param", "unknown")
            payload = item.get("payload", "")
            inject_type = item.get("inject_type", "")
            cwe = item.get("cwe", "CWE-79")
            severity = (item.get("severity", "HIGH") or "HIGH").upper()
            if severity not in ("LOW", "MEDIUM", "HIGH", "CRITICAL"):
                severity = "HIGH"

            type_map = {"R": "Reflected", "S": "Stored", "V": "Verified DOM"}
            xss_label = type_map.get(xss_type, xss_type)

            title = f"XSS ({xss_label}) in parameter '{param}'"
            if len(title) > 200:
                title = title[:197] + "..."

            description_md = (
                f"**Type:** {xss_label} XSS\n"
                f"**Parameter:** {param}\n"
                f"**Inject Type:** {inject_type}\n"
                f"**Payload:** `{payload[:200]}`\n"
                f"**PoC URL:** {poc_url[:500]}\n"
                f"**CWE:** {cwe}\n"
            )

            # Build structured exploit_evidence from dalfox JSON
            exploit_ev = {
                "tool_used": "dalfox",
                "confirmation_type": "reflected" if xss_type == "R" else "stored" if xss_type == "S" else "verified",
                "payload": {"raw": payload[:500], "delivery_method": f"URL parameter '{param}'"},
                "http_request": {"method": "GET", "url": poc_url[:2000]},
                "poc_url": poc_url[:2000],
                "xss_type": xss_label,
                "parameter": param,
            }

            findings.append({
                "title": title,
                "severity": severity,
                "category": "INJECTION",
                "finding_type": f"xss_{xss_type.lower()}_{param}",
                "affected_target": poc_url[:500] or target,
                "description_md": description_md,
                "created_by": "dalfox",
                "exploit_evidence": exploit_ev,
            })

        return findings

    def _parse_crlfuzz_output(self, stdout: str, task: SwarmTaskEnhanced) -> List[Dict[str, Any]]:
        """Parse crlfuzz output into finding payloads."""
        findings = []
        target = (task.input_params or {}).get("target", task.asset_identifier or "unknown")

        stripped = stdout.strip()
        if not stripped:
            return []

        # CRLFuzz outputs vulnerable URLs one per line
        seen = set()
        for line in stripped.split("\n"):
            url = line.strip()
            if not url or not url.startswith("http"):
                continue
            if url in seen:
                continue
            seen.add(url)

            # Extract the path for title
            from urllib.parse import urlparse
            parsed = urlparse(url)
            path = parsed.path or "/"

            title = f"CRLF Injection at {parsed.netloc}{path[:60]}"
            if len(title) > 200:
                title = title[:197] + "..."

            description_md = (
                f"**Vulnerable URL:** {url[:500]}\n"
                f"**CWE:** CWE-113 (HTTP Response Splitting)\n\n"
                f"CRLF injection allows an attacker to inject arbitrary HTTP headers "
                f"by inserting CR/LF characters into user-controlled input.\n"
            )

            # Build structured exploit_evidence from crlfuzz output
            exploit_ev = {
                "tool_used": "crlfuzz",
                "confirmation_type": "reflected",
                "http_request": {"method": "GET", "url": url[:2000]},
                "payload": {"raw": url[:500], "delivery_method": "URL with CRLF characters"},
                "poc_url": url[:2000],
            }

            findings.append({
                "title": title,
                "severity": "MEDIUM",
                "category": "INJECTION",
                "finding_type": f"crlf_injection_{parsed.netloc}{path[:30]}",
                "affected_target": url[:500] or target,
                "description_md": description_md,
                "created_by": "crlfuzz",
                "exploit_evidence": exploit_ev,
            })

        return findings

    def _persist_scan_findings(
        self, db: Session, run: Run, task: SwarmTaskEnhanced,
        scope_policy: ScopePolicy, output: Dict[str, Any],
        command_id_override: Optional[str] = None,
    ) -> int:
        """Parse scan tool output and INSERT findings via raw SQL.

        Checks for runner-provided parsed_findings first (which include
        structured exploit_evidence), falling back to stdout parsing.

        Args:
            command_id_override: For OPERATOR_CHAIN tasks, pass the step's
                command_id since task.command_id is None for chain tasks.
        """
        # Prefer runner-provided parsed_findings (include exploit_evidence)
        runner_findings = output.get("parsed_findings")
        if runner_findings and isinstance(runner_findings, list):
            findings_data = []
            for rf in runner_findings:
                if not isinstance(rf, dict) or not rf.get("title"):
                    continue
                # Normalize runner finding to our schema
                findings_data.append({
                    "title": (rf.get("title") or "Finding")[:200],
                    "severity": (rf.get("severity") or "MEDIUM").upper(),
                    "category": rf.get("category", "OTHER"),
                    "finding_type": rf.get("type") or rf.get("finding_type") or "unknown",
                    "affected_target": rf.get("url") or rf.get("affected_target") or "unknown",
                    "description_md": rf.get("description_md") or rf.get("summary") or rf.get("title", ""),
                    "created_by": rf.get("created_by") or rf.get("tool_used") or "runner",
                    "exploit_evidence": rf.get("exploit_evidence") or rf.get("_exploit_evidence") or {},
                })
            if findings_data:
                # Skip stdout parsing — runner findings are higher quality
                pass
            else:
                runner_findings = None  # Fall through to stdout parsing

        if not runner_findings:
            stdout = output.get("stdout", "")
            if not stdout or len(stdout) < 10:
                return 0

            cmd = command_id_override or task.command_id
            findings_data = []
            if cmd == "web.dast_scan":
                findings_data = self._parse_nuclei_output(stdout, task)
            elif cmd == "web.nikto_scan":
                findings_data = self._parse_nikto_output(stdout, task)
            elif cmd == "vuln.xss":
                findings_data = self._parse_dalfox_output(stdout, task)
            elif cmd == "vuln.crlf":
                findings_data = self._parse_crlfuzz_output(stdout, task)

        if not findings_data:
            return 0

        project_id, scope_id, tenant_id = self._get_run_metadata(db, run)
        if not project_id:
            logger.warning(f"Cannot persist findings: run {run.id} metadata not found")
            return 0

        run_profile = self._resolve_run_profile(run, scope_policy)
        persisted = 0
        dropped = 0
        dropped_reasons: Dict[str, int] = {}
        for f in findings_data:
            # ── P0.3 QUALITY GATE: Drop low-quality scan findings ──
            severity = (f.get("severity") or "").upper()
            title = f.get("title") or ""

            # 1. Drop ALL INFO findings — informational, not exploitable
            if severity == "INFO":
                dropped += 1
                continue

            # 2. Drop nikto header noise (known false-positive prefixes)
            source = (f.get("created_by") or "").lower()
            _NIKTO_NOISE = [
                "The anti-clickjacking", "The X-Content-Type", "The X-XSS-Protection",
                "Server may leak", "Uncommon header", "No CGI Directories",
                "Allowed HTTP Methods", "OSVDB-", "Server banner", "Cookie ",
                "Retrieved ", "The site uses", "Entry '", "OPTIONS:",
                "Strict-Transport-Security", "Content-Security-Policy",
            ]
            if "nikto" in source and any(title.startswith(p) for p in _NIKTO_NOISE):
                dropped += 1
                continue

            # 3. Drop nuclei/dalfox LOW/MEDIUM without actual response proof
            if severity in ("LOW", "MEDIUM"):
                exploit_ev = f.get("exploit_evidence") or {}
                http_resp = exploit_ev.get("http_response") or {}
                has_body = bool(http_resp.get("body_excerpt"))
                has_extracted = bool(exploit_ev.get("extracted_data"))
                has_payload = bool(exploit_ev.get("payload", {}).get("raw") if isinstance(exploit_ev.get("payload"), dict) else False)
                if not has_body and not has_extracted and not has_payload:
                    dropped += 1
                    continue

            gate_input = {
                "title": f.get("title"),
                "finding_type": f.get("finding_type"),
                "type": f.get("finding_type"),
                "severity": severity,
                "affected_target": f.get("affected_target"),
                "evidence_text": f.get("description_md", ""),
                "http_response_proof": f.get("http_response_proof", ""),
                "exploit_evidence": f.get("exploit_evidence") or {},
                "pipeline_stage": "ATTACK",
                "tenant_id": tenant_id,
            }
            gate = evaluate_finding_for_persistence(
                finding=gate_input,
                profile=run_profile,
                pipeline_stage="ATTACK",
            )
            if not gate.accepted:
                dropped += 1
                dropped_reasons[gate.reason_code] = dropped_reasons.get(gate.reason_code, 0) + 1
                continue

            # ── End P0.3 quality gate ──

            # Deduplicate by title + finding_type (template_id)
            # Same template hitting different URL paths on same run = one finding
            existing = db.execute(
                sa_text("""
                    SELECT COUNT(*) FROM findings
                    WHERE run_id = :rid AND title = :title AND finding_type = :ftype
                """),
                {"rid": str(run.id), "title": f["title"], "ftype": f["finding_type"]}
            ).scalar()
            if existing and existing > 0:
                continue

            db.execute(
                sa_text("""
                    INSERT INTO findings (
                        id, run_id, project_id, scope_id, tenant_id,
                        title, severity, category, finding_type, affected_target,
                        description_md, validation_status, created_by,
                        exploit_evidence,
                        created_at, updated_at
                    ) VALUES (
                        :id, :run_id, :project_id, :scope_id, :tenant_id,
                        :title, :severity, :category, :finding_type, :affected_target,
                        :description_md, 'PENDING', :created_by,
                        CAST(:exploit_evidence AS jsonb),
                        NOW(), NOW()
                    )
                """),
                {
                    "id": str(uuid4()),
                    "run_id": str(run.id),
                    "project_id": project_id,
                    "scope_id": scope_id,
                    "tenant_id": tenant_id or "default",
                    "title": f["title"],
                    "severity": f["severity"],
                    "category": f["category"],
                    "finding_type": f["finding_type"],
                    "affected_target": f["affected_target"],
                    "description_md": f["description_md"],
                    "created_by": f["created_by"],
                    "exploit_evidence": json.dumps(f.get("exploit_evidence") or {}),
                }
            )
            persisted += 1

        if persisted:
            db.commit()
        if persisted or dropped:
            logger.info(
                "Scan findings for run %s (task %s, cmd=%s): persisted=%d, quality-gate-dropped=%d, dropped_reasons=%s",
                run.id, task.id, task.command_id, persisted, dropped, dropped_reasons,
            )

        return persisted

    def _persist_browser_findings(
        self,
        db: Session,
        run: Run,
        task: SwarmTaskEnhanced,
        scope_policy: ScopePolicy,
        output: Dict[str, Any],
    ) -> int:
        """Persist findings discovered by the browser agent (BrowserAgentLoop).

        Browser findings arrive in output["findings"] as a list of dicts with
        keys: type, title, url, endpoint, severity, description, evidence, cwe_ids.
        """
        findings_list = output.get("findings", [])
        if not findings_list:
            return 0

        project_id, scope_id, tenant_id = self._get_run_metadata(db, run)
        if not project_id:
            logger.warning(f"Cannot persist browser findings: run {run.id} metadata not found")
            return 0

        run_profile = self._resolve_run_profile(run, scope_policy)
        phase_upper = str(getattr(task, "phase", "") or "").upper()
        pipeline_stage = (
            "RECON"
            if any(p in phase_upper for p in ("RECON", "ENUMERATION", "AUTH_MAPPING", "SURFACE_MODELING"))
            else "ATTACK"
        )

        # Severity normalisation mapping
        severity_map = {
            "critical": "CRITICAL", "high": "HIGH", "medium": "MEDIUM",
            "low": "LOW", "info": "INFO", "informational": "INFO",
        }

        # Category mapping: browser finding types → valid findingcategory enum
        # Valid: RECON, CONFIG, EXPOSURE, AUTHZ, INJECTION, CRYPTO, NETWORK, OTHER
        category_map = {
            "xss": "INJECTION", "sqli": "INJECTION", "sql_injection": "INJECTION",
            "injection": "INJECTION", "command_injection": "INJECTION",
            "rce": "INJECTION", "ssti": "INJECTION", "ssrf": "INJECTION",
            "lfi": "INJECTION", "rfi": "INJECTION",
            "auth_bypass": "AUTHZ", "idor": "AUTHZ", "broken_access_control": "AUTHZ",
            "privilege_escalation": "AUTHZ", "session_fixation": "AUTHZ",
            "csrf": "AUTHZ", "authentication": "AUTHZ",
            "information_disclosure": "EXPOSURE", "sensitive_data": "EXPOSURE",
            "directory_listing": "EXPOSURE", "error_disclosure": "EXPOSURE",
            "misconfiguration": "CONFIG", "insecure_config": "CONFIG",
            "cors": "CONFIG", "security_headers": "CONFIG",
            "ssl": "CRYPTO", "tls": "CRYPTO", "weak_crypto": "CRYPTO",
            "open_port": "NETWORK", "network": "NETWORK",
        }

        persisted = 0
        dropped_browser = 0
        dropped_reasons: Dict[str, int] = {}
        for f in findings_list:
            title = (f.get("title") or f.get("type") or "Browser Finding")[:500]
            finding_type = f.get("type", "browser_discovery")

            # ── P0.4 QUALITY GATE: Drop low-quality browser findings ──
            evidence_raw = str(f.get("evidence") or "").strip()

            # 1. Drop findings with trivially short evidence (<50 chars)
            if len(evidence_raw) < 50:
                dropped_browser += 1
                continue

            # 2. Drop extracted_content — page scraping, not a vuln
            if finding_type in ("extracted_content", "page_content", "observation"):
                dropped_browser += 1
                continue

            # 3. Drop observation-style titles (same filter as P0.1)
            title_lower = title.lower()
            _OBS = [
                "indicate", "suggests", "potential", "possible", "may be",
                "could be", "might be", "appears to", "seems to",
                "detected", "discovered", "observed",
                "access control confirmed", "access control enforced",
                "security header", "missing header", "header detected",
                "waf block", "waf detected", "firewall detected",
                "rate limit", "rate limiting",
                "script found", "file found", "page found",
                "configuration issue", "misconfiguration detected",
                "information disclosure",
            ]
            _EXPLOIT = [
                "bypass", "extract", "dump", "inject", "execute", "exfiltrat",
                "read file", "access unauthorized", "escalat", "overrid",
                "steal", "hijack", "takeover", "impersonat",
            ]
            has_exploit = any(v in title_lower for v in _EXPLOIT)
            if not has_exploit and any(ind in title_lower for ind in _OBS):
                dropped_browser += 1
                continue

            gate_input = {
                "title": title,
                "finding_type": finding_type,
                "type": finding_type,
                "severity": f.get("severity", "medium"),
                "affected_target": f.get("url") or f.get("endpoint") or task.asset_identifier or "",
                "evidence": f.get("evidence") or "",
                "evidence_text": f.get("description") or f.get("summary") or "",
                "payload_used": f.get("payload_used") or "",
                "http_response_proof": f.get("http_response_proof") or "",
                "exploit_evidence": f.get("exploit_evidence") or {},
                "pipeline_stage": pipeline_stage,
                "tenant_id": tenant_id,
            }
            gate = evaluate_finding_for_persistence(
                finding=gate_input,
                profile=run_profile,
                pipeline_stage=pipeline_stage,
            )
            if not gate.accepted:
                dropped_browser += 1
                dropped_reasons[gate.reason_code] = dropped_reasons.get(gate.reason_code, 0) + 1
                continue

            # ── End P0.4 quality gate ──
            severity_raw = (f.get("severity") or "medium").lower()
            severity = severity_map.get(severity_raw, "MEDIUM")

            # Auto-escalate severity for known HIGH/CRITICAL vulnerability types
            SEVERITY_ESCALATION = {
                "sqli": "CRITICAL", "sql_injection": "CRITICAL", "sql": "CRITICAL",
                "command_injection": "CRITICAL", "rce": "CRITICAL",
                "cmd_injection": "CRITICAL",
                "ssti": "CRITICAL", "template_injection": "CRITICAL",
                "auth_bypass": "CRITICAL", "authentication_bypass": "CRITICAL",
                "insecure_deserialization": "CRITICAL", "deserialization": "CRITICAL",
                "xss_stored": "HIGH", "stored_xss": "HIGH",
                "xxe": "HIGH", "xml_external_entity": "HIGH",
                "ssrf": "HIGH", "idor": "HIGH",
                "path_traversal": "HIGH", "lfi": "HIGH",
                "file_upload": "HIGH", "unrestricted_upload": "HIGH",
                "jwt_bypass": "HIGH", "jwt": "HIGH",
            }
            escalated = SEVERITY_ESCALATION.get(finding_type.lower())
            if escalated:
                SRANK = {"INFO": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
                if SRANK.get(escalated, 0) > SRANK.get(severity, 0):
                    logger.info(
                        "Browser finding severity escalated: %s -> %s for type '%s'",
                        severity, escalated, finding_type,
                    )
                    severity = escalated

            affected_target = f.get("url") or f.get("endpoint") or task.asset_identifier or ""
            description = f.get("description") or f.get("summary") or ""
            evidence = f.get("evidence") or ""
            cwe_ids = f.get("cwe_ids") or []
            exploit_evidence = f.get("exploit_evidence") or {}
            if f.get("http_response_proof") and not exploit_evidence.get("http_response_body_proof"):
                exploit_evidence["http_response_body_proof"] = f.get("http_response_proof")
            if f.get("payload_used") and not exploit_evidence.get("payload"):
                exploit_evidence["payload"] = {
                    "raw": f.get("payload_used"),
                    "delivery_method": "browser",
                }

            # Map finding type to valid category enum
            category = category_map.get(finding_type.lower(), "OTHER")

            # Build description markdown
            description_md = description
            if evidence:
                description_md += f"\n\n**Evidence:**\n```\n{evidence[:2000]}\n```"
            if cwe_ids:
                description_md += f"\n\n**CWE:** {', '.join(cwe_ids)}"

            # Deduplicate by title + finding_type (same as scan findings)
            try:
                existing = db.execute(
                    sa_text("""
                        SELECT COUNT(*) FROM findings
                        WHERE run_id = :rid AND title = :title AND finding_type = :ftype
                    """),
                    {"rid": str(run.id), "title": title, "ftype": finding_type}
                ).scalar()
                if existing and existing > 0:
                    continue

                db.execute(
                    sa_text("""
                        INSERT INTO findings (
                        id, run_id, project_id, scope_id, tenant_id,
                        title, severity, category, finding_type, affected_target,
                        description_md, validation_status, created_by, exploit_evidence,
                        created_at, updated_at
                    ) VALUES (
                        :id, :run_id, :project_id, :scope_id, :tenant_id,
                        :title, :severity, :category, :finding_type, :affected_target,
                        :description_md, 'PENDING', :created_by, CAST(:exploit_evidence AS jsonb),
                        NOW(), NOW()
                    )
                """),
                {
                        "id": str(uuid4()),
                        "run_id": str(run.id),
                        "project_id": project_id,
                        "scope_id": scope_id,
                        "tenant_id": tenant_id or "default",
                        "title": title,
                        "severity": severity,
                        "category": category,
                        "finding_type": finding_type,
                        "affected_target": affected_target[:1000],
                        "description_md": description_md[:5000],
                        "created_by": "browser_agent",
                        "exploit_evidence": json.dumps(exploit_evidence),
                    }
                )
                persisted += 1
            except Exception as e:
                logger.warning(f"Failed to persist browser finding '{title}': {e}")
                db.rollback()

        if persisted:
            db.commit()
        if persisted or dropped_browser:
            logger.info(
                "Browser findings for run %s (task %s): persisted=%d, quality-gate-dropped=%d, dropped_reasons=%s",
                run.id, task.id, persisted, dropped_browser, dropped_reasons,
            )

        return persisted

    # =========================================================================
    # PHASE-AWARE PROCESSING
    # =========================================================================

    def _process_run_legacy(
        self, db: Session, run: Run,
        scope_policy: ScopePolicy, coverage: CoverageMetrics,
    ) -> None:
        """Process a legacy v11 run without phase tracking (backward compatible).

        If the run already has SwarmTaskEnhanced tasks with command_id set, it
        should be phase-aware. Bootstrap it into the phase lifecycle so next
        cycle picks it up via the phase-aware path.
        """
        swarm_task_count = (
            db.query(SwarmTaskEnhanced)
            .filter(
                SwarmTaskEnhanced.run_id == run.id,
                SwarmTaskEnhanced.command_id.isnot(None),
            )
            .count()
        )

        # ── Bootstrap stuck RUNNING runs into the phase lifecycle ──
        # If this run already has phase-style tasks (command_id set) but
        # current_phase is None, it means _start_run() partially failed.
        # Promote it into Phase 03 (PASSIVE_RECON) so it enters the phase pipeline.
        if swarm_task_count > 0:
            from json import dumps as json_dumps
            now = datetime.utcnow().isoformat()
            phase_history = [
                {"phase": "01_INTAKE_AUTHORIZATION", "entered_at": now,
                 "completed_at": now, "message": "Auto-completed (legacy bootstrap)"},
                {"phase": "02_THREAT_MODELING", "entered_at": now,
                 "completed_at": now, "message": "Auto-completed (legacy bootstrap)"},
                {"phase": "03_PASSIVE_RECON", "entered_at": now,
                 "message": "Bootstrapped from legacy mode"},
            ]
            db.execute(
                sa_text("""
                    UPDATE runs
                    SET current_phase = :phase,
                        phase_history = :history
                    WHERE id = :rid
                """),
                {
                    "phase": PentestPhase.PASSIVE_RECON.value,
                    "history": json_dumps(phase_history),
                    "rid": str(run.id),
                },
            )
            db.commit()
            logger.info(
                "Legacy bootstrap: promoted run %s into Phase 03 (%d existing tasks). "
                "Next cycle will use phase-aware path.",
                run.id, swarm_task_count,
            )
            return  # Let next cycle process via phase-aware path

        if swarm_task_count == 0:
            # Cancel legacy tasks and bootstrap
            legacy_tasks = (
                db.query(SwarmTaskEnhanced)
                .filter(
                    SwarmTaskEnhanced.run_id == run.id,
                    SwarmTaskEnhanced.command_id.is_(None),
                    SwarmTaskEnhanced.status.in_(["QUEUED", "RUNNING"]),
                )
                .all()
            )
            if legacy_tasks:
                for lt in legacy_tasks:
                    lt.status = "CANCELLED"
                    lt.error_message = "Replaced by SwarmManager tasks"
                db.flush()
                logger.info(f"Cancelled {len(legacy_tasks)} legacy tasks for run {run.id}")

            logger.info(f"Legacy run {run.id}: bootstrapping flat task set")
            self._bootstrap_tasks(db, run)

        self._process_completed_tasks(db, run, scope_policy)

        if self._should_stop(db, run, scope_policy, coverage):
            self._complete_run(db, run)
            return

        self._process_tool_phase(db, run, scope_policy, coverage)
        self._process_browser_phase(db, run, scope_policy, coverage)
        self._process_validation_phase(db, run, scope_policy, coverage)
        self._update_coverage_metrics(db, run, coverage)

    def _ensure_phase_tasks(
        self, db: Session, run: Run,
        phase: PentestPhase, scope_policy: ScopePolicy,
    ) -> None:
        """Create tasks for the given phase if they don't already exist."""
        # Check if tasks already exist for this phase
        existing_count = (
            db.query(SwarmTaskEnhanced)
            .filter(
                SwarmTaskEnhanced.run_id == run.id,
                SwarmTaskEnhanced.phase == phase.value,
            )
            .count()
        )
        if existing_count > 0:
            return  # Tasks already created for this phase

        priority = PHASE_PRIORITIES.get(phase, 5)

        # Determine protocol and internal status
        allowed_protocols = scope_policy.allowed_protocols or ["http", "https"]
        protocol = "http" if "http" in allowed_protocols else "https"
        is_internal = any(
            ".svc.cluster.local" in d for d in (scope_policy.allowlisted_domains or [])
        )

        tasks = []

        # Identify hosts that have an explicit port variant — skip bare hostname
        # to avoid creating URLs like http://juice-shop.ns:80 when :3000 is correct
        raw_domains = scope_policy.allowlisted_domains or []
        hosts_with_port = {
            d.lstrip('*.').split(":")[0]
            for d in raw_domains
            if ":" in d.lstrip('*.').split("//")[-1]
        }

        # Build filtered domain list
        filtered_domains = []
        for domain in raw_domains:
            clean_domain = domain.lstrip('*.')
            host_only = clean_domain.split(":")[0]
            if ":" not in clean_domain and host_only in hosts_with_port:
                logger.debug("Skipping bare domain %s (port-specific variant exists)", clean_domain)
                continue
            filtered_domains.append((domain, clean_domain, host_only))

        # ---- Operator Chain path: one OPERATOR_CHAIN task per domain per chain ----
        chain_names = PHASE_CHAIN_MAP.get(phase)
        if chain_names:
            for domain, clean_domain, host_only in filtered_domains:
                base_url = f"{protocol}://{clean_domain}"
                for chain_name in chain_names:
                    dedupe = f"{phase.value}:chain:{chain_name}:{clean_domain}"
                    tasks.append(
                        SwarmTaskEnhanced(
                            id=uuid4(),
                            run_id=run.id,
                            tenant_id=scope_policy.tenant_id,
                            task_type="OPERATOR_CHAIN",
                            status="QUEUED",
                            phase=phase.value,
                            asset_type=AssetType.WEB,
                            asset_identifier=base_url,
                            command_id=None,
                            input_params={
                                "chain": chain_name,
                                "base_url": base_url,
                                "host": host_only,
                                "scope_domains": [d[1] for d in filtered_domains],
                            },
                            priority=priority,
                            approval_tier=ApprovalTier.A,
                            dedupe_key=dedupe,
                        )
                    )
            # ---- Standalone heavy tools: dispatched as separate SCAN_WEB tasks ----
            # These run in their own unified agent pods with unlimited time.
            standalone_cmds = PHASE_STANDALONE_COMMANDS.get(phase, [])
            standalone_count = 0
            for domain, clean_domain, host_only in filtered_domains:
                base_url = f"{protocol}://{clean_domain}"
                for cmd_id in standalone_cmds:
                    task = self._build_phase_task(
                        run, scope_policy, phase, cmd_id,
                        base_url, host_only, clean_domain, domain, priority,
                    )
                    if task:
                        tasks.append(task)
                        standalone_count += 1

            logger.info(
                "Created %d OPERATOR_CHAIN + %d standalone tasks for phase %s, run %s",
                len(tasks) - standalone_count, standalone_count, phase.value, run.id,
            )
        else:
            # ---- Legacy per-tool path ----
            command_ids = PHASE_TASK_MAP.get(phase, [])
            for domain, clean_domain, host_only in filtered_domains:
                base_url = f"{protocol}://{clean_domain}"
                for cmd_id in command_ids:
                    if is_internal and cmd_id in ("network.port_scan", "network.fast_scan", "dns.subdomain_enum"):
                        continue
                    task = self._build_phase_task(
                        run, scope_policy, phase, cmd_id,
                        base_url, host_only, clean_domain, domain, priority,
                    )
                    if task:
                        tasks.append(task)

        # Phase 11 ACTIVE_HUNTING: Create BROWSE_OPERATOR tasks enriched with findings context
        if phase == PentestPhase.ACTIVE_HUNTING:
            # Query existing findings to build targeted browser goals
            existing_findings = db.execute(
                sa_text("""
                    SELECT title, severity, affected_target, finding_type, category,
                           description_md, exploit_evidence
                    FROM findings WHERE run_id = :rid
                    ORDER BY CASE severity
                        WHEN 'CRITICAL' THEN 1 WHEN 'HIGH' THEN 2
                        WHEN 'MEDIUM' THEN 3 WHEN 'LOW' THEN 4 ELSE 5
                    END
                    LIMIT 20
                """),
                {"rid": str(run.id)}
            ).fetchall()

            if existing_findings:
                findings_context = "\n".join(
                    f"- [{f[1]}] {f[0]} at {f[2]}" for f in existing_findings
                )
                hunting_goal = (
                    f"The following vulnerabilities were found by automated scanners. "
                    f"Perform deeper manual testing to validate, escalate, and find related issues:\n\n"
                    f"{findings_context}\n\n"
                    f"Focus on: reproducing the findings, escalating severity, "
                    f"testing similar endpoints, chaining vulnerabilities, "
                    f"and finding bypasses for any security controls."
                )
            else:
                hunting_goal = (
                    "Explore the application thoroughly. Find login pages, forms, "
                    "API endpoints, admin panels, file upload features, and any "
                    "interactive functionality. Test for authentication bypass, "
                    "XSS, SQL injection, IDOR, and other OWASP Top 10 vulnerabilities."
                )

            for domain in (scope_policy.allowlisted_domains or []):
                clean_domain = domain.lstrip('*.')
                base_url = f"{protocol}://{clean_domain}"
                tasks.append(
                    SwarmTaskEnhanced(
                        id=uuid4(), run_id=run.id,
                        tenant_id=scope_policy.tenant_id,
                        task_type="BROWSE_OPERATOR", status="QUEUED",
                        phase=phase.value,
                        asset_type=AssetType.WEB,
                        asset_identifier=base_url,
                        command_id=None,
                        input_params={
                            "start_url": base_url,
                            "goal": hunting_goal,
                            "max_iterations": 40,
                            "scope": {
                                "allowed_domains": list(scope_policy.allowlisted_domains or []),
                            },
                        },
                        priority=priority,
                        approval_tier=ApprovalTier.A,
                        dedupe_key=f"{phase.value}:browse:{domain}",
                    )
                )

            # Create targeted per-finding confirmation tasks for CRITICAL/HIGH findings
            # that lack exploit_evidence (detected but not proven)
            if existing_findings:
                confirm_count = 0
                for f in existing_findings:
                    f_title, f_severity, f_target, f_type, f_category = f[0], f[1], f[2], f[3], f[4]
                    f_desc = f[5] or "" if len(f) > 5 else ""
                    f_evidence = f[6] if len(f) > 6 else None
                    # Only create confirmation tasks for CRITICAL/HIGH without strong evidence
                    if f_severity not in ("CRITICAL", "HIGH"):
                        continue
                    if f_evidence and str(f_evidence) not in ('{}', '[]', 'None', '', 'null'):
                        # Has evidence — skip (browser will validate in general hunt)
                        continue
                    if confirm_count >= 5:
                        break  # Cap at 5 targeted confirmations per run

                    # Build a targeted confirmation goal for this specific finding
                    confirm_goal = (
                        f"EXPLOIT CONFIRMATION TASK: A scanner detected a potential {f_type} "
                        f"vulnerability but could not prove exploitation.\n\n"
                        f"Finding: {f_title}\n"
                        f"Severity: {f_severity}\n"
                        f"Target URL: {f_target}\n"
                        f"Description: {f_desc[:500]}\n\n"
                        f"YOUR MISSION: Navigate to {f_target}, reproduce this vulnerability, "
                        f"and capture concrete proof. You MUST:\n"
                        f"1. Navigate to the exact URL\n"
                        f"2. Inject the appropriate payload for {f_type}\n"
                        f"3. Observe and record the server's response\n"
                        f"4. Report findings with http_response_proof (actual server response text)\n\n"
                        f"If the vulnerability is real, you should be able to demonstrate impact "
                        f"(data extraction, code execution, access control bypass, etc.)."
                    )
                    # Use the finding's target URL as start_url if it's a full URL
                    start_url = f_target if f_target.startswith("http") else base_url
                    tasks.append(
                        SwarmTaskEnhanced(
                            id=uuid4(), run_id=run.id,
                            tenant_id=scope_policy.tenant_id,
                            task_type="BROWSE_OPERATOR", status="QUEUED",
                            phase=phase.value,
                            asset_type=AssetType.WEB,
                            asset_identifier=start_url,
                            command_id=None,
                            input_params={
                                "start_url": start_url,
                                "goal": confirm_goal,
                                "max_iterations": 20,
                                "scope": {
                                    "allowed_domains": list(scope_policy.allowlisted_domains or []),
                                },
                            },
                            priority=max(0, priority - 1),  # Higher priority than general hunting
                            approval_tier=ApprovalTier.A,
                            dedupe_key=f"{phase.value}:confirm:{f_type}:{f_target[:100]}",
                        )
                    )
                    confirm_count += 1
                if confirm_count:
                    logger.info("Created %d targeted exploit confirmation tasks for run %s",
                               confirm_count, str(run.id)[:8])

        # Phase 06 AUTH_MAPPING: Create browser.auth_test tasks
        if phase == PentestPhase.AUTH_MAPPING:
            for domain in (scope_policy.allowlisted_domains or []):
                clean_domain = domain.lstrip('*.')
                base_url = f"{protocol}://{clean_domain}"
                tasks.append(
                    SwarmTaskEnhanced(
                        id=uuid4(), run_id=run.id,
                        tenant_id=scope_policy.tenant_id,
                        task_type="BROWSE_OPERATOR", status="QUEUED",
                        phase=phase.value,
                        asset_type=AssetType.WEB,
                        asset_identifier=base_url,
                        command_id=None,
                        input_params={
                            "start_url": base_url,
                            "goal": (
                                "Map all authentication surfaces. Find login forms, registration, "
                                "password reset, SSO, OAuth, API key auth, session management. "
                                "Test for default credentials, weak passwords, auth bypass, "
                                "session fixation, and token leakage."
                            ),
                            "max_iterations": 25,
                            "scope": {
                                "allowed_domains": list(scope_policy.allowlisted_domains or []),
                            },
                        },
                        priority=priority,
                        approval_tier=ApprovalTier.A,
                        dedupe_key=f"{phase.value}:auth_test:{domain}",
                    )
                )

        # Cloud inventory tasks (Phase 03 PASSIVE_RECON)
        if phase == PentestPhase.PASSIVE_RECON:
            for account_id in (scope_policy.allowed_cloud_accounts or []):
                tasks.append(
                    SwarmTaskEnhanced(
                        id=uuid4(), run_id=run.id,
                        tenant_id=scope_policy.tenant_id,
                        task_type="SCAN_CLOUD", status="QUEUED",
                        phase=phase.value,
                        asset_type=AssetType.CLOUD,
                        asset_identifier=f"aws:{account_id}",
                        command_id="aws.inventory",
                        input_params={
                            "account_id": account_id,
                            "regions": scope_policy.allowed_regions or ["us-east-1"],
                            "services": scope_policy.allowed_services or ["ec2", "s3", "iam"],
                        },
                        priority=10,
                        approval_tier=ApprovalTier.A,
                        dedupe_key=f"{phase.value}:aws.inventory:{account_id}",
                    )
                )

        # Deduplicate and add
        added = 0
        for task in tasks:
            existing = (
                db.query(SwarmTaskEnhanced)
                .filter(
                    SwarmTaskEnhanced.run_id == run.id,
                    SwarmTaskEnhanced.dedupe_key == task.dedupe_key,
                )
                .first()
            )
            if not existing:
                db.add(task)
                added += 1

        if added > 0:
            db.commit()
            logger.info(
                f"Phase {phase.value}: created {added} tasks for run {run.id}"
            )

    def _build_phase_task(
        self, run: Run, scope_policy: ScopePolicy,
        phase: PentestPhase, cmd_id: str,
        base_url: str, host_only: str, clean_domain: str,
        domain: str, priority: int,
    ) -> Optional[SwarmTaskEnhanced]:
        """Build a SwarmTaskEnhanced for a specific command in a phase."""
        # Map command_id to task_type and input_params
        task_type = "SCAN_WEB"
        asset_identifier = base_url
        input_params = {}

        if cmd_id == "dns.subdomain_enum":
            asset_identifier = host_only
            input_params = {"target": host_only}
        elif cmd_id == "dns.resolve":
            asset_identifier = host_only
            input_params = {"target": host_only}
        elif cmd_id == "web.crawl":
            input_params = {"base_url": base_url, "depth": 3}
        elif cmd_id == "network.port_scan":
            task_type = "SCAN_WEB"
            asset_identifier = host_only
            input_params = {"target": host_only, "ports": "top-1000"}
        elif cmd_id == "network.fast_scan":
            task_type = "SCAN_WEB"
            asset_identifier = host_only
            input_params = {"target": host_only}
        elif cmd_id == "web.directory_brute":
            input_params = {
                "target": base_url,
                "wordlist": "/usr/share/wordlists/dirb/common.txt",
                "extensions": "php,html,js,json,xml,txt,asp,aspx,jsp",
            }
        elif cmd_id == "web.param_discovery":
            input_params = {"target": base_url}
        elif cmd_id == "api.endpoint_probe":
            input_params = {
                "base_url": base_url,
                "methods": ["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"],
                "headers": {"Content-Type": "application/json"},
            }
        elif cmd_id == "api.openapi_parse":
            input_params = {"base_url": base_url}
        elif cmd_id == "web.dast_scan":
            # Don't specify templates — let nuclei use all 11k+ templates for full coverage.
            # Old v2 directory names (cves, vulnerabilities) don't match v3 paths.
            # dast=False: fuzzing templates not installed yet; standard templates only.
            input_params = {
                "base_url": base_url,
                "severity": "info,low,medium,high,critical",
                "dast": False,
            }
        elif cmd_id == "ssl.analyze":
            asset_identifier = host_only
            input_params = {"target": host_only}
        elif cmd_id == "ssl.test":
            asset_identifier = host_only
            input_params = {"target": host_only}
        elif cmd_id == "vuln.sqli":
            input_params = {
                "target": base_url,
                "arguments": {
                    "url": base_url,
                    "level": 2,
                    "risk": 2,
                },
            }
        elif cmd_id == "vuln.cmdi":
            input_params = {
                "target": base_url,
            }
        elif cmd_id == "browser.auth_test":
            # Handled separately in _ensure_phase_tasks
            return None
        else:
            input_params = {"target": base_url}

        return SwarmTaskEnhanced(
            id=uuid4(), run_id=run.id,
            tenant_id=scope_policy.tenant_id,
            task_type=task_type, status="QUEUED",
            phase=phase.value,
            asset_type=AssetType.WEB,
            asset_identifier=asset_identifier,
            command_id=cmd_id,
            input_params=input_params,
            priority=priority,
            approval_tier=ApprovalTier.A,
            dedupe_key=f"{phase.value}:{cmd_id}:{domain}",
        )

    def _handle_phase_completion(
        self, db: Session, run: Run,
        current_phase: PentestPhase, scope_policy: ScopePolicy,
    ) -> None:
        """Handle completion of the current phase and advance to next."""
        logger.info(f"Phase {current_phase.value} complete for run {run.id}")

        next_phase = get_next_phase(current_phase)
        if not next_phase:
            # No more phases — finalize
            self._complete_run_with_phases(db, run)
            return

        run_intent = self._get_run_intent(run)
        while next_phase and self._should_skip_phase_for_intent(run_intent, next_phase):
            reason = f"intent_policy_skip:{run_intent.value.lower()}"
            self._phase_controller.skip_phase(
                db=db,
                run_id=run.id,
                phase=next_phase,
                reason=reason,
            )
            logger.info(
                "Run %s intent policy skipped phase %s (%s)",
                run.id,
                next_phase.value,
                reason,
            )
            next_phase = get_next_phase(next_phase)

        if not next_phase:
            self._complete_run_with_phases(db, run)
            return

        # Advance to next phase
        self._phase_controller.advance_phase(
            db, run.id, next_phase,
            message=f"Phase {current_phase.value} complete, advancing to {next_phase.value}"
        )
        logger.info(f"Run {run.id}: advanced to {next_phase.value}")

    def _get_run_intent(self, run: Run) -> EngagementIntent:
        intent = getattr(run, "engagement_intent", None)
        if isinstance(intent, EngagementIntent):
            return intent
        if isinstance(intent, str):
            try:
                return EngagementIntent(intent)
            except ValueError:
                return EngagementIntent.BUG_BOUNTY
        return EngagementIntent.BUG_BOUNTY

    @staticmethod
    def _should_skip_phase_for_intent(intent: EngagementIntent, phase: PentestPhase) -> bool:
        if intent == EngagementIntent.CTF_FLAG and phase in {
            PentestPhase.VALIDATION_GATE,
            PentestPhase.RISK_SCORING,
        }:
            return True
        return False

    def _process_llm_phase(
        self, db: Session, run: Run,
        phase: PentestPhase, scope_policy: ScopePolicy,
    ) -> None:
        """Process an LLM reasoning phase (07, 09, 10).

        These phases use the Strategist to analyze completed tasks
        and create follow-up insights, candidate findings, or attack models.
        """
        # Check if already completed
        if self._phase_controller.is_phase_complete(db, run.id, phase):
            return

        # Run division commanders before phase-specific logic
        try:
            commander_intel = self._division_commander.run_commanders(
                db, str(run.id), phase.value,
            )
            if commander_intel:
                injection = self._division_commander.build_strategist_injection(commander_intel)
                self._run_cve_intelligence.setdefault(str(run.id), "")
                self._run_cve_intelligence[str(run.id)] += injection
                logger.info(
                    "Division commanders produced intelligence for %d divisions in run %s phase %s",
                    len(commander_intel), run.id, phase.value,
                )
        except Exception as exc:
            logger.warning("Division commander error for run %s: %s", run.id, exc)
            db.rollback()  # Clear aborted transaction to prevent cascading failures

        if phase == PentestPhase.SURFACE_MODELING:
            # Phase 07: Analyze discovered assets and model attack surface
            self._run_surface_modeling(db, run, scope_policy)
        elif phase == PentestPhase.CANDIDATE_SYNTHESIS:
            # Phase 09: Synthesize candidate findings from scanning results
            self._run_candidate_synthesis(db, run, scope_policy)
        elif phase == PentestPhase.EXPLOITABILITY_ANALYSIS:
            # Phase 10: Assess exploitability of candidates
            self._run_exploitability_analysis(db, run, scope_policy)

        # Mark phase as completed
        self._phase_controller.complete_current_phase(
            db, run.id,
            message=f"LLM reasoning phase {phase.value} completed"
        )

    def _run_surface_modeling(
        self, db: Session, run: Run, scope_policy: ScopePolicy,
    ) -> None:
        """Phase 07: LLM synthesizes attack surface model from recon results."""
        # Gather completed recon tasks from phases 03-05
        recon_tasks = (
            db.query(SwarmTaskEnhanced)
            .filter(
                SwarmTaskEnhanced.run_id == run.id,
                SwarmTaskEnhanced.status.in_(["SUCCESS", "SUCCEEDED"]),
                SwarmTaskEnhanced.phase.in_([
                    PentestPhase.PASSIVE_RECON.value,
                    PentestPhase.ACTIVE_RECON.value,
                    PentestPhase.ENUMERATION.value,
                ]),
            )
            .all()
        )

        # Count discovered assets
        asset_count = (
            db.query(RunGraphAsset)
            .filter(RunGraphAsset.run_id == run.id)
            .count()
        )

        logger.info(
            f"Phase 07 Surface Modeling for run {run.id}: "
            f"{len(recon_tasks)} recon tasks completed, {asset_count} assets discovered"
        )

        # CVE correlation: extract tech fingerprints and correlate with NVD
        intel_result = self._intel_processor.process_phase_07(db, str(run.id))
        cve_summary = ""
        if intel_result.get("cve_matches"):
            cve_summary = (
                f", {len(intel_result['cve_matches'])} CVEs correlated "
                f"from {len(intel_result['tech_fingerprints'])} tech fingerprints"
            )
            # Store intelligence summary for strategist consumption
            self._run_cve_intelligence = getattr(self, "_run_cve_intelligence", {})
            self._run_cve_intelligence[str(run.id)] = intel_result.get("intelligence_summary", "")

        # Emit event with summary
        self._phase_controller.emit_event(
            db, run.id, "TOOL_EXECUTED",
            phase=PentestPhase.SURFACE_MODELING.value,
            message=(
                f"Surface model built: {len(recon_tasks)} recon tasks analyzed, "
                f"{asset_count} assets in attack surface{cve_summary}"
            ),
        )

    def _run_candidate_synthesis(
        self, db: Session, run: Run, scope_policy: ScopePolicy,
    ) -> None:
        """Phase 09: Create CandidateFindings from scan results not yet captured as findings."""
        # Get all completed scan tasks with output (including TIMEOUT with partial results)
        scan_tasks = (
            db.query(SwarmTaskEnhanced)
            .filter(
                SwarmTaskEnhanced.run_id == run.id,
                SwarmTaskEnhanced.status.in_(["SUCCESS", "SUCCEEDED", "TIMEOUT"]),
                SwarmTaskEnhanced.phase == PentestPhase.AUTOMATED_SCANNING.value,
            )
            .all()
        )

        # Get existing finding titles to avoid duplicates
        existing_titles = set()
        rows = db.execute(
            sa_text("SELECT title FROM findings WHERE run_id = :rid"),
            {"rid": str(run.id)}
        ).fetchall()
        for row in rows:
            existing_titles.add(row[0])

        # Also get existing candidate titles
        existing_candidate_titles = set()
        rows = db.execute(
            sa_text("SELECT title FROM candidate_findings WHERE run_id = :rid"),
            {"rid": str(run.id)}
        ).fetchall()
        for row in rows:
            existing_candidate_titles.add(row[0])

        candidates_created = 0
        for task in scan_tasks:
            output = task.output_artifacts or {}
            if isinstance(output, str):
                try:
                    output = json.loads(output)
                except (json.JSONDecodeError, TypeError):
                    continue

            stdout = output.get("stdout", "") if isinstance(output, dict) else ""
            if not stdout or len(stdout) < 10:
                continue

            # Parse scan output
            findings_data = []
            if task.command_id == "web.dast_scan":
                findings_data = self._parse_nuclei_output(stdout, task)
            elif task.command_id == "web.nikto_scan":
                findings_data = self._parse_nikto_output(stdout, task)

            for f in findings_data:
                # Skip if already exists as finding or candidate
                if f["title"] in existing_titles or f["title"] in existing_candidate_titles:
                    continue

                # Create CandidateFinding via raw SQL
                try:
                    db.execute(
                        sa_text("""
                            INSERT INTO candidate_findings (
                                id, run_id, tenant_id,
                                title, category, severity,
                                asset_type, asset_identifier,
                                confidence, source_tool, created_by_agent_id,
                                status, created_at, updated_at
                            ) VALUES (
                                :id, :run_id, :tenant_id,
                                :title, :category, :severity,
                                'web', :asset_identifier,
                                :confidence, :source_tool, :agent_id,
                                'QUEUED', NOW(), NOW()
                            )
                        """),
                        {
                            "id": str(uuid4()),
                            "run_id": str(run.id),
                            "tenant_id": scope_policy.tenant_id or "default",
                            "title": f["title"],
                            "category": f["category"].lower(),
                            "severity": f["severity"],
                            "asset_identifier": f["affected_target"],
                            "confidence": 0.7 if f["severity"] in ("HIGH", "CRITICAL") else 0.5,
                            "source_tool": f["created_by"],
                            "agent_id": f"swarm_manager_{self._orchestrator_id}",
                        }
                    )
                    existing_candidate_titles.add(f["title"])
                    candidates_created += 1
                except Exception as e:
                    db.rollback()
                    logger.warning(f"Failed to create candidate finding: {e}")

        if candidates_created > 0:
            db.commit()

        existing_candidates = db.execute(
            sa_text("SELECT COUNT(*) FROM candidate_findings WHERE run_id = :run_id"),
            {"run_id": str(run.id)},
        ).scalar() or 0

        logger.info(
            f"Phase 09 Candidate Synthesis for run {run.id}: "
            f"{len(scan_tasks)} scan tasks, {candidates_created} new candidates, "
            f"{existing_candidates} total candidates"
        )

        self._phase_controller.emit_event(
            db, run.id, "TOOL_EXECUTED",
            phase=PentestPhase.CANDIDATE_SYNTHESIS.value,
            message=(
                f"Candidate synthesis: {len(scan_tasks)} scans analyzed, "
                f"{candidates_created} new candidates created, "
                f"{existing_candidates} total candidates"
            ),
        )

    def _run_exploitability_analysis(
        self, db: Session, run: Run, scope_policy: ScopePolicy,
    ) -> None:
        """Phase 10: Assess exploitability and promote/reject candidate findings.

        Uses raw SQL to avoid ORM enum mapper conflicts (findingcategory mismatch).

        - Tool-sourced MEDIUM+ severity → auto-classify (ready for validation)
        - Low confidence (<0.3) → reject as noise
        - Everything else → classify for validation
        """
        # Batch classify: tool-sourced with MEDIUM+ severity
        result = db.execute(
            sa_text("""
                UPDATE candidate_findings
                SET status = 'CLASSIFIED', updated_at = NOW()
                WHERE run_id = :run_id
                  AND status = 'QUEUED'
                  AND source_tool IS NOT NULL
                  AND CAST(severity AS TEXT) IN ('MEDIUM', 'HIGH', 'CRITICAL')
            """),
            {"run_id": str(run.id)},
        )
        classified = result.rowcount

        # Batch reject: low confidence
        result = db.execute(
            sa_text("""
                UPDATE candidate_findings
                SET status = 'REJECTED', updated_at = NOW()
                WHERE run_id = :run_id
                  AND status = 'QUEUED'
                  AND confidence IS NOT NULL
                  AND confidence < 0.3
            """),
            {"run_id": str(run.id)},
        )
        rejected = result.rowcount

        # Classify remaining QUEUED candidates
        result = db.execute(
            sa_text("""
                UPDATE candidate_findings
                SET status = 'CLASSIFIED', updated_at = NOW()
                WHERE run_id = :run_id
                  AND status = 'QUEUED'
            """),
            {"run_id": str(run.id)},
        )
        classified += result.rowcount

        if classified or rejected:
            db.commit()

        total_candidates = db.execute(
            sa_text("SELECT COUNT(*) FROM candidate_findings WHERE run_id = :run_id"),
            {"run_id": str(run.id)},
        ).scalar() or 0

        total_validated = db.execute(
            sa_text("SELECT COUNT(*) FROM validated_findings WHERE run_id = :run_id"),
            {"run_id": str(run.id)},
        ).scalar() or 0

        logger.info(
            f"Phase 10 Exploitability Analysis for run {run.id}: "
            f"{classified} classified, {rejected} rejected, "
            f"{total_candidates} total candidates, {total_validated} validated"
        )

        self._phase_controller.emit_event(
            db, run.id, "TOOL_EXECUTED",
            phase=PentestPhase.EXPLOITABILITY_ANALYSIS.value,
            message=(
                f"Exploitability analysis: {classified} classified for validation, "
                f"{rejected} rejected, {total_validated} previously validated"
            ),
        )

    def _process_api_phase(
        self, db: Session, run: Run, phase: PentestPhase,
    ) -> None:
        """Process an API service phase (14, 15)."""
        if phase == PentestPhase.RISK_SCORING:
            # Phase 14: advance to reporting, actual scoring happens at finalization
            self._phase_controller.advance_phase(
                db, run.id, PentestPhase.REPORTING,
                message="Risk scoring phase → advancing to reporting"
            )
        elif phase == PentestPhase.REPORTING:
            # Phase 15: finalize strictly through API completion service + real-run gate.
            self._finalize_run_via_completion_service(db, run)

    # =========================================================================
    # STOP CONDITIONS
    # =========================================================================

    # Minimum time a run must stay active before it can be stopped for "no pending work"
    MIN_ACTIVE_MINUTES = 5

    def _should_stop(
        self,
        db: Session,
        run: Run,
        scope_policy: ScopePolicy,
        coverage: CoverageMetrics,
    ) -> bool:
        """Check if run should stop based on various conditions."""
        # Time budget (0 = unlimited)
        if scope_policy.time_budget_minutes > 0 and run.started_at:
            elapsed_minutes = (datetime.now(timezone.utc) - run.started_at).total_seconds() / 60
            if elapsed_minutes >= scope_policy.time_budget_minutes:
                logger.info(f"Run {run.id} stopped: time budget exhausted")
                return True

        # Max tasks (0 = unlimited)
        if scope_policy.max_tasks > 0 and coverage.tasks_completed >= scope_policy.max_tasks:
            logger.info(f"Run {run.id} stopped: max tasks reached")
            return True

        # Diminishing returns
        if self._is_diminishing_returns(coverage):
            logger.info(f"Run {run.id} stopped: diminishing returns")
            return True

        # No more pending tasks and no active agents
        pending_tasks = (
            db.query(SwarmTaskEnhanced)
            .filter(
                SwarmTaskEnhanced.run_id == run.id,
                SwarmTaskEnhanced.status.in_(["QUEUED", "RUNNING"]),
            )
            .count()
        )

        pending_candidates = db.execute(
            sa_text("""
                SELECT COUNT(*) FROM candidate_findings
                WHERE run_id = :run_id AND status IN ('QUEUED', 'VALIDATING')
            """),
            {"run_id": str(run.id)},
        ).scalar() or 0

        # Phase-aware: don't stop for "no pending work" in intermediate phases
        # The phase controller will create new tasks when advancing to the next phase
        current_phase = self._phase_controller.get_current_phase(db, run.id)
        if current_phase and current_phase not in (PentestPhase.REPORTING, PentestPhase.RISK_SCORING):
            # In an intermediate phase — the "no pending work" check would
            # prematurely stop the run before later phases get to create tasks
            if pending_tasks == 0 and pending_candidates == 0:
                return False

        # Only check for "no pending work" if the run has SwarmManager tasks
        swarm_tasks = (
            db.query(SwarmTaskEnhanced)
            .filter(
                SwarmTaskEnhanced.run_id == run.id,
                or_(
                    SwarmTaskEnhanced.command_id.isnot(None),
                    SwarmTaskEnhanced.phase.isnot(None),
                ),
            )
            .count()
        )
        successful_tasks = (
            db.query(SwarmTaskEnhanced)
            .filter(
                SwarmTaskEnhanced.run_id == run.id,
                or_(
                    SwarmTaskEnhanced.command_id.isnot(None),
                    SwarmTaskEnhanced.phase.isnot(None),
                ),
                SwarmTaskEnhanced.status.in_(["SUCCESS", "SUCCEEDED"]),
            )
            .count()
        )
        if run.status == RunStatus.RUNNING and swarm_tasks > 0 and successful_tasks > 0 and pending_tasks == 0 and pending_candidates == 0:
            if run.started_at:
                elapsed = (datetime.now(timezone.utc) - run.started_at).total_seconds() / 60
                if elapsed < self.MIN_ACTIVE_MINUTES:
                    logger.info(
                        f"Run {run.id}: no pending tasks but only {elapsed:.1f}min elapsed "
                        f"(min {self.MIN_ACTIVE_MINUTES}min) — waiting"
                    )
                    return False
            logger.info(f"Run {run.id} stopped: no pending work (swarm tasks: {swarm_tasks}, successful: {successful_tasks})")
            return True
        elif run.status == RunStatus.RUNNING and swarm_tasks == 0:
            logger.info(f"Run {run.id} has 0 SwarmManager tasks — needs bootstrapping, not stopping")
            return False

        return False

    def _is_diminishing_returns(self, coverage: CoverageMetrics) -> bool:
        """Check if we're seeing diminishing returns."""
        if coverage.cycles_completed < 3:
            return False

        return (
            coverage.new_assets_last_cycle == 0 and
            coverage.new_endpoints_last_cycle == 0
        )

    # =========================================================================
    # TASK BOOTSTRAPPING
    # =========================================================================

    def _bootstrap_tasks(self, db: Session, run: Run) -> None:
        """Create comprehensive initial task set for a run.

        For each in-scope domain, creates the full attack pipeline:
        1. web.crawl — Spider/crawl to discover URLs and endpoints
        2. web.dast_scan — Nuclei vulnerability scanner against the target
        3. web.directory_brute — Gobuster directory/file brute-forcing
        4. web.param_discovery — Arjun parameter discovery
        5. api.endpoint_probe — HTTPx probing for live endpoints
        6. network.port_scan — Nmap port scan (if not internal CTF)
        7. dns.subdomain_enum — Subfinder subdomain enumeration (external only)
        8. BROWSE_OPERATOR — Browser agent for interactive exploration

        The reactive pipeline (_process_completed_tasks) will create
        additional follow-up tasks based on scan results.
        """
        scope_policy = (
            db.query(ScopePolicy)
            .filter(ScopePolicy.run_id == run.id)
            .first()
        )

        if not scope_policy:
            return

        tasks = []

        # Determine protocol from scope (prefer http for internal CTF apps)
        allowed_protocols = scope_policy.allowed_protocols or ["http", "https"]
        protocol = "http" if "http" in allowed_protocols else "https"

        # Check if this is an internal target (k8s service URL)
        is_internal = any(
            ".svc.cluster.local" in d for d in (scope_policy.allowlisted_domains or [])
        )

        # Identify hosts that have an explicit port variant — skip bare hostname
        raw_domains = scope_policy.allowlisted_domains or []
        hosts_with_port = {
            d.lstrip('*.').split(":")[0]
            for d in raw_domains
            if ":" in d.lstrip('*.').split("//")[-1]
        }

        for domain in raw_domains:
            clean_domain = domain.lstrip('*.')
            host_only = clean_domain.split(":")[0]
            # Skip bare hostname if a port-specific variant exists
            if ":" not in clean_domain and host_only in hosts_with_port:
                logger.debug("Bootstrap: skipping bare domain %s (port-specific variant exists)", clean_domain)
                continue
            base_url = f"{protocol}://{clean_domain}"

            # 1. Web crawl — discover URLs and endpoints
            tasks.append(
                SwarmTaskEnhanced(
                    id=uuid4(), run_id=run.id,
                    tenant_id=scope_policy.tenant_id,
                    task_type="SCAN_WEB", status="QUEUED",
                    asset_type=AssetType.WEB,
                    asset_identifier=base_url,
                    command_id="web.crawl",
                    input_params={"base_url": base_url, "depth": 3},
                    priority=10, approval_tier=ApprovalTier.A,
                    dedupe_key=f"web.crawl:{domain}",
                )
            )

            # 2. DAST vulnerability scan — nuclei templates
            tasks.append(
                SwarmTaskEnhanced(
                    id=uuid4(), run_id=run.id,
                    tenant_id=scope_policy.tenant_id,
                    task_type="SCAN_WEB", status="QUEUED",
                    asset_type=AssetType.WEB,
                    asset_identifier=base_url,
                    command_id="web.dast_scan",
                    input_params={
                        "base_url": base_url,
                        "severity": "info,low,medium,high,critical",
                    },
                    priority=9, approval_tier=ApprovalTier.A,
                    dedupe_key=f"web.dast_scan:{domain}",
                )
            )

            # 3. Directory brute-forcing — gobuster
            tasks.append(
                SwarmTaskEnhanced(
                    id=uuid4(), run_id=run.id,
                    tenant_id=scope_policy.tenant_id,
                    task_type="SCAN_WEB", status="QUEUED",
                    asset_type=AssetType.WEB,
                    asset_identifier=base_url,
                    command_id="web.directory_brute",
                    input_params={
                        "target": base_url,
                        "wordlist": "/usr/share/wordlists/dirb/common.txt",
                        "extensions": "php,html,js,json,xml,txt,asp,aspx,jsp",
                    },
                    priority=8, approval_tier=ApprovalTier.A,
                    dedupe_key=f"web.directory_brute:{domain}",
                )
            )

            # 4. HTTP probing — httpx for tech detection & live check
            tasks.append(
                SwarmTaskEnhanced(
                    id=uuid4(), run_id=run.id,
                    tenant_id=scope_policy.tenant_id,
                    task_type="SCAN_WEB", status="QUEUED",
                    asset_type=AssetType.WEB,
                    asset_identifier=base_url,
                    command_id="api.endpoint_probe",
                    input_params={
                        "base_url": base_url,
                        "methods": ["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"],
                        "headers": {"Content-Type": "application/json"},
                    },
                    priority=8, approval_tier=ApprovalTier.A,
                    dedupe_key=f"api.endpoint_probe:{domain}",
                )
            )

            # 5. Parameter discovery — arjun
            tasks.append(
                SwarmTaskEnhanced(
                    id=uuid4(), run_id=run.id,
                    tenant_id=scope_policy.tenant_id,
                    task_type="SCAN_WEB", status="QUEUED",
                    asset_type=AssetType.WEB,
                    asset_identifier=base_url,
                    command_id="web.param_discovery",
                    input_params={"target": base_url},
                    priority=7, approval_tier=ApprovalTier.A,
                    dedupe_key=f"web.param_discovery:{domain}",
                )
            )

            # 6. Port scan — nmap (skip for internal CTF to save time)
            if not is_internal:
                # Extract hostname without port for nmap
                host_only = clean_domain.split(":")[0]
                tasks.append(
                    SwarmTaskEnhanced(
                        id=uuid4(), run_id=run.id,
                        tenant_id=scope_policy.tenant_id,
                        task_type="SCAN_WEB", status="QUEUED",
                        asset_type=AssetType.INFRASTRUCTURE,
                        asset_identifier=host_only,
                        command_id="network.port_scan",
                        input_params={"target": host_only, "ports": "top-1000"},
                        priority=6, approval_tier=ApprovalTier.A,
                        dedupe_key=f"network.port_scan:{domain}",
                    )
                )

                # 7. Subdomain enumeration — subfinder (external only)
                tasks.append(
                    SwarmTaskEnhanced(
                        id=uuid4(), run_id=run.id,
                        tenant_id=scope_policy.tenant_id,
                        task_type="SCAN_WEB", status="QUEUED",
                        asset_type=AssetType.WEB,
                        asset_identifier=host_only,
                        command_id="dns.subdomain_enum",
                        input_params={"target": host_only},
                        priority=6, approval_tier=ApprovalTier.A,
                        dedupe_key=f"dns.subdomain_enum:{domain}",
                    )
                )

            # 8. Browser operator — interactive exploration with LLM
            tasks.append(
                SwarmTaskEnhanced(
                    id=uuid4(), run_id=run.id,
                    tenant_id=scope_policy.tenant_id,
                    task_type="BROWSE_OPERATOR", status="QUEUED",
                    asset_type=AssetType.WEB,
                    asset_identifier=base_url,
                    command_id=None,  # Browser tasks don't use CLI runners
                    input_params={
                        "start_url": base_url,
                        "goal": (
                            "Explore the application thoroughly. Find login pages, forms, "
                            "API endpoints, admin panels, file upload features, and any "
                            "interactive functionality. Test for authentication bypass, "
                            "XSS, SQL injection, IDOR, and other OWASP Top 10 vulnerabilities."
                        ),
                        "max_iterations": 100,
                        "scope": {
                            "allowed_domains": list(scope_policy.allowlisted_domains or []),
                        },
                    },
                    priority=7, approval_tier=ApprovalTier.A,
                    dedupe_key=f"browse:{domain}",
                )
            )

        # Cloud inventory tasks for each account
        for account_id in scope_policy.allowed_cloud_accounts:
            tasks.append(
                SwarmTaskEnhanced(
                    id=uuid4(), run_id=run.id,
                    tenant_id=scope_policy.tenant_id,
                    task_type="SCAN_CLOUD", status="QUEUED",
                    asset_type=AssetType.CLOUD,
                    asset_identifier=f"aws:{account_id}",
                    command_id="aws.inventory",
                    input_params={
                        "account_id": account_id,
                        "regions": scope_policy.allowed_regions or ["us-east-1"],
                        "services": scope_policy.allowed_services or ["ec2", "s3", "iam"],
                    },
                    priority=10, approval_tier=ApprovalTier.A,
                    dedupe_key=f"aws.inventory:{account_id}",
                )
            )

        # Add tasks to database (deduplicate)
        added = 0
        for task in tasks:
            existing = (
                db.query(SwarmTaskEnhanced)
                .filter(
                    SwarmTaskEnhanced.run_id == run.id,
                    SwarmTaskEnhanced.dedupe_key == task.dedupe_key,
                )
                .first()
            )
            if not existing:
                db.add(task)
                added += 1

        db.commit()

        logger.info(
            f"Bootstrapped {added}/{len(tasks)} tasks for run {run.id} "
            f"({len(scope_policy.allowlisted_domains)} domains, "
            f"{len(scope_policy.allowed_cloud_accounts)} cloud accounts)"
        )

    # =========================================================================
    # STUCK TASK RECOVERY
    # =========================================================================

    # Threshold for marking a RUNNING task as stuck (seconds)
    STUCK_TASK_THRESHOLD_SEC = 1800       # 30 minutes for single-tool tasks
    STUCK_HEAVY_THRESHOLD_SEC = 5400      # 90 minutes for heavy tools (gobuster, kiterunner, nuclei)
    STUCK_CHAIN_THRESHOLD_SEC = 7200      # 2 hours for OPERATOR_CHAIN (multi-tool)

    # Heavy tool command_ids that need longer thresholds
    HEAVY_TOOL_COMMANDS = ["web.directory_brute", "api.route_brute", "web.dast_scan"]

    def _recover_orphaned_tasks(self, db: Session, run: Run) -> int:
        """Recover tasks assigned to agent pods that no longer exist.

        When an agent pod exits or crashes without calling complete_v2_task(),
        the task stays RUNNING forever. This method checks K8s to see if the
        assigned agent's job still has active pods. If not, the task is
        immediately marked TIMEOUT (no need to wait for the full stuck threshold).

        Only checks tasks that have been RUNNING for at least 60 seconds
        (to avoid false positives during pod scheduling).

        Returns the number of recovered tasks.
        """
        running_tasks = db.execute(
            sa_text("""
                SELECT id, assigned_agent_id, task_type, phase, command_id
                FROM swarm_tasks_v2
                WHERE run_id = :rid
                  AND status = 'RUNNING'
                  AND assigned_agent_id IS NOT NULL
                  AND claimed_at < NOW() - INTERVAL '60 seconds'
            """),
            {"rid": str(run.id)},
        ).fetchall()

        if not running_tasks:
            return 0

        # Group by agent_id, check pod liveness once per agent
        agent_ids = set(row[1] for row in running_tasks)
        dead_agents = set()
        for agent_id in agent_ids:
            job_name = self._agent_id_to_job_name(agent_id, str(run.id))
            if not self._is_job_active(job_name):
                dead_agents.add(agent_id)

        if not dead_agents:
            return 0

        # Mark all tasks from dead agents as TIMEOUT
        result = db.execute(
            sa_text("""
                UPDATE swarm_tasks_v2
                SET status = 'TIMEOUT',
                    completed_at = NOW(),
                    error_message = 'Orphaned: agent pod no longer exists'
                WHERE run_id = :rid
                  AND status = 'RUNNING'
                  AND assigned_agent_id = ANY(:dead_ids)
                RETURNING id, task_type, phase, assigned_agent_id, command_id
            """),
            {"rid": str(run.id), "dead_ids": list(dead_agents)},
        )
        recovered = result.fetchall()
        if recovered:
            for row in recovered:
                logger.warning(
                    "Recovered orphaned task %s: type=%s phase=%s agent=%s cmd=%s (pod gone)",
                    row[0], row[1], row[2], row[3], row[4],
                )
            db.commit()
        return len(recovered)

    def _agent_id_to_job_name(self, agent_id: str, run_id: str) -> str:
        """Derive K8s job name from agent_id.

        Agent IDs follow patterns:
        - unified-{run_id[:8]}     -> vext-agent-{run_id[:8]}
        - unified-{run_id[:8]}-NN  -> vext-agent-{run_id[:8]}-NN
        - operator-{run_id[:8]}    -> vext-op-agent-{run_id[:8]}
        - operator-{run_id[:8]}-NN -> vext-op-agent-{run_id[:8]}-NN
        """
        if agent_id.startswith("operator-"):
            suffix = agent_id[len("operator-"):]
            return f"vext-op-agent-{suffix}"
        elif agent_id.startswith("unified-"):
            suffix = agent_id[len("unified-"):]
            return f"vext-agent-{suffix}"
        else:
            # Fallback: try as-is with vext-agent prefix
            return f"vext-agent-{run_id[:8]}"

    def _is_job_active(self, job_name: str) -> bool:
        """Check if a K8s Job still has active pods."""
        try:
            from kubernetes import client
            from kubernetes.client.rest import ApiException
            from apps.agentic_orchestrator.k8s_jobs import _load_k8s_config

            _load_k8s_config()
            batch_api = client.BatchV1Api()
            job = batch_api.read_namespaced_job(job_name, self.runs_namespace)
            return (job.status.active or 0) > 0
        except Exception:
            # Job not found or API error — treat as dead
            return False

    def _recover_stuck_tasks(self, db: Session, run: Run) -> int:
        """Detect and recover tasks stuck in RUNNING state.

        When an agent pod exits or crashes without calling complete_v2_task(),
        the task stays RUNNING forever, blocking phase advancement. This method
        detects tasks that have been RUNNING longer than the threshold
        and transitions them to TIMEOUT so phases can advance.

        Uses three thresholds:
        - OPERATOR_CHAIN tasks: 2 hours (chains run multiple tools sequentially)
        - Heavy tools (gobuster, kiterunner, nuclei): 90 minutes
        - All other tasks: 30 minutes

        Returns the number of recovered tasks.
        """
        result = db.execute(
            sa_text("""
                UPDATE swarm_tasks_v2
                SET status = 'TIMEOUT',
                    completed_at = NOW(),
                    error_message = 'Recovered: task stuck in RUNNING state (agent pod likely exited)'
                WHERE run_id = :rid
                  AND status = 'RUNNING'
                  AND claimed_at IS NOT NULL
                  AND (
                    (task_type = 'OPERATOR_CHAIN' AND claimed_at < NOW() - INTERVAL '1 second' * :chain_threshold)
                    OR
                    (task_type != 'OPERATOR_CHAIN' AND command_id = ANY(:heavy_cmds)
                     AND claimed_at < NOW() - INTERVAL '1 second' * :heavy_threshold)
                    OR
                    (task_type != 'OPERATOR_CHAIN' AND (command_id IS NULL OR NOT (command_id = ANY(:heavy_cmds)))
                     AND claimed_at < NOW() - INTERVAL '1 second' * :threshold)
                  )
                RETURNING id, task_type, phase, assigned_agent_id, command_id
            """),
            {
                "rid": str(run.id),
                "threshold": self.STUCK_TASK_THRESHOLD_SEC,
                "heavy_threshold": self.STUCK_HEAVY_THRESHOLD_SEC,
                "chain_threshold": self.STUCK_CHAIN_THRESHOLD_SEC,
                "heavy_cmds": self.HEAVY_TOOL_COMMANDS,
            },
        )
        recovered = result.fetchall()
        if recovered:
            for row in recovered:
                logger.warning(
                    "Recovered stuck task %s: type=%s phase=%s agent=%s cmd=%s",
                    row[0], row[1], row[2], row[3], row[4],
                )
            db.commit()
        return len(recovered)

    # =========================================================================
    # REACTIVE TASK PIPELINE
    # =========================================================================

    def _process_completed_tasks(
        self,
        db: Session,
        run: Run,
        scope_policy: ScopePolicy,
    ) -> None:
        """
        Process completed tasks and create follow-up tasks.

        This is the REACTIVE PIPELINE that makes the swarm intelligent:
        - web.crawl completes → create DAST scans for discovered URLs
        - DAST scan finds potential vuln → create browser operator task
        - Browser explores → create validation tasks for findings

        This is what enables 70+ agents to swarm a target.
        """
        # Find tasks that completed (or timed out with partial results) and haven't been processed.
        # Include TIMEOUT because nuclei streaming capture preserves findings before timeout.
        completed_tasks = (
            db.query(SwarmTaskEnhanced)
            .filter(
                SwarmTaskEnhanced.run_id == run.id,
                SwarmTaskEnhanced.status.in_(["SUCCESS", "SUCCEEDED", "TIMEOUT"]),
            )
            .all()
        )

        tasks_created = 0

        for task in completed_tasks:
            # Check if we already processed this task for follow-ups
            output = task.output_artifacts or {}
            if isinstance(output, str):
                try:
                    output = json.loads(output)
                except (json.JSONDecodeError, TypeError):
                    output = {}

            # Skip if already processed
            if output.get("_follow_ups_created"):
                continue

            # ---- OPERATOR_CHAIN tasks: process each step's output ----
            if task.task_type == "OPERATOR_CHAIN":
                steps = output.get("steps", [])
                for step in steps:
                    step_cmd = step.get("cmd", "")
                    step_output = {
                        "stdout": step.get("stdout", ""),
                        "stderr": step.get("stderr", ""),
                        "exit_code": step.get("exit_code", -1),
                    }
                    # Create follow-ups from chain step outputs
                    if step_cmd == "web.crawl" and step.get("success"):
                        tasks_created += self._create_crawl_followups(
                            db, run, task, scope_policy, step_output
                        )
                    elif step_cmd in ("web.dast_scan", "web.nikto_scan", "vuln.xss", "vuln.crlf", "vuln.sqli", "vuln.cmdi"):
                        if step.get("success") and step_cmd == "web.dast_scan":
                            tasks_created += self._create_dast_followups(
                                db, run, task, scope_policy, step_output
                            )
                        try:
                            self._persist_scan_findings(
                                db, run, task, scope_policy, step_output,
                                command_id_override=step_cmd,
                            )
                        except Exception as e:
                            logger.warning("Failed to persist chain step findings: %s", e)
                    elif step_cmd == "api.endpoint_probe" and step.get("success"):
                        tasks_created += self._create_probe_followups(
                            db, run, task, scope_policy, step_output
                        )
            else:
                # ---- Per-tool tasks: existing reactive pipeline ----
                # Process based on command type — create follow-up tasks
                if task.command_id == "web.crawl":
                    tasks_created += self._create_crawl_followups(
                        db, run, task, scope_policy, output
                    )
                elif task.command_id == "web.dast_scan":
                    tasks_created += self._create_dast_followups(
                        db, run, task, scope_policy, output
                    )
                elif task.command_id == "api.endpoint_probe":
                    tasks_created += self._create_probe_followups(
                        db, run, task, scope_policy, output
                    )

                # Parse scan output into findings (nuclei, nikto, dalfox, crlfuzz)
                if task.command_id in ("web.dast_scan", "web.nikto_scan", "vuln.xss", "vuln.crlf", "vuln.sqli", "vuln.cmdi"):
                    try:
                        self._persist_scan_findings(db, run, task, scope_policy, output)
                    except Exception as e:
                        logger.warning(f"Failed to persist scan findings for task {task.id}: {e}")

                # ---- BROWSE_OPERATOR: persist browser-discovered findings + chain ----
                if task.task_type == "BROWSE_OPERATOR":
                    try:
                        self._persist_browser_findings(db, run, task, scope_policy, output)
                    except Exception as e:
                        logger.warning(f"Failed to persist browser findings for task {task.id}: {e}")
                    try:
                        chain_count = self._create_browser_followups(db, run, task, scope_policy, output)
                        if chain_count:
                            tasks_created += chain_count
                    except Exception as e:
                        logger.warning(f"Failed to create browser follow-ups for task {task.id}: {e}")

            # Mark task as processed for follow-ups
            # IMPORTANT: Create a NEW dict to trigger SQLAlchemy JSONB dirty detection
            if isinstance(output, dict):
                task.output_artifacts = {**output, "_follow_ups_created": True}
            else:
                task.output_artifacts = {"_follow_ups_created": True, "raw": output}

        # Always commit to persist _follow_ups_created markers (even if no new tasks)
        db.commit()
        if tasks_created > 0:
            logger.info(f"Created {tasks_created} follow-up tasks for run {run.id}")

    def _create_crawl_followups(
        self,
        db: Session,
        run: Run,
        task: SwarmTaskEnhanced,
        scope_policy: ScopePolicy,
        output: Dict[str, Any],
    ) -> int:
        """Create follow-up tasks from web.crawl results."""
        tasks_created = 0
        stdout = output.get("stdout", "")

        # Extract discovered URLs from crawl output
        # Katana outputs JSONL (each line is a JSON object with request.endpoint)
        # Also handles plain URL lines as fallback
        urls = []
        for line in stdout.split("\n"):
            line = line.strip()
            if not line:
                continue
            # Try JSONL format first (katana default)
            if line.startswith("{"):
                try:
                    obj = json.loads(line)
                    endpoint = obj.get("request", {}).get("endpoint", "")
                    if endpoint and endpoint.startswith("http"):
                        urls.append(endpoint)
                    continue
                except (json.JSONDecodeError, TypeError):
                    pass
            # Fall back to plain URL
            if line.startswith("http://") or line.startswith("https://"):
                urls.append(line)

        # Deduplicate and limit
        unique_urls = list(set(urls))[:50]  # Top 50 unique URLs

        if not unique_urls:
            # No URLs found - create targeted browser task to find forms and test them
            base_url = task.input_params.get("base_url", task.asset_identifier)
            if base_url:
                self._create_task_if_new(
                    db, run, scope_policy,
                    task_type="BROWSE_OPERATOR",
                    asset_identifier=base_url,
                    command_id=None,
                    input_params={
                        "start_url": base_url,
                        "goal": f"Find and test forms, login pages, and search fields on {base_url}. "
                                f"Try SQL injection and XSS payloads on every input you find.",
                        "playbook": "reflected_xss",
                        "max_iterations": 30,
                        "scope": {"allowed_domains": list(scope_policy.allowlisted_domains or [])},
                    },
                    priority=8,
                    dedupe_key=f"browser:{base_url}:reflected_xss",
                )
                tasks_created += 1
            return tasks_created

        # Create DAST scan tasks for discovered URLs
        for url in unique_urls[:20]:  # Limit DAST scans
            created = self._create_task_if_new(
                db, run, scope_policy,
                task_type="SCAN_WEB",
                asset_identifier=url,
                command_id="web.dast_scan",
                input_params={
                    "base_url": url,
                    "severity": "medium,high,critical",
                },
                priority=7,
                dedupe_key=f"dast:{url}",
            )
            if created:
                tasks_created += 1

        # Create XSS scan tasks for URLs with query parameters
        param_urls = [u for u in unique_urls if "?" in u]
        for url in param_urls[:15]:  # Limit XSS scans
            created = self._create_task_if_new(
                db, run, scope_policy,
                task_type="SCAN_WEB",
                asset_identifier=url,
                command_id="vuln.xss",
                input_params={"target": url},
                priority=8,
                dedupe_key=f"xss:{url}",
            )
            if created:
                tasks_created += 1

        # Create CRLF injection scan tasks for URLs with query parameters
        for url in param_urls[:15]:  # Limit CRLF scans
            created = self._create_task_if_new(
                db, run, scope_policy,
                task_type="SCAN_WEB",
                asset_identifier=url,
                command_id="vuln.crlf",
                input_params={"target": url},
                priority=7,
                dedupe_key=f"crlf:{url}",
            )
            if created:
                tasks_created += 1

        # Create SQLi scan tasks for URLs with query parameters
        for url in param_urls[:10]:
            created = self._create_task_if_new(
                db, run, scope_policy,
                task_type="SCAN_WEB",
                asset_identifier=url,
                command_id="vuln.sqli",
                input_params={"target": url, "arguments": {"url": url, "level": 3, "risk": 2}},
                priority=9,  # SQLi is CRITICAL — high priority
                dedupe_key=f"sqli:{url}",
            )
            if created:
                tasks_created += 1

        # Create command injection scan tasks for URLs with query parameters
        for url in param_urls[:5]:
            created = self._create_task_if_new(
                db, run, scope_policy,
                task_type="SCAN_WEB",
                asset_identifier=url,
                command_id="vuln.cmdi",
                input_params={"target": url},
                priority=8,
                dedupe_key=f"cmdi:{url}",
            )
            if created:
                tasks_created += 1

        # Create API endpoint probe tasks for API-like URLs
        api_patterns = ["/api/", "/v1/", "/v2/", "/graphql", "/rest/", ".json"]
        api_urls = [u for u in unique_urls if any(p in u.lower() for p in api_patterns)]

        for url in api_urls[:10]:  # Limit API probes
            created = self._create_task_if_new(
                db, run, scope_policy,
                task_type="SCAN_API",
                asset_identifier=url,
                command_id="api.endpoint_probe",
                input_params={
                    "url": url,
                    "methods": ["GET", "POST", "PUT", "DELETE"],
                    "headers": {"Content-Type": "application/json"},
                },
                priority=6,
                dedupe_key=f"api.probe:{url}",
            )
            if created:
                tasks_created += 1

        # Create targeted browser tasks based on crawled URL intelligence
        base_url = task.input_params.get("base_url", task.asset_identifier)
        browser_goals = self._build_browser_goals_from_crawl(unique_urls, base_url or "")
        allowed_domains = list(scope_policy.allowlisted_domains or [])
        for bg in browser_goals[:6]:  # Max 6 browser tasks per crawl
            created = self._create_task_if_new(
                db, run, scope_policy,
                task_type="BROWSE_OPERATOR",
                asset_identifier=bg["start_url"],
                command_id=None,
                input_params={
                    "start_url": bg["start_url"],
                    "goal": bg["goal"],
                    "playbook": bg.get("playbook"),
                    "max_iterations": bg.get("max_iterations", 25),
                    "scope": {"allowed_domains": allowed_domains},
                },
                priority=8,
                dedupe_key=f"browser:{bg['start_url']}:{bg.get('playbook', 'explore')}",
            )
            if created:
                tasks_created += 1

        return tasks_created

    def _create_dast_followups(
        self,
        db: Session,
        run: Run,
        task: SwarmTaskEnhanced,
        scope_policy: ScopePolicy,
        output: Dict[str, Any],
    ) -> int:
        """Create follow-up tasks from DAST scan results."""
        tasks_created = 0
        stdout = output.get("stdout", "")
        target = task.input_params.get("target", task.input_params.get("base_url", task.asset_identifier))
        allowed_domains = list(scope_policy.allowlisted_domains or [])

        # Parse nuclei JSONL output for specific findings
        findings_data = []
        for line in stdout.split("\n"):
            line = line.strip()
            if line.startswith("{"):
                try:
                    f = json.loads(line)
                    if f.get("info", {}).get("severity") in ("high", "critical"):
                        findings_data.append(f)
                except (json.JSONDecodeError, TypeError):
                    pass

        # Create targeted browser validation tasks for HIGH/CRITICAL findings
        for f in findings_data[:5]:
            vuln_name = f.get("info", {}).get("name", f.get("template-id", "vulnerability"))
            severity = f.get("info", {}).get("severity", "unknown")
            matched_at = f.get("matched-at", target)
            playbook = self._select_playbook_for_vuln(vuln_name)

            created = self._create_task_if_new(
                db, run, scope_policy,
                task_type="BROWSE_OPERATOR",
                asset_identifier=matched_at,
                command_id=None,
                input_params={
                    "start_url": matched_at,
                    "goal": f"Reproduce and verify {severity.upper()} vulnerability: {vuln_name} at {matched_at}. "
                            f"Navigate to the URL, interact with the page, and confirm the vulnerability is exploitable.",
                    "playbook": playbook,
                    "max_iterations": 25,
                    "scope": {"allowed_domains": allowed_domains},
                },
                priority=9,
                dedupe_key=f"browser:validate:{matched_at}:{vuln_name[:30]}",
            )
            if created:
                tasks_created += 1

        # Fallback: generic validation if we have indicators but couldn't parse specific findings
        if not findings_data:
            vuln_indicators = ["vulnerability", "critical", "high", "sqli", "xss", "rce", "lfi", "ssrf", "idor"]
            has_findings = any(indicator in stdout.lower() for indicator in vuln_indicators)
            if has_findings and target:
                created = self._create_task_if_new(
                    db, run, scope_policy,
                    task_type="BROWSE_OPERATOR",
                    asset_identifier=target,
                    command_id=None,
                    input_params={
                        "start_url": target,
                        "goal": f"Validate and reproduce the vulnerabilities found by DAST scan at {target}. "
                                f"Test for SQL injection, XSS, and other injection attacks.",
                        "playbook": "sqli_form",
                        "max_iterations": 25,
                        "scope": {"allowed_domains": allowed_domains},
                    },
                    priority=9,
                    dedupe_key=f"browser:validate:{target}",
                )
                if created:
                    tasks_created += 1

        return tasks_created

    def _build_browser_goals_from_crawl(self, urls: List[str], base_url: str) -> List[Dict[str, Any]]:
        """Build targeted browser goals from crawled URL intelligence."""
        goals: List[Dict[str, Any]] = []

        # Find login/auth pages
        auth_urls = [u for u in urls if any(k in u.lower() for k in
            ("login", "signin", "auth", "register", "signup", "forgot", "reset"))]
        if auth_urls:
            goals.append({
                "start_url": auth_urls[0],
                "goal": f"Test authentication security on {auth_urls[0]}. "
                        f"Try default credentials (admin/admin, admin/password), "
                        f"SQL injection in login form, and check for auth bypass.",
                "playbook": "auth_bypass",
                "max_iterations": 30,
            })

        # Find pages with query parameters (injection targets)
        param_urls = [u for u in urls if re.search(r'\?[^/]*=', u)]
        for url in param_urls[:5]:
            playbook = "sqli_form" if any(k in url.lower() for k in ("id=", "user", "item", "product", "order")) else "reflected_xss"
            goals.append({
                "start_url": url,
                "goal": f"Test {url} for injection vulnerabilities. "
                        f"The URL has query parameters — test each for SQL injection and XSS.",
                "playbook": playbook,
                "max_iterations": 25,
            })

        # Find search/form pages
        search_urls = [u for u in urls if any(k in u.lower() for k in
            ("search", "query", "find", "lookup", "filter"))]
        for url in search_urls[:3]:
            goals.append({
                "start_url": url,
                "goal": f"Test the search functionality at {url} for reflected XSS and injection.",
                "playbook": "reflected_xss",
                "max_iterations": 20,
            })

        # Find file/download pages (path traversal)
        file_urls = [u for u in urls if any(k in u.lower() for k in
            ("file", "download", "include", "page=", "path=", "doc=", "template"))]
        for url in file_urls[:3]:
            goals.append({
                "start_url": url,
                "goal": f"Test {url} for path traversal and local file inclusion.",
                "playbook": "path_traversal",
                "max_iterations": 20,
            })

        # Find API/GraphQL endpoints (SSRF/GraphQL targets)
        api_urls = [u for u in urls if any(k in u.lower() for k in
            ("api/", "graphql", "/v1/", "/v2/", "webhook", "callback", "rest/", "json"))]
        for url in api_urls[:3]:
            playbook = "graphql_attacks" if "graphql" in url.lower() else "ssrf_basic"
            goals.append({
                "start_url": url,
                "goal": f"Test API endpoint {url} for SSRF, injection, and access control issues.",
                "playbook": playbook,
                "max_iterations": 25,
            })

        # Find profile/comment/message pages (stored XSS targets)
        store_urls = [u for u in urls if any(k in u.lower() for k in
            ("profile", "comment", "message", "feedback", "review", "post", "forum",
             "guestbook", "contact", "ticket", "note"))]
        for url in store_urls[:3]:
            goals.append({
                "start_url": url,
                "goal": f"Test stored content at {url} for persistent XSS — submit payload, navigate away, return to verify.",
                "playbook": "stored_xss",
                "max_iterations": 25,
            })

        # Find OAuth/SSO pages
        oauth_urls = [u for u in urls if any(k in u.lower() for k in
            ("oauth", "authorize", "callback", "sso", "saml", "openid"))]
        for url in oauth_urls[:2]:
            goals.append({
                "start_url": url,
                "goal": f"Test OAuth/SSO flow at {url} for redirect_uri manipulation and token leakage.",
                "playbook": "oauth_attacks",
                "max_iterations": 20,
            })

        # Find upload pages (file upload targets)
        upload_urls = [u for u in urls if any(k in u.lower() for k in
            ("upload", "attach", "import", "avatar", "image", "photo"))]
        for url in upload_urls[:2]:
            goals.append({
                "start_url": url,
                "goal": f"Test file upload at {url} for extension bypass, content-type manipulation, and path traversal in filename.",
                "playbook": "file_upload_advanced",
                "max_iterations": 20,
            })

        # Fallback: general attack if no specific targets found
        # v27: Use None playbook to trigger META_METHODOLOGY (general pentester reasoning)
        if not goals and base_url:
            goals.append({
                "start_url": base_url,
                "goal": f"Find forms and inputs on {base_url}, test for XSS and SQL injection with actual payloads.",
                "playbook": None,
                "max_iterations": 30,
            })

        return goals

    def _create_browser_followups(
        self,
        db: Session,
        run: Run,
        task: SwarmTaskEnhanced,
        scope_policy: ScopePolicy,
        output: Dict[str, Any],
    ) -> int:
        """Create follow-up browser tasks based on browser agent discoveries."""
        created = 0
        findings = output.get("findings", [])
        final_url = output.get("final_url", "")
        allowed_domains = list(scope_policy.allowlisted_domains or [])

        for finding in findings:
            ftype = (finding.get("type") or finding.get("title", "")).lower()
            url = finding.get("url") or finding.get("endpoint") or final_url

            if not url:
                continue

            # Login page found -> spawn auth_bypass attack
            if any(k in ftype for k in ("login", "auth", "sign", "credential")):
                c = self._create_task_if_new(
                    db, run, scope_policy,
                    task_type="BROWSE_OPERATOR",
                    asset_identifier=url,
                    command_id=None,
                    input_params={
                        "start_url": url,
                        "goal": f"Attack the login form at {url}. Try SQL injection, default credentials, and auth bypass.",
                        "playbook": "auth_bypass",
                        "max_iterations": 30,
                        "scope": {"allowed_domains": allowed_domains},
                    },
                    priority=9,
                    dedupe_key=f"browser:auth_attack:{url}",
                )
                if c:
                    created += 1

            # Form/input/search found -> spawn injection attack
            if any(k in ftype for k in ("form", "input", "parameter", "search", "injection")):
                c = self._create_task_if_new(
                    db, run, scope_policy,
                    task_type="BROWSE_OPERATOR",
                    asset_identifier=url,
                    command_id=None,
                    input_params={
                        "start_url": url,
                        "goal": f"Test the form at {url} for SQL injection and XSS. Use actual attack payloads.",
                        "playbook": "sqli_form",
                        "max_iterations": 25,
                        "scope": {"allowed_domains": allowed_domains},
                    },
                    priority=8,
                    dedupe_key=f"browser:injection_attack:{url}",
                )
                if c:
                    created += 1

        if created:
            logger.info(f"Created {created} browser follow-up tasks from browser findings for run {run.id}")
        return created

    def _select_playbook_for_vuln(self, vuln_name: str) -> Optional[str]:
        """Select attack playbook based on vulnerability name from nuclei/scanner output.

        Priority-ordered: most specific patterns first to avoid false matches.
        E.g. 'nosql injection' must match nosql, not generic sqli.
        """
        name = vuln_name.lower()

        # --- Specific injection types (before generic "sql" / "injection") ---
        if any(k in name for k in ("nosql", "mongodb", "mongo ")):
            return "nosql_injection"
        if any(k in name for k in ("command injection", "cmdi", "os command", "rce", "remote code")):
            return "command_injection"
        if any(k in name for k in ("crlf", "header injection", "response splitting")):
            return "crlf_injection"
        if any(k in name for k in ("ldap",)):
            return "ldap_injection"
        if any(k in name for k in ("xpath",)):
            return "xpath_injection"
        if any(k in name for k in ("ssti", "server-side template", "template injection")):
            return "ssti_deep"
        if any(k in name for k in ("sql injection", "sqli", "sql-injection", "blind sql")):
            return "sqli_form"

        # --- XSS variants (specific before generic) ---
        if any(k in name for k in ("stored xss", "persistent xss", "stored cross-site")):
            return "stored_xss"
        if any(k in name for k in ("dom xss", "dom-based xss", "dom cross-site")):
            return "xss_dom"
        if any(k in name for k in ("xss", "cross-site scripting", "reflected")):
            return "reflected_xss"

        # --- XML / XXE ---
        if any(k in name for k in ("xxe", "xml external entity")):
            return "xxe"
        if any(k in name for k in ("xml injection", "soap injection", "saml")):
            return "xml_injection"

        # --- Auth / Session ---
        if any(k in name for k in ("jwt", "json web token")):
            return "jwt_deep"
        if any(k in name for k in ("oauth", "redirect_uri", "authorization code")):
            return "oauth_attacks"
        if any(k in name for k in ("mfa", "2fa", "multi-factor", "otp bypass")):
            return "mfa_bypass"
        if any(k in name for k in ("session fixation",)):
            return "session_fixation"
        if any(k in name for k in ("password reset", "forgot password")):
            return "insecure_password_reset"

        # --- Server-side ---
        if any(k in name for k in ("ssrf", "server-side request")):
            return "ssrf_basic"
        if any(k in name for k in ("deserializ", "viewstate", "pickle")):
            return "deserialization"
        if any(k in name for k in ("prototype pollution", "__proto__")):
            return "prototype_pollution"
        if any(k in name for k in ("smuggl", "http desync", "cl.te", "te.cl")):
            return "http_smuggling"
        if any(k in name for k in ("cache poison", "web cache")):
            return "cache_poisoning"

        # --- Client-side / headers ---
        if any(k in name for k in ("cors", "cross-origin")):
            return "cors_advanced"
        if any(k in name for k in ("csrf", "cross-site request forgery")):
            return "csrf_deep"
        if any(k in name for k in ("clickjack", "x-frame-options", "frame-ancestors")):
            return "clickjacking"
        if any(k in name for k in ("parameter pollution", "hpp")):
            return "hpp"

        # --- API / Protocol ---
        if any(k in name for k in ("graphql", "introspection")):
            return "graphql_attacks"
        if any(k in name for k in ("websocket", "ws://", "wss://")):
            return "websocket_attacks"
        if any(k in name for k in ("race condition", "toctou", "double spend")):
            return "race_condition"
        if any(k in name for k in ("rate limit", "brute force", "account lockout")):
            return "rate_limit_bypass"

        # --- Access control / file ---
        if any(k in name for k in ("traversal", "lfi", "path ", "inclusion", "directory")):
            return "path_traversal"
        if any(k in name for k in ("file upload", "unrestricted upload")):
            return "file_upload_advanced"
        if any(k in name for k in ("mass assignment", "parameter tamper")):
            return "mass_assignment"
        if any(k in name for k in ("host header",)):
            return "host_header"
        if any(k in name for k in ("subdomain takeover", "dangling")):
            return "subdomain_takeover"

        # --- v27: New attack classes ---
        if any(k in name for k in ("privilege escalation", "priv esc", "vertical escalation", "horizontal escalation")):
            return "privilege_escalation"
        if any(k in name for k in ("account takeover", "credential stuff", "ato")):
            return "account_takeover"
        if any(k in name for k in ("business logic", "logic flaw", "price manipulation", "workflow bypass")):
            return "business_logic_abuse"
        if any(k in name for k in ("information disclosure", "debug endpoint", "stack trace", "source code leak")):
            return "info_disclosure_deep"
        if any(k in name for k in ("predictable", "insecure random", "weak prng", "sequential id")):
            return "insecure_randomness"
        if any(k in name for k in ("api abuse", "bfla", "bola", "excessive data")):
            return "api_abuse"
        if any(k in name for k in ("crypto", "padding oracle", "weak tls", "weak cipher")):
            return "cryptographic_weaknesses"
        if any(k in name for k in ("workflow", "step bypass", "approval bypass")):
            return "workflow_manipulation"

        # --- Broad matchers (last — catch-all) ---
        if any(k in name for k in ("redirect", "open redirect")):
            return "open_redirect"
        if any(k in name for k in ("auth", "login", "credential", "bypass")):
            return "auth_bypass"
        if any(k in name for k in ("idor", "insecure direct", "access control")):
            return "idor"

        return None

    def _create_probe_followups(
        self,
        db: Session,
        run: Run,
        task: SwarmTaskEnhanced,
        scope_policy: ScopePolicy,
        output: Dict[str, Any],
    ) -> int:
        """Create follow-up tasks from API probe results."""
        tasks_created = 0
        stdout = output.get("stdout", "")

        # Check for successful API responses that warrant deeper testing
        if "200" in stdout or "application/json" in stdout.lower():
            url = task.input_params.get("url", task.asset_identifier)
            if url:
                # Create DAST scan specifically for the API endpoint
                created = self._create_task_if_new(
                    db, run, scope_policy,
                    task_type="SCAN_API",
                    asset_identifier=url,
                    command_id="web.dast_scan",
                    input_params={
                        "base_url": url,
                        "severity": "low,medium,high,critical",
                    },
                    priority=7,
                    dedupe_key=f"api.dast:{url}",
                )
                if created:
                    tasks_created += 1

        return tasks_created

    def _create_task_if_new(
        self,
        db: Session,
        run: Run,
        scope_policy: ScopePolicy,
        task_type: str,
        asset_identifier: str,
        command_id: Optional[str],
        input_params: Dict[str, Any],
        priority: int,
        dedupe_key: str,
        phase: Optional[str] = None,
    ) -> bool:
        """Create a task if it doesn't already exist (deduplication)."""
        # Check if task already exists
        existing = (
            db.query(SwarmTaskEnhanced)
            .filter(
                SwarmTaskEnhanced.run_id == run.id,
                SwarmTaskEnhanced.dedupe_key == dedupe_key,
            )
            .first()
        )

        if existing:
            return False

        # Auto-tag with current phase if not specified
        if phase is None:
            current_phase = self._phase_controller.get_current_phase(db, run.id)
            phase = current_phase.value if current_phase else None

        # Auto-inject findings context for browser tasks (training loop)
        if task_type in ("BROWSE_OPERATOR", "BROWSER"):
            findings_ctx = self._get_findings_context_for_browser(db, run)
            if findings_ctx:
                input_params = {**input_params, "findings_context": findings_ctx}

        # Create new task
        task = SwarmTaskEnhanced(
            id=uuid4(),
            run_id=run.id,
            tenant_id=scope_policy.tenant_id,
            task_type=task_type,
            status="QUEUED",
            phase=phase,
            asset_type=AssetType.WEB if task_type != "SCAN_CLOUD" else AssetType.CLOUD,
            asset_identifier=asset_identifier,
            command_id=command_id,
            input_params=input_params,
            priority=priority,
            approval_tier=ApprovalTier.A,
            dedupe_key=dedupe_key,
        )
        db.add(task)

        logger.info(f"Created follow-up task: {task_type} for {asset_identifier[:50]} (phase={phase})")
        return True

    def _next_agent_index(self, run_id: str) -> int:
        """Get the next agent index for a run (round-robin, capped at AGENTS_PER_RUN)."""
        idx = self._agent_indices.get(run_id, 0)
        self._agent_indices[run_id] = (idx + 1) % self._max_agents_per_run
        return idx

    # =========================================================================
    # PHASE PROCESSING
    # =========================================================================

    # Task types that should be processed as tool tasks (CLI tools)
    # Only SwarmManager types — legacy types have no command_id/runner mapping
    TOOL_TASK_TYPES = ["SCAN_WEB", "SCAN_API", "SCAN_CLOUD"]

    def _process_tool_phase(
        self,
        db: Session,
        run: Run,
        scope_policy: ScopePolicy,
        coverage: CoverageMetrics,
    ) -> None:
        """Process tool execution tasks (filtered by current phase)."""
        # Phase filter: only dispatch/count tasks for the current phase
        if run.current_phase:
            phase_filter = SwarmTaskEnhanced.phase == run.current_phase
        else:
            phase_filter = SwarmTaskEnhanced.phase.is_(None)

        # ---- Dispatch OPERATOR_CHAIN tasks (operator agent pods) ----
        # Only dispatch if no operator is currently running a chain task
        # (avoids re-dispatching every 2s while operator pod is starting)
        running_chains = (
            db.query(SwarmTaskEnhanced)
            .filter(
                SwarmTaskEnhanced.run_id == run.id,
                SwarmTaskEnhanced.status == "RUNNING",
                SwarmTaskEnhanced.task_type == "OPERATOR_CHAIN",
                phase_filter,
            )
            .count()
        )
        if running_chains == 0:
            pending_chains = (
                db.query(SwarmTaskEnhanced)
                .filter(
                    SwarmTaskEnhanced.run_id == run.id,
                    SwarmTaskEnhanced.status == "QUEUED",
                    SwarmTaskEnhanced.task_type == "OPERATOR_CHAIN",
                    phase_filter,
                )
                .order_by(SwarmTaskEnhanced.priority.desc())
                .all()
            )
            if pending_chains:
                new_chains = [t for t in pending_chains if str(t.id) not in self._dispatched_task_ids]
                if new_chains:
                    logger.info(
                        "Found %d new pending OPERATOR_CHAIN tasks for run %s",
                        len(new_chains), run.id,
                    )
                for task in pending_chains:
                    self._dispatch_chain_task(db, run, task, scope_policy)

        # ---- Dispatch per-tool tasks (unified agent pods) ----
        # Count active tool tasks (only current-phase tasks with command_id)
        active_count = (
            db.query(SwarmTaskEnhanced)
            .filter(
                SwarmTaskEnhanced.run_id == run.id,
                SwarmTaskEnhanced.status == "RUNNING",
                SwarmTaskEnhanced.task_type.in_(self.TOOL_TASK_TYPES),
                SwarmTaskEnhanced.command_id.isnot(None),
                phase_filter,
            )
            .count()
        )

        # Dispatch more if under limit
        slots_available = self.max_concurrent_tools - active_count
        if slots_available <= 0:
            return

        # Get pending tasks — only current-phase tasks with command_id
        pending_tasks = (
            db.query(SwarmTaskEnhanced)
            .filter(
                SwarmTaskEnhanced.run_id == run.id,
                SwarmTaskEnhanced.status == "QUEUED",
                SwarmTaskEnhanced.task_type.in_(self.TOOL_TASK_TYPES),
                SwarmTaskEnhanced.command_id.isnot(None),
                SwarmTaskEnhanced.approval_tier == "A",
                phase_filter,
            )
            .order_by(SwarmTaskEnhanced.priority.desc())
            .limit(slots_available)
            .all()
        )

        # Only log new pending tasks (not already dispatched) to avoid spam
        new_pending = [t for t in pending_tasks if str(t.id) not in self._dispatched_task_ids]
        if new_pending:
            logger.info(f"Found {len(new_pending)} new pending tool tasks for run {run.id}")

        for task in pending_tasks:
            self._dispatch_tool_task(db, run, task, scope_policy)

    def _extract_target_domain(self, task: SwarmTaskEnhanced) -> Optional[str]:
        """Extract the target domain from a task's input_params for rate limiting."""
        params = task.input_params or {}
        # Check common input field names
        for key in ("base_url", "target", "url", "start_url", "target_url", "hostname"):
            val = params.get(key)
            if val and isinstance(val, str):
                try:
                    from urllib.parse import urlparse
                    parsed = urlparse(val if "://" in val else f"https://{val}")
                    return parsed.hostname or val
                except Exception:
                    return val
        # Fall back to scope allowed_domains
        scope_domains = params.get("scope", {}).get("allowed_domains", [])
        if scope_domains:
            return scope_domains[0]
        return None

    def _dispatch_tool_task(
        self,
        db: Session,
        run: Run,
        task: SwarmTaskEnhanced,
        scope_policy: ScopePolicy,
    ) -> None:
        """Dispatch a tool task to an agent."""
        # Validate scope (only for known commands - unknown commands pass through
        # since the orchestrator already validated scope at task creation time)
        if task.command_id:
            from apps.agentic_orchestrator.command_registry import get_command
            if get_command(task.command_id):
                valid, reason = validate_scope_for_command(
                    task.command_id,
                    task.input_params,
                    scope_policy.allowlisted_domains,
                    scope_policy.allowlisted_cidrs,
                    scope_policy.allowed_cloud_accounts,
                )
                if not valid:
                    logger.warning(f"Task {task.id} blocked: {reason}")
                    self._record_scope_violation(db, run, scope_policy, task, reason)
                    task.status = "CANCELLED"
                    task.error_message = f"Scope violation: {reason}"
                    db.commit()
                    return

        # Rate limit check: ensure domain has quota before dispatching
        domain = self._extract_target_domain(task)
        if domain and not self._rate_limiter.check_domain_quota(domain):
            # Domain is rate limited — defer task, don't dispatch yet
            logger.info(
                "Rate limited: deferring task %s for domain %s (run %s)",
                task.id, domain, run.id,
            )
            # Record rate_limited_at so we can track deferred tasks
            try:
                db.execute(
                    sa_text(
                        "UPDATE swarm_tasks_v2 SET rate_limited_at = NOW() "
                        "WHERE id = :task_id AND rate_limited_at IS NULL"
                    ),
                    {"task_id": str(task.id)},
                )
                db.commit()
            except Exception:
                db.rollback()
            return

        # Launch agent pod (if not already running)
        try:
            agent_idx = self._next_agent_index(str(run.id))

            # Resolve specialization for this agent slot
            extra_env = {"TASK_ID": str(task.id)}
            current_phase = PentestPhase(run.current_phase) if run.current_phase else None
            spec_id = self._get_specialization_for_agent(str(run.id), agent_idx, current_phase)
            if spec_id:
                extra_env["SPECIALIZATION_ID"] = spec_id

            env_vars = self._build_agent_env_vars(run, scope_policy, extra=extra_env, db=db)

            launch_agent_pod(
                run_id=str(run.id),
                namespace=self.runs_namespace,
                image=self.agent_image,
                env_vars=env_vars,
                agent_index=agent_idx,
            )

            # Task stays QUEUED — agent claims it via claim_v2_tasks API.
            # Re-dispatch on next cycle is benign (launch_agent_pod deduplicates via k8s job).
            task_key = str(task.id)
            if task_key not in self._dispatched_task_ids:
                self._dispatched_task_ids.add(task_key)
                logger.info(
                    "Dispatched tool task %s (cmd=%s) to agent-%02d [%s] for run %s",
                    task.id, task.command_id, agent_idx, spec_id or "base", run.id,
                )

        except Exception as e:
            logger.error(f"Failed to dispatch task {task.id}: {e}")
            task.status = "FAILED"
            task.error_message = str(e)
            db.commit()

    def _dispatch_chain_task(
        self,
        db: Session,
        run: Run,
        task: SwarmTaskEnhanced,
        scope_policy: ScopePolicy,
    ) -> None:
        """Dispatch an OPERATOR_CHAIN task to an operator agent pod."""
        try:
            env_vars = self._build_agent_env_vars(
                run, scope_policy,
                extra={"TASK_ID": str(task.id)},
                db=db,
            )

            launch_operator_agent_pod(
                run_id=str(run.id),
                namespace=self.runs_namespace,
                image=self.agent_image,
                env_vars=env_vars,
            )

            # Task stays QUEUED — operator agent claims via claim_v2_tasks API.
            task_key = str(task.id)
            if task_key not in self._dispatched_task_ids:
                self._dispatched_task_ids.add(task_key)
                logger.info(
                    "Dispatched OPERATOR_CHAIN task %s (chain=%s) for run %s",
                    task.id, task.input_params.get("chain", "?"), run.id,
                )

        except Exception as e:
            logger.error(f"Failed to dispatch chain task {task.id}: {e}")
            task.status = "FAILED"
            task.error_message = str(e)
            db.commit()

    def _process_browser_phase(
        self,
        db: Session,
        run: Run,
        scope_policy: ScopePolicy,
        coverage: CoverageMetrics,
    ) -> None:
        """Process browser operator tasks (filtered by current phase)."""
        # Phase filter: only dispatch/count browser tasks for the current phase
        if run.current_phase:
            phase_filter = SwarmTaskEnhanced.phase == run.current_phase
        else:
            phase_filter = SwarmTaskEnhanced.phase.is_(None)

        active_count = (
            db.query(SwarmTaskEnhanced)
            .filter(
                SwarmTaskEnhanced.run_id == run.id,
                SwarmTaskEnhanced.status == "RUNNING",
                SwarmTaskEnhanced.task_type == "BROWSE_OPERATOR",
                phase_filter,
            )
            .count()
        )

        slots_available = self.max_concurrent_browsers - active_count
        if slots_available <= 0:
            return

        pending_tasks = (
            db.query(SwarmTaskEnhanced)
            .filter(
                SwarmTaskEnhanced.run_id == run.id,
                SwarmTaskEnhanced.status == "QUEUED",
                SwarmTaskEnhanced.task_type == "BROWSE_OPERATOR",
                phase_filter,
            )
            .order_by(SwarmTaskEnhanced.priority.desc())
            .limit(slots_available)
            .all()
        )

        for task in pending_tasks:
            self._dispatch_browser_task(db, run, task, scope_policy)

    def _dispatch_browser_task(
        self,
        db: Session,
        run: Run,
        task: SwarmTaskEnhanced,
        scope_policy: ScopePolicy,
    ) -> None:
        """Dispatch a browser task to an agent pod.

        Browser tasks are now handled by the unified_agent which supports
        BROWSE_OPERATOR task types via the BrowserAgentLoop.
        """
        # Rate limit check for browser tasks
        domain = self._extract_target_domain(task)
        if domain and not self._rate_limiter.check_domain_quota(domain):
            logger.info(
                "Rate limited: deferring browser task %s for domain %s (run %s)",
                task.id, domain, run.id,
            )
            try:
                db.execute(
                    sa_text(
                        "UPDATE swarm_tasks_v2 SET rate_limited_at = NOW() "
                        "WHERE id = :task_id AND rate_limited_at IS NULL"
                    ),
                    {"task_id": str(task.id)},
                )
                db.commit()
            except Exception:
                db.rollback()
            return

        try:
            # Use agent pod for browser tasks - the unified_agent handles
            # BROWSE_OPERATOR task types with BrowserAgentLoop
            agent_idx = self._next_agent_index(str(run.id))

            # Resolve specialization for this agent slot
            extra_env = {"TASK_ID": str(task.id)}
            current_phase = PentestPhase(run.current_phase) if run.current_phase else None
            spec_id = self._get_specialization_for_agent(str(run.id), agent_idx, current_phase)
            if spec_id:
                extra_env["SPECIALIZATION_ID"] = spec_id

            env_vars = self._build_agent_env_vars(run, scope_policy, extra=extra_env, db=db)

            launch_agent_pod(
                run_id=str(run.id),
                namespace=self.runs_namespace,
                image=self.agent_image,
                env_vars=env_vars,
                agent_index=agent_idx,
            )

            # Task stays QUEUED — agent claims it via claim_v2_tasks API.
            # Re-dispatch on next cycle is benign (launch_agent_pod deduplicates via k8s job).
            task_key = str(task.id)
            if task_key not in self._dispatched_task_ids:
                self._dispatched_task_ids.add(task_key)
                logger.info(
                    "Dispatched browser task %s to agent-%02d [%s] for run %s",
                    task.id, agent_idx, spec_id or "base", run.id,
                )

        except Exception as e:
            logger.error(f"Failed to launch agent pod for browser task {task.id}: {e}")
            task.status = "FAILED"
            task.error_message = f"Pod creation failed: {str(e)}"
            db.commit()

    def _process_validation_phase(
        self,
        db: Session,
        run: Run,
        scope_policy: ScopePolicy,
        coverage: CoverageMetrics,
    ) -> None:
        """Process finding validation."""
        # Count active validation tasks
        active_count = (
            db.query(SwarmTaskEnhanced)
            .filter(
                SwarmTaskEnhanced.run_id == run.id,
                SwarmTaskEnhanced.status == "RUNNING",
                SwarmTaskEnhanced.task_type == "VALIDATE_FINDING",
            )
            .count()
        )

        slots_available = self.max_concurrent_validators - active_count
        if slots_available <= 0:
            return

        # Get pending candidates via raw SQL to avoid ORM enum mapper conflicts
        pending_rows = db.execute(
            sa_text("""
                SELECT id, title, CAST(category AS TEXT) as category,
                       asset_identifier, confidence
                FROM candidate_findings
                WHERE run_id = :run_id AND status = 'QUEUED'
                ORDER BY confidence DESC NULLS LAST
                LIMIT :limit
            """),
            {"run_id": str(run.id), "limit": slots_available},
        ).fetchall()

        for row in pending_rows:
            self._dispatch_validation_raw(db, run, row, scope_policy)

    def _dispatch_validation(
        self,
        db: Session,
        run: Run,
        candidate: CandidateFinding,
        scope_policy: ScopePolicy,
    ) -> None:
        """Dispatch a candidate for validation (ORM version — kept for backward compat)."""
        self._dispatch_validation_raw(
            db, run,
            (candidate.id, candidate.title,
             candidate.category.value if hasattr(candidate.category, 'value') else str(candidate.category),
             candidate.asset_identifier, candidate.confidence),
            scope_policy,
        )

    def _dispatch_validation_raw(
        self,
        db: Session,
        run: Run,
        row,
        scope_policy: ScopePolicy,
    ) -> None:
        """Dispatch a candidate for validation using raw SQL row data.

        row: (id, title, category, asset_identifier, confidence)
        """
        candidate_id = str(row[0])
        title = row[1] or ""
        category = str(row[2] or "other")
        asset_identifier = row[3] or ""

        task_id = str(uuid4())
        db.execute(
            sa_text("""
                INSERT INTO swarm_tasks_v2 (
                    id, run_id, tenant_id, task_type, status, phase,
                    input_params, priority, approval_tier, started_at,
                    created_at, updated_at
                ) VALUES (
                    :task_id, :run_id, :tenant_id, 'VALIDATE_FINDING', 'RUNNING',
                    :phase, CAST(:input_params AS jsonb), 5, 'A', NOW(),
                    NOW(), NOW()
                )
            """),
            {
                "task_id": task_id,
                "run_id": str(run.id),
                "tenant_id": scope_policy.tenant_id or "default",
                "phase": PentestPhase.VALIDATION_GATE.value,
                "input_params": json.dumps({
                    "candidate_id": candidate_id,
                    "title": title,
                    "category": category,
                    "asset_identifier": asset_identifier,
                }),
            },
        )

        db.execute(
            sa_text("""
                UPDATE candidate_findings SET status = 'VALIDATING', updated_at = NOW()
                WHERE id = :candidate_id
            """),
            {"candidate_id": candidate_id},
        )
        db.commit()

        try:
            env_vars = self._build_agent_env_vars(
                run, scope_policy,
                extra={
                    "TASK_ID": task_id,
                    "CANDIDATE_ID": candidate_id,
                },
                db=db,
            )

            launch_agent_pod(
                run_id=f"{run.id}-validator",
                namespace=self.runs_namespace,
                image=self.agent_image,
                env_vars=env_vars,
            )

            logger.info(f"Dispatched validation for candidate {candidate_id}")

        except Exception as e:
            logger.error(f"Failed to dispatch validation: {e}")
            db.execute(
                sa_text("""
                    UPDATE swarm_tasks_v2 SET status = 'FAILED', error_message = :error
                    WHERE id = :task_id
                """),
                {"task_id": task_id, "error": str(e)[:500]},
            )
            db.execute(
                sa_text("""
                    UPDATE candidate_findings SET status = 'QUEUED', updated_at = NOW()
                    WHERE id = :candidate_id
                """),
                {"candidate_id": candidate_id},
            )
            db.commit()

    # =========================================================================
    # VALIDATOR CONSENSUS
    # =========================================================================

    def _evaluate_consensus(self, db: Session, run: Run) -> None:
        """Evaluate validator consensus for findings that have enough votes.

        Checks findings in VALIDATING or PENDING consensus state that have
        received new validator votes and applies the consensus engine.
        """
        from apps.agentic_orchestrator.validator_consensus import record_vote, REQUIRED_VOTES

        try:
            # Find findings with validator_votes that haven't reached consensus yet
            rows = db.execute(
                sa_text(
                    "SELECT id, validator_votes, consensus_count "
                    "FROM findings "
                    "WHERE run_id = :run_id "
                    "AND consensus_status IN ('PENDING', NULL) "
                    "AND consensus_count > 0 "
                    "AND consensus_count < :required"
                ),
                {"run_id": str(run.id), "required": REQUIRED_VOTES},
            ).fetchall()

            if not rows:
                return

            for row in rows:
                finding_id = str(row[0])
                votes = row[1] or []
                # Re-evaluate consensus (the votes are already stored,
                # consensus engine will check if threshold is met)
                from apps.agentic_orchestrator.validator_consensus import (
                    _load_votes,
                    _evaluate_consensus as eval_consensus,
                    _apply_consensus,
                )
                loaded_votes = _load_votes(db, finding_id)
                result = eval_consensus(loaded_votes)
                if result.consensus_status not in ("PENDING",):
                    _apply_consensus(db, finding_id, result)

        except Exception as e:
            logger.debug("Consensus evaluation error (non-fatal): %s", e)

    # =========================================================================
    # SCOPE ENFORCEMENT
    # =========================================================================

    def _record_scope_violation(
        self,
        db: Session,
        run: Run,
        scope_policy: ScopePolicy,
        task: SwarmTaskEnhanced,
        reason: str,
    ) -> None:
        """Record a scope violation."""
        violation = ScopeViolation(
            id=uuid4(),
            run_id=run.id,
            policy_id=scope_policy.id,
            tenant_id=scope_policy.tenant_id,
            attempted_target=task.asset_identifier or "",
            blocked_by="orchestrator",
            task_id=task.id,
            tool_name=task.command_id,
            task_cancelled=True,
        )
        db.add(violation)
        db.commit()

        logger.warning(
            f"Scope violation recorded: run={run.id}, task={task.id}, "
            f"target={task.asset_identifier}, reason={reason}"
        )

    # =========================================================================
    # COVERAGE METRICS
    # =========================================================================

    def _update_coverage_metrics(
        self,
        db: Session,
        run: Run,
        coverage: CoverageMetrics,
    ) -> None:
        """Update coverage metrics for a run."""
        # Count completed tasks
        coverage.tasks_completed = (
            db.query(SwarmTaskEnhanced)
            .filter(
                SwarmTaskEnhanced.run_id == run.id,
                SwarmTaskEnhanced.status == "SUCCEEDED",
            )
            .count()
        )

        coverage.tasks_failed = (
            db.query(SwarmTaskEnhanced)
            .filter(
                SwarmTaskEnhanced.run_id == run.id,
                SwarmTaskEnhanced.status == "FAILED",
            )
            .count()
        )

        # Count findings (raw SQL to avoid ORM enum mapper conflicts)
        coverage.candidates_created = db.execute(
            sa_text("SELECT COUNT(*) FROM candidate_findings WHERE run_id = :run_id"),
            {"run_id": str(run.id)},
        ).scalar() or 0

        coverage.candidates_validated = db.execute(
            sa_text("""
                SELECT COUNT(*) FROM candidate_findings
                WHERE run_id = :run_id AND status = 'CLASSIFIED'
            """),
            {"run_id": str(run.id)},
        ).scalar() or 0

        coverage.findings_confirmed = db.execute(
            sa_text("SELECT COUNT(*) FROM validated_findings WHERE run_id = :run_id"),
            {"run_id": str(run.id)},
        ).scalar() or 0

        # Count assets
        web_assets = (
            db.query(RunGraphAsset)
            .filter(
                RunGraphAsset.run_id == run.id,
                RunGraphAsset.asset_type == AssetType.WEB,
            )
            .count()
        )
        coverage.web_pages_visited = web_assets

        api_assets = (
            db.query(RunGraphAsset)
            .filter(
                RunGraphAsset.run_id == run.id,
                RunGraphAsset.asset_type == AssetType.API,
            )
            .count()
        )
        coverage.api_endpoints_discovered = api_assets

        coverage.updated_at = datetime.utcnow()
        db.commit()

    # =========================================================================
    # HELPERS
    # =========================================================================

    def _get_internal_token(self) -> str:
        """Get internal service token."""
        import os
        return os.getenv("INTERNAL_SERVICE_TOKEN", "")

    # =========================================================================
    # VPN / PROXY ROUTING
    # =========================================================================

    HTB_SUBNETS = ("10.10.10.", "10.10.11.", "10.129.")

    def _is_htb_target(self, scope_policy: ScopePolicy) -> bool:
        """Detect if a run targets HackTheBox machines.

        HTB machines live in 10.10.10.0/24, 10.10.11.0/24, or 10.129.x.x.
        Domains ending in .htb are also HTB indicators.
        """
        # Check allowlisted domains for .htb suffix
        for domain in (scope_policy.allowlisted_domains or []):
            if domain.endswith(".htb") or "hackthebox" in domain.lower():
                return True
        # Check allowlisted CIDRs for HTB subnets
        for cidr in (scope_policy.allowlisted_cidrs or []):
            for subnet in self.HTB_SUBNETS:
                if cidr.startswith(subnet):
                    return True
        return False

    def _build_agent_env_vars(
        self,
        run: "Run",
        scope_policy: ScopePolicy,
        extra: Optional[Dict[str, str]] = None,
        db: Optional[Any] = None,
    ) -> Dict[str, str]:
        """Build environment variables for agent pods.

        Includes: run identity, LLM config, and proxy/VPN routing.
        For HTB targets, routes traffic through the VPN gateway SOCKS5 proxy.
        """
        env_vars: Dict[str, str] = {
            "RUN_ID": str(run.id),
            "CONTROL_PLANE_INTERNAL_URL": os.getenv(
                "CONTROL_PLANE_INTERNAL_URL",
                "http://vext-api.vext.svc.cluster.local:8000",
            ),
            # Compatibility for components still keyed to CONTROL_PLANE_API_URL.
            # Keep both vars synchronized to prevent silent session/evidence drops.
            "CONTROL_PLANE_API_URL": os.getenv(
                "CONTROL_PLANE_INTERNAL_URL",
                "http://vext-api.vext.svc.cluster.local:8000",
            ),
            "INTERNAL_SERVICE_TOKEN": self._get_internal_token(),
            "PYTHONUNBUFFERED": "1",
        }

        # Scope data — agents use this to enforce target boundaries
        # run.scope is usually None (scope lives in separate Scope table).
        # Load from Scope table if not directly on run.
        import json as _json
        scope_data = getattr(run, 'scope', None) or {}
        logger.info("RUN_SCOPE: run.scope=%s, scope_id=%s, db=%s", bool(scope_data), run.scope_id, bool(db))
        if not scope_data and run.scope_id and db:
            try:
                from sqlalchemy import text as _sa_text
                _row = db.execute(
                    _sa_text("SELECT scope_json FROM scopes WHERE id = :sid"),
                    {"sid": str(run.scope_id)},
                ).fetchone()
                if _row:
                    scope_data = _row[0] if isinstance(_row[0], dict) else _json.loads(_row[0])
                    logger.info("RUN_SCOPE: loaded %d targets from Scope table", len(scope_data.get("targets", [])))
                else:
                    logger.warning("RUN_SCOPE: no scope row found for id=%s", run.scope_id)
            except Exception as _e:
                logger.error("RUN_SCOPE: failed to load scope: %s", _e)
        if scope_data:
            env_vars["RUN_SCOPE"] = _json.dumps(scope_data)
            logger.info("RUN_SCOPE: set env var (%d chars)", len(env_vars["RUN_SCOPE"]))

        # Customer ID — agents use this for persistent cross-run memory
        if db:
            _cid = self._get_customer_id(db, run)
            if _cid:
                env_vars["CUSTOMER_ID"] = _cid

        # LLM configuration — tiered model routing
        for var in (
            "VEXT_LLM_PROVIDER", "VEXT_OLLAMA_URL", "VEXT_LOCAL_LLM_MODEL",
            "VEXT_OLLAMA_TIMEOUT", "AWS_REGION", "VEXT_MODEL_NAME",
            "BEDROCK_MODEL_ID", "OPENAI_API_KEY", "OPENAI_BASE_URL",
            "OPENAI_MODEL", "OPENAI_TIMEOUT", "OPENAI_MAX_TIMEOUT",
            "OPENAI_TIMEOUT_PER_1K_CHARS",
            "OPENAI_MAX_RETRIES", "OPENAI_MAX_RETRIES_VISION",
            "OPENAI_MAX_TOKENS",
            "OPENAI_MAX_TOKENS_JSON", "OPENAI_MAX_TOKENS_JSON_CAP",
            "OPENAI_MAX_TOKENS_TEXT",
            "OPENAI_MAX_TOKENS_VISION", "ANTHROPIC_API_KEY",
            "GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_BASE_URL", "GEMINI_TIMEOUT",
            "GEMINI_MAX_RETRIES", "GEMINI_MAX_RETRIES_JSON",
            "GEMINI_FALLBACK_MODELS", "GEMINI_GLOBAL_COOLDOWN_SECONDS",
            "GEMINI_GLOBAL_COOLDOWN_KEY", "GEMINI_MAX_COOLDOWN_SECONDS",
            "GEMINI_RPM_LIMIT", "GEMINI_RPS_LIMIT",
            "GEMINI_USE_REDIS_THROTTLE",
            "AGENT_LLM_RATE_LIMIT_COOLDOWN_SECONDS",
            # T2a/T2b: DeepSeek self-hosted endpoints for agent-side strategic calls
            "VLLM_DEEPSEEK_URL", "VLLM_DEEPSEEK_MODEL",
            "VLLM_DEEPSEEK_R1_URL", "VLLM_DEEPSEEK_R1_MODEL",
            "GROQ_API_KEY",
            # v63: Source analyst dedicated LLM routing
            "SOURCE_ANALYST_LLM_BASE_URL", "SOURCE_ANALYST_LLM_MODEL",
        ):
            val = os.getenv(var)
            if val:
                env_vars[var] = val

        # Dual-model routing: orchestrator uses OPENAI_BASE_URL (strategist/GLM)
        # but agent pods should use AGENT_LLM_BASE_URL (operator/Qwen3-Coder) if set.
        agent_llm_url = os.getenv("AGENT_LLM_BASE_URL")
        agent_llm_model = os.getenv("AGENT_LLM_MODEL")
        if agent_llm_url:
            env_vars["OPENAI_BASE_URL"] = agent_llm_url
            logger.info("Agent LLM override: base_url=%s", agent_llm_url)
        if agent_llm_model:
            env_vars["OPENAI_MODEL"] = agent_llm_model
            logger.info("Agent LLM override: model=%s", agent_llm_model)

        # Canonical token defaults for orchestrator/agent runtime.
        token_defaults = {
            "OPENAI_MAX_TOKENS": "4096",
            "OPENAI_MAX_TOKENS_JSON": "4096",
            "OPENAI_MAX_TOKENS_JSON_CAP": "8192",
            "OPENAI_MAX_TOKENS_TEXT": "4096",
            "OPENAI_MAX_TOKENS_VISION": "4096",
        }
        for var, default_val in token_defaults.items():
            val = os.getenv(var, "").strip()
            env_vars[var] = val if val else default_val

        # Proxy / VPN routing
        if self._is_htb_target(scope_policy):
            # Route all traffic through VPN gateway SOCKS5 proxy
            vpn_proxy = os.getenv(
                "HTB_VPN_PROXY_URL",
                "socks5://vpn-gateway.vext-runs.svc.cluster.local:1080",
            )
            env_vars["HTTP_PROXY"] = vpn_proxy
            env_vars["HTTPS_PROXY"] = vpn_proxy
            env_vars["BROWSER_PROXY_URL"] = vpn_proxy
            # Don't proxy internal k8s traffic
            env_vars["NO_PROXY"] = (
                "localhost,127.0.0.1,.svc.cluster.local,.cluster.local,"
                "10.0.0.0/8,172.16.0.0/12,192.168.0.0/16"
            )
            logger.info(f"Run {run.id}: HTB target detected, routing through VPN gateway")
        else:
            # Browser engine selection (auto = Camoufox for external, Chromium for internal)
            env_vars["BROWSER_ENGINE"] = os.getenv("BROWSER_ENGINE", "auto")

        # mitmproxy sidecar — injected by k8s_jobs.py, agents use localhost proxy
        mitmproxy_enabled = os.getenv("MITMPROXY_SIDECAR_ENABLED", "false")
        if mitmproxy_enabled.lower() == "true":
            env_vars["MITMPROXY_SIDECAR_ENABLED"] = "true"
            # Set proxy env vars so CLI tools (nuclei, sqlmap, etc.) route through mitmproxy
            if "HTTP_PROXY" not in env_vars:
                env_vars["HTTP_PROXY"] = "http://127.0.0.1:8080"
                env_vars["HTTPS_PROXY"] = "http://127.0.0.1:8080"
            env_vars.setdefault("NO_PROXY", (
                "localhost,127.0.0.1,.svc.cluster.local,.cluster.local,"
                "10.0.0.0/8,172.16.0.0/12,192.168.0.0/16"
            ))

        # interactsh OOB collaborator — callback domain for blind vuln detection
        interactsh_server = os.getenv("INTERACTSH_SERVER_URL", "")
        if interactsh_server:
            env_vars["INTERACTSH_SERVER_URL"] = interactsh_server
        interactsh_domain = os.getenv("INTERACTSH_CALLBACK_DOMAIN", "")
        if interactsh_domain:
            env_vars["INTERACTSH_CALLBACK_DOMAIN"] = interactsh_domain

        # Browser timeouts
        env_vars["BROWSER_NAV_TIMEOUT_MS"] = os.getenv("BROWSER_NAV_TIMEOUT_MS", "60000")
        env_vars["BROWSER_SECONDARY_NAV_TIMEOUT_MS"] = os.getenv("BROWSER_SECONDARY_NAV_TIMEOUT_MS", "45000")
        env_vars["BROWSER_ACTION_TIMEOUT_MS"] = os.getenv("BROWSER_ACTION_TIMEOUT_MS", "10000")
        env_vars["BROWSER_MAX_RUNTIME_SECONDS"] = os.getenv("BROWSER_MAX_RUNTIME_SECONDS", "900")
        env_vars["BROWSER_LLM_TIMEOUT_SEC"] = os.getenv("BROWSER_LLM_TIMEOUT_SEC", "240")
        env_vars["AGENT_REQUIRE_ACTION_AUTH"] = os.getenv("AGENT_REQUIRE_ACTION_AUTH", "true")

        # Engagement profile drives strict-vs-ctf prompt and quality behavior.
        env_vars["ENGAGEMENT_PROFILE"] = self._resolve_run_profile(run, scope_policy)
        intent_value = getattr(run, "engagement_intent", "")
        if hasattr(intent_value, "value"):
            intent_value = intent_value.value
        source_value = getattr(run, "intent_source", "")
        if hasattr(source_value, "value"):
            source_value = source_value.value
        env_vars["ENGAGEMENT_INTENT"] = str(intent_value or "")
        env_vars["INTENT_SOURCE"] = str(source_value or "")
        if getattr(run, "compliance_frameworks", None):
            import json as _json
            env_vars["COMPLIANCE_FRAMEWORKS"] = _json.dumps(run.compliance_frameworks)

        # Target fingerprint — active classification signal from orchestrator probe.
        # Agents read this to skip redundant LLM classification and adapt behavior.
        target_fp = getattr(self, '_target_fingerprint_json', '')
        if target_fp:
            env_vars["TARGET_FINGERPRINT"] = target_fp

        # CTF flag extraction mode — propagate to agent pods
        ctf_flag = os.getenv("CTF_FLAG_EXTRACTION", "")
        if ctf_flag:
            env_vars["CTF_FLAG_EXTRACTION"] = ctf_flag

        # v64: CTF_MODE — unlocks shell/file-read/exploitation for CTF benchmarks
        ctf_mode = os.getenv("CTF_MODE", "")
        if ctf_mode:
            env_vars["CTF_MODE"] = ctf_mode

        # Run profile — propagated for agent-side CTF fast path detection
        run_profile = getattr(run, "run_profile", "") or ""
        if run_profile:
            env_vars["RUN_PROFILE"] = str(run_profile)

        # CTF LLM routing — use brain model for faster inference on CTF runs
        _eng_profile = env_vars.get("ENGAGEMENT_PROFILE", "")
        _intent = env_vars.get("ENGAGEMENT_INTENT", "")
        _is_ctf = (
            _intent == "ctf"
            or _eng_profile in ("CTF_EXPLOIT", "CTF_HUNTER")
            or str(run_profile).upper().startswith("CTF")
        )
        if _is_ctf and os.getenv("CTF_LLM_BASE_URL"):
            env_vars["OPENAI_BASE_URL"] = os.getenv("CTF_LLM_BASE_URL")
            env_vars["OPENAI_MODEL"] = os.getenv(
                "CTF_LLM_MODEL", env_vars.get("OPENAI_MODEL", "")
            )

        # Redis for cross-agent coordination (WAF state, circuit breaker, rate limiting)
        redis_url = os.getenv("REDIS_URL", os.getenv("REDIS_RATE_LIMIT_URL", ""))
        if redis_url:
            env_vars["REDIS_URL"] = redis_url
            env_vars["REDIS_RATE_LIMIT_URL"] = redis_url

        # CapSolver API key for automated CAPTCHA solving
        capsolver_key = os.getenv("CAPSOLVER_API_KEY", "")
        if capsolver_key:
            env_vars["CAPSOLVER_API_KEY"] = capsolver_key

        # Adaptive learning: propagate reflection/telemetry flags to agent pods
        for adaptive_var in (
            "REFLECTION_ENABLED", "BYPASS_PROPAGATION_ENABLED",
            "LEARNING_CURATION_ENABLED", "TELEMETRY_ETR_ENABLED",
            "EXPLOIT_CHAINING_ENABLED", "STRATEGIC_PLANNER_ENABLED",
            # Conversational mode flags (multi-turn, reasoning capture, tactical planning)
            "AGENT_CONVERSATIONAL_MODE",
            "AGENT_REASONING_CAPTURE",
            "AGENT_PLANNING_ENABLED",
            # JSON response format control ("auto" = enabled for non-reasoning models)
            "ENABLE_JSON_RESPONSE_FORMAT",
        ):
            val = os.getenv(adaptive_var)
            if val:
                env_vars[adaptive_var] = val

        # Rate limit profile: WAF-aware (read from target scores or env override)
        pipeline_stage = (extra or {}).get("AGENT_PIPELINE_STAGE", "")
        default_rate_profile = os.getenv("DEFAULT_RATE_LIMIT_PROFILE", "")
        if default_rate_profile:
            env_vars["RATE_LIMIT_PROFILE"] = default_rate_profile
        elif pipeline_stage == "RECON":
            env_vars["RATE_LIMIT_PROFILE"] = "passive"
        elif pipeline_stage == "ATTACK":
            env_vars["RATE_LIMIT_PROFILE"] = os.getenv("ATTACK_RATE_LIMIT_PROFILE", "active")

        # Auth configuration for authenticated testing (v45)
        auth_email = os.getenv("AUTH_EMAIL_ALIAS", "")
        if auth_email:
            env_vars["AUTH_EMAIL"] = auth_email

        auth_creds = (run.scope or {}).get("auth", {})
        if auth_creds:
            import json as _creds_json
            if isinstance(auth_creds, dict) and auth_creds.get("auth_credentials"):
                env_vars["AUTH_CREDENTIALS"] = _creds_json.dumps(auth_creds["auth_credentials"])

        # Program intelligence for bug bounty scope parsing (v45)
        program_config = (run.scope or {}).get("program", {})
        if program_config and isinstance(program_config, dict):
            import json as _prog_json
            env_vars["PROGRAM_INTELLIGENCE"] = _prog_json.dumps(program_config)

        # Shodan API key (passive recon)
        shodan_key = os.getenv("SHODAN_API_KEY", "")
        if shodan_key:
            env_vars["SHODAN_API_KEY"] = shodan_key

        # Merge any extra vars (e.g. TASK_ID, CANDIDATE_ID, SPECIALIZATION_ID)
        if extra:
            env_vars.update(extra)

        return env_vars

    def _get_specialization_for_agent(
        self, run_id: str, agent_index: int, phase: Optional[PentestPhase] = None,
    ) -> Optional[str]:
        """Get the SPECIALIZATION_ID for a given agent index in a run.

        Checks cached phase assignments first. If none cached and phase provided,
        schedules specializations for the phase.
        """
        assignments = self._run_phase_assignments.get(run_id)
        if not assignments and phase:
            try:
                assignments = self._role_scheduler.schedule_for_phase(phase)
                self._run_phase_assignments[run_id] = assignments
            except Exception as e:
                logger.debug("Role scheduler failed for run %s: %s", run_id, e)
                return None

        if assignments and 0 <= agent_index < len(assignments):
            return assignments[agent_index]
        return None

    def _update_phase_assignments(
        self, run_id: str, phase: PentestPhase,
        post_exploitation_authorized: bool = False,
    ) -> None:
        """Update specialization assignments when phase changes."""
        try:
            assignments = self._role_scheduler.schedule_for_phase(
                phase, post_exploitation_authorized=post_exploitation_authorized,
            )
            self._run_phase_assignments[run_id] = assignments
        except Exception as e:
            logger.warning("Failed to update phase assignments for run %s: %s", run_id, e)


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    """Main entry point for SwarmManager."""
    import os

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    )

    manager = SwarmManager(
        poll_interval_sec=float(os.getenv("POLL_INTERVAL_SEC", "5")),
        max_concurrent_tools=int(os.getenv("MAX_CONCURRENT_TOOLS", "6")),
        max_concurrent_browsers=int(os.getenv("MAX_CONCURRENT_BROWSERS", "3")),
        max_concurrent_validators=int(os.getenv("MAX_CONCURRENT_VALIDATORS", "2")),
        runs_namespace=os.getenv("RUNS_NAMESPACE", "vext-runs"),
        agent_image=os.getenv("AGENT_IMAGE"),
        operator_image=os.getenv("OPERATOR_IMAGE"),
        validator_image=os.getenv("VALIDATOR_IMAGE"),
        # max_pods_per_minute removed — no rate limiting on agent pod creation
    )

    try:
        manager.run_forever()
    except KeyboardInterrupt:
        manager.stop()


if __name__ == "__main__":
    main()
