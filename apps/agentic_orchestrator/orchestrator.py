"""Agentic orchestrator loop for durable runs."""
import json
import logging
import os
import time
import uuid
import requests
import ipaddress
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, List, Optional

from sqlalchemy import and_, or_
from sqlalchemy.orm import Session

from apps.api.db.session import SessionLocal
from apps.api.models.run import Run, RunStatus
from apps.api.models.scope import Scope
from apps.api.models.agent_state import AgentState
from apps.api.models.tool_execution import ToolExecution, ToolExecutionStatus
from apps.api.models.run_event import RunEvent
from sqlalchemy import text as sa_text
from apps.api.services.session_event_service import emit_session_event, resolve_tenant_id
from apps.agentic_orchestrator.tool_registry import (
    TOOL_CONTRACTS,
    get_tool_contract,
    extract_allowlist,
    is_target_allowed,
    validate_scope_for_tool,
)
from apps.schemas.tool_request import ToolRequest
from apps.agentic_orchestrator.k8s_jobs import launch_agent_pod, cleanup_run_pods

logger = logging.getLogger(__name__)


_TERMINAL_TOOL_STATUSES = {
    ToolExecutionStatus.SUCCESS,
    ToolExecutionStatus.ERROR,
    ToolExecutionStatus.TIMEOUT,
    ToolExecutionStatus.BLOCKED,
}


class AgenticOrchestrator:
    def __init__(self) -> None:
        self.orchestrator_id = os.getenv("ORCHESTRATOR_ID") or f"agentic-orchestrator-{uuid.uuid4().hex[:8]}"
        self.poll_interval = float(os.getenv("ORCHESTRATOR_POLL_INTERVAL_SEC", "2"))
        self.max_runs_per_cycle = int(os.getenv("ORCHESTRATOR_MAX_RUNS_PER_CYCLE", "5"))
        self.lease_seconds = int(os.getenv("ORCHESTRATOR_LEASE_SECONDS", "30"))
        self.max_failures = int(os.getenv("ORCHESTRATOR_MAX_FAILURES", "3"))
        self.max_concurrent_tools = int(os.getenv("MAX_CONCURRENT_TOOLS", "6"))

        self.tool_job_namespace = os.getenv("RUNS_NAMESPACE", "vext-runs")
        self.tool_job_image = os.getenv("TOOL_JOB_IMAGE", os.getenv("AGENT_IMAGE", "securityflash-agents:latest"))
        self.agent_pod_image = os.getenv("AGENT_POD_IMAGE", self.tool_job_image)
        self.operator_pod_image = os.getenv("OPERATOR_POD_IMAGE", self.agent_pod_image)
        self._agent_pods: Dict[str, str] = {}  # run_id -> job_name
        self._operator_pods: Dict[str, str] = {}
        control_plane_url = os.getenv("CONTROL_PLANE_INTERNAL_URL") or os.getenv("CONTROL_PLANE_API_URL") or ""
        control_plane_url = control_plane_url.rstrip("/")
        if control_plane_url.endswith("/api/v1"):
            control_plane_url = control_plane_url[: -len("/api/v1")]
        self.control_plane_url = control_plane_url
        self.internal_token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
        self._heartbeat_cache: Dict[str, datetime] = {}

        # Rate limiter for LLM strategist calls (avoid 429s)
        self._last_strategist_call: float = 0.0
        self._strategist_min_interval: float = float(os.getenv("STRATEGIST_MIN_INTERVAL_SEC", "2.0"))

        # LLM reasoning
        self.reasoning_enabled = os.getenv("ORCHESTRATOR_REASONING_ENABLED", "true").lower() == "true"
        self.max_reasoning_rounds = int(os.getenv("ORCHESTRATOR_MAX_REASONING_ROUNDS", "10"))
        self._strategist = None
        if self.reasoning_enabled:
            try:
                from apps.llm.openai_provider import OpenAIProvider
                from apps.agentic_orchestrator.strategist import AgenticStrategist
                # T2a: Use in-cluster DeepSeek V3.2 for strategic reasoning
                deepseek_url = os.getenv(
                    "VLLM_DEEPSEEK_URL",
                    "http://vllm-deepseek-vext-llm.vext-llm.svc.cluster.local:8000",
                )
                deepseek_model = os.getenv("VLLM_DEEPSEEK_MODEL", "deepseek-ai/DeepSeek-V3.2")
                llm = OpenAIProvider(
                    api_key="sk-dummy",
                    model=deepseek_model,
                    base_url=deepseek_url,
                    timeout=60.0,
                )
                self._strategist = AgenticStrategist(llm)
                logger.info("LLM strategist initialized: T2a DeepSeek V3.2 at %s", deepseek_url)
            except Exception as exc:
                logger.warning("DeepSeek V3.2 strategist failed (%s), trying fallback provider", exc)
                try:
                    from apps.llm.provider_factory import LLMProviderFactory
                    llm = LLMProviderFactory.create_provider()
                    self._strategist = AgenticStrategist(llm)
                    logger.info("LLM strategist initialized with fallback: %s", type(llm).__name__)
                except Exception as exc2:
                    logger.warning("All strategist providers failed, reasoning disabled: %s", exc2)
                    self.reasoning_enabled = False

        # Training data capture (fire-and-forget)
        self._training_capture = None
        if self.control_plane_url and self.internal_token:
            try:
                from apps.agentic_orchestrator.training_capture import TrainingDataClient
                self._training_capture = TrainingDataClient(self.control_plane_url, self.internal_token)
                logger.info("Training data capture initialized")
            except Exception as exc:
                logger.warning("Training data capture not available: %s", exc)

        logger.info("Agentic orchestrator initialized")
        logger.info("  orchestrator_id=%s", self.orchestrator_id)
        logger.info("  poll_interval=%s", self.poll_interval)
        logger.info("  lease_seconds=%s", self.lease_seconds)
        logger.info("  tool_job_namespace=%s", self.tool_job_namespace)
        logger.info("  tool_job_image=%s", self.tool_job_image)
        logger.info("  max_concurrent_tools=%s", self.max_concurrent_tools)
        logger.info("  reasoning_enabled=%s", self.reasoning_enabled)
        logger.info("  control_plane_url=%s", self.control_plane_url or "(NOT SET)")
        logger.info("  internal_token=%s", "***configured***" if self.internal_token else "(NOT SET)")

    def run_forever(self) -> None:
        logger.info("Entering run_forever loop...")
        while True:
            try:
                logger.debug("Poll cycle starting...")
                with SessionLocal() as db:
                    runs = self._get_candidate_runs(db)
                    logger.info("Found %d candidate runs", len(runs))
                    for run in runs:
                        if not self._claim_run(db, run.id):
                            continue
                        try:
                            self._process_run(db, run.id)
                        except Exception as exc:
                            logger.exception("Run processing failed: run_id=%s error=%s", run.id, exc)
                        finally:
                            self._extend_lease(db, run.id)
                time.sleep(self.poll_interval)
            except Exception as exc:
                logger.exception("Orchestrator loop error: %s", exc)
                time.sleep(self.poll_interval)

    def _get_candidate_runs(self, db: Session) -> List[Run]:
        now = datetime.now(timezone.utc)
        # Include CREATED runs — orchestrator auto-starts them if scope is locked
        runs = (
            db.query(Run)
            .filter(
                Run.status.in_([RunStatus.CREATED, RunStatus.QUEUED, RunStatus.RUNNING]),
                or_(Run.lease_expires_at.is_(None), Run.lease_expires_at < now),
            )
            .order_by(Run.created_at.asc())
            .limit(self.max_runs_per_cycle)
            .all()
        )
        # Auto-start CREATED runs that have a locked scope (raw SQL to avoid mapper conflicts)
        for run in runs:
            if run.status == RunStatus.CREATED:
                scope_status = db.execute(
                    sa_text("SELECT status FROM scopes WHERE id = :sid"),
                    {"sid": str(run.scope_id)},
                ).scalar()
                if scope_status == "locked":
                    run.status = RunStatus.RUNNING
                    run.started_at = datetime.now(timezone.utc)
                    db.add(run)
                    db.commit()
                    logger.info("Auto-started run %s (scope locked)", run.id)
                else:
                    logger.debug("Skipping CREATED run %s — scope status: %s", run.id, scope_status)
        return [r for r in runs if r.status in (RunStatus.QUEUED, RunStatus.RUNNING)]

    def _claim_run(self, db: Session, run_id: uuid.UUID) -> bool:
        now = datetime.now(timezone.utc)
        lease_until = now + timedelta(seconds=self.lease_seconds)
        updated = (
            db.query(Run)
            .filter(
                Run.id == run_id,
                or_(Run.lease_expires_at.is_(None), Run.lease_expires_at < now),
            )
            .update(
                {
                    Run.claimed_by: self.orchestrator_id,
                    Run.claimed_at: now,
                    Run.lease_expires_at: lease_until,
                },
                synchronize_session=False,
            )
        )
        db.commit()
        if updated == 1:
            run = db.query(Run).filter(Run.id == run_id).first()
            if run:
                tenant_id = resolve_tenant_id(db, str(run.id))
                emit_session_event(
                    db,
                    session_id=str(run.id),
                    run_id=str(run.id),
                    tenant_id=tenant_id,
                    event_type="session.dispatched",
                    severity="INFO",
                    payload={"claimed_by": self.orchestrator_id},
                    actor="orchestrator",
                    allow_duplicate=False,
                )
                db.commit()
        return updated == 1

    def _extend_lease(self, db: Session, run_id: uuid.UUID) -> None:
        run = db.query(Run).filter(Run.id == run_id).first()
        if not run:
            return
        if run.status not in [RunStatus.QUEUED, RunStatus.RUNNING]:
            return
        if run.claimed_by != self.orchestrator_id:
            return
        lease_until = datetime.now(timezone.utc) + timedelta(seconds=self.lease_seconds)
        run.lease_expires_at = lease_until
        db.add(run)
        db.commit()

    def _release_run(self, db: Session, run: Run) -> None:
        run.claimed_by = None
        run.claimed_at = None
        run.lease_expires_at = None
        db.add(run)
        db.commit()

    def _process_run(self, db: Session, run_id: uuid.UUID) -> None:
        run = db.query(Run).filter(Run.id == run_id).first()
        if not run:
            return

        if run.kill_switch_activated_at:
            self._finalize_run(db, run, RunStatus.ABORTED, "kill_switch")
            return

        if run.status == RunStatus.QUEUED:
            run.status = RunStatus.RUNNING
            if not run.started_at:
                run.started_at = datetime.now(timezone.utc)
            db.add(run)
            db.commit()
            self._emit_event(db, run.id, "status", "INFO", "orchestrator", "Run started")
            tenant_id = resolve_tenant_id(db, str(run.id))
            emit_session_event(
                db,
                session_id=str(run.id),
                run_id=str(run.id),
                tenant_id=tenant_id,
                event_type="session.started",
                severity="INFO",
                payload={"status": run.status.value},
                actor="orchestrator",
                allow_duplicate=False,
            )
            # Emit orchestrator agent session so it appears in the UI grid
            emit_session_event(
                db,
                session_id=str(run.id),
                run_id=str(run.id),
                tenant_id=tenant_id,
                event_type="agent.session.started",
                severity="INFO",
                payload={
                    "agent_id": "orchestrator",
                    "session_type": "tool",
                    "tool_name": "orchestrator",
                },
                actor="orchestrator",
                allow_duplicate=False,
            )
            db.commit()

        self._ensure_defaults(db, run)

        # Heartbeat (throttled)
        last_heartbeat = self._heartbeat_cache.get(str(run.id))
        now = datetime.now(timezone.utc)
        if not last_heartbeat or (now - last_heartbeat).total_seconds() >= 15:
            tenant_id = resolve_tenant_id(db, str(run.id))
            emit_session_event(
                db,
                session_id=str(run.id),
                run_id=str(run.id),
                tenant_id=tenant_id,
                event_type="orchestrator.heartbeat",
                severity="DEBUG",
                payload={"orchestrator_id": self.orchestrator_id},
                actor="orchestrator",
            )
            db.commit()
            self._heartbeat_cache[str(run.id)] = now

        if self._check_budgets(db, run):
            return

        state = self._get_or_create_state(db, run)

        # Observe ALL completed tool executions
        self._observe_all_completed(db, run, state)

        # Check timeout on active executions
        self._check_active_timeouts(db, run)

        # Count active executions
        active_count = self._count_active_executions(db, run)

        # Continuous reasoning: call strategist when new completions arrive AND queue is empty,
        # even if some tools are still running. This makes the orchestrator reactive.
        if not state.todo_queue:
            if active_count == 0 and not state.completed_actions:
                # Nothing ever ran and nothing queued — shouldn't happen, finalize
                self._finalize_run(db, run, RunStatus.COMPLETED, "no_actions_remaining")
                return

            # Check if we have new completions since last reasoning round
            last_round = (state.plan or {}).get("reasoning_round", 0)
            completed_count = len(state.completed_actions or [])
            last_reasoned_at_count = (state.plan or {}).get("_last_reasoned_at_count", 0)
            has_new_completions = completed_count > last_reasoned_at_count

            if has_new_completions and self.reasoning_enabled and self._strategist:
                new_actions = self._reason_next_actions(db, run, state)
                # Track how many completions we've reasoned about
                plan = dict(state.plan or {})
                plan["_last_reasoned_at_count"] = completed_count
                state.plan = plan
                if new_actions is None:
                    if active_count == 0:
                        self._finalize_run(db, run, RunStatus.COMPLETED, "strategist_complete")
                        return
                    # Strategist says stop but tools still running — wait for them
                else:
                    state.todo_queue = new_actions
                db.add(state)
                db.commit()
            elif not has_new_completions and active_count == 0:
                # No new completions and nothing active — done
                self._finalize_run(db, run, RunStatus.COMPLETED, "no_actions_remaining")
                return

        # Always ensure agent pod is running if there are pending executions
        pending_count = (
            db.query(ToolExecution)
            .filter(
                ToolExecution.run_id == run.id,
                ToolExecution.status.in_([ToolExecutionStatus.REQUESTED, ToolExecutionStatus.RUNNING]),
            )
            .count()
        )
        if pending_count > 0:
            logger.info("Ensuring agent pod for %d pending executions", pending_count)
            self._ensure_agent_pod(run)

        # Dispatch as many tools as concurrency allows
        slots_available = self.max_concurrent_tools - active_count
        if slots_available <= 0 or not state.todo_queue:
            return

        todo_queue = list(state.todo_queue or [])
        dispatched = 0

        while slots_available > 0 and todo_queue:
            action = todo_queue.pop(0)
            contract = get_tool_contract(action.get("tool"))
            if not contract:
                logger.warning("Unknown tool %s, skipping", action.get("tool"))
                continue

            is_allowed, reason = validate_scope_for_tool(contract, action.get("input", {}), run.scope or {})
            if not is_allowed:
                # Auto-correct: if LLM hallucinated a wrong target, rewrite to scope target
                corrected = self._try_autocorrect_target(action, run.scope or {})
                if corrected:
                    is_allowed2, _ = validate_scope_for_tool(contract, corrected.get("input", {}), run.scope or {})
                    if is_allowed2:
                        logger.info("Auto-corrected out-of-scope target → %s", corrected["input"].get("target", ""))
                        action = corrected
                    else:
                        logger.warning("Action blocked (out of scope): %s", reason)
                        self._emit_event(db, run.id, "decision", "WARN", "orchestrator", "Action blocked (out of scope)", {"reason": reason})
                        continue
                else:
                    logger.warning("Action blocked (out of scope): %s", reason)
                    self._emit_event(db, run.id, "decision", "WARN", "orchestrator", "Action blocked (out of scope)", {"reason": reason})
                    continue

            tool_input = dict(action.get("input", {}))
            if action.get("id"):
                tool_input["_action_id"] = action.get("id")

            target_value = tool_input.get("target") or action.get("target") or ""
            tool_request_payload = {
                "tool_name": contract.name,
                "target": target_value,
                "run_id": run.id,
                "tenant_id": resolve_tenant_id(db, str(run.id)),
                "asset_id": None,
                "scope_policy_id": str(run.scope_id) if run.scope_id else None,
                "constraints": tool_input.get("constraints") or {},
                "artifacts": tool_input.get("artifacts") or {},
                "justification": action.get("description") or action.get("reasoning") or "orchestrator_tool_request",
            }

            try:
                tool_request = ToolRequest(**tool_request_payload)
            except Exception as exc:
                logger.warning("ToolRequest validation failed: %s", exc)
                continue

            # Merge original tool_input with validated request to preserve tool-specific fields
            # (e.g., browser_agent needs start_url and goal which aren't in ToolRequest schema)
            execution_input = {**tool_input, **tool_request.model_dump(mode='json')}

            execution = ToolExecution(
                run_id=run.id,
                tool_name=contract.name,
                tool_version=contract.version,
                input=execution_input,
                status=ToolExecutionStatus.REQUESTED,
            )
            db.add(execution)
            db.commit()
            db.refresh(execution)

            run.tool_call_count += 1
            dispatched += 1
            slots_available -= 1

            self._emit_event(
                db,
                run.id,
                "tool.requested",
                "INFO",
                contract.name,
                f"Tool requested: {contract.name}",
                {"tool_execution_id": str(execution.id)},
            )

            tenant_id = resolve_tenant_id(db, str(run.id))
            step_id = tool_input.get("_action_id") or str(execution.id)
            emit_session_event(
                db,
                session_id=str(run.id),
                run_id=str(run.id),
                tenant_id=tenant_id,
                event_type="agent.step.started",
                severity="INFO",
                payload={
                    "step_id": step_id,
                    "tool_name": contract.name,
                    "tool_execution_id": str(execution.id),
                },
                actor="orchestrator",
            )

        state.todo_queue = todo_queue
        db.add(state)
        db.add(run)
        db.commit()

        if dispatched > 0:
            logger.info("Dispatched %d executions (active: %d/%d)", dispatched, active_count + dispatched, self.max_concurrent_tools)

    def _ensure_defaults(self, db: Session, run: Run) -> None:
        updated = False
        if not run.objective:
            run.objective = "Authorized security assessment"
            updated = True
        if run.scope is None and run.scope_id:
            try:
                row = db.execute(sa_text(
                    "SELECT scope_json FROM scopes WHERE id = :sid"
                ), {"sid": str(run.scope_id)}).fetchone()
                if row and row[0]:
                    scope_data = row[0]
                    run.scope = scope_data if isinstance(scope_data, dict) else json.loads(scope_data)
                    updated = True
                    logger.info("Backfilled run.scope from scope record for run %s", run.id)
            except Exception as e:
                logger.warning("Failed to backfill scope for run %s: %s", run.id, e)
        if run.budgets is None:
            # Determine max runtime from project config or environment
            max_runtime_seconds = int(os.getenv("ORCHESTRATOR_MAX_RUNTIME_SECONDS", "3600"))

            # Try to get project-level runtime configuration
            project = None
            if run.project_id:
                from apps.api.models.project import Project
                project = db.query(Project).filter(Project.id == run.project_id).first()

            if project:
                # Use project's max_runtime_minutes if set (NULL = unlimited)
                if project.max_runtime_minutes is not None:
                    max_runtime_seconds = project.max_runtime_minutes * 60
                elif project.default_max_runtime_minutes is not None:
                    max_runtime_seconds = project.default_max_runtime_minutes * 60
                # If both are NULL, this is a bug bounty with unlimited runtime
                elif project.max_runtime_minutes is None and run.program_id:
                    max_runtime_seconds = 0  # 0 = unlimited

            run.budgets = {
                "max_steps": run.max_iterations,
                "max_tool_calls": max(run.max_iterations, 10),
                "max_runtime_seconds": max_runtime_seconds,
                "max_cost_estimate": 0,
                "max_failures": self.max_failures,
            }
            updated = True
        if updated:
            db.add(run)
            db.commit()

    def _get_or_create_state(self, db: Session, run: Run) -> AgentState:
        state = db.query(AgentState).filter(AgentState.run_id == run.id).first()
        if not state:
            state = AgentState(run_id=run.id)
            db.add(state)
            db.commit()
            db.refresh(state)

        if not state.plan and not state.completed_actions:
            state.plan, state.todo_queue = self._bootstrap_plan(db, run)
        elif state.todo_queue is None:
            state.todo_queue = []
            db.add(state)
            db.commit()

        return state

    def _bootstrap_plan(self, db: Session, run: Run) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
        allowlist = extract_allowlist(run.scope or {})
        allowlist = allowlist[: int(os.getenv("ORCHESTRATOR_MAX_TARGETS", "20"))]

        actions: List[Dict[str, Any]] = []
        for target in allowlist:
            url = target if target.startswith("http") else f"https://{target}"
            is_http_target = target.startswith("http")

            # Phase 1: Reconnaissance + Browser exploration
            # HTTP targets (web apps, CTFs): skip amass (no subdomains)
            # Domain targets: full recon suite
            if not is_http_target:
                actions.append({
                    "id": str(uuid.uuid4()),
                    "tool": "amass",
                    "input": {"target": target},
                    "description": f"Enumerate subdomains for {target} (amass)",
                })

            actions.append({
                "id": str(uuid.uuid4()),
                "tool": "httpx",
                "input": {"target": url, "timeout": 30},
                "description": f"Probe HTTP endpoint {url}",
            })
            actions.append({
                "id": str(uuid.uuid4()),
                "tool": "masscan",
                "input": {"target": target, "ports": "80,443,8080,8443", "rate": 500},
                "description": f"Fast port scan (masscan) for {target}",
            })

            # Launch browser agent and crawlers for web targets
            # Includes: explicit URLs, and non-wildcard domains (likely web apps)
            # Excludes: wildcard domains like *.example.com (need subdomain enum first)
            is_browsable = is_http_target or "://" in target or not target.startswith("*.")
            if is_browsable:
                actions.append({
                    "id": str(uuid.uuid4()),
                    "tool": "gospider",
                    "input": {"target": url, "depth": 2},
                    "description": f"Crawl web application at {url} (gospider)",
                })
                actions.append({
                    "id": str(uuid.uuid4()),
                    "tool": "browser_agent",
                    "input": {
                        "goal": "Explore the web application thoroughly: discover all pages, forms, login flows, API endpoints, and interactive features. Document what you find.",
                        "start_url": url,
                    },
                    "description": f"Browser exploration of {url}",
                })

        mode = "autonomous" if self.reasoning_enabled else "static"
        plan = {
            "version": 3,
            "mode": mode,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "objective": run.objective,
            "phases": ["reconnaissance"],
            "reasoning_round": 0,
            "steps": [
                {"tool": action["tool"], "description": action["description"]}
                for action in actions
            ],
        }

        self._emit_event(
            db=db,
            run_id=run.id,
            event_type="decision",
            level="INFO",
            source="orchestrator",
            message=f"Bootstrap: {len(actions)} recon tools (mode={mode}). Next phases decided by strategist.",
        )

        return plan, actions

    def _check_budgets(self, db: Session, run: Run) -> bool:
        budgets = run.budgets or {}
        # Parse JSON string if needed
        if isinstance(budgets, str):
            try:
                budgets = json.loads(budgets)
            except (json.JSONDecodeError, TypeError):
                budgets = {}
        max_steps = budgets.get("max_steps")
        max_tool_calls = budgets.get("max_tool_calls")
        max_runtime_seconds = budgets.get("max_runtime_seconds")

        now = datetime.now(timezone.utc)
        # max_runtime_seconds of 0 = unlimited (used for bug bounty continuous hunting)
        if max_runtime_seconds and max_runtime_seconds > 0 and run.started_at:
            if (now - run.started_at).total_seconds() > max_runtime_seconds:
                self._finalize_run(db, run, RunStatus.FAILED, "runtime_exceeded")
                return True

        if max_steps is not None and run.step_count >= max_steps:
            self._finalize_run(db, run, RunStatus.COMPLETED, "max_steps")
            return True

        if max_tool_calls is not None and run.tool_call_count >= max_tool_calls:
            self._finalize_run(db, run, RunStatus.FAILED, "max_tool_calls")
            return True

        return False

    def _count_active_executions(self, db: Session, run: Run) -> int:
        return (
            db.query(ToolExecution)
            .filter(
                ToolExecution.run_id == run.id,
                ToolExecution.status.in_([ToolExecutionStatus.REQUESTED, ToolExecutionStatus.RUNNING]),
            )
            .count()
        )

    def _check_active_timeouts(self, db: Session, run: Run) -> None:
        active_executions = (
            db.query(ToolExecution)
            .filter(
                ToolExecution.run_id == run.id,
                ToolExecution.status == ToolExecutionStatus.RUNNING,
            )
            .all()
        )
        for active in active_executions:
            if active.started_at:
                timeout_seconds = self._get_tool_timeout(active.tool_name)
                if timeout_seconds and (datetime.now(timezone.utc) - active.started_at).total_seconds() > timeout_seconds:
                    active.status = ToolExecutionStatus.TIMEOUT
                    active.error_detail = f"Tool timeout after {timeout_seconds}s"
                    active.ended_at = datetime.now(timezone.utc)
                    db.add(active)
                    self._emit_event(
                        db,
                        run.id,
                        "tool.timeout",
                        "ERROR",
                        active.tool_name,
                        "Tool execution timed out",
                        {"tool_execution_id": str(active.id)},
                    )
        db.commit()

    def _observe_all_completed(self, db: Session, run: Run, state: AgentState) -> None:
        completed_ids = {
            entry.get("tool_execution_id")
            for entry in (state.completed_actions or [])
            if isinstance(entry, dict)
        }

        executions = (
            db.query(ToolExecution)
            .filter(
                ToolExecution.run_id == run.id,
                ToolExecution.status.in_(_TERMINAL_TOOL_STATUSES),
            )
            .order_by(ToolExecution.created_at.asc())
            .all()
        )

        new_completions = [e for e in executions if str(e.id) not in completed_ids]
        if not new_completions:
            return

        completed = list(state.completed_actions or [])
        tenant_id = resolve_tenant_id(db, str(run.id))

        for execution in new_completions:
            observation = {
                "tool_execution_id": str(execution.id),
                "tool": execution.tool_name,
                "status": execution.status.value,
                "output": execution.output,
                "error_detail": execution.error_detail,
            }

            completed.append({
                "tool_execution_id": str(execution.id),
                "tool": execution.tool_name,
                "status": execution.status.value,
                "observed_at": datetime.now(timezone.utc).isoformat(),
            })

            state.last_observation = observation
            run.step_count += 1

            self._emit_event(
                db,
                run.id,
                "observed",
                "INFO",
                "orchestrator",
                f"Observed tool execution: {execution.tool_name}",
                {"tool_execution_id": str(execution.id), "status": execution.status.value},
            )

            step_id = (execution.input or {}).get("_action_id") or str(execution.id)
            duration_ms = None
            if execution.started_at and execution.ended_at:
                duration_ms = int((execution.ended_at - execution.started_at).total_seconds() * 1000)

            tool_event_type = "tool.call.completed" if execution.status == ToolExecutionStatus.SUCCESS else "tool.call.failed"
            step_event_type = "agent.step.completed" if execution.status == ToolExecutionStatus.SUCCESS else "agent.step.failed"

            emit_session_event(
                db,
                session_id=str(run.id),
                run_id=str(run.id),
                tenant_id=tenant_id,
                event_type=tool_event_type,
                severity="INFO" if execution.status == ToolExecutionStatus.SUCCESS else "ERROR",
                payload={
                    "tool_execution_id": str(execution.id),
                    "tool_name": execution.tool_name,
                    "status": execution.status.value,
                    "duration_ms": duration_ms,
                    "error_detail": execution.error_detail,
                },
                actor="orchestrator",
            )
            emit_session_event(
                db,
                session_id=str(run.id),
                run_id=str(run.id),
                tenant_id=tenant_id,
                event_type=step_event_type,
                severity="INFO" if execution.status == ToolExecutionStatus.SUCCESS else "ERROR",
                payload={
                    "step_id": step_id,
                    "tool_execution_id": str(execution.id),
                    "status": execution.status.value,
                    "duration_ms": duration_ms,
                },
                actor="orchestrator",
            )

        state.completed_actions = completed

        # Check failure threshold — only kill run if majority of tools failed
        # (recon tools often fail on HTTP-only targets; that's expected)
        total = len(completed)
        failures = sum(1 for entry in completed if entry.get("status") != "SUCCESS")
        if total >= 6 and failures > total * 0.75:
            logger.warning("Run %s: %d/%d tools failed (>75%%), marking FAILED", run.id, failures, total)
            self._finalize_run(db, run, RunStatus.FAILED, "tool_failures")

        db.add(state)
        db.add(run)
        db.commit()

    def _reason_next_actions(self, db: Session, run: Run, state: AgentState) -> Optional[List[Dict[str, Any]]]:
        """Call LLM strategist to decide next actions. Returns None if assessment is complete."""
        # Rate-limit strategist calls to avoid Anthropic 429s
        now = time.time()
        elapsed = now - self._last_strategist_call
        if elapsed < self._strategist_min_interval:
            time.sleep(self._strategist_min_interval - elapsed)
        self._last_strategist_call = time.time()

        plan = dict(state.plan or {})
        reasoning_round = plan.get("reasoning_round", 0) + 1

        if reasoning_round > self.max_reasoning_rounds:
            logger.info("Max reasoning rounds (%d) reached for run %s", self.max_reasoning_rounds, run.id)
            self._emit_event(db, run.id, "reasoning", "WARN", "strategist",
                f"Max reasoning rounds ({self.max_reasoning_rounds}) reached, stopping.")
            return None

        # Fetch all completed executions with outputs
        executions = (
            db.query(ToolExecution)
            .filter(
                ToolExecution.run_id == run.id,
                ToolExecution.status.in_(_TERMINAL_TOOL_STATUSES),
            )
            .order_by(ToolExecution.created_at.asc())
            .all()
        )

        # Extract browser agent findings for strategist context
        browser_findings = []
        for ex in executions:
            if ex.tool_name == "browser_agent" and ex.output and isinstance(ex.output, dict):
                findings = ex.output.get("findings", [])
                if findings:
                    browser_findings.extend(findings)

        # Fetch validated findings to provide feedback to strategist
        # Use raw SQL to avoid ORM mapper conflicts between orchestrator and API models
        validated_findings = []
        try:
            rows = db.execute(
                sa_text(
                    "SELECT title, finding_type, category, affected_target, "
                    "validation_status, validator_confidence, severity "
                    "FROM findings WHERE run_id = :run_id"
                ),
                {"run_id": str(run.id)},
            ).fetchall()
            for r in rows:
                validated_findings.append({
                    "title": r[0] or "",
                    "vulnerability_type": r[1] or r[2] or "",
                    "affected_target": r[3] or "",
                    "validation_status": r[4] or "PENDING",
                    "confidence": float(r[5]) if r[5] is not None else 0.5,
                    "severity": r[6] or "INFO",
                })
        except Exception as exc:
            logger.warning("Failed to fetch findings for strategist context: %s", exc)

        # Load cross-run learning: past findings from client_memory
        # This gives agents knowledge of what was found in PREVIOUS runs for this customer
        past_findings = []
        try:
            customer_id = resolve_tenant_id(db, str(run.id))
            if customer_id and customer_id != "unknown":
                mem_row = db.execute(
                    sa_text(
                        "SELECT memory_value FROM client_memory "
                        "WHERE customer_id = :cid AND memory_key = 'past_findings'"
                    ),
                    {"cid": customer_id},
                ).fetchone()
                if mem_row and mem_row[0]:
                    import json
                    mem_val = mem_row[0] if isinstance(mem_row[0], dict) else json.loads(mem_row[0])
                    past_findings = mem_val.get("findings", [])
                    # Exclude findings from the current run (those are in validated_findings already)
                    current_run_id = str(run.id)
                    past_findings = [f for f in past_findings if f.get("run_id") != current_run_id]
                    logger.info("Loaded %d past findings from client_memory for customer %s", len(past_findings), customer_id)
        except Exception as exc:
            logger.warning("Failed to load past findings from client_memory: %s", exc)

        logger.info("Reasoning round %d for run %s (%d completed executions, %d browser findings, %d findings)",
            reasoning_round, run.id, len(executions), len(browser_findings), len(validated_findings))

        strategist_start = time.time()
        result = self._strategist.reason_next_actions(
            objective=run.objective or "Authorized security assessment",
            scope=run.scope or {},
            completed_executions=executions,
            reasoning_round=reasoning_round,
            max_rounds=self.max_reasoning_rounds,
            browser_findings=browser_findings,
            validated_findings=validated_findings,
            past_findings=past_findings,
        )
        strategist_latency_ms = int((time.time() - strategist_start) * 1000)

        # Capture training data (fire-and-forget)
        if self._training_capture:
            try:
                llm_provider = type(self._strategist.llm).__name__ if self._strategist else "unknown"
                llm_model = getattr(self._strategist.llm, "model", "unknown") if self._strategist else "unknown"
                self._training_capture.log_inference(
                    run_id=str(run.id),
                    provider=llm_provider,
                    model=llm_model,
                    system_prompt=result.system_prompt or "(fallback — no LLM call)",
                    messages=[{"role": "user", "content": result.user_prompt or f"Round {reasoning_round} (fallback)"}],
                    response=result.reasoning,
                    latency_ms=strategist_latency_ms,
                    tool_calls=[{"tool": a.get("tool"), "target": a.get("input", {}).get("target", "")} for a in result.actions],
                    reasoning=result.reasoning,
                    context={"phase": result.phase, "round": reasoning_round, "should_stop": result.should_stop},
                )
                for action in result.actions:
                    self._training_capture.log_decision(
                        run_id=str(run.id),
                        chosen_tool=action.get("tool", "unknown"),
                        tool_arguments=action.get("input", {}),
                        reasoning=result.reasoning,
                        state_snapshot={"phase": result.phase, "round": reasoning_round, "completed_tools": len(executions)},
                        available_tools=list(TOOL_CONTRACTS.keys()),
                    )
            except Exception as exc:
                logger.debug("Training data capture failed (non-fatal): %s", exc)

        # Update plan state
        plan["reasoning_round"] = reasoning_round
        plan["last_phase"] = result.phase
        state.plan = plan
        db.add(state)

        # Emit reasoning event for UI
        self._emit_event(db, run.id, "reasoning", "INFO", "strategist",
            f"Round {reasoning_round}: Phase={result.phase}. {result.reasoning}",
            {"actions_count": len(result.actions), "should_stop": result.should_stop, "round": reasoning_round})

        tenant_id = resolve_tenant_id(db, str(run.id))
        emit_session_event(
            db,
            session_id=str(run.id),
            run_id=str(run.id),
            tenant_id=tenant_id,
            event_type="strategist.reasoning",
            severity="INFO",
            payload={
                "round": reasoning_round,
                "phase": result.phase,
                "reasoning": result.reasoning,
                "actions_count": len(result.actions),
                "should_stop": result.should_stop,
            },
            actor="strategist",
        )
        # Also emit as agent.log so the UI shows the strategist's thinking
        action_names = [a.get("tool", "?") for a in result.actions[:10]]
        reasoning_output = (
            f"🧠 Strategist Round {reasoning_round} — Phase: {result.phase}\n"
            f"Reasoning: {result.reasoning}\n"
            f"Actions: {', '.join(action_names)}\n"
            f"Should stop: {result.should_stop}"
        )
        emit_session_event(
            db,
            session_id=str(run.id),
            run_id=str(run.id),
            tenant_id=tenant_id,
            event_type="agent.log",
            severity="INFO",
            payload={
                "agent_id": "strategist",
                "output": reasoning_output,
                "line": reasoning_output,
                "session_event_type": "terminal",
            },
            actor="strategist",
        )
        # Emit strategist session start if first round
        if reasoning_round == 1:
            emit_session_event(
                db,
                session_id=str(run.id),
                run_id=str(run.id),
                tenant_id=tenant_id,
                event_type="agent.session.started",
                severity="INFO",
                payload={
                    "agent_id": "strategist",
                    "session_type": "tool",
                    "tool_name": "strategist",
                },
                actor="strategist",
                allow_duplicate=False,
            )
        db.commit()

        if result.should_stop or not result.actions:
            logger.info("Strategist says stop (round %d): %s", reasoning_round, result.reasoning)
            return None

        logger.info("Strategist recommends %d actions (phase=%s, round=%d)",
            len(result.actions), result.phase, reasoning_round)
        return result.actions

    def _finalize_run(self, db: Session, run: Run, status: RunStatus, reason: str) -> None:
        run.status = status
        run.stop_reason = reason
        run.ended_at = datetime.now(timezone.utc)
        run.completed_at = run.ended_at
        db.add(run)
        db.commit()
        self._emit_event(db, run.id, "status", "INFO", "orchestrator", f"Run {status.value}", {"reason": reason})

        # Auto-generate report on completion
        self._auto_generate_report(db, run)

        # Capture finding outcomes for training data (raw SQL to avoid mapper conflicts)
        if self._training_capture:
            try:
                rows = db.execute(
                    sa_text(
                        "SELECT id, validation_status, severity "
                        "FROM findings WHERE run_id = :run_id"
                    ),
                    {"run_id": str(run.id)},
                ).fetchall()
                run_duration = (run.ended_at - run.started_at).total_seconds() if run.started_at and run.ended_at else None
                for r in rows:
                    self._training_capture.log_outcome(
                        finding_id=str(r[0]),
                        outcome_type="true_positive" if r[1] == "VALIDATED" else "pending",
                        severity_confirmed=r[2] if r[2] else None,
                        time_to_discover_seconds=int(run_duration) if run_duration else None,
                    )
            except Exception as exc:
                logger.debug("Training outcome capture failed (non-fatal): %s", exc)

        tenant_id = resolve_tenant_id(db, str(run.id))
        if status == RunStatus.COMPLETED:
            session_event = "session.completed"
            severity = "INFO"
        elif status in [RunStatus.ABORTED, RunStatus.CANCELED]:
            session_event = "session.canceled"
            severity = "WARN"
        else:
            session_event = "session.failed"
            severity = "ERROR"
        emit_session_event(
            db,
            session_id=str(run.id),
            run_id=str(run.id),
            tenant_id=tenant_id,
            event_type=session_event,
            severity=severity,
            payload={"reason": reason, "status": status.value},
            actor="orchestrator",
            allow_duplicate=False,
        )
        db.commit()
        self._release_run(db, run)

        # Cleanup agent and operator pods for completed run
        try:
            cleanup_run_pods(str(run.id), self.tool_job_namespace)
        except Exception as e:
            logger.warning("Failed to cleanup pods for run %s: %s", run.id, e)

        # v90: Track project effectiveness for smart target allocation
        try:
            self._update_project_effectiveness(db, run)
        except Exception as exc:
            logger.debug("Project effectiveness tracking failed: %s", exc)

        # ── Super Intelligence: Post-Run Evolution Hooks ──────────────────
        # These run after every finalization to drive self-improvement.

        # Tier 1A: Prompt Evolution — collect metrics, trigger evolution if due
        if os.getenv("PROMPT_EVOLUTION_ENABLED", "false").lower() in ("true", "1"):
            try:
                from apps.agentic_orchestrator.prompt_evolution import PromptEvolutionManager
                evolution_mgr = PromptEvolutionManager(db)
                evolution_mgr.collect_run_metrics(str(run.id))
                mutations = evolution_mgr.evolve_if_due()
                if mutations:
                    logger.info("Prompt evolution: %d mutations generated for A/B testing", len(mutations))
            except Exception as exc:
                logger.debug("Prompt evolution failed (non-fatal): %s", exc)

        # Tier 1B: Strategy Genome — report fitness, evolve next generation
        if os.getenv("STRATEGY_GENOME_ENABLED", "false").lower() in ("true", "1"):
            try:
                from apps.unified_agent.strategy_genome import StrategyEvolutionEngine
                strategy_engine = StrategyEvolutionEngine()
                # Fitness data will be collected by the engine from run results
                logger.debug("Strategy genome evolution check for run %s", run.id)
            except Exception as exc:
                logger.debug("Strategy genome evolution failed (non-fatal): %s", exc)

        # Tier 1C: Spawn Trigger Learning — analyze which triggers led to findings
        if os.getenv("SPAWN_TRIGGER_LEARNING_ENABLED", "false").lower() in ("true", "1"):
            try:
                from apps.agentic_orchestrator.spawn_trigger_learner import SpawnTriggerLearner
                trigger_learner = SpawnTriggerLearner(db)
                new_triggers = trigger_learner.learn_new_triggers(str(run.id))
                if new_triggers:
                    logger.info("Spawn trigger learning: %d new triggers proposed", len(new_triggers))
            except Exception as exc:
                logger.debug("Spawn trigger learning failed (non-fatal): %s", exc)

        # Tier 1D: Tool Gap Detection — scan for missing tools
        if os.getenv("TOOL_GAP_DETECTION_ENABLED", "false").lower() in ("true", "1"):
            try:
                from apps.agentic_orchestrator.tool_gap_detector import ToolGapDetector
                gap_detector = ToolGapDetector(db)
                gaps = gap_detector.scan_run_for_gaps(str(run.id))
                if gaps:
                    logger.info("Tool gap detection: %d gaps identified", len(gaps))
            except Exception as exc:
                logger.debug("Tool gap detection failed (non-fatal): %s", exc)

        # Tier 4A: Meta-Optimizer — propose config changes (every N runs)
        if os.getenv("META_OPTIMIZER_ENABLED", "false").lower() in ("true", "1"):
            try:
                from apps.agentic_orchestrator.meta_optimizer import MetaOptimizer
                meta_opt = MetaOptimizer(db)
                if meta_opt.should_run():
                    proposals = meta_opt.propose_changes(meta_opt.analyze_trends())
                    if proposals:
                        logger.info("Meta-optimizer: %d config proposals generated", len(proposals))
            except Exception as exc:
                logger.debug("Meta-optimizer failed (non-fatal): %s", exc)

        # Tier 4C: Self-Benchmark — schedule if overdue
        if os.getenv("SELF_BENCHMARK_ENABLED", "false").lower() in ("true", "1"):
            try:
                from apps.agentic_orchestrator.self_benchmark import SelfBenchmark
                benchmark = SelfBenchmark(db)
                if benchmark.should_run():
                    logger.info("Self-benchmark: scheduling benchmark run")
            except Exception as exc:
                logger.debug("Self-benchmark check failed (non-fatal): %s", exc)

        # Auto-restart: create a new run for the same project/scope (continuous training)
        if os.getenv("ORCHESTRATOR_AUTO_RESTART_RUNS", "false").lower() == "true":
            if status == RunStatus.COMPLETED and reason not in ("kill_switch",):
                try:
                    self._auto_restart_run(db, run)
                except Exception as exc:
                    logger.warning("Auto-restart failed for run %s: %s", run.id, exc)

    def _update_project_effectiveness(self, db: Session, run: Run) -> None:
        """v90: Track per-project validation rate for smart target allocation."""
        project_id = str(run.project_id)
        tenant_id = run.tenant_id
        if not tenant_id:
            return
        # Count findings for this run
        result = db.execute(
            sa_text(
                "SELECT validation_status, COUNT(*) FROM findings "
                "WHERE run_id = :run_id GROUP BY validation_status"
            ),
            {"run_id": str(run.id)},
        )
        counts = dict(result.fetchall())
        validated = counts.get("VALIDATED", 0)
        fp = counts.get("FALSE_POSITIVE", 0)
        total = sum(counts.values())
        # Load existing stats
        row = db.execute(
            sa_text(
                "SELECT memory_value FROM client_memory "
                "WHERE customer_id = :tenant AND memory_key = 'PROJECT_EFFECTIVENESS'"
            ),
            {"tenant": tenant_id},
        ).fetchone()
        stats = {}
        if row and row[0]:
            try:
                stats = row[0] if isinstance(row[0], dict) else json.loads(row[0])
            except (json.JSONDecodeError, TypeError):
                stats = {}
        projects = stats.get("projects", {})
        proj = projects.get(project_id, {"total_runs": 0, "validated": 0, "fp": 0, "total_findings": 0})
        proj["total_runs"] = proj.get("total_runs", 0) + 1
        proj["validated"] = proj.get("validated", 0) + validated
        proj["fp"] = proj.get("fp", 0) + fp
        proj["total_findings"] = proj.get("total_findings", 0) + total
        proj["rate"] = round(proj["validated"] / max(proj["total_findings"], 1), 3)
        projects[project_id] = proj
        stats["projects"] = projects
        # Upsert
        db.execute(
            sa_text(
                "INSERT INTO client_memory (id, customer_id, memory_key, memory_value, created_at, updated_at, last_updated_by_run_id) "
                "VALUES (gen_random_uuid(), :tenant, 'PROJECT_EFFECTIVENESS', :val, NOW(), NOW(), :run_id) "
                "ON CONFLICT (customer_id, memory_key) "
                "DO UPDATE SET memory_value = :val, updated_at = NOW(), last_updated_by_run_id = :run_id"
            ),
            {"tenant": tenant_id, "val": json.dumps(stats), "run_id": str(run.id)},
        )
        db.commit()
        logger.info(
            "Project %s effectiveness: %d runs, %d validated, %d FP, rate=%.1f%%",
            project_id[:8], proj["total_runs"], proj["validated"], proj["fp"], proj["rate"] * 100,
        )

    def _auto_restart_run(self, db: Session, completed_run: Run) -> None:
        """Create a new run for the same project/scope to continue training data generation."""
        project_id = str(completed_run.project_id)
        # v90: Smart allocation — check project effectiveness before restarting
        agent_count = int(os.getenv("AGENTS_PER_RUN", "15"))
        try:
            row = db.execute(
                sa_text(
                    "SELECT memory_value FROM client_memory "
                    "WHERE customer_id = :tenant AND memory_key = 'PROJECT_EFFECTIVENESS'"
                ),
                {"tenant": completed_run.tenant_id},
            ).fetchone()
            if row and row[0]:
                stats = row[0] if isinstance(row[0], dict) else json.loads(row[0])
                proj = stats.get("projects", {}).get(project_id, {})
                total_runs = proj.get("total_runs", 0)
                validated = proj.get("validated", 0)
                if total_runs >= 5 and validated == 0:
                    logger.info(
                        "SKIP auto-restart for project %s — %d runs, 0 validated. Target is likely hardened.",
                        project_id[:8], total_runs,
                    )
                    return
                if total_runs >= 3 and validated == 0:
                    agent_count = min(agent_count, 5)
                    logger.info(
                        "REDUCED agents for project %s — %d runs, 0 validated. Trying with %d agents.",
                        project_id[:8], total_runs, agent_count,
                    )
        except Exception as exc:
            logger.debug("Smart allocation lookup failed: %s", exc)

        new_run_id = uuid.uuid4()
        short_id = str(new_run_id)[:8].upper()
        db.execute(
            sa_text(
                "INSERT INTO runs (id, short_id, project_id, tenant_id, scope_id, policy_version, "
                "status, objective, scope, budgets, step_count, tool_call_count, "
                "iteration_count, max_iterations, target_agent_count, created_at, created_by) "
                "VALUES (:id, :short_id, :project_id, :tenant_id, :scope_id, :policy_version, "
                ":status, :objective, :scope, :budgets, 0, 0, 0, 100, :agent_count, NOW(), :created_by)"
            ),
            {
                "id": str(new_run_id),
                "short_id": short_id,
                "project_id": project_id,
                "tenant_id": completed_run.tenant_id,
                "scope_id": str(completed_run.scope_id),
                "policy_version": completed_run.policy_version or "1.0",
                "status": "CREATED",
                "objective": completed_run.objective or "Authorized security assessment - continuous training",
                "scope": json.dumps(completed_run.scope) if completed_run.scope else None,
                "budgets": json.dumps(completed_run.budgets) if completed_run.budgets else None,
                "agent_count": agent_count,
                "created_by": "orchestrator-auto",
            },
        )
        db.commit()
        logger.info("Auto-restarted: created new run %s for project %s (agents=%d, previous: %s)",
                     new_run_id, project_id[:8], agent_count, completed_run.id)

    def _try_autocorrect_target(self, action: Dict[str, Any], scope: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Try to auto-correct an out-of-scope target by substituting the scope's primary target.

        When the LLM hallucinates a target like example.com but the scope has a real target,
        rewrite the action's target to use the scope's primary domain while preserving the path.
        """
        from urllib.parse import urlparse, urlunparse
        targets = extract_allowlist(scope)
        if not targets or len(targets) == 0:
            return None

        primary_target = targets[0]  # Use first (highest priority) target
        action_input = action.get("input", {})
        original_target = action_input.get("target", "")
        if not original_target:
            return None

        # Parse the original target to extract path
        try:
            parsed = urlparse(original_target if "://" in original_target else f"https://{original_target}")
            path = parsed.path or ""
            # Reconstruct with scope target
            if "://" in primary_target:
                new_target = primary_target.rstrip("/") + path
            else:
                new_target = f"https://{primary_target.rstrip('/')}{path}"
        except Exception:
            new_target = primary_target

        corrected = dict(action)
        corrected["input"] = dict(action_input)
        corrected["input"]["target"] = new_target
        return corrected

    def _emit_event(
        self,
        db: Session,
        run_id: uuid.UUID,
        event_type: str,
        level: str,
        source: str,
        message: str,
        data: Optional[Dict[str, Any]] = None,
    ) -> None:
        # Write to run_events table
        event = RunEvent(
            run_id=run_id,
            event_type=event_type,
            level=level,
            source=source,
            message=message,
            data=data,
        )
        db.add(event)
        db.commit()

        # Also emit canonical session log event
        try:
            tenant_id = resolve_tenant_id(db, str(run_id))
            emit_session_event(
                db,
                session_id=str(run_id),
                run_id=str(run_id),
                tenant_id=tenant_id,
                event_type="agent.log",
                severity=level,
                payload={
                    "agent_id": "orchestrator",
                    "message": message,
                    "output": message,
                    "line": message,
                    "source": source,
                    "event_type": event_type,
                    "data": data,
                    "session_event_type": "terminal",
                },
                actor="orchestrator",
            )
            db.commit()
        except Exception:
            db.rollback()

        # Also send to telemetry API for SSE streaming
        self._send_log_event(str(run_id), event_type, level, source, message, data)

    def _send_log_event(
        self,
        run_id: str,
        event_type: str,
        level: str,
        source: str,
        message: str,
        data: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Send log event to telemetry API for SSE streaming."""
        if not self.control_plane_url:
            return
        try:
            url = f"{self.control_plane_url}/api/telemetry/logs"
            payload = {
                "events": [{
                    "run_id": run_id,
                    "agent_id": "orchestrator",
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "level": level,
                    "channel": "orchestrator",
                    "source": source,
                    "message": f"[{event_type}] {message}",
                    "meta": data,
                }]
            }
            resp = requests.post(
                url,
                json=payload,
                headers={"X-Internal-Token": self.internal_token},
                timeout=5,
            )
            if resp.status_code != 200:
                logger.warning("Failed to send log event: %s", resp.text[:200])
        except Exception as e:
            logger.warning("Error sending log event: %s", e)

    @staticmethod
    def _extract_allowed_cidrs(scope_json: Optional[Dict[str, Any]]) -> list[str]:
        if not scope_json:
            return []
        targets_raw = scope_json.get("targets", []) or []
        assets_raw = scope_json.get("assets", []) or []
        values: list[str] = []
        for item in targets_raw + assets_raw:
            if isinstance(item, dict):
                value = item.get("value") or item.get("target") or item.get("host")
                if value:
                    values.append(str(value))
            elif isinstance(item, str):
                values.append(item)

        cidrs: list[str] = []
        for value in values:
            value = value.strip()
            try:
                if "/" in value:
                    ipaddress.ip_network(value, strict=False)
                    cidrs.append(value)
                else:
                    ip_val = ipaddress.ip_address(value)
                    cidrs.append(f"{ip_val}/32")
            except ValueError:
                continue
        return cidrs

    def _ensure_agent_pod(self, run: Run) -> None:
        """Ensure the target number of agent pods are running for this run.

        Spawns ``run.target_agent_count`` agents (default from env
        AGENTS_PER_RUN, typically 15).  Each agent independently polls
        for REQUESTED ToolExecutions and executes them in parallel.
        """
        run_id_str = str(run.id)

        # Determine target agent count from DB column or env default
        target_agents = int(os.getenv("AGENTS_PER_RUN", "15"))
        if hasattr(run, "target_agent_count") and run.target_agent_count:
            target_agents = run.target_agent_count
        # v90: Depth mode — cap agent count for deeper engagement
        if os.getenv("DEPTH_MODE", "false").lower() == "true":
            depth_cap = int(os.getenv("DEPTH_MODE_AGENTS", "10"))
            target_agents = min(target_agents, depth_cap)

        # Count already-launched agents for this run
        launched_key_prefix = f"{run_id_str}:"
        existing_count = sum(1 for k in self._agent_pods if k == run_id_str or k.startswith(launched_key_prefix))

        if existing_count >= target_agents and run_id_str in self._operator_pods:
            return  # Already at target

        try:
            env_vars = {
                "RUN_ID": run_id_str,
                "CONTROL_PLANE_INTERNAL_URL": self.control_plane_url or "",
                "CONTROL_PLANE_API_URL": self.control_plane_url or "",
                "INTERNAL_SERVICE_TOKEN": self.internal_token,
                "PYTHONUNBUFFERED": "1",
                # Use legacy ToolExecution polling (orchestrator creates ToolExecutions, not V2 tasks)
                "USE_V2_TASKS": "false",
                # LLM Configuration
                "VEXT_LLM_PROVIDER": os.getenv("VEXT_LLM_PROVIDER", ""),
                "VEXT_LLM_FALLBACK": os.getenv("VEXT_LLM_FALLBACK", ""),
                # Ollama / local LLM
                "VEXT_OLLAMA_URL": os.getenv("VEXT_OLLAMA_URL", ""),
                "VEXT_LOCAL_LLM_MODEL": os.getenv("VEXT_LOCAL_LLM_MODEL", ""),
                "VEXT_OLLAMA_TIMEOUT": os.getenv("VEXT_OLLAMA_TIMEOUT", "120"),
                # Anthropic (Claude)
                "ANTHROPIC_API_KEY": os.getenv("ANTHROPIC_API_KEY", ""),
                "ANTHROPIC_MODEL": os.getenv("ANTHROPIC_MODEL", ""),
                # T1: vLLM brain / vext-security-v1 (agent execution)
                "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY", "sk-dummy"),
                "OPENAI_BASE_URL": os.getenv("OPENAI_BASE_URL", ""),
                "OPENAI_MODEL": os.getenv("OPENAI_MODEL", "vext-security-v1"),
                "VEXT_MODEL_NAME": os.getenv("VEXT_MODEL_NAME", "vext-security-v1"),
                # T2a/T2b: DeepSeek self-hosted for agent-side strategic calls
                "VLLM_DEEPSEEK_URL": os.getenv("VLLM_DEEPSEEK_URL", ""),
                "VLLM_DEEPSEEK_MODEL": os.getenv("VLLM_DEEPSEEK_MODEL", ""),
                "VLLM_DEEPSEEK_R1_URL": os.getenv("VLLM_DEEPSEEK_R1_URL", ""),
                "VLLM_DEEPSEEK_R1_MODEL": os.getenv("VLLM_DEEPSEEK_R1_MODEL", ""),
                # No proxy — agents use direct internet access for all targets
                # Browser timeouts for slow external sites
                "BROWSER_NAV_TIMEOUT_MS": os.getenv("BROWSER_NAV_TIMEOUT_MS", "60000"),
                "BROWSER_SECONDARY_NAV_TIMEOUT_MS": os.getenv("BROWSER_SECONDARY_NAV_TIMEOUT_MS", "45000"),
                "BROWSER_ACTION_TIMEOUT_MS": os.getenv("BROWSER_ACTION_TIMEOUT_MS", "10000"),
            }

            # Spawn agents up to target count
            agents_to_spawn = target_agents - existing_count
            if agents_to_spawn > 0:
                logger.info(
                    "Spawning %d agent pods for run %s (target=%d, existing=%d)",
                    agents_to_spawn, run_id_str[:8], target_agents, existing_count,
                )
            for i in range(existing_count, existing_count + agents_to_spawn):
                try:
                    job_name = launch_agent_pod(
                        run_id=run_id_str,
                        namespace=self.tool_job_namespace,
                        image=self.agent_pod_image,
                        env_vars=env_vars,
                        agent_index=i,
                    )
                    agent_key = run_id_str if i == 0 else f"{run_id_str}:{i}"
                    self._agent_pods[agent_key] = job_name
                except Exception as exc:
                    logger.error("Failed to spawn agent %d for run %s: %s", i, run_id_str[:8], exc)

            # Operator pod removed — all agents use autonomous mode
        except Exception as exc:
            logger.error("Failed to launch agent pods for run %s: %s", run_id_str, exc)

    def _auto_generate_report(self, db: Session, run: Run) -> None:
        """Generate a comprehensive report on run finalization."""
        try:
            run_id = str(run.id)
            # Collect all tool executions
            tool_execs = (
                db.query(ToolExecution)
                .filter(ToolExecution.run_id == run.id)
                .order_by(ToolExecution.created_at.asc())
                .all()
            )

            state = db.query(AgentState).filter(AgentState.run_id == run.id).first()

            # Build report data
            succeeded = [e for e in tool_execs if e.status == ToolExecutionStatus.SUCCESS]
            failed = [e for e in tool_execs if e.status != ToolExecutionStatus.SUCCESS]

            # Extract all browser findings
            browser_findings = []
            for ex in tool_execs:
                if ex.tool_name == "browser_agent" and ex.output and isinstance(ex.output, dict):
                    browser_findings.extend(ex.output.get("findings", []))

            # Persist browser findings to the findings table so they appear in the UI
            self._persist_browser_findings(db, run, browser_findings)

            # Persist CLI tool findings (nuclei, nikto, etc.) to the findings table
            self._persist_tool_findings(db, run, tool_execs)

            # Build tool results summary
            tool_summaries = []
            for ex in tool_execs:
                summary = {
                    "tool": ex.tool_name,
                    "status": ex.status.value,
                    "target": (ex.input or {}).get("target", ""),
                }
                if ex.started_at and ex.ended_at:
                    summary["duration_sec"] = round((ex.ended_at - ex.started_at).total_seconds(), 1)
                if ex.output and isinstance(ex.output, dict):
                    # Extract key findings from output
                    out_str = json.dumps(ex.output)
                    summary["output_size"] = len(out_str)
                    summary["output_preview"] = out_str[:500]
                if ex.error_detail:
                    summary["error"] = ex.error_detail[:200]
                tool_summaries.append(summary)

            plan = state.plan if state else {}
            report_json = {
                "run_id": run_id,
                "status": run.status.value,
                "stop_reason": run.stop_reason,
                "started_at": run.started_at.isoformat() if run.started_at else None,
                "ended_at": run.ended_at.isoformat() if run.ended_at else None,
                "duration_sec": round((run.ended_at - run.started_at).total_seconds(), 1) if run.started_at and run.ended_at else None,
                "objective": run.objective,
                "scope": run.scope,
                "stats": {
                    "total_tools": len(tool_execs),
                    "succeeded": len(succeeded),
                    "failed": len(failed),
                    "step_count": run.step_count,
                    "tool_call_count": run.tool_call_count,
                    "reasoning_rounds": (plan or {}).get("reasoning_round", 0),
                    "browser_findings": len(browser_findings),
                },
                "tool_executions": tool_summaries,
                "browser_findings": browser_findings[:50],
                "plan": {
                    "mode": (plan or {}).get("mode"),
                    "last_phase": (plan or {}).get("last_phase"),
                    "reasoning_rounds": (plan or {}).get("reasoning_round", 0),
                },
            }

            # Store report as a RunEvent for easy retrieval
            self._emit_event(
                db, run.id, "report.generated", "INFO", "orchestrator",
                f"Run report: {len(succeeded)}/{len(tool_execs)} tools succeeded, "
                f"{len(browser_findings)} browser findings",
                report_json,
            )

            # Also try to call the report generation API endpoint for PDF
            if self.control_plane_url and self.internal_token:
                try:
                    import requests as req
                    # Generate PDF report
                    resp = req.post(
                        f"{self.control_plane_url}/api/v1/reports/{run_id}/generate",
                        params={"format": "pdf"},
                        headers={"X-Internal-Token": self.internal_token},
                        timeout=60,  # PDF generation can take time
                    )
                    if resp.ok:
                        report_data = resp.json()
                        logger.info("PDF report generated for run %s: %s", run_id, report_data.get("download_url"))
                    else:
                        logger.warning("Report generation API returned %s: %s", resp.status_code, resp.text[:200])
                except Exception as e:
                    logger.warning("Failed to call report generation API: %s", e)

            logger.info("Report auto-generated for run %s: %d tools, %d browser findings",
                run_id, len(tool_execs), len(browser_findings))

            # Log outcome for self-learning
            try:
                from eval.outcome_logger import log_run_outcome
                log_run_outcome(
                    run_id=run_id,
                    status=run.status.value,
                    objective=run.objective or "",
                    scope_targets=extract_allowlist(run.scope or {}),
                    tool_executions=tool_summaries,
                    browser_findings=browser_findings,
                    reasoning_rounds=(plan or {}).get("reasoning_round", 0),
                    duration_sec=report_json.get("duration_sec"),
                )
            except Exception as e:
                logger.debug("Outcome logging skipped: %s", e)

        except Exception as exc:
            logger.warning("Auto-report generation failed for run %s: %s", run.id, exc)

    def _persist_browser_findings(self, db: Session, run: Run, browser_findings: List[Dict[str, Any]]) -> None:
        """Persist browser agent findings to the findings table via API for UI visibility."""
        if not browser_findings:
            logger.debug("No browser findings to persist for run %s", run.id)
            return

        if not self.control_plane_url:
            logger.error(
                "CONTROL_PLANE_INTERNAL_URL not configured - cannot persist %d browser findings for run %s. "
                "Set CONTROL_PLANE_INTERNAL_URL environment variable.",
                len(browser_findings), run.id
            )
            return

        if not self.internal_token:
            logger.error(
                "INTERNAL_SERVICE_TOKEN not configured - cannot persist %d browser findings for run %s. "
                "Set INTERNAL_SERVICE_TOKEN environment variable.",
                len(browser_findings), run.id
            )
            return

        # Extract scope allowlist for finding validation
        allowlist = extract_allowlist(run.scope or {})
        logger.debug("Scope allowlist for finding validation: %s", allowlist)

        CATEGORY_MAP = {
            "sqli": "INJECTION", "xss_reflected": "INJECTION", "xss_stored": "INJECTION",
            "xss_dom": "INJECTION", "command_injection": "INJECTION", "ssrf": "INJECTION",
            "file_upload": "INJECTION", "path_traversal": "INJECTION",
            "idor": "AUTHZ", "broken_access_control": "AUTHZ", "privilege_escalation": "AUTHZ",
            "default_credentials": "AUTHZ", "weak_auth": "AUTHZ", "username_enumeration": "AUTHZ",
            "csrf": "AUTHZ", "session_fixation": "AUTHZ", "weak_session": "AUTHZ",
            "missing_security_headers": "CONFIG", "security_misconfiguration": "CONFIG",
            "directory_listing": "CONFIG", "insecure_cookies": "CONFIG",
            "outdated_component": "CONFIG", "known_cve": "CONFIG",
            "information_disclosure": "EXPOSURE", "sensitive_data_exposure": "EXPOSURE",
            "cleartext_credentials": "EXPOSURE",
        }

        headers = {"X-Internal-Token": self.internal_token}
        persisted = 0

        skipped_out_of_scope = 0
        for finding in browser_findings:
            try:
                # Extract the affected target from the finding
                affected_target = finding.get("endpoint") or finding.get("url") or ""

                # Validate finding is in scope (skip proxy/infrastructure findings)
                if allowlist and affected_target:
                    if not is_target_allowed(affected_target, allowlist):
                        logger.debug(
                            "Skipping out-of-scope finding: %s (target: %s not in %s)",
                            finding.get("type"), affected_target, allowlist
                        )
                        skipped_out_of_scope += 1
                        continue

                finding_type = finding.get("type", "unknown")

                # Skip "extracted_content" findings - these are raw page dumps, not vulnerabilities
                # The browser agent creates these when using the "extract" action
                if finding_type == "extracted_content":
                    logger.debug("Skipping extracted_content finding (not a vulnerability)")
                    continue

                severity_str = (finding.get("severity") or "info").upper()
                if severity_str not in ("INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"):
                    severity_str = "INFO"
                category = CATEGORY_MAP.get(finding_type, "OTHER")

                title = finding.get("detail") or finding.get("title") or f"{finding_type} finding"
                if len(title) > 200:
                    title = title[:197] + "..."

                description = finding.get("detail") or finding.get("description") or title
                evidence = finding.get("evidence") or ""
                compliance = finding.get("compliance") or []
                screenshot_url = finding.get("screenshot") or finding.get("screenshot_url") or ""

                description_md = f"**Type:** {finding_type}\n\n{description}"
                if evidence:
                    description_md += f"\n\n**Evidence:** {evidence}"
                if compliance:
                    description_md += f"\n\n**Compliance:** {', '.join(str(c) for c in compliance)}"

                payload = {
                    "title": title,
                    "severity": severity_str,
                    "category": category,
                    "finding_type": finding_type,  # Granular type for grader matching (sqli, xss_reflected, etc.)
                    "affected_target": affected_target or "unknown",
                    "description_md": description_md,
                    "created_by": "browser_agent",
                }

                # Include screenshot URL if available
                if screenshot_url:
                    payload["screenshot_url"] = screenshot_url

                resp = requests.post(
                    f"{self.control_plane_url}/api/v1/runs/{run.id}/findings",
                    headers=headers,
                    json=payload,
                    timeout=10,
                )
                if resp.ok:
                    persisted += 1
                else:
                    logger.debug("Finding persist failed (%s): %s", resp.status_code, resp.text[:100])
            except Exception as e:
                logger.debug("Failed to persist finding: %s", e)

        if persisted or skipped_out_of_scope:
            logger.info(
                "Persisted %d/%d browser findings for run %s (skipped %d out-of-scope)",
                persisted, len(browser_findings), run.id, skipped_out_of_scope
            )

    def _persist_tool_findings(self, db: Session, run: Run, tool_execs: List[ToolExecution]) -> None:
        """Parse CLI tool output (nuclei, nikto, httpx, etc.) and create Finding records."""
        if not self.control_plane_url or not self.internal_token:
            logger.debug("Cannot persist tool findings: missing control plane URL or token")
            return

        allowlist = extract_allowlist(run.scope or {})
        headers = {"X-Internal-Token": self.internal_token}
        persisted = 0
        seen_titles = set()  # Deduplicate

        for ex in tool_execs:
            if not ex.output or not isinstance(ex.output, dict):
                continue
            stdout = ex.output.get("stdout", "")
            if not stdout or len(stdout) < 10:
                continue

            findings_data = []

            if ex.tool_name == "nuclei":
                findings_data = self._parse_nuclei_findings(stdout, ex)
            elif ex.tool_name == "nikto":
                findings_data = self._parse_nikto_findings(stdout, ex)
            elif ex.tool_name == "httpx":
                findings_data = self._parse_httpx_findings(stdout, ex)

            for f in findings_data:
                # Deduplicate by title
                dedup_key = f"{f['title']}|{f.get('affected_target', '')}"
                if dedup_key in seen_titles:
                    continue
                seen_titles.add(dedup_key)

                # Validate in scope
                affected = f.get("affected_target", "")
                if allowlist and affected and not is_target_allowed(affected, allowlist):
                    continue

                try:
                    resp = requests.post(
                        f"{self.control_plane_url}/api/v1/runs/{run.id}/findings",
                        headers=headers,
                        json=f,
                        timeout=10,
                    )
                    if resp.ok:
                        persisted += 1
                    else:
                        logger.debug("Tool finding persist failed (%s): %s", resp.status_code, resp.text[:100])
                except Exception as e:
                    logger.debug("Failed to persist tool finding: %s", e)

        if persisted:
            logger.info("Persisted %d CLI tool findings for run %s", persisted, run.id)

    def _parse_nuclei_findings(self, stdout: str, ex: ToolExecution) -> List[Dict[str, Any]]:
        """Parse nuclei JSONL output into finding payloads."""
        findings = []
        target = (ex.input or {}).get("target", "unknown")

        for line in stdout.strip().split("\n"):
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

            findings.append({
                "title": title,
                "severity": severity,
                "category": category,
                "finding_type": template_id or "nuclei",
                "affected_target": matched_at or target,
                "description_md": description_md,
                "created_by": "nuclei",
            })

        return findings

    def _parse_nikto_findings(self, stdout: str, ex: ToolExecution) -> List[Dict[str, Any]]:
        """Parse nikto plaintext output into finding payloads."""
        findings = []
        target = (ex.input or {}).get("target", "unknown")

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
            # Skip informational lines that aren't findings
            if "No CGI Directories" in line or "items checked" in line:
                continue

            detail = line.lstrip("+ ").strip()
            if not detail or len(detail) < 10:
                continue

            # Determine severity/category based on content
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

            # Extract path if present (nikto format: "/path: description")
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
            # Extract reference URLs from nikto output
            if "See:" in detail:
                ref_start = detail.index("See:")
                ref = detail[ref_start + 4:].strip()
                description_md += f"\n\n**Reference:** {ref}"

            findings.append({
                "title": title,
                "severity": severity,
                "category": category,
                "finding_type": finding_type,
                "affected_target": affected_target,
                "description_md": description_md,
                "created_by": "nikto",
            })

        return findings

    def _parse_httpx_findings(self, stdout: str, ex: ToolExecution) -> List[Dict[str, Any]]:
        """Parse httpx output for interesting findings (redirects, tech detection, etc.)."""
        findings = []
        target = (ex.input or {}).get("target", "unknown")
        lines = stdout.strip().split("\n")

        for line in lines:
            line_lower = line.lower()
            # Detect open redirects, interesting status codes, tech stacks
            if "redirect" in line_lower and ("open" in line_lower or "location:" in line_lower):
                findings.append({
                    "title": f"Potential redirect detected: {line[:150]}",
                    "severity": "LOW",
                    "category": "CONFIG",
                    "finding_type": "open_redirect",
                    "affected_target": target,
                    "description_md": f"**Scanner:** httpx\n\n{line}\n\n**Target:** {target}",
                    "created_by": "httpx",
                })

        return findings

    def _get_tool_timeout(self, tool_name: str) -> Optional[int]:
        contract = get_tool_contract(tool_name)
        if contract:
            return contract.timeout_sec
        return None
