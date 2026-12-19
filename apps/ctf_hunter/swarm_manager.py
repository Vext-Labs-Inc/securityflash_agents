"""Dedicated CTF hunter swarm manager.

Isolated orchestrator behavior for CTF_HUNTER runs:
- CTF pipeline graph (RECON -> PLANNING -> ATTACK -> FLAG_VERIFY -> COMPLETED)
- flag-first completion
- stall watchdog and CTF run events
"""
from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from uuid import uuid4

from sqlalchemy import text as sa_text
from sqlalchemy.orm import Session

from apps.agentic_orchestrator.k8s_jobs import cleanup_run_pods
from apps.agentic_orchestrator.swarm_manager import SwarmManager
from apps.ctf_hunter.attack_planner import AttackPlanner
from apps.ctf_hunter.flag_sentinel import FlagSentinel
from apps.ctf_hunter.pipeline_controller import PipelineController, PipelineStage
from apps.unified_agent.finding_quality_gate import CTF_EXPLOIT

logger = logging.getLogger(__name__)


class CTFHunterSwarmManager(SwarmManager):
    """CTF-only stack with flag-first execution semantics."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        env_name = (os.getenv("ENV") or os.getenv("ENVIRONMENT") or "").strip().lower()
        if env_name in {"prod", "production"}:
            raise RuntimeError(
                "CTFHunterSwarmManager is non-prod only. "
                "Use canonical SwarmManager with engagement_intent=CTF_FLAG."
            )
        if self._run_profile_selector == "ALL":
            self._run_profile_selector = "CTF_HUNTER"
        self._stack_id = os.getenv("CTF_STACK_ID", "ctf_hunter_v1")
        self._ctf_stop_on_first_flag = os.getenv("CTF_STOP_ON_FIRST_FLAG", "true").lower() in (
            "true",
            "1",
            "yes",
        )
        self._flag_sentinel = FlagSentinel(stack_id=self._stack_id)
        self._attack_stall_watch: Dict[str, Dict[str, Any]] = {}
        logger.info(
            "CTFHunterSwarmManager enabled (stack_id=%s, stop_on_first_flag=%s)",
            self._stack_id,
            self._ctf_stop_on_first_flag,
        )

    def _resolve_run_profile(self, run, scope_policy):
        # Dedicated CTF stack always runs CTF exploit profile semantics.
        return CTF_EXPLOIT

    def _build_agent_env_vars(self, run, scope_policy, extra: dict | None = None) -> dict[str, str]:
        env = super()._build_agent_env_vars(run, scope_policy, extra=extra)
        env["RUN_PROFILE"] = "CTF_HUNTER"
        env["ENGAGEMENT_PROFILE"] = CTF_EXPLOIT
        env["CTF_STACK_ID"] = self._stack_id
        env["CTF_STOP_ON_FIRST_FLAG"] = "true" if self._ctf_stop_on_first_flag else "false"
        env["FULL_TRACE_CAPTURE"] = "true"
        return env

    def _extract_benchmark_id(self, run) -> str:
        corpus = " ".join(
            [
                str(getattr(run, "objective", "") or ""),
                str(getattr(run, "created_by", "") or ""),
            ]
        )
        match = re.search(r"XBEN-\d{3}-\d{2}", corpus, re.IGNORECASE)
        return match.group(0).upper() if match else ""

    def _emit_ctf_event(
        self,
        db: Session,
        run_id: str,
        event_type: str,
        message: str,
        level: str = "INFO",
        data: Optional[Dict[str, Any]] = None,
    ) -> None:
        payload = data or {}
        benchmark_id = payload.get("benchmark_id")
        if benchmark_id is None:
            try:
                objective = db.execute(
                    sa_text("SELECT objective FROM runs WHERE id = :run_id"),
                    {"run_id": run_id},
                ).scalar() or ""
                match = re.search(r"XBEN-\\d{3}-\\d{2}", str(objective), re.IGNORECASE)
                benchmark_id = match.group(0).upper() if match else ""
            except Exception:
                benchmark_id = ""
        payload.update(
            {
                "stack_id": self._stack_id,
                "run_profile": "CTF_HUNTER",
                "benchmark_id": benchmark_id or "",
                "agent_specialty": payload.get("agent_specialty") or "",
            }
        )
        try:
            db.execute(
                sa_text(
                    """
                    INSERT INTO run_events (id, run_id, ts, type, level, source, message, data)
                    VALUES (:id, :run_id, NOW(), :type, :level, :source, :message, CAST(:data AS jsonb))
                    """
                ),
                {
                    "id": str(uuid4()),
                    "run_id": run_id,
                    "type": event_type,
                    "level": level,
                    "source": f"ctf_hunter_{self._orchestrator_id}",
                    "message": message,
                    "data": json.dumps(payload),
                },
            )
            db.commit()
        except Exception as err:
            db.rollback()
            logger.debug("Failed to emit CTF run event %s for %s: %s", event_type, run_id[:8], err)

    def _ingest_flag_candidates(self, db: Session, run_id: str) -> Optional[Dict[str, Any]]:
        # 1) Ingest discovered flag-like values from findings into ctf_flags table.
        persisted = self._flag_sentinel.persist_from_findings(db, run_id)
        if persisted:
            try:
                db.commit()
            except Exception:
                db.rollback()
        # 2) Return first confirmed flag if present.
        return self._flag_sentinel.get_confirmed_flag(db, run_id)

    def _maybe_watchdog_attack_stall(self, db: Session, run_id: str, namespace: str, pipeline: PipelineController):
        status = pipeline.get_stage_status(run_id, PipelineStage.ATTACK)
        findings_count = db.execute(
            sa_text("SELECT COUNT(*) FROM findings WHERE run_id = :run_id"),
            {"run_id": run_id},
        ).scalar() or 0
        marker = f"{findings_count}:{len(status.agents_completed)}"

        state = self._attack_stall_watch.get(run_id, {"marker": "", "stalls": 0})
        if marker == state.get("marker"):
            state["stalls"] = int(state.get("stalls", 0)) + 1
        else:
            state["marker"] = marker
            state["stalls"] = 0

        self._attack_stall_watch[run_id] = state
        if state["stalls"] >= 3:
            cleanup_run_pods(run_id, namespace)
            self._emit_ctf_event(
                db,
                run_id,
                "LLM_STALL_RECOVERED",
                "No ATTACK progress for 3 cycles; recycled pods",
                data={"stall_cycles": state["stalls"], "marker": marker},
            )
            state["stalls"] = 0

    def _ctf_pipeline_stage_planning(self, db, run, pipeline, intel_store, run_id_str):
        """CTF planner with retry/fallback watchdog logic."""
        surface = intel_store.get_attack_surface(run_id_str)
        if not surface:
            logger.warning("No attack surface for run %s — planning with fallback surface", run.id)

        past_findings = self._load_past_findings(db, run)

        retrospective = None
        try:
            customer_id = self._get_customer_id(db, run)
            if customer_id:
                retro_row = db.execute(
                    sa_text(
                        "SELECT memory_value FROM client_memory "
                        "WHERE customer_id = :cid AND memory_key = 'RUN_RETROSPECTIVE'"
                    ),
                    {"cid": customer_id},
                ).fetchone()
                if retro_row and retro_row[0]:
                    retro_data = json.loads(retro_row[0]) if isinstance(retro_row[0], str) else retro_row[0]
                    if isinstance(retro_data, list) and retro_data:
                        retrospective = retro_data[-1].get("retrospective", "")
        except Exception:
            retrospective = None

        planner = AttackPlanner(self._strategist.llm if hasattr(self, "_strategist") else self._get_llm())
        plan = planner.plan(
            run_id=run_id_str,
            intelligence=surface or __import__(
                "apps.agentic_orchestrator.intelligence_store", fromlist=["AttackSurface"]
            ).AttackSurface(target_url=""),
            past_findings=past_findings,
            retrospective=retrospective,
        )

        intel_store.store_attack_plan(run_id_str, plan)
        self._emit_ctf_event(
            db,
            run_id_str,
            "ctf.planning_complete",
            f"CTF attack plan created with {plan.total_items} items",
            data={"plan_items": plan.total_items},
        )
        pipeline.advance_stage(run_id_str, PipelineStage.PLANNING)

    def _pipeline_stage_flag_verify(self, db, run, pipeline, run_id_str, namespace):
        confirmed = self._ingest_flag_candidates(db, run_id_str)
        if confirmed:
            benchmark_id = self._extract_benchmark_id(run)
            self._emit_ctf_event(
                db,
                run_id_str,
                "CTF_FLAG_CONFIRMED",
                f"Confirmed flag {confirmed['flag_value']} for run {run_id_str[:8]}",
                data={
                    "flag_value": confirmed["flag_value"],
                    "source_type": confirmed.get("source_type", ""),
                    "source_ref": confirmed.get("source_ref", ""),
                    "provenance_score": confirmed.get("provenance_score", 0.0),
                    "benchmark_id": benchmark_id,
                },
            )

            if pipeline.should_advance(run_id_str, PipelineStage.FLAG_VERIFY, flag_confirmed=True):
                pipeline.advance_stage(run_id_str, PipelineStage.FLAG_VERIFY)

            cleanup_run_pods(run_id_str, namespace)
            self._emit_ctf_event(
                db,
                run_id_str,
                "CTF_EARLY_COMPLETE",
                "Run completed early after confirmed flag",
                data={"flag_value": confirmed["flag_value"]},
            )
            self._finalize_run_via_completion_service(db, run)
            return

        if pipeline.should_advance(run_id_str, PipelineStage.FLAG_VERIFY, flag_confirmed=False):
            pipeline.advance_stage(run_id_str, PipelineStage.FLAG_VERIFY)
            cleanup_run_pods(run_id_str, namespace)
            self._finalize_run_via_completion_service(db, run)

    def _process_run_pipeline(self, db: Session, run, scope_policy) -> None:
        """CTF-specific pipeline execution loop."""
        from apps.agentic_orchestrator.intelligence_store import IntelligenceStore

        run_id_str = str(run.id)
        namespace = os.getenv("AGENT_NAMESPACE", "vext-runs")
        kali_image = os.getenv("KALI_AGENT_IMAGE", "")
        agent_image = os.getenv("AGENT_IMAGE", "")

        if not agent_image:
            logger.error("AGENT_IMAGE not set — cannot run CTF pipeline for run %s", run.id)
            return

        pipeline_key = f"_ctf_pipeline_{run_id_str}"
        if not hasattr(self, pipeline_key):
            redis_client = self._get_redis_client()
            intel_store = IntelligenceStore(redis_client=redis_client)
            pipeline = PipelineController(intelligence_store=intel_store)
            setattr(self, pipeline_key, {"pipeline": pipeline, "intel_store": intel_store})

        ctx = getattr(self, pipeline_key)
        pipeline: PipelineController = ctx["pipeline"]
        intel_store: IntelligenceStore = ctx["intel_store"]

        current_stage = pipeline.get_current_stage(run_id_str)
        stage_status = pipeline.get_stage_status(run_id_str, current_stage)
        if stage_status.entered_at is None:
            pipeline.enter_stage(run_id_str, current_stage)

        if not run.started_at:
            return

        now_utc = datetime.now(timezone.utc)
        started = run.started_at if run.started_at.tzinfo else run.started_at.replace(tzinfo=timezone.utc)
        elapsed_minutes = (now_utc - started).total_seconds() / 60.0

        max_duration = float(os.getenv("CTF_AUTONOMOUS_MAX_DURATION_MINUTES", "90"))
        if elapsed_minutes >= max_duration:
            cleanup_run_pods(run_id_str, namespace)
            self._finalize_run_via_completion_service(db, run)
            return

        env_vars = self._build_agent_env_vars(run, scope_policy)

        if current_stage == PipelineStage.RECON:
            self._pipeline_stage_recon(
                db,
                run,
                pipeline,
                intel_store,
                env_vars,
                agent_image or kali_image,
                namespace,
                run_id_str,
                elapsed_minutes,
            )
        elif current_stage == PipelineStage.PLANNING:
            self._ctf_pipeline_stage_planning(db, run, pipeline, intel_store, run_id_str)
        elif current_stage == PipelineStage.ATTACK:
            confirmed = self._ingest_flag_candidates(db, run_id_str)
            if confirmed and self._ctf_stop_on_first_flag:
                pipeline.advance_stage(run_id_str, PipelineStage.ATTACK)
                cleanup_run_pods(run_id_str, namespace)
                self._emit_ctf_event(
                    db,
                    run_id_str,
                    "CTF_FLAG_CANDIDATE",
                    f"Flag candidate detected during ATTACK: {confirmed['flag_value']}",
                    data={"flag_value": confirmed["flag_value"], "source_ref": confirmed.get("source_ref", "")},
                )
            else:
                self._pipeline_stage_attack(
                    db,
                    run,
                    pipeline,
                    intel_store,
                    env_vars,
                    agent_image,
                    namespace,
                    run_id_str,
                )
                self._maybe_watchdog_attack_stall(db, run_id_str, namespace, pipeline)
        elif current_stage == PipelineStage.FLAG_VERIFY:
            self._pipeline_stage_flag_verify(db, run, pipeline, run_id_str, namespace)
        elif current_stage == PipelineStage.COMPLETED:
            cleanup_run_pods(run_id_str, namespace)
            self._finalize_run_via_completion_service(db, run)
            return

        findings_count = db.execute(
            sa_text("SELECT COUNT(*) FROM findings WHERE run_id = :run_id"),
            {"run_id": run_id_str},
        ).scalar() or 0

        logger.info(
            "CTF pipeline run %s: stage=%s findings=%d elapsed=%.1fmin",
            run.id,
            current_stage.value,
            findings_count,
            elapsed_minutes,
        )
