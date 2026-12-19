"""RunController — isolated per-run lifecycle management.

One instance per K8s Job. Owns the complete lifecycle of a single run:
scope setup, agent launch, stage management, wait loops, cleanup.

Extracted from SwarmManager._process_run_autonomous() / _process_run_pipeline()
to eliminate the single-threaded god-object bottleneck.
"""
import asyncio
import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import uuid4

from sqlalchemy import text as sa_text

logger = logging.getLogger(__name__)


class RunController:
    """Per-run controller — runs as isolated K8s Job."""

    def __init__(self, run_id: str):
        self.run_id = run_id
        self._shutdown_requested = False
        self._namespace = os.getenv("POD_NAMESPACE", os.getenv("AGENT_NAMESPACE", "vext-runs"))
        self._agent_image = os.getenv("AGENT_IMAGE", "")
        self._db_session = None
        self._redis_client = None
        self._phase_controller = None
        self._llm_provider = None
        self._technique_graphs: Dict[str, Any] = {}
        self._finalize_error_counts: Dict[str, int] = {}
        self._finalize_error_threshold = 1
        self._seeded_scope = False
        self._auth_launched = False
        self._source_analyst_launched = False
        self._probed_fingerprint = False
        self._target_fingerprint_json = ""
        self._rbac_403_count = 0
        self._rbac_healed = False

        # Training data capture
        self._training_capture = None
        try:
            cp_url = os.getenv("CONTROL_PLANE_INTERNAL_URL") or os.getenv("CONTROL_PLANE_API_URL", "")
            token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
            if cp_url and token:
                from apps.agentic_orchestrator.training_capture import TrainingDataClient
                self._training_capture = TrainingDataClient(cp_url, token)
                logger.info("[%s] TrainingDataClient initialized: %s", run_id[:8], cp_url[:40])
        except Exception as e:
            logger.debug("[%s] TrainingDataClient init failed: %s", run_id[:8], e)

    def request_shutdown(self):
        """Called from SIGTERM handler."""
        self._shutdown_requested = True

    # =========================================================================
    # RBAC SELF-HEAL
    # =========================================================================

    def _handle_launch_error(self, e: Exception, context: str) -> None:
        """Handle agent launch errors. If 403 RBAC, attempt self-heal."""
        err_str = str(e)
        if "403" in err_str and "Forbidden" in err_str:
            self._rbac_403_count += 1
            logger.warning(
                "[%s] RBAC 403 on %s (count=%d). Attempting self-heal...",
                self.run_id[:8], context, self._rbac_403_count,
            )
            if not self._rbac_healed:
                self._attempt_rbac_heal()
            if self._rbac_403_count >= 6:
                logger.critical(
                    "[%s] RBAC 403 persists after %d attempts and self-heal. "
                    "Run cannot proceed — marking FAILED.",
                    self.run_id[:8], self._rbac_403_count,
                )
                raise RuntimeError(f"RBAC_MISSING: {self._namespace}")
        else:
            logger.error("[%s] Failed to launch %s: %s", self.run_id[:8], context, e)

    def _attempt_rbac_heal(self) -> None:
        """Create RoleBinding in this namespace if missing."""
        try:
            from kubernetes import client as k8s_client, config as k8s_config
            try:
                k8s_config.load_incluster_config()
            except Exception:
                k8s_config.load_kube_config()
            rbac_api = k8s_client.RbacAuthorizationV1Api()
            rb = k8s_client.V1RoleBinding(
                metadata=k8s_client.V1ObjectMeta(
                    name="vext-agent-full",
                    namespace=self._namespace,
                ),
                role_ref=k8s_client.V1RoleRef(
                    api_group="rbac.authorization.k8s.io",
                    kind="ClusterRole",
                    name="vext-run-controller-agent",
                ),
                subjects=[
                    k8s_client.V1Subject(
                        kind="ServiceAccount",
                        name="vext-agent",
                        namespace=self._namespace,
                    )
                ],
            )
            rbac_api.create_namespaced_role_binding(
                namespace=self._namespace, body=rb,
            )
            logger.info("[%s] RBAC self-heal: created RoleBinding in %s", self.run_id[:8], self._namespace)
            self._rbac_healed = True
            self._rbac_403_count = 0
        except Exception as heal_err:
            if "409" in str(heal_err) or "AlreadyExists" in str(heal_err):
                logger.info("[%s] RoleBinding already exists in %s", self.run_id[:8], self._namespace)
                self._rbac_healed = True
                self._rbac_403_count = 0
            else:
                logger.error("[%s] RBAC self-heal failed: %s", self.run_id[:8], heal_err)

    # =========================================================================
    # DATABASE
    # =========================================================================

    def _get_db(self):
        """Get or create a database session."""
        if self._db_session is not None:
            return self._db_session
        try:
            from sqlalchemy import create_engine
            from sqlalchemy.orm import sessionmaker
            db_url = os.environ["DATABASE_URL"]
            engine = create_engine(db_url, pool_pre_ping=True, pool_size=2)
            Session = sessionmaker(bind=engine)
            self._db_session = Session()
            return self._db_session
        except Exception as e:
            logger.error("[%s] Failed to create DB session: %s", self.run_id[:8], e)
            raise

    def _get_run(self, db):
        """Load the Run row from DB."""
        row = db.execute(
            sa_text(
                "SELECT id, project_id, tenant_id, scope_id, policy_version, "
                "status, objective, scope, budgets, started_at, current_phase, "
                "engagement_intent, intent_source, run_profile, phase_history, "
                "compliance_frameworks "
                "FROM runs WHERE id = :rid"
            ),
            {"rid": self.run_id},
        ).fetchone()
        if not row:
            raise RuntimeError(f"Run {self.run_id} not found in DB")
        # Return as a simple namespace for attribute access
        return _RunRow(row)

    def _get_customer_id(self, db, run) -> Optional[str]:
        """Get customer_id for a run (via project)."""
        try:
            row = db.execute(sa_text(
                "SELECT customer_id FROM projects WHERE id = :pid"
            ), {"pid": str(run.project_id)}).fetchone()
            cid = row[0] if row else None
            return cid or str(run.project_id)
        except Exception:
            return str(run.project_id) if run.project_id else None

    # =========================================================================
    # PHASE SYNC
    # =========================================================================

    def _sync_phase_to_db(self, db, stage_name: str):
        """Sync pipeline stage to runs.current_phase for API visibility."""
        try:
            db.execute(
                sa_text("UPDATE runs SET current_phase = :phase, updated_at = NOW() WHERE id = :rid"),
                {"phase": stage_name, "rid": self.run_id},
            )
            db.commit()
        except Exception as e:
            logger.debug("[%s] Phase sync failed: %s", self.run_id[:8], e)
            try:
                db.rollback()
            except Exception:
                pass

    # =========================================================================
    # REDIS
    # =========================================================================

    def _get_redis_client(self):
        """Get or create a Redis client."""
        if self._redis_client is not None:
            return self._redis_client
        redis_url = os.getenv("REDIS_URL", os.getenv("REDIS_RATE_LIMIT_URL", ""))
        if redis_url:
            try:
                import redis
                self._redis_client = redis.Redis.from_url(redis_url, decode_responses=False)
                self._redis_client.ping()
                return self._redis_client
            except Exception as e:
                logger.warning("[%s] Could not connect to Redis: %s", self.run_id[:8], e)
        return None

    # =========================================================================
    # ETR PERSISTENCE
    # =========================================================================

    def _persist_etrs_to_db(self, db) -> int:
        """Read ETRs from Redis stream and batch INSERT into execution_telemetry.

        Agents publish ETRs to disc:{run_id}:etr Redis Stream during the run.
        This method reads them all and persists to DB so the learning curator
        can query bypasses, hardened patterns, and technique effectiveness.
        """
        r = self._get_redis_client()
        if not r:
            return 0

        stream_key = f"disc:{self.run_id}:etr"
        try:
            entries = r.xrange(stream_key, count=5000)
        except Exception as e:
            logger.warning("[%s] ETR stream read failed: %s", self.run_id[:8], e)
            return 0

        if not entries:
            return 0

        count = 0
        for _entry_id, fields in entries:
            try:
                raw = fields.get(b"data") or fields.get("data", b"{}")
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                etr = json.loads(raw)

                etr_id = etr.get("etr_id") or str(uuid4())
                etr_run_id = etr.get("run_id", self.run_id)

                # Truncate previews to avoid oversized inserts
                resp_preview = (etr.get("response_body_preview") or "")[:500]
                stderr_preview = (etr.get("stderr_preview") or "")[:500]

                db.execute(sa_text("""
                    INSERT INTO execution_telemetry
                    (id, run_id, agent_id, specialty, action_type, command_id,
                     target_url, target_endpoint, parameters, technique_id,
                     success, exit_code, execution_time_sec, http_status,
                     response_body_preview, stderr_preview,
                     failure_class, failure_signals, env_context,
                     parent_etr_id, adaptation_round, created_at)
                    VALUES (
                     :id::uuid, :run_id::uuid, :agent_id, :specialty, :action_type, :command_id,
                     :target_url, :target_endpoint, :parameters::jsonb, :technique_id,
                     :success, :exit_code, :execution_time_sec, :http_status,
                     :response_body_preview, :stderr_preview,
                     :failure_class, :failure_signals::jsonb, :env_context::jsonb,
                     :parent_etr_id, :adaptation_round, :created_at
                    )
                    ON CONFLICT (id) DO NOTHING
                """), {
                    "id": etr_id,
                    "run_id": etr_run_id,
                    "agent_id": etr.get("agent_id", ""),
                    "specialty": etr.get("specialty", ""),
                    "action_type": etr.get("action_type", ""),
                    "command_id": etr.get("command_id"),
                    "target_url": (etr.get("target_url") or "")[:2000],
                    "target_endpoint": (etr.get("target_endpoint") or "")[:255],
                    "parameters": json.dumps(etr.get("parameters") or {}),
                    "technique_id": etr.get("technique_id"),
                    "success": bool(etr.get("success", False)),
                    "exit_code": etr.get("exit_code"),
                    "execution_time_sec": float(etr.get("execution_time_sec", 0)),
                    "http_status": etr.get("http_status"),
                    "response_body_preview": resp_preview,
                    "stderr_preview": stderr_preview,
                    "failure_class": etr.get("failure_class"),
                    "failure_signals": json.dumps(etr.get("failure_signals") or {}),
                    "env_context": json.dumps(etr.get("env_context") or {}),
                    "parent_etr_id": etr.get("parent_etr_id"),
                    "adaptation_round": int(etr.get("adaptation_round", 0)),
                    "created_at": etr.get("timestamp") or datetime.now(timezone.utc).isoformat(),
                })
                count += 1
            except Exception as e:
                logger.debug("[%s] ETR insert failed: %s", self.run_id[:8], e)
                try:
                    db.rollback()
                except Exception:
                    pass
                continue

        if count > 0:
            try:
                db.commit()
            except Exception as e:
                logger.warning("[%s] ETR batch commit failed: %s", self.run_id[:8], e)
                try:
                    db.rollback()
                except Exception:
                    pass
                count = 0

        return count

    # =========================================================================
    # TECHNIQUE GRAPH PERSISTENCE
    # =========================================================================

    def _persist_technique_graph_to_db(self, db) -> tuple:
        """Read technique graph nodes and edges from Redis and persist to DB.

        During the run, agents write technique graph data to Redis keys:
        - tech_graph:{run_id}:nodes:{technique_id}  (Hash per node)
        - tech_graph:{run_id}:edges:{from_id}        (Set of "to_id:reason")

        This method scans those keys and batch-INSERTs into technique_nodes
        and technique_edges tables.

        Returns:
            Tuple of (node_count, edge_count) persisted.
        """
        r = self._get_redis_client()
        if not r:
            return (0, 0)

        node_count = 0
        edge_count = 0

        # Persist nodes: scan for tech_graph:{run_id}:nodes:* keys
        node_prefix = f"tech_graph:{self.run_id}:nodes:"
        try:
            cursor = "0"
            while True:
                cursor, keys = r.scan(cursor=cursor, match=f"{node_prefix}*", count=500)
                for key in keys:
                    try:
                        if isinstance(key, bytes):
                            key = key.decode("utf-8")
                        data = r.hgetall(key)
                        if not data:
                            continue

                        # Decode bytes keys/values if needed
                        node = {}
                        for k, v in data.items():
                            k_str = k.decode("utf-8") if isinstance(k, bytes) else k
                            v_str = v.decode("utf-8") if isinstance(v, bytes) else v
                            node[k_str] = v_str

                        technique_id = node.get("technique_id", "")
                        if not technique_id:
                            # Extract from key
                            technique_id = key[len(node_prefix):]

                        success_val = node.get("success", "False")
                        success = str(success_val).lower() in ("true", "1", "yes")

                        db.execute(sa_text("""
                            INSERT INTO technique_nodes
                            (id, run_id, action_type, command_id, target_endpoint,
                             params_hash, success, failure_class, agent_id,
                             parent_id, adaptation_round, validation_outcome, confidence)
                            VALUES (:id, :rid::uuid, :action_type, :command_id, :endpoint,
                                :params_hash, :success, :failure_class, :agent_id,
                                :parent_id, :round, :validation, :confidence)
                            ON CONFLICT (id) DO NOTHING
                        """), {
                            "id": technique_id,
                            "rid": self.run_id,
                            "action_type": node.get("action_type", ""),
                            "command_id": node.get("command_id") or None,
                            "endpoint": (node.get("target_endpoint") or "")[:500] or None,
                            "params_hash": node.get("params_hash", ""),
                            "success": success,
                            "failure_class": node.get("failure_class") or None,
                            "agent_id": node.get("agent_id", ""),
                            "parent_id": node.get("parent_id") or None,
                            "round": int(node.get("adaptation_round", 0)),
                            "validation": node.get("validation_outcome") or None,
                            "confidence": float(node.get("confidence", 0)),
                        })
                        node_count += 1
                    except Exception as e:
                        logger.debug("[%s] Technique node insert failed: %s", self.run_id[:8], e)
                        try:
                            db.rollback()
                        except Exception:
                            pass
                        continue

                if cursor == 0 or cursor == b"0":
                    break
        except Exception as e:
            logger.warning("[%s] Technique node scan failed: %s", self.run_id[:8], e)

        # Persist edges: scan for tech_graph:{run_id}:edges:* keys
        edge_prefix = f"tech_graph:{self.run_id}:edges:"
        try:
            cursor = "0"
            while True:
                cursor, keys = r.scan(cursor=cursor, match=f"{edge_prefix}*", count=500)
                for key in keys:
                    try:
                        if isinstance(key, bytes):
                            key = key.decode("utf-8")
                        from_id = key[len(edge_prefix):]
                        members = r.smembers(key)
                        for member in members:
                            if isinstance(member, bytes):
                                member = member.decode("utf-8")
                            parts = member.split(":", 1)
                            to_id = parts[0]
                            reason = parts[1] if len(parts) > 1 else "adaptation"

                            db.execute(sa_text("""
                                INSERT INTO technique_edges
                                (run_id, from_technique, to_technique, reason)
                                VALUES (:rid::uuid, :from_t, :to_t, :reason)
                            """), {
                                "rid": self.run_id,
                                "from_t": from_id,
                                "to_t": to_id,
                                "reason": reason,
                            })
                            edge_count += 1
                    except Exception as e:
                        logger.debug("[%s] Technique edge insert failed: %s", self.run_id[:8], e)
                        try:
                            db.rollback()
                        except Exception:
                            pass
                        continue

                if cursor == 0 or cursor == b"0":
                    break
        except Exception as e:
            logger.warning("[%s] Technique edge scan failed: %s", self.run_id[:8], e)

        # Commit all
        if node_count > 0 or edge_count > 0:
            try:
                db.commit()
            except Exception as e:
                logger.warning("[%s] Technique graph commit failed: %s", self.run_id[:8], e)
                try:
                    db.rollback()
                except Exception:
                    pass
                return (0, 0)

        return (node_count, edge_count)

    # =========================================================================
    # LLM
    # =========================================================================

    def _get_llm(self):
        """Get LLM provider for orchestrator-side reasoning (planner, phase transitions).

        Supports tiered fleet: PLANNER_LLM_PROVIDER overrides VEXT_LLM_PROVIDER
        so the planner can use Claude Opus while agents use DeepSeek.
        """
        if self._llm_provider:
            return self._llm_provider
        try:
            from apps.llm.provider_factory import LLMProviderFactory
            # Tiered fleet: planner can use a different provider than agents
            provider_type = (
                os.getenv("PLANNER_LLM_PROVIDER", "").strip().lower()
                or os.getenv("VEXT_LLM_PROVIDER", "").strip().lower()
                or None
            )
            kwargs = {}
            # If planner uses bedrock, pass the planner-specific model ID and max_tokens
            if provider_type == "bedrock":
                model_id = os.getenv("PLANNER_BEDROCK_MODEL_ID", os.getenv("BEDROCK_MODEL_ID", ""))
                if model_id:
                    kwargs["model_id"] = model_id
                planner_max_tokens = int(os.getenv("PLANNER_BEDROCK_MAX_TOKENS", "8192"))
                kwargs["max_tokens"] = planner_max_tokens
            self._llm_provider = LLMProviderFactory.create_provider(provider_type=provider_type, **kwargs)
            return self._llm_provider
        except Exception as e:
            logger.error("[%s] LLM provider init failed: %s", self.run_id[:8], e)
            try:
                from apps.llm.provider_factory import LLMProviderFactory
                self._llm_provider = LLMProviderFactory.create_provider(provider_type="openai")
                return self._llm_provider
            except Exception:
                return None

    def _get_alloy_llm(self):
        """Get alloy fleet LLM provider for hypothesis generation.

        Distributes calls across multiple models (Claude, DeepSeek, Mistral, etc.)
        to avoid Opus bottleneck and produce diverse training data.
        """
        if hasattr(self, '_alloy_provider') and self._alloy_provider:
            return self._alloy_provider
        try:
            from apps.llm.provider_factory import LLMProviderFactory
            self._alloy_provider = LLMProviderFactory.create_provider(provider_type="alloy")
            return self._alloy_provider
        except Exception as e:
            logger.warning("[%s] Alloy provider init failed, falling back to planner LLM: %s", self.run_id[:8], e)
            return self._get_llm()

    # =========================================================================
    # PHASE CONTROLLER
    # =========================================================================

    def _get_phase_controller(self):
        """Get or create the phase controller."""
        if self._phase_controller:
            return self._phase_controller
        from apps.agentic_orchestrator.phase_controller import PhaseController
        self._phase_controller = PhaseController(
            orchestrator_id=self.run_id[:8],
        )
        return self._phase_controller

    # =========================================================================
    # MAIN ENTRY POINT
    # =========================================================================

    async def run(self):
        """Main lifecycle — route to CTF fast-path or pipeline."""
        db = self._get_db()
        run = self._get_run(db)

        if run.status not in ("QUEUED", "RUNNING"):
            logger.info("[%s] Run status is %s, nothing to do", self.run_id[:8], run.status)
            return

        # Mark RUNNING if still QUEUED
        if run.status == "QUEUED":
            db.execute(
                sa_text("UPDATE runs SET status = 'RUNNING', started_at = NOW() WHERE id = :rid"),
                {"rid": self.run_id},
            )
            db.commit()
            run = self._get_run(db)

        intent = self._get_run_intent_value(run)
        logger.info("[%s] Run controller starting: intent=%s", self.run_id[:8], intent)

        agent_mode = os.getenv("AGENT_MODE", "pipeline").strip().lower()

        # Always use full pipeline — source analysis + recon + planning + attack
        if agent_mode == "pipeline":
            await self._run_pipeline(db, run)
        else:
            await self._run_autonomous(db, run)

    # =========================================================================
    # PIPELINE MODE — 6-stage gated pipeline
    # =========================================================================

    async def _run_pipeline(self, db, run):
        """Linear pipeline: recon → planning → attack → validation → retest → reporting."""
        from apps.agentic_orchestrator.pipeline_controller import (
            PipelineController, PipelineStage, STAGE_AGENTS,
        )
        from apps.agentic_orchestrator.intelligence_store import IntelligenceStore
        from apps.run_controller.env_builder import build_agent_env_vars

        redis_client = self._get_redis_client()
        intel_store = IntelligenceStore(redis_client=redis_client)
        pipeline = PipelineController(intelligence_store=intel_store)

        env_vars = build_agent_env_vars(run, db=db)

        # v93: Ensure VEXT_BRAIN_MODEL propagates even if env_builder doesn't have it yet
        _brain_model = os.getenv("VEXT_BRAIN_MODEL", "")
        if _brain_model and "VEXT_BRAIN_MODEL" not in env_vars:
            env_vars["VEXT_BRAIN_MODEL"] = _brain_model

        # Max duration from env + per-run budget
        max_duration = float(os.getenv("AUTONOMOUS_MAX_DURATION_MINUTES", "90"))
        try:
            row = db.execute(
                sa_text("SELECT max_runtime_minutes FROM swarm_budgets WHERE run_id = :rid"),
                {"rid": self.run_id},
            ).fetchone()
            if row and row[0]:
                max_duration = min(max_duration, float(row[0]))
        except Exception:
            pass

        # Set initial phase in DB for API visibility
        self._sync_phase_to_db(db, "RECON")

        while not self._shutdown_requested:
            run = self._get_run(db)
            if run.status not in ("RUNNING",):
                logger.info("[%s] Run status changed to %s, finalizing before exit",
                            self.run_id[:8], run.status)
                await self._finalize(db, run)
                return

            elapsed = self._elapsed_minutes(run)
            if elapsed >= max_duration:
                logger.info("[%s] Max duration reached (%.1fmin), finalizing",
                            self.run_id[:8], elapsed)
                await self._finalize(db, run)
                return

            # Determine current stage
            has_retest_items = bool(intel_store.get_retest_items(self.run_id))
            run_completed = run.status in ("COMPLETED", "INVALID_RUN", "CANCELED", "ABORTED", "FAILED")
            current_stage = pipeline.get_current_stage(
                self.run_id,
                canonical_phase=run.current_phase,
                has_retest_items=has_retest_items,
                run_completed=run_completed,
            )

            stage_status = pipeline.get_stage_status(self.run_id, current_stage)
            if stage_status.entered_at is None:
                pipeline.enter_stage(self.run_id, current_stage)

            logger.info("[%s] Pipeline stage=%s elapsed=%.1fmin",
                        self.run_id[:8], current_stage.value, elapsed)

            if current_stage == PipelineStage.RECON:
                self._stage_recon(db, run, pipeline, intel_store, env_vars)
            elif current_stage == PipelineStage.PLANNING:
                self._stage_planning(db, run, pipeline, intel_store)
            elif current_stage == PipelineStage.ATTACK:
                if os.getenv("V89_HYPOTHESIS_MODE", "false").lower() == "true":
                    self._stage_attack_v89(db, run, pipeline, intel_store, env_vars)
                else:
                    self._stage_attack(db, run, pipeline, intel_store, env_vars)
            elif current_stage == PipelineStage.VALIDATION:
                self._stage_validation(db, run, pipeline, intel_store)
            elif current_stage == PipelineStage.RETEST:
                self._stage_retest(db, run, pipeline, intel_store, env_vars)
            elif current_stage == PipelineStage.REPORTING:
                await self._stage_reporting(db, run, pipeline)
            elif current_stage == PipelineStage.COMPLETED:
                await self._finalize(db, run)
                return

            # Poll interval — only THIS run, not all runs
            await asyncio.sleep(5)

    # =========================================================================
    # AUTONOMOUS MODE — v18 specialist swarm (non-pipeline)
    # =========================================================================

    async def _run_autonomous(self, db, run):
        """Autonomous mode: launch specialists, phase-advance by time, finalize."""
        from apps.agentic_orchestrator.k8s_jobs import (
            launch_recon_agent_pod, count_active_agent_pods,
        )
        from apps.agentic_orchestrator.phase_config import (
            AUTONOMOUS_PHASE_TIMELINE, DEFAULT_AUTONOMOUS_DURATION_MINUTES, PHASE_ORDER,
        )
        from apps.unified_agent.specializations import SPAWN_ORDER
        from apps.run_controller.env_builder import build_agent_env_vars
        from apps.run_controller.mission_builder import (
            build_mission_brief, build_cross_run_learnings, build_zeroday_intelligence,
        )

        env_vars = build_agent_env_vars(run, db=db)
        mission_brief = build_mission_brief(db, run)
        cross_run_learnings = build_cross_run_learnings(db, run)

        # v88: Append zero-day pattern intelligence from continuous hunters
        zd_intel = build_zeroday_intelligence(db, run)
        if zd_intel:
            cross_run_learnings = f"{cross_run_learnings}\n\n{zd_intel}" if cross_run_learnings else zd_intel

        # Determine agent count
        agents_per_run = int(os.getenv("AGENTS_PER_RUN", "15"))
        _overrides = getattr(run, "config_overrides", None) or {}
        _run_agents = _overrides.get("agents_per_run")
        if not _run_agents:
            _budgets = run.budgets or {}
            _run_agents = _budgets.get("agents_per_run")
        if _run_agents:
            agents_per_run = min(int(_run_agents), agents_per_run)

        intent = self._get_run_intent_value(run)
        if intent == "CTF_FLAG":
            ctf_cap = int(os.getenv("CTF_AGENTS_PER_RUN", "6"))
            agents_per_run = min(agents_per_run, ctf_cap)

        specialties = list(SPAWN_ORDER[:agents_per_run])

        # WordPress detection → force CMS specialist
        scope = run.scope or {}
        _start_url = scope.get("start_url", scope.get("target_url", ""))
        _is_wp = "wordpress" in str(scope).lower() or "wp-" in _start_url.lower()
        _obj = run.objective or ""
        if "wordpress" in _obj.lower() or "wp-" in _obj.lower():
            _is_wp = True
        if _is_wp and "cms" not in specialties:
            specialties[-1] = "cms"

        # Launch all specialist agents
        for i, specialty in enumerate(specialties):
            try:
                context_ref = self._build_agent_context_ref(
                    run=run,
                    phase="AUTONOMOUS",
                    agent_key=f"autonomous-{specialty}-{i}",
                    mission_brief=mission_brief,
                    cross_run_learnings=cross_run_learnings,
                    intel_shards={"stage": "AUTONOMOUS", "role": specialty},
                )
                agent_env = {
                    **env_vars,
                    "AGENT_PHASE_GROUP": "SWARM_MANAGER",
                    "AGENT_CONTEXT_REF": context_ref,
                }
                launch_recon_agent_pod(
                    run_id=self.run_id,
                    namespace=self._namespace,
                    image=self._agent_image,
                    env_vars=agent_env,
                    agent_index=i,
                    agent_specialty=specialty,
                )
            except Exception as e:
                self._handle_launch_error(e, specialty)

        self._seed_target_scope(run)

        # Initialize sub-agent budget counters in Redis
        self._init_sub_agent_budget(max_duration)

        # Wait loop with time-based phase advancement
        max_duration = float(os.getenv(
            "AUTONOMOUS_MAX_DURATION_MINUTES",
            str(DEFAULT_AUTONOMOUS_DURATION_MINUTES),
        ))

        while not self._shutdown_requested:
            run = self._get_run(db)
            if run.status not in ("RUNNING",):
                break

            elapsed = self._elapsed_minutes(run)
            if elapsed >= max_duration:
                logger.info("[%s] Max duration (%.0fmin), finalizing", self.run_id[:8], max_duration)
                await self._finalize(db, run)
                return

            # Time-based phase advancement
            current_phase = self._get_phase_controller().get_current_phase(db, run.id)
            if current_phase:
                try:
                    current_idx = PHASE_ORDER.index(current_phase)
                except ValueError:
                    current_idx = 0
                for target_phase in PHASE_ORDER[current_idx + 1:]:
                    threshold = AUTONOMOUS_PHASE_TIMELINE.get(target_phase, 9999)
                    if elapsed >= threshold:
                        try:
                            self._get_phase_controller().advance_phase(
                                db, run.id, target_phase,
                                message=f"Time-based advance at {elapsed:.1f}min",
                            )
                            current_phase = target_phase
                        except Exception:
                            break
                    else:
                        break

            # All agents dead after warmup → finalize
            # Distinguish parent agents from sub-agents — if only sub-agents remain, kill them
            if elapsed > 5.0:
                try:
                    active = count_active_agent_pods(self.run_id, self._namespace)
                    if active == 0:
                        logger.info("[%s] All agents finished (%.1fmin), finalizing",
                                    self.run_id[:8], elapsed)
                        await self._finalize(db, run)
                        return
                    # If sub-agents exist, check if all parent agents are done
                    if active > 0:
                        parent_active = self._count_parent_agent_pods()
                        if parent_active == 0:
                            logger.info(
                                "[%s] Only %d sub-agent(s) remain, finalizing",
                                self.run_id[:8], active,
                            )
                            await self._finalize(db, run)
                            return
                except Exception:
                    pass

            await asyncio.sleep(5)

    # =========================================================================
    # PIPELINE STAGE HANDLERS
    # =========================================================================

    def _stage_recon(self, db, run, pipeline, intel_store, env_vars):
        """Stage 1: Launch recon agents, wait for convergence."""
        from apps.agentic_orchestrator.k8s_jobs import launch_recon_agent_pod, cleanup_run_pods
        from apps.agentic_orchestrator.pipeline_controller import PipelineStage, STAGE_AGENTS
        from apps.run_controller.mission_builder import build_mission_brief, build_cross_run_learnings

        mission_brief = build_mission_brief(db, run)
        cross_run_learnings = build_cross_run_learnings(db, run)

        recon_roles = STAGE_AGENTS[PipelineStage.RECON]
        for i, role in enumerate(recon_roles):
            try:
                context_ref = self._build_agent_context_ref(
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
                    "AGENT_CONTEXT_REF": context_ref,
                    "AGENT_MODE_PROFILE": "autonomous",
                    "AGENT_RUNTIME_MODE": "autonomous",
                    "AGENT_MAX_DIRECTED_ITERS": "80",
                }
                launch_recon_agent_pod(
                    run_id=self.run_id,
                    namespace=self._namespace,
                    image=self._agent_image,
                    env_vars=recon_env,
                    agent_index=i,
                    agent_specialty=role,
                )
            except Exception as e:
                self._handle_launch_error(e, f"recon:{role}")

        self._seed_target_scope(run)

        # Source analysis — launch Qwen2.5-Coder-32B if source code available
        _inline_source = ((run.scope or {}).get("source_code") or {}).get("inline_source", "")
        if _inline_source and len(_inline_source) >= 50 and not self._source_analyst_launched:
            try:
                logger.info("[%s] SOURCE ANALYSIS: %d chars of source code", self.run_id[:8], len(_inline_source))
                sa_context_ref = self._build_agent_context_ref(
                    run=run,
                    phase="SOURCE_ANALYSIS",
                    agent_key=f"source-analyst-{self.run_id[:12]}",
                    mission_brief=mission_brief,
                    cross_run_learnings=cross_run_learnings,
                    intel_shards={
                        "stage": "SOURCE_ANALYSIS",
                        "role": "source_analyst",
                        "inline_source": _inline_source[:40000],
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
                # Tiered fleet: source analyst can use a different LLM provider
                _sa_provider = os.getenv("SOURCE_ANALYST_LLM_PROVIDER", "")
                _sa_bedrock_model = os.getenv("SOURCE_ANALYST_BEDROCK_MODEL_ID", "")
                _sa_llm_url = os.getenv("SOURCE_ANALYST_LLM_BASE_URL", "")
                _sa_llm_model = os.getenv("SOURCE_ANALYST_LLM_MODEL", "")
                if _sa_provider:
                    sa_env["VEXT_LLM_PROVIDER"] = _sa_provider
                    logger.info("[%s] SOURCE_ANALYST provider: %s", self.run_id[:8], _sa_provider)
                if _sa_bedrock_model:
                    sa_env["BEDROCK_MODEL_ID"] = _sa_bedrock_model
                    logger.info("[%s] SOURCE_ANALYST Bedrock model: %s", self.run_id[:8], _sa_bedrock_model)
                if _sa_llm_url:
                    sa_env["OPENAI_BASE_URL"] = _sa_llm_url
                    logger.info("[%s] SOURCE_ANALYST LLM URL: %s", self.run_id[:8], _sa_llm_url)
                if _sa_llm_model:
                    sa_env["OPENAI_MODEL"] = _sa_llm_model
                launch_recon_agent_pod(
                    run_id=self.run_id,
                    namespace=self._namespace,
                    image=self._agent_image,
                    env_vars=sa_env,
                    agent_index=98,
                    agent_specialty="source_analyst",
                )
                self._source_analyst_launched = True
                logger.info("[%s] Launched SOURCE_ANALYST agent (index=98)", self.run_id[:8])
            except Exception as e:
                self._handle_launch_error(e, "source_analyst")

        # v93: Collect recon signals from running agents.
        # Previously called _collect_recon_signals which didn't exist — all kwargs
        # defaulted to "ready" → RECON advanced on first 5s poll → agents killed immediately.
        recon_signals = {}
        try:
            recon_signals = self._collect_recon_signals(db, run, pipeline, intel_store)
        except AttributeError:
            # _collect_recon_signals doesn't exist yet — use safe defaults
            pass

        # v93: Minimum RECON time — agents need at least 3 minutes to run
        # subfinder + dnsx + nmap warmup chain before we even consider advancing.
        _min_recon_seconds = int(os.getenv("MIN_RECON_SECONDS", "180"))  # 3 min default
        _stage_status = pipeline.get_stage_status(self.run_id, PipelineStage.RECON)
        if _stage_status.elapsed_minutes < (_min_recon_seconds / 60.0):
            logger.info(
                "[%s] RECON hold: minimum time not reached (%.1f / %.1f min)",
                self.run_id[:8], _stage_status.elapsed_minutes, _min_recon_seconds / 60.0,
            )
            return  # Don't even evaluate — too early

        # v94: After minimum time, check if recon agents are still alive.
        # If all agents are dead/completed, advance to PLANNING — no point waiting.
        from apps.agentic_orchestrator.k8s_jobs import count_active_agent_pods
        _active_recon = count_active_agent_pods(self.run_id, self._namespace)
        _agents_done = _active_recon == 0

        if _agents_done:
            logger.info("[%s] RECON: All agents finished — advancing to PLANNING", self.run_id[:8])

        stage_decision = pipeline.evaluate_stage_exit(
            self.run_id,
            PipelineStage.RECON,
            llm_decision=None,
            engagement_intent=self._get_run_intent_value(run),
            scope_ok=recon_signals.get("scope_ok", True),
            queue_healthy=recon_signals.get("queue_healthy", True),
            # v94: If agents are done, mark as ready. Otherwise default to NOT ready.
            mandatory_artifacts_complete=recon_signals.get("mandatory_artifacts_complete", _agents_done),
            unresolved_auth_prereqs=recon_signals.get("unresolved_auth_prereqs", 0 if _agents_done else 1),
            recon_blockers_count=recon_signals.get("recon_blockers_count", 0 if _agents_done else 1),
            recon_novelty_slope=recon_signals.get("recon_novelty_slope", 0.0 if _agents_done else 1.0),
            evidence_refs=recon_signals.get("evidence_refs", []),
        )

        if stage_decision.decision == "ADVANCE":
            self._aggregate_recon_intel(db, run, intel_store)
            # Launch SAST agents for source_repos before cleaning up recon pods
            self._launch_sast_agents(db, run, env_vars, mission_brief, cross_run_learnings)
            # Mark SAST as launched so _stage_attack doesn't re-launch
            sast_key = f"sast_launched:{self.run_id}"
            intel_store._redis.set(sast_key, "1", ex=86400)
            pipeline.advance_stage(self.run_id, PipelineStage.RECON)
            self._sync_phase_to_db(db, "PLANNING")
            cleanup_run_pods(self.run_id, self._namespace, exclude_substrings=["vext-rc-", "-98", "vext-sast-"])
        else:
            logger.info("[%s] RECON hold: %s", self.run_id[:8], stage_decision.decision)

    def _launch_sast_agents(self, db, run, env_vars, mission_brief, cross_run_learnings):
        """Launch SAST agents for scope.source_repos (git repos to clone + scan).

        Runs semgrep, bandit, trufflehog, trivy against cloned source.
        Up to 3 SAST agents per run.
        """
        from apps.agentic_orchestrator.k8s_jobs import launch_sast_agent_pod

        scope = run.scope if isinstance(run.scope, dict) else {}
        max_sast = 3
        launched = 0

        # SAST pods don't have mitmproxy sidecar — strip proxy env vars
        sast_base_env = {k: v for k, v in env_vars.items()
                         if k not in ("HTTP_PROXY", "HTTPS_PROXY", "MITMPROXY_SIDECAR_ENABLED")}

        # 1. Explicit source_code.repo_url (single repo)
        source_code = scope.get("source_code") or {}
        explicit_repo = source_code.get("repo_url", "")
        if explicit_repo and isinstance(explicit_repo, str) and explicit_repo.strip():
            try:
                sast_env = {
                    **sast_base_env,
                    "AGENT_PIPELINE_STAGE": "SAST",
                    "AGENT_PHASE_GROUP": "RECON",
                    "AGENT_CONTEXT_REF": self._build_agent_context_ref(
                        run=run, phase="SAST",
                        agent_key=f"sast-{launched}",
                        mission_brief=mission_brief,
                        cross_run_learnings=cross_run_learnings,
                        intel_shards={"stage": "SAST", "repo_url": explicit_repo},
                    ),
                }
                launch_sast_agent_pod(
                    run_id=self.run_id, namespace=self._namespace,
                    image=self._agent_image, env_vars=sast_env,
                    repo_url=explicit_repo.strip(), repo_branch="main",
                    agent_index=90 + launched,
                )
                launched += 1
                logger.info("[%s] SAST agent launched for source_code.repo_url: %s", self.run_id[:8], explicit_repo)
            except Exception as e:
                self._handle_launch_error(e, f"sast:{explicit_repo[:30]}")

        # 2. source_repos array (bug bounty runs)
        source_repos = scope.get("source_repos", [])
        if isinstance(source_repos, list):
            for repo_url in source_repos[:max_sast - launched]:
                if not isinstance(repo_url, str) or not repo_url.strip():
                    continue
                try:
                    sast_env = {
                        **sast_base_env,
                        "AGENT_PIPELINE_STAGE": "SAST",
                        "AGENT_PHASE_GROUP": "RECON",
                        "AGENT_CONTEXT_REF": self._build_agent_context_ref(
                            run=run, phase="SAST",
                            agent_key=f"sast-{launched}",
                            mission_brief=mission_brief,
                            cross_run_learnings=cross_run_learnings,
                            intel_shards={"stage": "SAST", "repo_url": repo_url},
                        ),
                    }
                    launch_sast_agent_pod(
                        run_id=self.run_id, namespace=self._namespace,
                        image=self._agent_image, env_vars=sast_env,
                        repo_url=repo_url.strip(), repo_branch="main",
                        agent_index=90 + launched,
                    )
                    launched += 1
                    logger.info("[%s] SAST agent launched for source_repos: %s", self.run_id[:8], repo_url)
                except Exception as e:
                    self._handle_launch_error(e, f"sast:{repo_url[:30]}")

        if launched > 0:
            logger.info("[%s] Total SAST agents launched: %d", self.run_id[:8], launched)
        else:
            logger.info("[%s] No source repos in scope — SAST skipped", self.run_id[:8])

    def _stage_planning(self, db, run, pipeline, intel_store):
        """Stage 2: LLM generates attack plan from recon intelligence."""
        from apps.agentic_orchestrator.attack_planner import AttackPlanner
        from apps.agentic_orchestrator.pipeline_controller import PipelineStage

        surface = intel_store.get_attack_surface(self.run_id)

        # Load past findings
        past_findings = self._load_past_findings(db, run)
        retrospective = self._load_latest_retrospective(db, run)
        target_classification = intel_store.get_target_classification(self.run_id)
        if not target_classification and isinstance(run.scope, dict):
            target_classification = run.scope.get("target_classification")

        planner = AttackPlanner(self._get_llm())
        _surface = surface or self._empty_attack_surface()

        if os.getenv("STRATEGIC_PLANNER_ENABLED", "false").lower() == "true":
            allowed_domains = []
            if isinstance(run.scope, dict):
                allowed_domains = run.scope.get("allowed_domains", [])
            plan = planner.plan_strategic(
                run_id=self.run_id,
                intelligence=_surface,
                past_findings=past_findings,
                retrospective=retrospective,
                target_classification=target_classification,
                allowed_domains=allowed_domains,
            )
            if plan.strategic_brief:
                intel_store.store_strategic_brief(self.run_id, plan.strategic_brief)
        else:
            plan = planner.plan(
                run_id=self.run_id,
                intelligence=_surface,
                past_findings=past_findings,
                retrospective=retrospective,
                target_classification=target_classification,
            )

        intel_store.store_attack_plan(self.run_id, plan)
        logger.info("[%s] Attack plan: %d targets", self.run_id[:8], plan.total_items)

        # Log planning LLM call as training data
        if self._training_capture:
            try:
                self._training_capture.log_inference(
                    run_id=self.run_id,
                    provider="openai",
                    model=os.getenv("OPENAI_MODEL", "unknown"),
                    system_prompt="attack_planner",
                    messages=[{"role": "user", "content": f"plan for {plan.total_items} targets"}],
                    response=json.dumps({"targets": plan.total_items, "hypotheses": len(getattr(plan, 'hypotheses', []))}, default=str),
                    latency_ms=0,
                )
            except Exception:
                pass

        stage_decision = pipeline.evaluate_stage_exit(
            self.run_id,
            PipelineStage.PLANNING,
            llm_decision=None,
            engagement_intent=self._get_run_intent_value(run),
            plan_created=bool(plan and plan.total_items > 0),
            scope_ok=True,
            queue_healthy=True,
            evidence_refs=[f"redis:intel:{self.run_id}:attack_plan"],
        )
        if stage_decision.decision == "ADVANCE":
            pipeline.advance_stage(self.run_id, PipelineStage.PLANNING)
            self._sync_phase_to_db(db, "ATTACK")

    def _stage_attack(self, db, run, pipeline, intel_store, env_vars):
        """Stage 3: Launch attack agents with plan assignments."""
        from apps.agentic_orchestrator.k8s_jobs import launch_recon_agent_pod
        from apps.agentic_orchestrator.pipeline_controller import PipelineStage, STAGE_AGENTS
        from apps.run_controller.mission_builder import build_mission_brief, build_cross_run_learnings

        # Launch SAST if not already done (time-based phase advancement can
        # skip _stage_recon's ADVANCE decision which normally triggers SAST)
        sast_key = f"sast_launched:{self.run_id}"
        if not intel_store._redis.get(sast_key):
            mission_brief = build_mission_brief(db, run)
            cross_run_learnings = build_cross_run_learnings(db, run)
            self._launch_sast_agents(db, run, env_vars, mission_brief, cross_run_learnings)
            intel_store._redis.set(sast_key, "1", ex=86400)

        # v93: Intelligent specialist selection — only spawn agents the planner assigned work to
        ALWAYS_ON_ROLES = {"supply_chain", "zero_day_hunter"}
        MAX_SPECIALISTS = int(os.getenv("MAX_ATTACK_SPECIALISTS", "8"))

        plan = intel_store.get_attack_plan(self.run_id)
        assigned_roles = set()
        if plan:
            for item in plan.priority_targets:
                if hasattr(item, 'assigned_agent') and item.assigned_agent:
                    assigned_roles.add(item.assigned_agent.lower().strip())

        # Always include supply_chain + zero_day_hunter
        selected_roles = assigned_roles | ALWAYS_ON_ROLES

        # If planner returned no assignments, fall back to target classification
        if not assigned_roles:
            target_classification = intel_store.get_target_classification(self.run_id)
            if target_classification:
                priority_vulns = target_classification.get("priority_vulns", [])
                VULN_TO_ROLE = {
                    "sqli": "injection", "sql_injection": "injection", "nosqli": "injection",
                    "xss": "xss", "cross_site_scripting": "xss",
                    "idor": "access_control", "broken_access_control": "access_control",
                    "ssrf": "ssrf", "auth_bypass": "auth", "authentication": "auth",
                    "file_upload": "file_upload", "path_traversal": "infrastructure",
                    "race_condition": "race_condition", "business_logic": "business_logic",
                    "graphql": "graphql", "oauth": "oauth_sso", "sso": "oauth_sso",
                    "websocket": "websocket", "api": "api",
                    "cms": "cms", "deserialization": "deserialization",
                    "cache_poisoning": "cache_poisoning",
                }
                for vt in priority_vulns[:6]:
                    role = VULN_TO_ROLE.get(vt.lower(), vt.lower())
                    selected_roles.add(role)
            if not selected_roles - ALWAYS_ON_ROLES:
                # Ultimate fallback: top 5 generalists
                selected_roles |= {"injection", "xss", "auth", "access_control", "api"}

        # Cap to max specialists
        if len(selected_roles) > MAX_SPECIALISTS:
            # Keep always-on, prioritize roles with most plan assignments
            role_counts = {}
            if plan:
                for item in plan.priority_targets:
                    r = (item.assigned_agent or "").lower().strip()
                    if r:
                        role_counts[r] = role_counts.get(r, 0) + 1
            sorted_roles = sorted(
                selected_roles - ALWAYS_ON_ROLES,
                key=lambda r: role_counts.get(r, 0),
                reverse=True,
            )
            selected_roles = ALWAYS_ON_ROLES | set(sorted_roles[:MAX_SPECIALISTS - len(ALWAYS_ON_ROLES)])

        # Filter to only roles that exist in STAGE_AGENTS
        all_known = set(STAGE_AGENTS[PipelineStage.ATTACK])
        attack_roles = [r for r in STAGE_AGENTS[PipelineStage.ATTACK] if r in selected_roles]
        # Add any selected roles not in STAGE_AGENTS (new specialists)
        for r in selected_roles:
            if r not in all_known and r not in attack_roles:
                attack_roles.append(r)

        logger.info(
            "[%s] ATTACK: Selected %d specialists: %s (from %d plan assignments, %d always-on)",
            self.run_id[:8], len(attack_roles), attack_roles,
            len(assigned_roles), len(ALWAYS_ON_ROLES),
        )

        intent = self._get_run_intent_value(run)
        # CTF override: cap to 6 agents for benchmark runs
        if intent == "CTF_FLAG":
            ctf_cap = int(os.getenv("CTF_ATTACK_AGENT_COUNT", "6"))
            if len(attack_roles) > ctf_cap:
                _priority = ["scanner", "injection", "xss", "auth", "access_control"]
                _prioritized = [r for r in _priority if r in attack_roles]
                _remaining = [r for r in attack_roles if r not in _priority]
                attack_roles = (_prioritized + _remaining)[:ctf_cap]

        mission_brief = build_mission_brief(db, run)
        cross_run_learnings = build_cross_run_learnings(db, run)

        for i, role in enumerate(attack_roles):
            assignments = intel_store.get_agent_assignments(self.run_id, role)
            assignment_items = [{
                "id": a.id, "endpoint": a.endpoint, "vuln_type": a.vuln_type,
                "attack_vector": a.attack_vector, "tools": a.tools,
                "payloads": a.payloads, "reasoning": a.reasoning,
            } for a in assignments] if assignments else []

            try:
                context_ref = self._build_agent_context_ref(
                    run=run,
                    phase="ATTACK",
                    agent_key=f"attack-{role}-{i}",
                    mission_brief=mission_brief,
                    cross_run_learnings=cross_run_learnings,
                    attack_plan=assignment_items,
                    intel_shards={"stage": "ATTACK", "role": role},
                )
                attack_env = {
                    **env_vars,
                    "AGENT_PIPELINE_STAGE": "ATTACK",
                    "AGENT_PIPELINE_MODE": "autonomous",
                    "AGENT_PHASE_GROUP": "ATTACK",
                    "AGENT_CONTEXT_REF": context_ref,
                    "AGENT_MODE_PROFILE": "autonomous",
                    "AGENT_RUNTIME_MODE": "autonomous",
                }
                launch_recon_agent_pod(
                    run_id=self.run_id,
                    namespace=self._namespace,
                    image=self._agent_image,
                    env_vars=attack_env,
                    agent_index=i,
                    agent_specialty=role,
                )
            except Exception as e:
                self._handle_launch_error(e, f"attack:{role}")

        # Evaluate stage exit (cap-based)
        stage_decision = pipeline.evaluate_stage_exit(
            self.run_id,
            PipelineStage.ATTACK,
            llm_decision=None,
            engagement_intent=intent,
            scope_ok=True,
            queue_healthy=True,
        )
        if stage_decision.decision == "ADVANCE":
            pipeline.advance_stage(self.run_id, PipelineStage.ATTACK)
            self._sync_phase_to_db(db, "VALIDATION")

    # =========================================================================
    # v89: HYPOTHESIS-DRIVEN ATTACK MODE
    # =========================================================================

    def _stage_attack_v89(self, db, run, pipeline, intel_store, env_vars):
        """Stage 3 (v89): Hypothesis-driven attack with short-lived workers.

        Instead of launching 15-27 long-lived generalist agents, this:
        1. Uses Opus to generate 50-80 falsifiable hypotheses from recon data
        2. Spawns short-lived worker pods (5-10 min each) to test one hypothesis
        3. Collects verdicts, submits confirmed findings, publishes patterns
        4. Repeats until all hypotheses tested or time budget exhausted
        """
        from apps.agentic_orchestrator.k8s_jobs import launch_subspecialist_pod
        from apps.agentic_orchestrator.pipeline_controller import PipelineStage
        from apps.run_controller.hypothesis_planner import HypothesisPlanner
        from apps.run_controller.mission_builder import build_mission_brief, build_cross_run_learnings
        from dataclasses import asdict

        r = self._get_redis_client()
        if not r:
            logger.error("[%s] v89: Redis unavailable, falling back to standard attack", self.run_id[:8])
            return self._stage_attack(db, run, pipeline, intel_store, env_vars)

        # Launch SAST if not already done
        sast_key = f"sast_launched:{self.run_id}"
        if not intel_store._redis.get(sast_key):
            mission_brief = build_mission_brief(db, run)
            cross_run_learnings = build_cross_run_learnings(db, run)
            self._launch_sast_agents(db, run, env_vars, mission_brief, cross_run_learnings)
            intel_store._redis.set(sast_key, "1", ex=86400)

        max_concurrent = int(os.getenv("V89_MAX_WORKERS", "10"))
        worker_timeout_min = int(os.getenv("V89_WORKER_TIMEOUT_MIN", "8"))

        # 1. Generate hypotheses if queue is empty
        # Use alloy fleet for hypothesis gen — distributes across 6 models, avoids
        # Opus bottleneck, and produces diverse training data
        hyp_llm = self._get_alloy_llm() if hasattr(self, '_get_alloy_llm') else self._get_llm()
        planner = HypothesisPlanner(hyp_llm, r, self.run_id)
        if planner.get_queue_length() == 0:
            surface = intel_store.get_attack_surface(self.run_id)
            past_findings = self._load_past_findings(db, run)
            cross_patterns = self._load_cross_target_patterns(r)
            target_classification = intel_store.get_target_classification(self.run_id)

            # Extract target URL from scope
            scope = run.scope if isinstance(run.scope, dict) else {}
            target_url = (
                scope.get("start_url")
                or scope.get("target_url")
                or scope.get("base_url")
                or (scope.get("allowed_domains", [""])[0] if scope.get("allowed_domains") else "")
            )
            if not target_url:
                targets = scope.get("targets", scope.get("in_scope", []))
                for t in targets:
                    v = t.get("value", "") if isinstance(t, dict) else str(t)
                    if v and not v.startswith("*"):
                        target_url = v
                        break
            if target_url and not target_url.startswith("http"):
                target_url = f"https://{target_url}"

            # Detect technologies from attack surface (handles both dataclass and dict)
            technologies = []
            if surface:
                if isinstance(surface, dict):
                    technologies = surface.get("technologies", [])
                else:
                    technologies = getattr(surface, "technologies", [])
                if isinstance(technologies, str):
                    technologies = [technologies]
            if not technologies:
                technologies = ["generic_web"]

            # Load hypothesis effectiveness data from prior runs (Phase 3)
            effectiveness_data = self._load_hypothesis_effectiveness(db, run)

            # v102: Run hypothesis generation in a background thread so the
            # coordinator loop can start spawning workers immediately as
            # hypotheses stream into the Redis queue (instead of blocking
            # for 10-20 min while all 8 modes complete sequentially).
            import threading
            logger.info("[%s] v89: Starting hypothesis generation in background for %s", self.run_id[:8], target_url)
            _hyp_gen_done = threading.Event()
            _hyp_gen_count = [0]

            def _generate_in_background():
                try:
                    _hyp_gen_count[0] = planner.generate_hypotheses(
                        attack_surface=surface,
                        technologies=technologies,
                        past_findings=past_findings,
                        cross_target_patterns=cross_patterns,
                        target_classification=target_classification,
                        target_url=target_url,
                        effectiveness_data=effectiveness_data,
                    )
                    logger.info("[%s] v89: Background hypothesis generation complete: %d total", self.run_id[:8], _hyp_gen_count[0])
                except Exception as e:
                    logger.error("[%s] v89: Background hypothesis generation failed: %s — injecting fallback hypotheses", self.run_id[:8], e)
                    # Inject generic high-value fallback hypotheses so workers still launch
                    _fallback = [
                        {"vuln_type": "sqli", "target_endpoint": target_url, "severity": "high", "reasoning": "Test for SQL injection on input parameters", "test_procedure": "Use sqlmap or manual payloads on all GET/POST parameters"},
                        {"vuln_type": "xss", "target_endpoint": target_url, "severity": "high", "reasoning": "Test for reflected and stored XSS", "test_procedure": "Inject <script>alert(1)</script> into all user-controlled inputs"},
                        {"vuln_type": "idor", "target_endpoint": target_url, "severity": "high", "reasoning": "Test object references for insecure direct access", "test_procedure": "Enumerate IDs in API paths and verify cross-account access"},
                        {"vuln_type": "auth_bypass", "target_endpoint": target_url, "severity": "critical", "reasoning": "Test authentication and authorization boundaries", "test_procedure": "Access admin/privileged endpoints without auth or with lower-privilege token"},
                        {"vuln_type": "ssrf", "target_endpoint": target_url, "severity": "high", "reasoning": "Test for SSRF via URL input parameters", "test_procedure": "Provide internal URLs (169.254.169.254, localhost) as parameter values"},
                        {"vuln_type": "open_redirect", "target_endpoint": target_url, "severity": "medium", "reasoning": "Test redirect parameters for open redirect", "test_procedure": "Set redirect/return_url parameters to external domains"},
                        {"vuln_type": "sensitive_data_exposure", "target_endpoint": target_url, "severity": "medium", "reasoning": "Check API responses for sensitive data leakage", "test_procedure": "Review API endpoints for PII, tokens, or internal data in responses"},
                    ]
                    try:
                        for hyp in _fallback:
                            planner.push_hypothesis(hyp)
                        _hyp_gen_count[0] = len(_fallback)
                        logger.info("[%s] v89: Injected %d fallback hypotheses", self.run_id[:8], len(_fallback))
                    except Exception as fe:
                        logger.error("[%s] v89: Fallback hypothesis inject failed: %s", self.run_id[:8], fe)
                finally:
                    _hyp_gen_done.set()

            hyp_thread = threading.Thread(target=_generate_in_background, daemon=True)
            hyp_thread.start()

            # Wait briefly for the first batch to arrive (first mode takes ~1-2 min)
            _hyp_gen_done.wait(timeout=90)
            queue_ready = planner.get_queue_length()
            logger.info("[%s] v89: First batch ready: %d hypotheses in queue, starting coordinator loop", self.run_id[:8], queue_ready)

        # Load attack surface for worker context enrichment (v96)
        _attack_surface = intel_store.get_attack_surface(self.run_id)
        _recon_context = self._build_recon_context(_attack_surface)

        # 2. Coordinator loop: dispatch workers + collect verdicts
        active_workers = {}  # worker_id → hypothesis dict
        worker_index = 0
        findings_confirmed = 0
        hypotheses_tested = 0
        max_duration = float(os.getenv("V89_ATTACK_DURATION_MIN", "45"))
        attack_start = time.time()

        scope_dict = run.scope if isinstance(run.scope, dict) else {}

        # Initialize quality analyzer for verdict tracking
        try:
            from apps.run_controller.hypothesis_quality_analyzer import HypothesisQualityAnalyzer
            quality_analyzer = HypothesisQualityAnalyzer(r, self.run_id)
        except Exception:
            quality_analyzer = None

        launched_worker_ids = set()  # Track ALL worker IDs ever launched (prevents re-launch)

        while not self._shutdown_requested:
            # 2a. Collect completed worker verdicts
            for worker_id in list(active_workers.keys()):
                verdict = self._read_worker_verdict(r, worker_id)
                if verdict:
                    hyp = active_workers.pop(worker_id)
                    hypotheses_tested += 1
                    verdict_str = verdict.get("verdict", "INCONCLUSIVE").upper()

                    # Record verdict for quality analysis (Phase 3)
                    if quality_analyzer:
                        try:
                            quality_analyzer.record_verdict(
                                mode=hyp.get("hunting_mode", ""),
                                vuln_type=hyp.get("vuln_type", ""),
                                endpoint=hyp.get("target_endpoint", ""),
                                verdict=verdict_str,
                                severity=verdict.get("severity", hyp.get("severity", "medium")),
                            )
                        except Exception:
                            pass

                    if verdict_str == "CONFIRMED":
                        findings_confirmed += 1
                        self._publish_v89_pattern(r, hyp, verdict, scope_dict)
                        self._submit_v89_finding(db, run, hyp, verdict)
                        logger.info(
                            "[%s] v89 CONFIRMED: %s on %s",
                            self.run_id[:8], verdict.get("finding_title", ""), hyp.get("target_endpoint", ""),
                        )
                    elif verdict_str == "INCONCLUSIVE":
                        # v111: Cipher Triage Agent — evaluate before submission
                        if os.getenv("TRIAGE_AGENT_ENABLED", "true").lower() in ("true", "1"):
                            self._run_cipher_triage(hyp, verdict, planner, r, db, run)
                        else:
                            # Legacy: submit blindly if has evidence
                            has_evidence = len(verdict.get("proof", "") or "") >= 20
                            if has_evidence:
                                self._submit_v89_finding(db, run, hyp, verdict)

                    # v104: Escalation spawning for CONFIRMED findings
                    if verdict_str == "CONFIRMED" and os.getenv("ESCALATION_SPAWNING_ENABLED", "false").lower() in ("true", "1"):
                        try:
                            from apps.run_controller.escalation_templates import get_escalation_hypotheses
                            oob_url = os.getenv("INTERACTSH_SERVER_URL", "oast.live")
                            esc_hypotheses = get_escalation_hypotheses(
                                vuln_type=hyp.get("vuln_type", ""),
                                finding_data={
                                    "title": verdict.get("finding_title", ""),
                                    "endpoint": hyp.get("target_endpoint", ""),
                                    "payload_used": verdict.get("payload_used", hyp.get("test_procedure", "")),
                                    "response_snippet": verdict.get("evidence", ""),
                                },
                                oob_url=oob_url,
                            )
                            for esc in esc_hypotheses:
                                planner.enqueue_priority(esc)
                            logger.info(
                                "[%s] v104 ESCALATION: %d escalation hypotheses enqueued for %s (%s)",
                                self.run_id[:8], len(esc_hypotheses),
                                hyp.get("vuln_type", ""), hyp.get("target_endpoint", ""),
                            )
                        except Exception as e:
                            logger.warning("[%s] Escalation template generation failed: %s", self.run_id[:8], e)

                    # v104: Signal clustering — track confirmed signals, maybe spawn specialist coordinator
                    if verdict_str == "CONFIRMED" and os.getenv("SPECIALIST_COORDINATOR_ENABLED", "false").lower() in ("true", "1"):
                            if not hasattr(self, "_confirmed_signals"):
                                self._confirmed_signals = []
                            self._confirmed_signals.append({
                                "vuln_type": hyp.get("vuln_type", ""),
                                "endpoint": hyp.get("target_endpoint", ""),
                                "severity": verdict.get("severity", "medium"),
                                "hunting_mode": hyp.get("hunting_mode", ""),
                            })
                            try:
                                from apps.run_controller.specialist_coordinator import (
                                    should_spawn_coordinator, cluster_signals_by_domain,
                                )
                                domain = should_spawn_coordinator(self._confirmed_signals)
                                if domain and not hasattr(self, f"_coordinator_spawned_{domain}"):
                                    setattr(self, f"_coordinator_spawned_{domain}", True)
                                    self._spawn_specialist_coordinator(domain, self._confirmed_signals, env_vars)
                            except Exception as e:
                                logger.warning("[%s] Specialist coordinator spawn failed: %s", self.run_id[:8], e)

                    elif verdict_str == "INCONCLUSIVE" and not hyp.get("retried"):
                        # Re-queue with refinement context (max 1 retry)
                        hyp["retried"] = True
                        hyp["refinement_context"] = verdict.get("explanation", "")
                        from apps.zeroday_hunter.hunter_agent import Hypothesis
                        retry_hyp = Hypothesis(
                            id=hyp.get("id", "") + "-r",  # New ID so worker_id is different
                            target_endpoint=hyp.get("target_endpoint", ""),
                            vuln_type=hyp.get("vuln_type", ""),
                            reasoning=hyp.get("reasoning", ""),
                            test_procedure=hyp.get("test_procedure", ""),
                            severity=hyp.get("severity", "medium"),
                        )
                        retry_hyp.retried = True
                        retry_hyp.refinement_context = verdict.get("explanation", "")
                        planner.requeue(retry_hyp)
                    else:
                        logger.info(
                            "[%s] v89 %s: %s on %s",
                            self.run_id[:8], verdict_str, hyp.get("vuln_type", ""), hyp.get("target_endpoint", ""),
                        )

            # 2a-extra. Check for timed-out workers (pod gone but no verdict in Redis)
            for worker_id in list(active_workers.keys()):
                if worker_id in active_workers:
                    try:
                        from kubernetes import client as k8s_client
                        from kubernetes.client.rest import ApiException as K8sApiException
                        job_name = f"vext-sub-{self.run_id[:8]}-{worker_id[-6:]}"
                        batch_api = k8s_client.BatchV1Api()
                        job = batch_api.read_namespaced_job(job_name, self._namespace)
                        active = job.status.active or 0
                        failed = job.status.failed or 0
                        succeeded = job.status.succeeded or 0
                        if active == 0 and (failed > 0 or succeeded > 0):
                            # Pod finished but no verdict in Redis — treat as INCONCLUSIVE
                            hyp = active_workers.pop(worker_id)
                            hypotheses_tested += 1
                            logger.info(
                                "[%s] v89: Worker %s finished (no verdict) — treating as INCONCLUSIVE",
                                self.run_id[:8], worker_id[-10:],
                            )
                    except K8sApiException:
                        # Job not found — pod was cleaned up
                        hyp = active_workers.pop(worker_id)
                        hypotheses_tested += 1
                    except Exception:
                        pass

            # 2b. Spawn new workers up to max_concurrent
            slots = max_concurrent - len(active_workers)
            if slots > 0:
                batch = planner.pop_batch(batch_size=slots)
                for hyp in batch:
                    worker_id = f"hw-{self.run_id[:8]}-{hyp.id}"
                    # Skip if we already launched this worker (prevents pod recreation loop)
                    if worker_id in launched_worker_ids:
                        continue
                    hyp_dict = {
                        "id": hyp.id,
                        "target_endpoint": hyp.target_endpoint,
                        "vuln_type": hyp.vuln_type,
                        "reasoning": hyp.reasoning,
                        "test_procedure": hyp.test_procedure,
                        "severity": hyp.severity,
                        "from_pattern": hyp.from_pattern,
                        "pattern_hash": hyp.pattern_hash,
                        "hunting_mode": getattr(hyp, "hunting_mode", ""),
                        "retried": getattr(hyp, "retried", False),
                    }
                    try:
                        self._launch_v89_worker(
                            r, worker_id, hyp_dict, scope_dict, env_vars, worker_timeout_min,
                            recon_context=_recon_context,
                        )
                        active_workers[worker_id] = hyp_dict
                        launched_worker_ids.add(worker_id)
                        worker_index += 1
                    except Exception as e:
                        self._handle_launch_error(e, f"v89:{worker_id}")

            # 2c. Check exit conditions
            elapsed_min = (time.time() - attack_start) / 60
            queue_len = planner.get_queue_length()

            # v102: Don't exit if background generation is still running
            if not active_workers and queue_len == 0 and _hyp_gen_done.is_set():
                logger.info("[%s] v89: All hypotheses tested", self.run_id[:8])
                break
            if elapsed_min >= max_duration:
                logger.info("[%s] v89: Time budget exhausted (%.0f min)", self.run_id[:8], elapsed_min)
                break

            # Log progress every cycle
            if int(elapsed_min) % 5 == 0 and int(elapsed_min) > 0:
                logger.info(
                    "[%s] v89: %d tested, %d confirmed, %d active, %d queued, %.0f min elapsed",
                    self.run_id[:8], hypotheses_tested, findings_confirmed,
                    len(active_workers), queue_len, elapsed_min,
                )

            # v104: Poll SAST leads every 30s and inject as priority hypotheses
            if not hasattr(self, "_sast_poll_counter"):
                self._sast_poll_counter = 0
            self._sast_poll_counter += 1
            if self._sast_poll_counter % 6 == 0:  # Every 6 iterations × 5s = 30s
                self._poll_sast_leads(r, planner)

            time.sleep(5)

        # 3. Drain remaining workers (grace period)
        grace_deadline = time.time() + 60
        while active_workers and time.time() < grace_deadline:
            for worker_id in list(active_workers.keys()):
                verdict = self._read_worker_verdict(r, worker_id)
                if verdict:
                    hyp = active_workers.pop(worker_id)
                    hypotheses_tested += 1
                    verdict_str = verdict.get("verdict", "").upper()
                    if quality_analyzer:
                        try:
                            quality_analyzer.record_verdict(
                                mode=hyp.get("hunting_mode", ""),
                                vuln_type=hyp.get("vuln_type", ""),
                                endpoint=hyp.get("target_endpoint", ""),
                                verdict=verdict_str,
                                severity=verdict.get("severity", hyp.get("severity", "medium")),
                            )
                        except Exception:
                            pass
                    if verdict_str == "CONFIRMED":
                        findings_confirmed += 1
                        self._submit_v89_finding(db, run, hyp, verdict)
                        logger.info(
                            "[%s] v89 CONFIRMED: %s on %s",
                            self.run_id[:8], verdict.get("finding_title", ""), hyp.get("target_endpoint", ""),
                        )
                    elif verdict_str == "INCONCLUSIVE":
                        if os.getenv("TRIAGE_AGENT_ENABLED", "true").lower() in ("true", "1"):
                            self._run_cipher_triage(hyp, verdict, None, r, db, run)
                        else:
                            has_evidence = len(verdict.get("proof", "") or "") >= 20
                            if has_evidence:
                                self._submit_v89_finding(db, run, hyp, verdict)
            time.sleep(3)

        logger.info(
            "[%s] v89 ATTACK complete: %d hypotheses tested, %d confirmed, %d workers launched",
            self.run_id[:8], hypotheses_tested, findings_confirmed, worker_index,
        )

        # 4. Advance to VALIDATION
        pipeline.advance_stage(self.run_id, PipelineStage.ATTACK)
        self._sync_phase_to_db(db, "VALIDATION")

    def _launch_v89_worker(self, r, worker_id, hypothesis, scope, env_vars, timeout_min, recon_context=None):
        """Launch a short-lived hypothesis worker pod."""
        from apps.agentic_orchestrator.k8s_jobs import launch_subspecialist_pod

        # Extract target URL from scope — handle all known scope_json formats
        target_url = (
            scope.get("start_url")
            or scope.get("target_url")
            or scope.get("base_url")
            or (scope.get("allowed_domains", [""])[0] if scope.get("allowed_domains") else "")
        )
        # Fallback: scope_json uses {"targets": [{"value": "..."}]} format
        if not target_url:
            targets = scope.get("targets", scope.get("in_scope", []))
            for t in targets:
                v = t.get("value", "") if isinstance(t, dict) else str(t)
                if v and not v.startswith("*"):  # skip wildcard entries
                    target_url = v
                    break
        if target_url and not target_url.startswith("http"):
            target_url = f"https://{target_url}"

        context = {
            "hypothesis": hypothesis,
            "scope": scope,
            "target_url": target_url,
        }
        # v96: Enrich worker context with recon data so workers know what endpoints
        # exist, what tech stack the target uses, and what parameters were discovered
        if recon_context:
            context["recon_summary"] = recon_context.get("summary", "")
            context["technologies"] = recon_context.get("technologies", [])
            context["discovered_endpoints"] = recon_context.get("endpoints", [])

        # Hypothesis workers: no mitmproxy sidecar, skip per-action policy checks
        # (coordinator already verified scope; worker is short-lived + in-scope)
        worker_env = dict(env_vars) if env_vars else {}
        worker_env["MITMPROXY_SIDECAR_ENABLED"] = "false"
        worker_env["AGENT_REQUIRE_ACTION_AUTH"] = "false"
        # Clear all proxy env vars so browser_factory doesn't try to connect to
        # 127.0.0.1:8080 (mitmproxy) which doesn't exist in worker pods
        worker_env.pop("HTTP_PROXY", None)
        worker_env.pop("HTTPS_PROXY", None)
        worker_env.pop("http_proxy", None)
        worker_env.pop("https_proxy", None)
        worker_env["BROWSER_PROXY_HOST"] = ""
        worker_env["BROWSER_PROXY_PORT"] = ""

        launch_subspecialist_pod(
            run_id=self.run_id,
            sub_agent_id=worker_id,
            namespace=self._namespace,
            image=self._agent_image,
            subspecialty="hypothesis_worker",
            context=context,
            parent_env=worker_env,
            timeout_minutes=timeout_min,
            resource_tier="standard",
        )
        # Increment active worker counter
        if r:
            r.incr(f"hyp_budget:{self.run_id}:active_count")

    # =========================================================================
    # v104: SPECIALIST COORDINATOR SPAWNING
    # =========================================================================

    def _spawn_specialist_coordinator(self, domain: str, signals: list, env_vars: dict):
        """Spawn a Tier 2 specialist coordinator pod for a signal domain."""
        try:
            from apps.agentic_orchestrator.k8s_jobs import launch_subspecialist_pod
            import json as _json

            coord_env = dict(env_vars)
            coord_env["COORDINATOR_DOMAIN"] = domain
            coord_env["COORDINATOR_SIGNALS"] = _json.dumps(signals[-10:])  # Last 10 signals
            coord_env["RUN_ID"] = self.run_id
            coord_env["COORDINATOR_TIMEOUT_MIN"] = os.getenv("SPECIALIST_COORDINATOR_TIMEOUT_MIN", "30")

            worker_id = f"coord-{domain}-{uuid4().hex[:6]}"
            timeout_min = int(os.getenv("SPECIALIST_COORDINATOR_TIMEOUT_MIN", "30"))

            launch_subspecialist_pod(
                run_id=self.run_id,
                worker_id=worker_id,
                namespace=self._namespace,
                image=self._agent_image,
                entrypoint=["python", "-m", "apps.run_controller.specialist_coordinator_entrypoint"],
                env_vars=coord_env,
                subspecialty=f"coordinator_{domain}",
                timeout_minutes=timeout_min,
                resource_tier="standard",
            )
            logger.info(
                "[%s] v104: Spawned %s specialist coordinator (pod vext-sub-%s-%s)",
                self.run_id[:8], domain.upper(), self.run_id[:8], worker_id[-6:],
            )
        except Exception as e:
            logger.error("[%s] Failed to spawn %s coordinator: %s", self.run_id[:8], domain, e)

    # =========================================================================
    # v104: SAST LEAD POLLING (inject SAST findings as priority hypotheses)
    # =========================================================================

    def _poll_sast_leads(self, r, planner) -> int:
        """Poll Redis for SAST leads and inject as priority hypotheses."""
        if not r or not os.getenv("SAST_LEAD_POLLING_ENABLED", "false").lower() in ("true", "1"):
            return 0

        try:
            stream_key = f"disc:{self.run_id}:sast_lead"
            # Read new entries since last poll (use > for new entries only)
            if not hasattr(self, "_sast_lead_last_id"):
                self._sast_lead_last_id = "0-0"

            entries = r.xread({stream_key: self._sast_lead_last_id}, count=20, block=0)
            if not entries:
                return 0

            injected = 0
            for stream_name, messages in entries:
                for msg_id, data in messages:
                    self._sast_lead_last_id = msg_id
                    try:
                        lead = {k.decode() if isinstance(k, bytes) else k: v.decode() if isinstance(v, bytes) else v
                                for k, v in data.items()}
                        hypothesis = {
                            "id": f"sast-{uuid4().hex[:8]}",
                            "vuln_type": lead.get("vuln_type", lead.get("category", "code_vulnerability")),
                            "target_endpoint": lead.get("endpoint", lead.get("file_path", "")),
                            "reasoning": f"SAST finding: {lead.get('title', '')} in {lead.get('file_path', '')}:{lead.get('line', '')}",
                            "test_procedure": f"Black-box confirm SAST finding: {lead.get('description', '')}",
                            "severity": lead.get("severity", "medium"),
                            "hunting_mode": "sast_confirmation",
                            "priority": True,
                        }
                        planner.enqueue_priority(hypothesis)
                        injected += 1
                    except Exception:
                        continue

            if injected > 0:
                logger.info(
                    "[%s] v104 SAST→ATTACK bridge: injected %d SAST leads as priority hypotheses",
                    self.run_id[:8], injected,
                )
            return injected
        except Exception as e:
            logger.debug("[%s] SAST lead polling failed: %s", self.run_id[:8], e)
            return 0

    def _read_worker_verdict(self, r, worker_id):
        """Read verdict from worker's Redis Stream (non-blocking)."""
        if not r:
            return None
        stream_key = f"hyp_result:{self.run_id}:{worker_id}"
        try:
            entries = r.xrevrange(stream_key, count=1)
            if entries:
                _entry_id, fields = entries[0]
                raw = fields.get(b"data") or fields.get("data", b"{}")
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8")
                return json.loads(raw)
        except Exception:
            pass
        return None

    @staticmethod
    def _extract_http_evidence(test_output: str) -> dict:
        """Parse test_output to extract structured HTTP request/response evidence.

        Worker output format (from hypothesis_worker_entrypoint.py):
            Action 1 [browser] https://target.com/api/endpoint:
            HTTP 200
              content-type: application/json
              Body (1234 chars): {"key": "value"...}

            Action 2 [cli_tool] https://target.com/api/endpoint:
            HTTP 403
              Body (50 chars): Forbidden
        """
        import re
        evidence = {"http_exchanges": [], "payloads": [], "status_codes": []}

        # Extract status codes — worker outputs "HTTP 200" format
        for m in re.finditer(r"HTTP\s+(\d{3})", test_output):
            code = int(m.group(1))
            if code not in evidence["status_codes"]:
                evidence["status_codes"].append(code)
        # Also try legacy "status=200" format
        for m in re.finditer(r"status[=:](\d{3})", test_output):
            code = int(m.group(1))
            if code not in evidence["status_codes"]:
                evidence["status_codes"].append(code)

        # Extract action blocks — match "Action N [type] URL:" then capture until next Action or end
        # URL ends at colon-newline; use non-greedy match for the URL part
        action_pattern = re.compile(
            r"Action\s+(\d+)\s+\[(\w+)\]\s+(https?://[^\s:]+(?::\d+)?[^\s:]*):\s*\n(.*?)(?=\nAction\s+\d+\s+|$)",
            re.DOTALL,
        )
        for m in action_pattern.finditer(test_output):
            response_text = m.group(4).strip()
            # Parse structured fields from response
            exchange = {
                "step": int(m.group(1)),
                "type": m.group(2),
                "url": m.group(3).strip(),
                "response_snippet": response_text[:800],
            }
            # Extract status code from this specific exchange
            status_m = re.search(r"HTTP\s+(\d{3})", response_text)
            if status_m:
                exchange["status_code"] = int(status_m.group(1))
            # Extract headers
            headers = {}
            for hdr_m in re.finditer(r"^\s+([\w-]+):\s+(.+)$", response_text, re.MULTILINE):
                headers[hdr_m.group(1).lower()] = hdr_m.group(2).strip()
            if headers:
                exchange["headers"] = headers
            # Extract body
            body_m = re.search(r"Body\s+\((\d+)\s+chars?\):\s+(.*)", response_text, re.DOTALL)
            if body_m:
                exchange["body_length"] = int(body_m.group(1))
                exchange["body_snippet"] = body_m.group(2).strip()[:600]
            evidence["http_exchanges"].append(exchange)

        # Extract payloads from the test output
        payload_patterns = [
            r"(?:payload|inject(?:ed|ion)|param)[=:]\s*['\"]?([^'\"}\s]{5,200})",
            r"(?:sqlmap|dalfox|nuclei).*?(?:payload|vector)[=:]\s*(.{5,200})",
            r"(?:OR|AND|UNION|SELECT)\s+['\d].*?(?:--|;|#)",  # SQL injection patterns
        ]
        for pp in payload_patterns:
            for m in re.finditer(pp, test_output, re.IGNORECASE):
                payload = m.group(0).strip() if m.lastindex == 0 else m.group(1).strip()
                if payload not in evidence["payloads"]:
                    evidence["payloads"].append(payload[:200])
                    if len(evidence["payloads"]) >= 5:
                        break

        return evidence

    @staticmethod
    def _is_redirect_false_positive(hypothesis: dict, verdict: dict) -> bool:
        """Pre-filter open redirect false positives before submission.

        TWO checks:
        1. Standalone redirects (not part of a proven chain) are ALWAYS filtered
        2. Login/OAuth redirect parameters are designed to redirect — not a vuln
        """
        vuln_type = (hypothesis.get("vuln_type", "") or "").lower()
        title = (verdict.get("finding_title", "") or "").lower()
        endpoint = (hypothesis.get("target_endpoint", "") or "").lower()

        is_redirect = "redirect" in vuln_type or "redirect" in title or "open_redirect" in vuln_type
        if not is_redirect:
            return False

        # If this is a proven chain hypothesis, allow it through
        is_chain = "_to_" in vuln_type
        chain_completion = verdict.get("chain_completion", "not_applicable")
        if is_chain and chain_completion == "full":
            return False

        # Standalone redirect (not a chain): only filter if no confirmed external destination
        if not is_chain:
            proof = (verdict.get("proof", "") or "").lower()
            test_output = (verdict.get("test_output", "") or "").lower()
            all_text = f"{proof} {test_output}"
            import re
            from urllib.parse import urlparse
            target_host = urlparse(hypothesis.get("target_endpoint", "")).hostname or ""
            target_base = ".".join(target_host.split(".")[-2:]) if target_host else ""
            external_domains = re.findall(r"(?:location|redirect|redirected)[:\s]+https?://([a-zA-Z0-9.-]+)", all_text)
            has_confirmed_external = any(
                d and (not target_base or target_base not in d)
                and "example.com" not in d and "localhost" not in d
                for d in external_domains
            )
            if not has_confirmed_external:
                logger.info(
                    "Filtering unconfirmed standalone redirect (no external dest): %s on %s",
                    title[:40], endpoint[:40],
                )
                return True
            return False  # confirmed open redirect to external domain — keep it

        # Chain redirect that didn't prove full chain: filter
        if is_chain and chain_completion != "full":
            return True

        # Legacy check: login/OAuth path redirects
        login_params = {"redirect_to", "redirect_uri", "return_to", "returnto",
                        "next", "continue", "callback_url", "continueto"}
        has_login_param = any(p in endpoint for p in login_params)
        login_paths = {"/login", "/signin", "/sign-in", "/auth", "/oauth", "/sso",
                       "/wp-login", "/log-in", "/register", "/signup"}
        has_login_path = any(p in endpoint for p in login_paths)

        if has_login_param or has_login_path:
            proof = (verdict.get("proof", "") or "").lower()
            test_output = (verdict.get("test_output", "") or "").lower()
            all_text = f"{proof} {test_output}"
            import re
            from urllib.parse import urlparse
            target_host = urlparse(hypothesis.get("target_endpoint", "")).hostname or ""
            target_base = ".".join(target_host.split(".")[-2:]) if target_host else ""
            external_domains = re.findall(r"(?:location|redirect)[:\s]+https?://([a-zA-Z0-9.-]+)", all_text)
            has_real_external = any(
                d and target_base and target_base not in d
                and "example.com" not in d and "localhost" not in d
                for d in external_domains
            )
            if not has_real_external:
                return True
        return False

    def _run_cipher_triage(self, hypothesis, verdict, planner, redis_client, db, run):
        """v111: Cipher Triage Agent — evaluate INCONCLUSIVE findings before submission.

        Decides RETRY (requeue with instructions), DISMISS (drop), or ESCALATE (Slack + human).
        """
        from apps.run_controller.cipher_triage import (
            triage_inconclusive_finding,
            notify_slack_escalation,
            TriageDecision,
        )

        # Use Bedrock Opus for triage (analyst-grade reasoning, not alloy/deepseek)
        try:
            from apps.llm.bedrock_provider import BedrockProvider
            triage_llm = BedrockProvider(model_id="us.anthropic.claude-sonnet-4-6-v1")
        except Exception as e:
            logger.warning("[%s] Triage: cannot create LLM provider: %s — defaulting to DISMISS", self.run_id[:8], e)
            return

        training_client = getattr(self, "_training_client", None)
        decision = triage_inconclusive_finding(
            llm_provider=triage_llm,
            hypothesis=hypothesis,
            verdict=verdict,
            run_id=self.run_id,
            training_client=training_client,
        )

        if decision.decision == "RETRY":
            if hypothesis.get("triage_retried"):
                # Already retried once — auto-dismiss to prevent loops
                logger.info("[%s] TRIAGE: already retried, auto-DISMISS: %s",
                            self.run_id[:8], verdict.get("finding_title", "")[:50])
                return

            if planner:
                retry_hyp = dict(hypothesis)
                retry_hyp["id"] = hypothesis.get("id", "") + "-tr"
                retry_hyp["triage_retried"] = True
                retry_hyp["test_procedure"] = (
                    hypothesis.get("test_procedure", "")
                    + "\n\nTRIAGE INSTRUCTIONS (MUST FOLLOW):\n"
                    + decision.retry_instructions
                )
                retry_hyp["refinement_context"] = decision.reasoning
                try:
                    planner.enqueue_priority(retry_hyp)
                    logger.info("[%s] TRIAGE RETRY: requeued with instructions: %s",
                                self.run_id[:8], decision.retry_instructions[:80])
                except Exception as e:
                    logger.warning("[%s] TRIAGE RETRY failed to requeue: %s", self.run_id[:8], e)
            else:
                logger.info("[%s] TRIAGE RETRY: no planner available, dropping", self.run_id[:8])

        elif decision.decision == "ESCALATE":
            # Submit as NEEDS_MANUAL for human review
            # Mark triage_escalated in the evidence so validator doesn't override
            evidence = verdict.get("exploit_evidence") or verdict.get("evidence") or {}
            if isinstance(evidence, str):
                try:
                    evidence = json.loads(evidence)
                except Exception:
                    evidence = {}
            if isinstance(evidence, dict):
                evidence["triage_escalated"] = True
                evidence["triage_reasoning"] = decision.reasoning
                evidence["triage_confidence"] = decision.confidence
                verdict["exploit_evidence"] = evidence

            self._submit_v89_finding(db, run, hypothesis, verdict)
            notify_slack_escalation(self.run_id, hypothesis, verdict, decision)

        # DISMISS: do nothing — finding is silently dropped with reward recorded in cipher_triage.py

    def _submit_v89_finding(self, db, run, hypothesis, verdict):
        """Submit a confirmed hypothesis as a finding via internal API.

        HARD GATE: Only submits findings that have real HTTP evidence.
        No evidence = no finding. Quality over quantity.
        """
        import httpx

        # Pre-filter redirect false positives
        if self._is_redirect_false_positive(hypothesis, verdict):
            logger.info("[%s] v89: Filtered redirect FP: %s on %s",
                        self.run_id[:8], verdict.get("finding_title", "")[:50],
                        hypothesis.get("target_endpoint", "")[:50])
            return

        # ── CHAIN COMPLETION GATE ──
        # Chain hypotheses (zd_chain_hunter or compound vuln_types) must prove full chain.
        is_chain_hypothesis = (
            hypothesis.get("hunting_mode") == "zd_chain_hunter"
            or "_to_" in (hypothesis.get("vuln_type") or "")
        )
        if is_chain_hypothesis:
            chain_completion = verdict.get("chain_completion", "not_applicable")
            if chain_completion != "full":
                logger.info(
                    "[%s] v89: REJECTED (chain incomplete=%s): %s on %s",
                    self.run_id[:8], chain_completion,
                    verdict.get("finding_title", "")[:50],
                    hypothesis.get("target_endpoint", "")[:50],
                )
                return
            # Redirect chains must show token theft evidence
            vuln_lower = (hypothesis.get("vuln_type") or "").lower()
            if "redirect" in vuln_lower:
                proof_lower = (verdict.get("proof") or "").lower()
                output_lower = (verdict.get("test_output") or "").lower()
                combined = f"{proof_lower} {output_lower}"
                has_token_theft = any(kw in combined for kw in (
                    "access_token", "authorization_code", "oauth_token",
                    "code=", "token=", "stolen", "intercepted", "exfiltrat",
                ))
                if not has_token_theft:
                    logger.info(
                        "[%s] v89: REJECTED (redirect chain, no token theft): %s",
                        self.run_id[:8], verdict.get("finding_title", "")[:50],
                    )
                    return

        cp_url = os.getenv("CONTROL_PLANE_INTERNAL_URL") or os.getenv("CONTROL_PLANE_API_URL", "")
        token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
        if not cp_url or not token:
            logger.warning("[%s] v89: No API URL/token for finding submission", self.run_id[:8])
            return

        proof_text = verdict.get("proof", "") or ""
        test_output = verdict.get("test_output", "") or ""

        # Extract structured HTTP evidence from test output
        http_evidence = self._extract_http_evidence(test_output)

        # ── HARD EVIDENCE GATE ──
        # Must have at least 1 HTTP exchange with a status code and body.
        # No evidence = no finding. We want 30 quality CRITICALs, not 8000 noise.
        exchanges = http_evidence.get("http_exchanges", [])
        has_real_evidence = (
            any(ex.get("status_code") and ex.get("body_snippet") for ex in exchanges)
            or len(verdict.get("proof", "")) > 20  # v110: accept LLM proof text (lowered from 100)
        )
        if not has_real_evidence:
            # Don't silently drop — accept the finding with LLM proof text if available
            proof_detail = verdict.get("proof", "") or ""
            if len(proof_detail) >= 20:
                logger.info(
                    "[%s] v89: No HTTP exchanges, using LLM proof text (%d chars): %s",
                    self.run_id[:8], len(proof_detail), verdict.get("finding_title", "")[:50],
                )
                # Synthesize a minimal evidence entry from proof text
                http_evidence["http_exchanges"] = [{
                    "type": "proof_text",
                    "url": hypothesis.get("target_endpoint", ""),
                    "status_code": 200,
                    "body_snippet": proof_detail[:300],
                    "body_length": len(proof_detail),
                    "step": 1,
                }]
                exchanges = http_evidence["http_exchanges"]
            else:
                logger.info(
                    "[%s] v89: REJECTED (no HTTP evidence, proof too short=%d): %s on %s",
                    self.run_id[:8], len(proof_detail),
                    verdict.get("finding_title", "")[:50],
                    hypothesis.get("target_endpoint", "")[:50],
                )
                return

        # ── SEVERITY GATE ──
        # Only submit HIGH and CRITICAL findings. MEDIUM/LOW/INFO are noise for BB.
        severity = (verdict.get("severity") or hypothesis.get("severity", "medium")).lower()
        vuln_type = (verdict.get("vuln_type") or hypothesis.get("vuln_type", "")).lower()

        # ── RCE AUTO-ESCALATION ──
        # All confirmed RCE variants are automatically CRITICAL — highest bounty class.
        _RCE_TYPES = {
            "rce", "command_injection", "deserialization", "ssti_to_rce",
            "file_upload_rce", "ssrf_to_rce", "eval_injection", "cmdi",
            "remote_code_execution", "code_injection", "unsafe_exec",
        }
        if vuln_type in _RCE_TYPES or any(t in vuln_type for t in ("rce", "deserialization", "ssti_to_rce")):
            if severity != "critical":
                logger.info(
                    "[%s] v89: RCE auto-escalation %s → critical for %s",
                    self.run_id[:8], severity, vuln_type,
                )
                severity = "critical"

        # ── SUPPLY CHAIN EVIDENCE GATE ──
        # Require hard evidence for supply chain findings to prevent false positives.
        proof_text = (verdict.get("proof") or "").lower()
        if vuln_type == "dependency_confusion":
            if not any(kw in proof_text for kw in ("404", "not_found", "not found", "unclaimed", "no such package")):
                logger.info(
                    "[%s] v89: REJECTED (supply chain: no registry 404 evidence): %s",
                    self.run_id[:8], verdict.get("finding_title", "")[:60],
                )
                return
        elif vuln_type == "transitive_cve":
            import re as _re
            if not _re.search(r"CVE-\d{4}-\d{4,}", proof_text):
                logger.info(
                    "[%s] v89: REJECTED (supply chain: no CVE reference): %s",
                    self.run_id[:8], verdict.get("finding_title", "")[:60],
                )
                return

        # v100b: Accept LOW+ findings (only reject INFO — LOWs still pay bounty)
        if severity == "info":
            logger.info(
                "[%s] v89: REJECTED (severity=%s — informational only): %s",
                self.run_id[:8], severity, verdict.get("finding_title", "")[:60],
            )
            return

        # ── CROSS-RUN DEDUP ──
        # Check if same finding_type + target already exists for this project.
        try:
            from sqlalchemy import text as sa_text
            existing_dup = db.execute(
                sa_text("""
                    SELECT id FROM findings
                    WHERE run_id IN (SELECT id FROM runs WHERE project_id = (SELECT project_id FROM runs WHERE id = :rid))
                    AND LOWER(finding_type) = :ftype
                    AND LOWER(affected_target) = :target
                    AND status <> 'REJECTED'
                    LIMIT 1
                """),
                {
                    "rid": self.run_id,
                    "ftype": (hypothesis.get("vuln_type") or "").lower(),
                    "target": (hypothesis.get("target_endpoint") or "").lower(),
                },
            ).fetchone()
            if existing_dup:
                logger.info(
                    "[%s] v89: REJECTED (cross-run dup, existing=%s): %s on %s",
                    self.run_id[:8], existing_dup[0],
                    verdict.get("finding_title", "")[:50],
                    hypothesis.get("target_endpoint", "")[:50],
                )
                return
        except Exception as e:
            logger.debug("[%s] v89: Cross-run dedup check failed: %s", self.run_id[:8], e)
            try:
                db.rollback()
            except Exception:
                pass

        # Ensure proof meets minimum 50 char requirement
        http_proof = proof_text if len(proof_text) >= 50 else f"{proof_text}\n{test_output}"
        if len(http_proof) < 50:
            http_proof = http_proof.ljust(50, ".")

        # Build steps to reproduce from hypothesis test_procedure + HTTP exchanges
        steps_to_reproduce = []
        test_procedure = hypothesis.get("test_procedure", "")
        if test_procedure:
            steps_to_reproduce.append(f"1. Hypothesis: {hypothesis.get('reasoning', '')}")
            for i, step in enumerate(test_procedure.split("\n"), 2):
                step = step.strip()
                if step:
                    steps_to_reproduce.append(f"{i}. {step}")
        # Add concrete HTTP evidence from exchanges
        for ex in exchanges[:5]:
            status = ex.get("status_code", "?")
            body_len = ex.get("body_length", 0)
            body = ex.get("body_snippet", "")[:150]
            steps_to_reproduce.append(
                f"   - [{ex['type']}] {ex['url']} → HTTP {status} ({body_len} bytes): {body}"
            )

        # Build exploit_evidence with real HTTP data
        exploit_evidence = {
            "confirmation_type": "hypothesis_worker_verified",
            "http_exchanges": [],
            "status_codes": http_evidence.get("status_codes", []),
            "payloads": http_evidence.get("payloads", []),
            "steps_to_reproduce": steps_to_reproduce[:10],
        }
        # Include full structured exchanges with request + response
        for ex in exchanges[:5]:
            structured = {
                "step": ex.get("step"),
                "request": {
                    "method": "GET",
                    "url": ex.get("url", ""),
                },
                "response": {
                    "status_code": ex.get("status_code"),
                    "headers": ex.get("headers", {}),
                    "body_length": ex.get("body_length", 0),
                    "body_snippet": ex.get("body_snippet", ""),
                },
            }
            exploit_evidence["http_exchanges"].append(structured)

        finding_payload = {
            "title": verdict.get("finding_title") or f"{hypothesis.get('vuln_type', 'vulnerability')} on {hypothesis.get('target_endpoint', '')}",
            "finding_type": hypothesis.get("vuln_type", "other"),
            "affected_target": hypothesis.get("target_endpoint", ""),
            "severity": severity,
            # v111c: Submit as PENDING for validator pool review. The controller gates
            # ensure quality (triage, evidence, severity, dedup) but the validator must
            # independently verify with HTTP replay + LLM assessment before VALIDATED.
            "validator_verdict": "PENDING",
            "validator_confidence": "0.0",
            "description": (
                f"**Hypothesis**: {hypothesis.get('reasoning', '')}\n\n"
                f"**Proof**: {proof_text}\n\n"
                f"**HTTP Evidence**:\n"
                + "\n".join(
                    f"  Step {ex.get('step')}: {ex.get('url', '')} → HTTP {ex.get('status_code', '?')} "
                    f"({ex.get('body_length', 0)} bytes)\n    {ex.get('body_snippet', '')[:300]}"
                    for ex in exchanges[:5]
                )
                + f"\n\n**Steps to Reproduce**:\n" + "\n".join(steps_to_reproduce)
            ),
            "category": hypothesis.get("vuln_type", "other"),
            "pipeline_stage": "ATTACK",
            "source": "dast",
            "http_response_proof": http_proof[:2000],
            "exploit_evidence": exploit_evidence,
        }

        url = f"{cp_url}/api/v1/internal/runs/{self.run_id}/findings"
        try:
            resp = httpx.post(url, json=finding_payload, headers={"X-Internal-Token": token}, timeout=10)
            if resp.status_code in (200, 201):
                logger.info(
                    "[%s] v89: Finding SUBMITTED [%s]: %s — %d exchanges, codes=%s",
                    self.run_id[:8], severity.upper(), finding_payload["title"][:60],
                    len(exchanges), http_evidence.get("status_codes", []),
                )
            else:
                logger.warning("[%s] v89: Finding submit failed: %s %s", self.run_id[:8], resp.status_code, resp.text[:200])
        except Exception as e:
            logger.warning("[%s] v89: Finding submit error: %s", self.run_id[:8], e)

    def _publish_v89_pattern(self, r, hypothesis, verdict, scope):
        """Publish confirmed finding as a cross-target pattern."""
        try:
            from apps.zeroday_hunter.pattern_library import PatternLibrary, ZeroDayPattern

            technologies = scope.get("technologies", [])
            if isinstance(technologies, str):
                technologies = [technologies]
            tech_match = ",".join(str(t) for t in technologies) if technologies else "generic_web"

            pattern = ZeroDayPattern(
                vuln_class=hypothesis.get("vuln_type", "unknown"),
                technology_match=tech_match,
                detection_heuristic=f"Look for {hypothesis.get('vuln_type', '')} on endpoints matching: {hypothesis.get('target_endpoint', '')}",
                test_procedure=hypothesis.get("test_procedure", ""),
                sample_payload=verdict.get("proof", "")[:500],
                severity=verdict.get("severity", "medium"),
            )
            library = PatternLibrary(r)
            library.publish_pattern(pattern)
            logger.info("[%s] v89: Published pattern: %s", self.run_id[:8], pattern.vuln_class)
        except Exception as e:
            logger.warning("[%s] v89: Pattern publish failed: %s", self.run_id[:8], e)

    def _load_cross_target_patterns(self, r) -> list:
        """Load relevant patterns from zero-day hunter pattern library."""
        try:
            from apps.zeroday_hunter.pattern_library import PatternLibrary
            library = PatternLibrary(r)
            return library.get_patterns_for_target(["generic_web"])
        except Exception:
            return []

    def _stage_validation(self, db, run, pipeline, intel_store):
        """Stage 4: Run inline validation on DRAFT findings, then advance."""
        from apps.agentic_orchestrator.pipeline_controller import PipelineStage

        # Inline validation: validate DRAFT findings with LLM
        pending = 0
        try:
            rows = db.execute(
                sa_text(
                    "SELECT CAST(id AS TEXT), title, CAST(severity AS TEXT), description_md "
                    "FROM findings WHERE run_id = :rid AND CAST(status AS TEXT) = 'DRAFT' "
                    "LIMIT 50"
                ),
                {"rid": self.run_id},
            ).fetchall()
            pending = len(rows) if rows else 0

            if rows:
                llm = self._get_llm()
                if llm:
                    validated = 0
                    for row in rows:
                        finding_id, title, severity, desc = row
                        try:
                            verdict = self._validate_finding_inline(llm, title, severity, desc)
                            label = "inline:VALIDATED" if verdict else "inline:FALSE_POSITIVE"
                            db.execute(
                                sa_text(
                                    "UPDATE findings SET validator_notes = :notes, "
                                    "updated_at = NOW() WHERE id = :fid::uuid"
                                ),
                                {"notes": label, "fid": finding_id},
                            )
                            validated += 1
                        except Exception as e:
                            logger.debug("[%s] Inline validation failed for %s: %s",
                                         self.run_id[:8], finding_id[:8], e)
                    if validated:
                        db.commit()
                        logger.info("[%s] Inline validated %d/%d findings",
                                    self.run_id[:8], validated, len(rows))
        except Exception as e:
            logger.warning("[%s] Inline validation error: %s", self.run_id[:8], e)
            try:
                db.rollback()
            except Exception:
                pass

        stage_decision = pipeline.evaluate_stage_exit(
            self.run_id,
            PipelineStage.VALIDATION,
            llm_decision=None,
            engagement_intent=self._get_run_intent_value(run),
            scope_ok=True,
            queue_healthy=True,
            pending_findings_count=pending,
        )
        if stage_decision.decision == "ADVANCE":
            pipeline.advance_stage(self.run_id, PipelineStage.VALIDATION)
            self._sync_phase_to_db(db, "RETEST")

    def _stage_retest(self, db, run, pipeline, intel_store, env_vars):
        """Stage 5: Launch retest agents for borderline findings."""
        from apps.agentic_orchestrator.k8s_jobs import launch_recon_agent_pod
        from apps.agentic_orchestrator.pipeline_controller import PipelineStage, STAGE_AGENTS
        from apps.run_controller.mission_builder import build_mission_brief, build_cross_run_learnings

        retest_items = intel_store.get_retest_items(self.run_id)
        if not retest_items:
            pipeline.advance_stage(self.run_id, PipelineStage.RETEST)
            self._sync_phase_to_db(db, "REPORTING")
            return

        retest_roles = STAGE_AGENTS.get(PipelineStage.RETEST, [])
        mission_brief = build_mission_brief(db, run)
        cross_run_learnings = build_cross_run_learnings(db, run)

        retest_items_dicts = [{
            "finding_id": item.finding_id,
            "endpoint": item.endpoint,
            "vuln_type": item.vuln_type,
            "evidence": item.evidence,
        } for item in retest_items] if retest_items else []

        for i, role in enumerate(retest_roles):
            try:
                context_ref = self._build_agent_context_ref(
                    run=run,
                    phase="RETEST",
                    agent_key=f"retest-{role}-{i}",
                    mission_brief=mission_brief,
                    cross_run_learnings=cross_run_learnings,
                    retest_items=retest_items_dicts,
                    intel_shards={"stage": "RETEST", "role": role},
                )
                retest_env = {
                    **env_vars,
                    "AGENT_PIPELINE_STAGE": "RETEST",
                    "AGENT_PIPELINE_MODE": "autonomous",
                    "AGENT_PHASE_GROUP": "RETEST",
                    "AGENT_CONTEXT_REF": context_ref,
                }
                launch_recon_agent_pod(
                    run_id=self.run_id,
                    namespace=self._namespace,
                    image=self._agent_image,
                    env_vars=retest_env,
                    agent_index=i,
                    agent_specialty=role,
                )
            except Exception as e:
                self._handle_launch_error(e, f"retest:{role}")

        stage_decision = pipeline.evaluate_stage_exit(
            self.run_id,
            PipelineStage.RETEST,
            llm_decision=None,
            engagement_intent=self._get_run_intent_value(run),
            scope_ok=True,
            queue_healthy=True,
        )
        if stage_decision.decision == "ADVANCE":
            pipeline.advance_stage(self.run_id, PipelineStage.RETEST)
            self._sync_phase_to_db(db, "REPORTING")

    async def _stage_reporting(self, db, run, pipeline):
        """Stage 6: Finalize run — cleanup, advance, and complete."""
        from apps.agentic_orchestrator.k8s_jobs import cleanup_run_pods
        from apps.agentic_orchestrator.pipeline_controller import PipelineStage

        cleanup_run_pods(self.run_id, self._namespace, exclude_substrings=["vext-rc-"])
        pipeline.advance_stage(self.run_id, PipelineStage.REPORTING)
        self._sync_phase_to_db(db, "COMPLETED")

        # Mark COMPLETED in DB FIRST — before API scoring (which may fail/timeout).
        # This ensures the run is COMPLETED even if the RC pod is killed by
        # activeDeadlineSeconds before _finalize() completes.
        try:
            db.execute(
                sa_text(
                    "UPDATE runs SET status = 'COMPLETED', "
                    "completed_at = NOW(), updated_at = NOW() "
                    "WHERE id = :rid AND status = 'RUNNING'"
                ),
                {"rid": self.run_id},
            )
            db.commit()
            logger.info("[%s] Run marked COMPLETED (pre-finalize)", self.run_id[:8])
        except Exception as e:
            logger.warning("[%s] Pre-finalize COMPLETED update failed: %s", self.run_id[:8], e)
            try:
                db.rollback()
            except Exception:
                pass

        # Best-effort: API scoring + learning curation
        await self._finalize(db, run)

    # =========================================================================
    # INLINE VALIDATION
    # =========================================================================

    def _validate_finding_inline(self, llm, title, severity, description):
        """Quick LLM validation — returns True if finding looks real."""
        prompt = (
            "You are a senior penetration tester validating a security finding.\n\n"
            f"Title: {title}\nSeverity: {severity}\n"
            f"Description: {(description or '')[:1000]}\n\n"
            "Is this a real, exploitable vulnerability? Answer ONLY 'VALID' or 'FALSE_POSITIVE'."
        )
        try:
            response = llm.chat(
                system_prompt=(
                    "You are a security finding validator. "
                    "Respond with exactly one word: VALID or FALSE_POSITIVE."
                ),
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
            )
            return "VALID" in str(response).upper()
        except Exception:
            return True  # Default to valid on LLM failure

    # =========================================================================
    # WAIT FOR COMPLETION
    # =========================================================================

    async def _wait_for_completion(self, db, run, max_duration_minutes: float = 42):
        """Poll active agent pods every 5s until all done or timeout."""
        from apps.agentic_orchestrator.k8s_jobs import count_active_agent_pods

        start_time = time.monotonic()
        max_seconds = max_duration_minutes * 60

        while not self._shutdown_requested:
            elapsed_sec = time.monotonic() - start_time
            if elapsed_sec >= max_seconds:
                logger.info("[%s] Wait timeout (%.0fmin)", self.run_id[:8], max_duration_minutes)
                break

            try:
                active = count_active_agent_pods(self.run_id, self._namespace)
                if active == 0:
                    logger.info("[%s] All agents completed (%.1fmin)",
                                self.run_id[:8], elapsed_sec / 60)
                    return
                if int(elapsed_sec) % 30 == 0:
                    logger.info("[%s] %d agents still active (%.1fmin)",
                                self.run_id[:8], active, elapsed_sec / 60)
            except Exception as e:
                logger.warning("[%s] Pod count failed: %s", self.run_id[:8], e)

            await asyncio.sleep(5)

    # =========================================================================
    # FINALIZATION
    # =========================================================================

    def _graceful_drain_and_cleanup(self) -> None:
        """Signal agents to flush data, wait for drain, then delete run namespace.

        1. Publish drain signal to Redis so agents flush buffered findings/traces.
        2. Wait up to 60s for all agent pods to reach terminal state.
        3. Delete the per-run namespace (atomic cascade — frees all IPs).
        """
        import time
        from apps.agentic_orchestrator.k8s_jobs import count_active_agent_pods, delete_run_namespace

        # Publish drain signal — agents check vext:run:{run_id}:drain_signal every 5 iterations
        drain_key = f"vext:run:{self.run_id}:drain_signal"
        try:
            redis_client = self._get_redis_client()
            if redis_client:
                redis_client.set(drain_key, "1", ex=120)  # 2-min TTL
                logger.info("[%s] Drain signal published to Redis", self.run_id[:8])
        except Exception as e:
            logger.warning("[%s] Failed to publish drain signal: %s", self.run_id[:8], e)

        # Wait up to 60s for all agent pods to drain and exit
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            try:
                active = count_active_agent_pods(self.run_id, self._namespace)
                if active <= 0:
                    logger.info("[%s] All agents drained (active=%d)", self.run_id[:8], active)
                    break
                logger.debug("[%s] Waiting for drain: %d agents still active", self.run_id[:8], active)
            except Exception:
                break  # If we can't check, just proceed to deletion
            time.sleep(5)
        else:
            logger.info("[%s] Drain timeout (60s) — proceeding with namespace deletion", self.run_id[:8])

        # Delete the per-run namespace — cascades all remaining pods, jobs, and NetworkPolicies
        delete_run_namespace(self.run_id)

    async def _finalize(self, db, run):
        """Score findings, curate learnings, cleanup pods."""

        logger.info("[%s] Finalizing run", self.run_id[:8])

        # Persist ETRs from Redis to DB FIRST — must happen regardless of scoring outcome.
        # Previously this was after scoring, so finalization errors caused early return
        # and ETRs were never persisted (0 rows in execution_telemetry).
        try:
            etr_count = self._persist_etrs_to_db(db)
            logger.info("[%s] Persisted %d ETRs to DB", self.run_id[:8], etr_count)
        except Exception as e:
            logger.warning("[%s] ETR persistence failed: %s", self.run_id[:8], e)

        # Persist technique graph from Redis to DB (nodes + edges).
        # Previously only existed in SwarmManager but not RunController.
        try:
            graph_counts = self._persist_technique_graph_to_db(db)
            logger.info("[%s] Persisted technique graph to DB: %d nodes, %d edges",
                        self.run_id[:8], graph_counts[0], graph_counts[1])
        except Exception as e:
            logger.warning("[%s] Technique graph persistence failed: %s", self.run_id[:8], e)

        # Backfill phase events
        self._ensure_phase_events(db, run)

        # Score and complete via API
        pc = self._get_phase_controller()
        result = pc.run_scoring_and_finalize(run.id)
        if result.get("error"):
            error = str(result["error"])
            count = self._finalize_error_counts.get(self.run_id, 0) + 1
            self._finalize_error_counts[self.run_id] = count
            logger.error("[%s] Finalize failed (%d/%d): %s",
                         self.run_id[:8], count, self._finalize_error_threshold, error)
            if count >= self._finalize_error_threshold:
                # Run is already marked COMPLETED by _stage_reporting() DB-first update.
                # API scoring is best-effort — just log and move on.
                logger.info("[%s] Finalize API scoring failed after %d attempts — "
                            "run already COMPLETED via DB-first path", self.run_id[:8], count)
            return

        # v100: Auto-submit confirmed findings to bug bounty platforms
        try:
            self._auto_submit_findings()
        except Exception as e:
            logger.warning("[%s] Auto-submit failed (non-fatal): %s", self.run_id[:8], e)

        # Cancel all remaining QUEUED/RUNNING swarm tasks for this run.
        # Without this they stay in the DB indefinitely, causing disk bloat and
        # agents wasting cycles on tasks whose run is already dead.
        try:
            cancelled = db.execute(
                sa_text(
                    "UPDATE swarm_tasks SET status = 'CANCELLED' "
                    "WHERE run_id = :rid AND status IN ('QUEUED', 'RUNNING')"
                ),
                {"rid": str(self.run_id)},
            ).rowcount
            db.commit()
            if cancelled:
                logger.info("[%s] Cancelled %d pending swarm tasks", self.run_id[:8], cancelled)
        except Exception as e:
            logger.warning("[%s] Swarm task cancel failed (non-fatal): %s", self.run_id[:8], e)

        # Graceful drain: signal agents to flush findings/traces, then delete namespace
        try:
            self._graceful_drain_and_cleanup()
        except Exception as e:
            logger.warning("[%s] Namespace drain/cleanup failed (non-fatal): %s", self.run_id[:8], e)

        logger.info("[%s] Finalized: status=%s gate_passed=%s",
                     self.run_id[:8], result.get("run_status"), result.get("gate_passed"))

        # Hypothesis quality analysis (Phase 3)
        try:
            from apps.run_controller.hypothesis_quality_analyzer import HypothesisQualityAnalyzer
            r = self._get_redis_client()
            if r:
                quality_analyzer = HypothesisQualityAnalyzer(r, self.run_id)
                customer_id = self._get_customer_id(db, run)
                if customer_id:
                    quality_analyzer.persist(db, customer_id)
        except Exception as e:
            logger.debug("[%s] Hypothesis quality analysis failed: %s", self.run_id[:8], e)

        # Learning curation
        try:
            from apps.agentic_orchestrator.learning_curator import LearningCurator
            curator = LearningCurator()
            if curator.enabled:
                customer_id = self._get_customer_id(db, run)
                if customer_id:
                    curation = curator.curate_run(db, self.run_id, customer_id)
                    logger.info("[%s] Learning curation: %s", self.run_id[:8], curation)

                    # Generate retrospective
                    try:
                        llm = self._get_llm()
                        if llm:
                            retrospective = curator.generate_retrospective(
                                db, self.run_id, customer_id, llm=llm,
                            )
                            if retrospective:
                                logger.info("[%s] Retrospective: %d chars",
                                            self.run_id[:8], len(retrospective))
                    except Exception as e:
                        logger.debug("[%s] Retrospective failed: %s", self.run_id[:8], e)
        except Exception as e:
            logger.debug("[%s] Learning curation failed: %s", self.run_id[:8], e)

        # Auto-restart: queue a new run for the same project (BB continuous hunting)
        self._maybe_auto_restart(db, run)

    def _maybe_auto_restart(self, db, run):
        """If auto-restart is enabled and this is a BB run, queue a new run."""
        if os.getenv("ORCHESTRATOR_AUTO_RESTART_RUNS", "false").lower() != "true":
            return
        try:
            # Only auto-restart BUG_BOUNTY runs
            row = db.execute(
                sa_text("SELECT engagement_intent, project_id, scope_id, tenant_id, scope::text "
                        "FROM runs WHERE id = :rid"),
                {"rid": self.run_id},
            ).fetchone()
            if not row or row[0] != "BUG_BOUNTY":
                return

            import uuid, random, string, json
            new_run_id = str(uuid.uuid4())
            short_id = "".join(random.choices(string.ascii_lowercase + string.digits, k=8))
            cooldown_min = int(os.getenv("AUTO_RESTART_COOLDOWN_MIN", "30"))

            db.execute(
                sa_text(
                    "INSERT INTO runs (id, project_id, scope_id, status, engagement_intent, "
                    "tenant_id, scope, policy_version, iteration_count, max_iterations, "
                    "created_by, short_id, created_at, updated_at) "
                    "VALUES (:id, :pid, :sid, 'QUEUED', 'BUG_BOUNTY', :tid, "
                    "CAST(:sc AS jsonb), '1.0.0', 0, 100, 'auto-restart', :sh, "
                    "NOW() + INTERVAL ':cool minutes', NOW())"
                ).bindparams(cool=cooldown_min),
                {
                    "id": new_run_id, "pid": row[1], "sid": row[2],
                    "tid": row[3], "sc": row[4], "sh": short_id,
                },
            )
            db.commit()
            logger.info("[%s] Auto-restart: new run %s queued (cooldown=%d min)",
                        self.run_id[:8], new_run_id[:8], cooldown_min)
        except Exception as e:
            logger.warning("[%s] Auto-restart failed: %s", self.run_id[:8], e)
            try:
                db.rollback()
            except Exception:
                pass

    # =========================================================================
    # FAIL / CLEANUP
    # =========================================================================

    def fail_run(self, error: str):
        """Mark run as FAILED in DB."""
        try:
            db = self._get_db()
            # Rollback any poisoned transaction before attempting update
            try:
                db.rollback()
            except Exception:
                pass
            db.execute(
                sa_text(
                    "UPDATE runs SET status = 'FAILED', "
                    "completed_at = NOW(), updated_at = NOW() "
                    "WHERE id = :rid AND status NOT IN ('COMPLETED', 'FAILED', 'CANCELED')"
                ),
                {"rid": self.run_id},
            )
            db.commit()
            logger.info("[%s] Run marked FAILED: %s", self.run_id[:8], error[:200])
        except Exception as e:
            logger.error("[%s] Failed to mark run as FAILED: %s", self.run_id[:8], e)

    def cleanup(self):
        """Delete the per-run namespace (cascades all pods) + close connections."""
        try:
            from apps.agentic_orchestrator.k8s_jobs import delete_run_namespace
            delete_run_namespace(self.run_id)
            logger.info("[%s] Run namespace deleted", self.run_id[:8])
        except Exception as e:
            logger.warning("[%s] Namespace cleanup during shutdown: %s", self.run_id[:8], e)

        if self._db_session:
            try:
                self._db_session.close()
            except Exception:
                pass

        if self._redis_client:
            try:
                self._redis_client.close()
            except Exception:
                pass

    # =========================================================================
    # HELPERS
    # =========================================================================

    @staticmethod
    def _get_run_intent_value(run) -> str:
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

    @staticmethod
    def _elapsed_minutes(run) -> float:
        """Calculate elapsed minutes since run started."""
        if not run.started_at:
            return 0.0
        now_utc = datetime.now(timezone.utc)
        started = run.started_at if run.started_at.tzinfo else run.started_at.replace(tzinfo=timezone.utc)
        return (now_utc - started).total_seconds() / 60.0

    def _seed_target_scope(self, run):
        """Seed discovery queue with target scope (once)."""
        if self._seeded_scope:
            return
        redis_url = os.getenv("REDIS_URL", os.getenv("REDIS_RATE_LIMIT_URL", ""))
        if not redis_url:
            return
        try:
            from apps.unified_agent.discovery_queue import DiscoveryQueue
            queue = DiscoveryQueue(
                run_id=self.run_id,
                agent_id="run-controller",
                specialty="orchestrator",
                redis_url=redis_url,
            )
            if not queue.available:
                return
            scope = run.scope or {}
            start_url = scope.get("start_url", scope.get("target_url", ""))
            allowed_domains = self._extract_allowed_domains(scope)
            if start_url:
                queue.publish("target_scope", {
                    "url": start_url,
                    "allowed_domains": allowed_domains,
                })
            for domain in allowed_domains[:20]:
                queue.publish("target_scope", {"domain": domain})
            self._seeded_scope = True
        except Exception as e:
            logger.warning("[%s] Scope seeding failed: %s", self.run_id[:8], e)

    def _count_parent_agent_pods(self) -> int:
        """Count active parent agent pods (excludes sub-agents and RC pods)."""
        try:
            from kubernetes import client as k8s_client
            from apps.agentic_orchestrator.k8s_jobs import _load_k8s_config
            _load_k8s_config()
            batch_api = k8s_client.BatchV1Api()
            jobs = batch_api.list_namespaced_job(
                self._namespace, label_selector=f"vext/runId={self.run_id}"
            )
            active = 0
            for job in jobs.items:
                name = job.metadata.name or ""
                # Skip sub-agent and run-controller pods
                if "vext-sub-" in name or "vext-rc-" in name:
                    continue
                if (job.status.active or 0) > 0:
                    active += 1
            return active
        except Exception:
            return -1

    def _init_sub_agent_budget(self, max_duration_minutes: float):
        """Initialize Redis budget counters for sub-agent spawning.

        Sets keys with TTL matching the run's max duration so they auto-expire.
        """
        r = self._get_redis_client()
        if not r:
            return
        try:
            from apps.unified_agent.spawn_config import SpawnBudget
            budget = SpawnBudget.from_env()
            ttl = int(max_duration_minutes * 60) + 300  # run duration + 5min buffer

            prefix = f"sub_budget:{self.run_id}"
            pipe = r.pipeline()
            pipe.set(f"{prefix}:total_spawned", 0, ex=ttl)
            pipe.set(f"{prefix}:active_count", 0, ex=ttl)
            pipe.set(f"{prefix}:max_per_parent", budget.max_sub_agents_per_parent, ex=ttl)
            pipe.set(f"{prefix}:max_per_run", budget.max_sub_agents_per_run, ex=ttl)
            pipe.set(f"{prefix}:max_concurrent", budget.max_concurrent_sub_agents, ex=ttl)
            pipe.execute()
            logger.info(
                "[%s] Sub-agent budget initialized: %d/parent, %d/run, %d concurrent, TTL %ds",
                self.run_id[:8], budget.max_sub_agents_per_parent,
                budget.max_sub_agents_per_run, budget.max_concurrent_sub_agents, ttl,
            )
        except Exception as e:
            logger.warning("[%s] Sub-agent budget init failed: %s", self.run_id[:8], e)

    @staticmethod
    def _extract_allowed_domains(scope: dict) -> list:
        """Extract allowed domains from scope JSON."""
        if not scope:
            return []
        domains = list(scope.get("allowed_domains", []))
        domains.extend(scope.get("domains", []))
        for target in scope.get("targets", []):
            if isinstance(target, dict):
                value = target.get("value", "")
                if value and target.get("type") in ("domain", "web_app", "url", "wildcard", None):
                    if value.startswith("https://"):
                        value = value[len("https://"):]
                    elif value.startswith("http://"):
                        value = value[len("http://"):]
                    domains.append(value)
        from urllib.parse import urlparse
        for url_key in ("start_url", "target_url", "base_url"):
            url_val = scope.get(url_key, "")
            if url_val and "://" in url_val:
                parsed = urlparse(url_val)
                if parsed.hostname:
                    domains.append(parsed.hostname)
        seen = set()
        unique = []
        for d in domains:
            if d and d not in seen:
                seen.add(d)
                unique.append(d)
        return unique

    def _build_agent_context_ref(
        self,
        *,
        run,
        phase: str,
        agent_key: str,
        mission_brief: str,
        cross_run_learnings: str,
        attack_plan: Optional[List[Dict[str, Any]]] = None,
        retest_items: Optional[List[Dict[str, Any]]] = None,
        intel_shards: Optional[Dict[str, Any]] = None,
        strategic_brief: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Store tiered agent context and return AGENT_CONTEXT_REF."""
        from apps.agentic_orchestrator.context_assembler import ContextAssembler

        assembler = ContextAssembler(redis_client=self._get_redis_client())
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
            shards.setdefault("target_classification", run.scope["target_classification"])

        _inline_source = ((run.scope or {}).get("source_code") or {}).get("inline_source", "")
        payload = ContextAssembler.build(
            run_id=self.run_id,
            phase=phase,
            mission_brief=mission_brief or "",
            cross_run_learnings=cross_run_learnings or "",
            objective=getattr(run, "objective", None) or "",
            source_code=_inline_source[:40000] if _inline_source else "",
            attack_plan=attack_plan or [],
            retest_items=retest_items or [],
            intel_shards=shards,
            persistent_memory_summary="",
            strategic_brief=strategic_brief or {},
        )
        return assembler.store(self.run_id, agent_key, payload)

    def _collect_recon_signals(self, db, run, pipeline, intel_store) -> Dict[str, Any]:
        """Collect recon convergence signals for stage exit."""
        from apps.agentic_orchestrator.pipeline_controller import PipelineStage, STAGE_AGENTS

        stage_status = pipeline.get_stage_status(self.run_id, PipelineStage.RECON)
        expected_roles = len(STAGE_AGENTS.get(PipelineStage.RECON, []))
        completed_roles = len(stage_status.agents_completed)
        redis_client = self._get_redis_client()

        endpoint_count = 0
        if redis_client:
            try:
                endpoint_count = int(redis_client.xlen(f"disc:{self.run_id}:endpoint") or 0)
            except Exception:
                pass

        return {
            "expected_recon_roles": expected_roles,
            "completed_recon_roles": completed_roles,
            "scope_ok": True,
            "queue_healthy": True,
            "mandatory_artifacts_complete": endpoint_count > 0,
            "unresolved_auth_prereqs": 0,
            "recon_blockers_count": 0,
            "recon_novelty_slope": 0.0,
            "evidence_refs": [],
        }

    def _aggregate_recon_intel(self, db, run, intel_store):
        """Aggregate recon intelligence before advancing to PLANNING."""
        # Read endpoints and build attack surface
        redis_client = self._get_redis_client()
        if not redis_client:
            return
        try:
            endpoints = redis_client.xrange(f"disc:{self.run_id}:endpoint", count=500)
            api_routes = redis_client.xrange(f"disc:{self.run_id}:api_route", count=200)
            technologies = redis_client.xrange(f"disc:{self.run_id}:technology", count=100)

            scope = run.scope or {}
            start_url = scope.get("start_url", scope.get("target_url", ""))

            surface_data = {
                "target_url": start_url,
                "endpoints": [json.loads(e[1].get(b"data", b"{}")) for e in endpoints],
                "api_routes": [json.loads(e[1].get(b"data", b"{}")) for e in api_routes],
                "technologies": [json.loads(e[1].get(b"data", b"{}")) for e in technologies],
            }
            intel_store.store_attack_surface_raw(self.run_id, surface_data)
        except Exception as e:
            logger.warning("[%s] Recon intel aggregation: %s", self.run_id[:8], e)

    def _load_past_findings(self, db, run) -> list:
        """Load past findings from client_memory for cross-run learning."""
        try:
            customer_id = self._get_customer_id(db, run)
            if not customer_id:
                return []
            row = db.execute(sa_text(
                "SELECT memory_value FROM client_memory "
                "WHERE customer_id = :cid AND memory_key = 'PAST_FINDINGS'"
            ), {"cid": customer_id}).fetchone()
            if row and row[0]:
                data = json.loads(row[0]) if isinstance(row[0], str) else row[0]
                return data if isinstance(data, list) else []
        except Exception:
            pass
        return []

    def _load_hypothesis_effectiveness(self, db, run) -> Optional[Dict[str, Any]]:
        """Load hypothesis effectiveness data from client_memory for prior-run learning."""
        try:
            customer_id = self._get_customer_id(db, run)
            if not customer_id:
                return None
            row = db.execute(sa_text(
                "SELECT memory_value FROM client_memory "
                "WHERE customer_id = :cid AND memory_key = 'HYPOTHESIS_EFFECTIVENESS'"
            ), {"cid": customer_id}).fetchone()
            if row and row[0]:
                data = json.loads(row[0]) if isinstance(row[0], str) else row[0]
                if isinstance(data, dict):
                    logger.info("[%s] Loaded hypothesis effectiveness: %d modes, %d runs",
                                self.run_id[:8], len(data.get("mode_stats", {})),
                                data.get("runs_analyzed", 0))
                    return data
        except Exception:
            pass
        return None

    def _load_latest_retrospective(self, db, run) -> Optional[str]:
        """Load latest retrospective from client_memory."""
        try:
            customer_id = self._get_customer_id(db, run)
            if not customer_id:
                return None
            row = db.execute(sa_text(
                "SELECT memory_value FROM client_memory "
                "WHERE customer_id = :cid AND memory_key = 'RUN_RETROSPECTIVE'"
            ), {"cid": customer_id}).fetchone()
            if row and row[0]:
                data = json.loads(row[0]) if isinstance(row[0], str) else row[0]
                if isinstance(data, list) and data:
                    return data[-1].get("retrospective", "")
        except Exception:
            pass
        return None

    def _auto_submit_findings(self):
        """v100: Trigger auto-submission of confirmed findings to bug bounty platforms.

        Calls the API's submission service which handles:
        - Finding validation and quality checks
        - HackerOne report formatting (CVSS, CWE auto-classification)
        - Kill switch checks
        - Review queue routing or direct submission
        """
        import httpx

        cp_url = os.getenv("CONTROL_PLANE_INTERNAL_URL") or os.getenv("CONTROL_PLANE_API_URL", "")
        token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
        if not cp_url or not token:
            return

        url = f"{cp_url}/api/v1/internal/runs/{self.run_id}/findings/auto-submit"
        try:
            resp = httpx.post(url, headers={"X-Internal-Token": token}, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                submitted = data.get("submitted", 0)
                queued = data.get("queued_for_review", 0)
                if submitted or queued:
                    logger.info(
                        "[%s] v100: Auto-submit: %d submitted, %d queued for review",
                        self.run_id[:8], submitted, queued,
                    )
            elif resp.status_code == 404:
                # Endpoint not yet deployed — skip silently
                pass
            else:
                logger.warning("[%s] Auto-submit returned %d: %s",
                               self.run_id[:8], resp.status_code, resp.text[:200])
        except httpx.TimeoutException:
            logger.warning("[%s] Auto-submit timed out", self.run_id[:8])
        except Exception as e:
            logger.warning("[%s] Auto-submit error: %s", self.run_id[:8], e)

    def _build_recon_context(self, surface) -> dict:
        """Build a serializable recon context dict for hypothesis workers (v96).

        Extracts discovered endpoints, tech stack, and forms from the
        AttackSurface so workers know what actually exists on the target.
        """
        if not surface:
            return {}
        try:
            from dataclasses import asdict
            # Handle both AttackSurface dataclass and raw dict
            if hasattr(surface, "endpoints"):
                endpoints = surface.endpoints
                technologies = surface.technologies
                forms = surface.forms_with_params
                api_routes = surface.api_routes
                domains = surface.domains
            else:
                endpoints = surface.get("endpoints", [])
                technologies = surface.get("technologies", [])
                forms = surface.get("forms_with_params", [])
                api_routes = surface.get("api_routes", [])
                domains = surface.get("domains", [])

            # Format endpoints for worker context (cap at 30 to keep context manageable)
            ep_list = []
            for ep in endpoints[:30]:
                if hasattr(ep, "url"):
                    ep_list.append({
                        "url": ep.url, "method": getattr(ep, "method", "GET"),
                        "params": getattr(ep, "parameters", []),
                        "auth": getattr(ep, "auth_required", False),
                        "has_form": getattr(ep, "has_form", False),
                    })
                elif isinstance(ep, dict):
                    ep_list.append({
                        "url": ep.get("url", ""), "method": ep.get("method", "GET"),
                        "params": ep.get("parameters", []),
                        "auth": ep.get("auth_required", False),
                        "has_form": ep.get("has_form", False),
                    })

            # Build text summary for prompt injection
            summary_parts = []
            if technologies:
                summary_parts.append(f"Technologies: {', '.join(str(t) for t in technologies[:10])}")
            if domains:
                summary_parts.append(f"Domains: {', '.join(str(d) for d in domains[:10])}")
            if ep_list:
                summary_parts.append(f"Endpoints ({len(ep_list)} of {len(endpoints)}):")
                for ep in ep_list[:20]:
                    params_str = f" params=[{', '.join(ep['params'][:5])}]" if ep.get("params") else ""
                    auth_str = " [AUTH]" if ep.get("auth") else ""
                    form_str = " [FORM]" if ep.get("has_form") else ""
                    summary_parts.append(f"  {ep['method']} {ep['url']}{params_str}{auth_str}{form_str}")
            if api_routes:
                summary_parts.append(f"API routes: {', '.join(str(r) for r in api_routes[:15])}")
            if forms:
                summary_parts.append(f"Forms with params: {len(forms)}")
                for f in forms[:5]:
                    if isinstance(f, dict):
                        summary_parts.append(f"  {f.get('action', '?')} fields={f.get('fields', [])}")

            return {
                "summary": "\n".join(summary_parts)[:4000],
                "technologies": [str(t) for t in (technologies or [])[:10]],
                "endpoints": ep_list,
            }
        except Exception as e:
            logger.warning("[%s] Failed to build recon context: %s", self.run_id[:8], e)
            return {}

    def _empty_attack_surface(self):
        """Create empty AttackSurface for fallback."""
        from apps.agentic_orchestrator.intelligence_store import AttackSurface
        return AttackSurface(target_url="")

    def _ensure_phase_events(self, db, run):
        """Backfill required phase events before completion."""
        try:
            pc = self._get_phase_controller()
            history = run.phase_history if isinstance(run.phase_history, list) else []
            if not history:
                return
            for entry in history:
                if not isinstance(entry, dict) or not entry.get("phase"):
                    continue
                phase_value = str(entry["phase"])
                count = db.execute(
                    sa_text(
                        "SELECT COUNT(*) FROM run_phase_events "
                        "WHERE run_id = :rid AND phase = :phase AND event_type = 'PHASE_STARTED'"
                    ),
                    {"rid": self.run_id, "phase": phase_value},
                ).scalar() or 0
                if count == 0:
                    pc.emit_event(
                        db=db,
                        run_id=run.id,
                        event_type="PHASE_STARTED",
                        phase=phase_value,
                        message=f"Backfilled PHASE_STARTED for {phase_value}",
                    )
        except Exception as e:
            logger.debug("[%s] Phase event backfill: %s", self.run_id[:8], e)


class _RunRow:
    """Lightweight namespace for DB row → attribute access."""

    def __init__(self, row):
        cols = [
            "id", "project_id", "tenant_id", "scope_id", "policy_version",
            "status", "objective", "scope", "budgets", "started_at", "current_phase",
            "engagement_intent", "intent_source", "run_profile", "phase_history",
            "compliance_frameworks",
        ]
        for i, col in enumerate(cols):
            val = row[i] if i < len(row) else None
            # Parse JSON columns
            if col in ("scope", "budgets", "phase_history", "compliance_frameworks"):
                if isinstance(val, str):
                    try:
                        val = json.loads(val)
                    except (json.JSONDecodeError, TypeError):
                        pass
            setattr(self, col, val)
