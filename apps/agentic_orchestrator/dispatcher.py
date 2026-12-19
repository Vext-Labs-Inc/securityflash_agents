"""Thin Run Dispatcher — polls for QUEUED runs and spawns Run Controller pods.

~200 lines. Zero LLM calls, zero per-run logic. All per-run intelligence
lives in the RunController pod (apps/run_controller/).

Replaces SwarmManager.run_forever() when DISPATCHER_MODE=true.
"""
import logging
import os
import time
from datetime import datetime, timezone

from sqlalchemy import create_engine, text as sa_text
from sqlalchemy.orm import sessionmaker

logger = logging.getLogger(__name__)


class RunDispatcher:
    """Thin dispatcher: poll DB → spawn K8s Jobs → GC orphans."""

    def __init__(
        self,
        poll_interval_sec: float = 5.0,
        max_concurrent_runs: int = 3,
        namespace: str = "vext-runs",
    ):
        self.poll_interval_sec = poll_interval_sec
        self.max_concurrent_runs = int(
            os.getenv("MAX_CONCURRENT_RUNS", str(max_concurrent_runs))
        )
        self.namespace = os.getenv("AGENT_NAMESPACE", namespace)
        self._orchestrator_image = os.getenv("ORCHESTRATOR_IMAGE", "")
        self._gc_interval_sec = 60.0
        self._last_gc_time = 0.0
        self._running = True

        # Tenant isolation
        self._tenant_filter = os.environ.get("TENANT_FILTER", "").strip() or None
        self._tenant_exclude = os.environ.get("TENANT_EXCLUDE", "").strip() or None
        if self._tenant_filter:
            logger.info("TENANT_FILTER active: only dispatching runs for tenant_id=%s", self._tenant_filter)
        if self._tenant_exclude:
            logger.info("TENANT_EXCLUDE active: skipping runs for tenant_id=%s", self._tenant_exclude)

        # Database
        db_url = os.environ.get("DATABASE_URL", "")
        if db_url:
            engine = create_engine(db_url, pool_pre_ping=True, pool_size=2)
            self._Session = sessionmaker(bind=engine)
        else:
            self._Session = None

    def run_forever(self):
        """Main polling loop. Blocks forever."""
        # Guard: verify deployment image matches ORCHESTRATOR_IMAGE
        own_image = os.environ.get("CONTAINER_IMAGE", "")
        orch_image = self._orchestrator_image
        if own_image and orch_image and own_image != orch_image:
            logger.critical(
                "IMAGE MISMATCH: deployment runs %s but ORCHESTRATOR_IMAGE=%s. "
                "Controllers will use a different image than the dispatcher. "
                "Update the deployment image to match ORCHESTRATOR_IMAGE.",
                own_image[:40], orch_image[:40],
            )

        logger.info(
            "RunDispatcher starting: max_concurrent=%d, poll=%.1fs, namespace=%s",
            self.max_concurrent_runs, self.poll_interval_sec, self.namespace,
        )

        while self._running:
            try:
                self._dispatch_cycle()
            except Exception as e:
                logger.error("Dispatch cycle error: %s", e, exc_info=True)

            # Periodic garbage collection
            now = time.monotonic()
            if now - self._last_gc_time >= self._gc_interval_sec:
                try:
                    self._garbage_collect_orphaned_runs()
                except Exception as e:
                    logger.error("GC cycle error: %s", e, exc_info=True)
                self._last_gc_time = now

            time.sleep(self.poll_interval_sec)

    def stop(self):
        """Request graceful shutdown."""
        self._running = False

    def _dispatch_cycle(self):
        """One dispatch cycle: count active, find QUEUED, launch controllers."""
        if not self._Session:
            logger.error("No DATABASE_URL — cannot dispatch")
            return

        db = self._Session()
        try:
            # Count active run controller jobs
            active_controllers = self._count_active_controllers()

            if active_controllers >= self.max_concurrent_runs:
                logger.debug(
                    "At capacity: %d/%d controllers active",
                    active_controllers, self.max_concurrent_runs,
                )
                return

            slots = self.max_concurrent_runs - active_controllers

            # Find QUEUED runs (oldest first), with tenant filtering
            tenant_clause = ""
            params = {"limit": slots}
            if self._tenant_filter:
                tenant_clause += " AND tenant_id = :tf"
                params["tf"] = self._tenant_filter
            if self._tenant_exclude:
                tenant_clause += " AND (tenant_id IS NULL OR tenant_id != :te)"
                params["te"] = self._tenant_exclude

            rows = db.execute(
                sa_text(
                    "SELECT id, engagement_intent FROM runs "
                    "WHERE status = 'QUEUED'" + tenant_clause + " "
                    "ORDER BY created_at ASC "
                    "LIMIT :limit"
                ),
                params,
            ).fetchall()

            if not rows:
                return

            for row in rows:
                run_id = str(row[0])
                raw_intent = str(row[1] or "").strip().upper()
                intent = "CTF_FLAG" if raw_intent in ("CTF", "CTF_FLAG", "CTF_HUNTER") else "BUG_BOUNTY"

                try:
                    self._launch_run_controller(run_id, intent)
                    # Mark as RUNNING so we don't re-dispatch on next cycle
                    db.execute(
                        sa_text(
                            "UPDATE runs SET status = 'RUNNING', "
                            "started_at = COALESCE(started_at, NOW()) "
                            "WHERE id = :rid AND status = 'QUEUED'"
                        ),
                        {"rid": run_id},
                    )
                    db.commit()
                    logger.info(
                        "Dispatched run controller for %s (intent=%s)",
                        run_id[:8], intent,
                    )
                except Exception as e:
                    logger.error(
                        "Failed to dispatch controller for %s: %s",
                        run_id[:8], e,
                    )
        finally:
            db.close()

    def _get_project_id_for_run(self, run_id: str) -> str:
        """Fetch project_id for a run via raw SQL. Returns empty string on miss."""
        if not self._Session:
            return ""
        db = self._Session()
        try:
            row = db.execute(
                sa_text("SELECT project_id FROM runs WHERE id = :rid"),
                {"rid": run_id},
            ).first()
            return str(row[0]) if row else ""
        except Exception as e:
            logger.warning("Could not fetch project_id for run %s: %s", run_id[:8], e)
            return ""
        finally:
            db.close()

    def _launch_run_controller(self, run_id: str, intent: str):
        """Create a per-run namespace and K8s Job for the run controller."""
        from apps.agentic_orchestrator.k8s_jobs import (
            launch_run_controller_pod,
            provision_run_namespace,
        )

        run_type = "ctf" if intent == "CTF_FLAG" else "bb"
        project_id = self._get_project_id_for_run(run_id)

        # Create the per-run namespace (idempotent). All agent pods for this
        # run will land here, giving full isolation from other concurrent runs.
        per_run_ns = provision_run_namespace(run_id, run_type, project_id)

        # Pass all orchestrator env vars to the controller pod.
        # Override AGENT_NAMESPACE and RUNS_NAMESPACE so the RC and all agents
        # it spawns use the per-run namespace, not the shared vext-runs default.
        env_vars = self._collect_controller_env_vars()
        env_vars["AGENT_NAMESPACE"] = per_run_ns
        env_vars["RUNS_NAMESPACE"] = per_run_ns

        launch_run_controller_pod(
            run_id=run_id,
            namespace=per_run_ns,
            intent=intent,
            image=self._orchestrator_image,
            env_vars=env_vars,
        )

    def _collect_controller_env_vars(self) -> dict:
        """Collect all env vars the run controller needs from our own env."""
        env_vars = {}
        # Everything the controller needs: DB, Redis, LLM, API, scope, auth, etc.
        passthrough_vars = [
            # Core
            "DATABASE_URL", "REDIS_URL", "REDIS_RATE_LIMIT_URL",
            "INTERNAL_SERVICE_TOKEN", "SECRET_KEY",
            "CONTROL_PLANE_INTERNAL_URL", "CONTROL_PLANE_API_URL",
            "ENV", "ENVIRONMENT",
            # K8s / agent config
            "AGENT_IMAGE", "OPERATOR_IMAGE", "VALIDATOR_IMAGE",
            "AGENT_NAMESPACE", "RUNS_NAMESPACE", "EKS_CLUSTER_NAME",
            "AGENT_REQUIRE_ACTION_AUTH", "AGENT_MODE",
            # LLM config
            "VEXT_LLM_PROVIDER", "VEXT_BRAIN_MODEL",  # v93m: consistent brain model
            "OPENAI_API_KEY", "OPENAI_BASE_URL",
            "OPENAI_MODEL", "OPENAI_TIMEOUT", "OPENAI_MAX_TIMEOUT",
            "OPENAI_TIMEOUT_PER_1K_CHARS",
            "OPENAI_MAX_RETRIES", "OPENAI_MAX_RETRIES_VISION",
            "OPENAI_MAX_TOKENS", "OPENAI_MAX_TOKENS_JSON",
            "OPENAI_MAX_TOKENS_JSON_CAP", "OPENAI_MAX_TOKENS_TEXT",
            "OPENAI_MAX_TOKENS_VISION",
            "AGENT_LLM_BASE_URL", "AGENT_LLM_MODEL",
            "AGENT_LLM_RATE_LIMIT_COOLDOWN_SECONDS",
            "CTF_LLM_BASE_URL", "CTF_LLM_MODEL",
            "SOURCE_ANALYST_LLM_BASE_URL", "SOURCE_ANALYST_LLM_MODEL",
            "SOURCE_ANALYST_LLM_PROVIDER", "SOURCE_ANALYST_BEDROCK_MODEL_ID",
            "PLANNER_LLM_PROVIDER", "PLANNER_BEDROCK_MODEL_ID",
            "BEDROCK_MODEL_ID",
            "VLLM_DEEPSEEK_URL", "VLLM_DEEPSEEK_MODEL",
            "VLLM_DEEPSEEK_R1_URL", "VLLM_DEEPSEEK_R1_MODEL",
            "GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_BASE_URL",
            "ANTHROPIC_API_KEY", "GROQ_API_KEY",
            # Proxy / VPN
            "MITMPROXY_SIDECAR_ENABLED", "HTB_VPN_PROXY_URL",
            "BROWSER_ENGINE",
            # Browser
            "BROWSER_NAV_TIMEOUT_MS", "BROWSER_SECONDARY_NAV_TIMEOUT_MS",
            "BROWSER_ACTION_TIMEOUT_MS", "BROWSER_MAX_RUNTIME_SECONDS",
            "BROWSER_LLM_TIMEOUT_SEC",
            # CTF / engagement
            "CTF_FLAG_EXTRACTION", "CTF_MODE", "CTF_MAX_DURATION_MINUTES",
            "CTF_AGENTS_PER_RUN", "CTF_ATTACK_AGENT_COUNT",
            "CTF_FAST_PATH_ENABLED",
            "AGENTS_PER_RUN",
            # Pipeline caps
            "PIPELINE_CAP_CTF_RECON_MIN", "PIPELINE_CAP_CTF_PLANNING_MIN",
            "PIPELINE_CAP_CTF_ATTACK_MIN",
            "AUTONOMOUS_MAX_DURATION_MINUTES",
            "PIPELINE_STAGE_EXIT_LLM_ENABLED",
            # Adaptive learning
            "REFLECTION_ENABLED", "TELEMETRY_ETR_ENABLED",
            "EXPLOIT_CHAINING_ENABLED", "STRATEGIC_PLANNER_ENABLED",
            "LEARNING_CURATION_ENABLED",
            "AGENT_CONVERSATIONAL_MODE", "AGENT_REASONING_CAPTURE",
            "AGENT_PLANNING_ENABLED", "ENABLE_JSON_RESPONSE_FORMAT",
            # Auth
            "ENABLE_AUTH_SETUP_PHASE", "AUTH_EMAIL_ALIAS",
            "FORCE_AUTH_SETUP_ALL_TARGETS",
            # Agent depth config
            "AGENT_CONTEXT_TOKENS", "AGENT_DECISION_INTERVAL",
            "BROWSER_MAX_ITERATIONS", "BROWSER_LLM_TEMPERATURE",
            # Other
            "CAPSOLVER_API_KEY", "SHODAN_API_KEY",
            "INTERACTSH_SERVER_URL", "INTERACTSH_CALLBACK_DOMAIN",
            "ENABLE_TARGET_SCORING", "ENABLE_AUTO_SAST_DISCOVERY",
            "DEFAULT_RATE_LIMIT_PROFILE", "ATTACK_RATE_LIMIT_PROFILE",
            "WAVE_SPAWN_ENABLED",
            "ORCHESTRATOR_AUTO_RESTART_RUNS",
            "S3_BUCKET", "AWS_REGION",
            # v86: Bedrock alloy fleet config
            "BEDROCK_ALLOY_MODELS", "BEDROCK_ALLOY_WEIGHTS",
            "PLANNER_BEDROCK_MAX_TOKENS",
            # v89: Hypothesis-driven attack mode
            "V89_HYPOTHESIS_MODE", "V89_MAX_WORKERS",
            "V89_WORKER_TIMEOUT_MIN", "V89_ATTACK_DURATION_MIN",
            # Solver retirement
            "SOLVER_RETIREMENT_THRESHOLD",
            "SAST_REACHABILITY_ENABLED", "SAST_OPUS_TRIAGE_ENABLED",
            "SAST_BEDROCK_MODEL_ID",
            # Finding quality gates — passthrough so agents respect orchestrator config
            "EXPLOIT_CHAIN_REQUIRED", "BOUNTY_WORTHINESS_CHECK",
            "EXPLOIT_VALIDATION_ENABLED", "TRIAGE_ENABLED",
            "KNOWN_FP_DATABASE_ENABLED", "ADVERSARIAL_SKEPTIC_ENABLED",
            "REPLAY_VALIDATOR_ENABLED", "CHECKLIST_VALIDATOR_ENABLED",
            "REQUIRE_INDEPENDENT_EVIDENCE", "CHECKLIST_MIN_SCORE",
            # v88: Zero-day hunting
            "ZERODAY_HUNTER_ENABLED", "ZERODAY_MAX_HUNTERS",
            "ZERODAY_TARGET_ROTATION_MIN", "ZERODAY_MAX_HYPOTHESES_PER_CYCLE",
            # VEXT Brain v2 — policy network shadow mode
            "VEXT_BRAIN_MODE", "VEXT_BRAIN_CANARY_PERCENT",
            "VEXT_BRAIN_MODEL_PATH", "VEXT_BRAIN_ALLOWED_PHASES",
            "VEXT_POLICY_ENGINE_ENABLED", "VEXT_POLICY_SHADOW_MODE",
            "VEXT_POLICY_CONFIDENCE_THRESHOLD", "VEXT_POLICY_MODEL_S3_PATH",
            "VEXT_POLICY_BACKEND",
        ]
        for var in passthrough_vars:
            val = os.getenv(var)
            if val is not None:
                env_vars[var] = val
        return env_vars

    def _count_active_controllers(self) -> int:
        """Count active run controller K8s Jobs across all per-run namespaces."""
        from kubernetes import client
        from apps.agentic_orchestrator.k8s_jobs import _load_k8s_config

        try:
            _load_k8s_config()
            batch_api = client.BatchV1Api()
            # Search cluster-wide: RC jobs now live in vext-run-{id} namespaces
            jobs = batch_api.list_job_for_all_namespaces(
                label_selector="vext/role=run-controller",
            )

            # If tenant-filtered, only count controllers for our tenant's runs
            if self._tenant_filter and self._Session:
                db = self._Session()
                try:
                    rows = db.execute(
                        sa_text("SELECT id FROM runs WHERE tenant_id = :tf AND status = 'RUNNING'"),
                        {"tf": self._tenant_filter},
                    ).fetchall()
                    our_run_ids = {str(r[0]) for r in rows}
                finally:
                    db.close()

                active = 0
                for job in jobs.items:
                    run_id = (job.metadata.labels or {}).get("vext/runId", "")
                    if run_id in our_run_ids and (job.status.active or 0) > 0:
                        active += 1
                return active

            active = 0
            for job in jobs.items:
                if (job.status.active or 0) > 0:
                    active += 1
            return active
        except Exception as e:
            logger.warning("Failed to count active controllers: %s", e)
            return 0

    def _garbage_collect_orphaned_runs(self):
        """Find RUNNING runs with no controller pod → mark FAILED + cleanup.

        Runs every ~60s. A run is orphaned if:
        1. Status is RUNNING
        2. No K8s Job exists with label vext/runId={run_id} and vext/role=run-controller
        3. Run has been RUNNING for >20 minutes (grace period for pod scheduling + image pull)

        Previous 5-minute grace period was too short — pods can take 5-15 min to
        schedule on new nodes (image pull, node scale-up). This caused ~200 runs/day
        to be prematurely killed.
        """
        if not self._Session:
            return

        db = self._Session()
        try:
            # Apply same tenant filtering to GC
            gc_tenant_clause = ""
            gc_params = {}
            if self._tenant_filter:
                gc_tenant_clause += " AND tenant_id = :tf"
                gc_params["tf"] = self._tenant_filter
            if self._tenant_exclude:
                gc_tenant_clause += " AND (tenant_id IS NULL OR tenant_id != :te)"
                gc_params["te"] = self._tenant_exclude

            rows = db.execute(
                sa_text(
                    "SELECT id FROM runs "
                    "WHERE status = 'RUNNING' "
                    "AND started_at < NOW() - INTERVAL '20 minutes'"
                    + gc_tenant_clause
                ),
                gc_params,
            ).fetchall()

            if not rows:
                return

            import datetime
            from kubernetes import client
            from kubernetes.client.rest import ApiException
            from apps.agentic_orchestrator.k8s_jobs import (
                _load_k8s_config,
                cleanup_run_pods,
                delete_run_namespace,
            )

            _load_k8s_config()
            batch_api = client.BatchV1Api()

            for row in rows:
                run_id = str(row[0])
                try:
                    # RC job lives in per-run namespace (new path) or vext-runs (legacy)
                    job_name = f"vext-rc-{run_id[:8]}"
                    per_run_ns = f"vext-run-{run_id[:8]}"
                    job = None
                    for ns in (per_run_ns, self.namespace):
                        try:
                            job = batch_api.read_namespaced_job(job_name, ns)
                            break
                        except ApiException as e:
                            if e.status != 404:
                                continue  # unexpected error — skip this namespace
                            # 404 in this namespace — try legacy namespace

                    if job is not None:
                        if (job.status.active or 0) > 0:
                            continue  # Controller still running — not orphaned

                        # Job exists but not active — check if it was created recently
                        if job.metadata.creation_timestamp:
                            age_sec = (datetime.datetime.now(datetime.timezone.utc) - job.metadata.creation_timestamp).total_seconds()
                            if age_sec < 1200:  # 20 min — matches SQL grace period
                                continue  # Too new — give it time to schedule

                    # No active controller → check if any agent pods still running
                    # (check per-run namespace first, fall back to legacy shared ns)
                    agent_jobs_items = []
                    for ns in (per_run_ns, self.namespace):
                        try:
                            result = batch_api.list_namespaced_job(
                                ns, label_selector=f"vext/runId={run_id}"
                            )
                            agent_jobs_items.extend(result.items)
                        except ApiException:
                            pass

                    has_active_agents = any(
                        (j.status.active or 0) > 0 for j in agent_jobs_items
                    )
                    if has_active_agents:
                        continue  # Agents still running — controller may have just finished

                    has_recent_job = any(
                        j.metadata.creation_timestamp
                        and (datetime.datetime.now(datetime.timezone.utc) - j.metadata.creation_timestamp).total_seconds() < 1200
                        for j in agent_jobs_items
                    )
                    if has_recent_job:
                        continue  # Recent jobs exist — still scheduling

                    # Truly orphaned — mark FAILED and delete the run namespace
                    logger.warning(
                        "GC: Run %s is orphaned (RUNNING >20min, no controller, no agents), marking FAILED",
                        run_id[:8],
                    )
                    db.execute(
                        sa_text(
                            "UPDATE runs SET status = 'FAILED', "
                            "completed_at = NOW() "
                            "WHERE id = :rid AND status = 'RUNNING'"
                        ),
                        {"rid": run_id},
                    )
                    # Cancel pending tasks immediately — prevents 500k task accumulation
                    db.execute(
                        sa_text(
                            "UPDATE swarm_tasks SET status = 'CANCELLED' "
                            "WHERE run_id = :rid AND status IN ('QUEUED', 'RUNNING')"
                        ),
                        {"rid": run_id},
                    )
                    db.commit()

                    try:
                        # Prefer namespace deletion (atomic); fall back to pod cleanup for legacy runs
                        delete_run_namespace(run_id)
                    except Exception:
                        try:
                            cleanup_run_pods(run_id, self.namespace)
                        except Exception:
                            pass

                except Exception as e:
                    logger.warning("GC check failed for run %s: %s", run_id[:8], e)
        finally:
            db.close()
