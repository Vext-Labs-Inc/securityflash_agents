"""
Worker Main Loop - Executes approved actions.

CRITICAL: This worker is responsible for:
1. Polling for APPROVED ActionSpecs
2. Executing tools via tool_registry runners
3. Storing stdout/stderr as Evidence artifacts
4. Updating action status via API

V1 Implementation:
- Simple polling loop
- Uses RunnerFactory to get tool runners
- Enforces timeouts and output caps from tool_registry
- Graceful shutdown on SIGTERM
"""
import logging
import time
import signal
import sys
import json
import os
import threading
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from datetime import datetime
from typing import Optional, Dict, Any
from sqlalchemy.orm import Session
from apps.api.db.session import SessionLocal
from apps.api.models.action_spec import ActionSpec, ActionStatus
from apps.api.models.run import Run, RunStatus
from apps.api.models.evidence import Evidence
from apps.api.models.execution import Execution, ExecutionStatus
# Import all models to fix SQLAlchemy relationships
from apps.api.models.finding import Finding
from apps.api.models.manual_validation_task import ManualValidationTask
from apps.api.models.validation_pack import ValidationPack
from apps.api.models.swarm_agent import SwarmAgent, SwarmAgentStatus
from apps.api.models.swarm_metrics import SwarmMetrics
from apps.api.models.swarm_task import SwarmTask, SwarmTaskStatus
from apps.api.services.audit_service import audit_log
from apps.workers.tool_registry import TOOL_REGISTRY
from apps.workers.runners.runner_factory import RunnerFactory
from apps.api.core.config import settings
import requests
from apps.observability.metrics import (
    CONTENT_TYPE_LATEST,
    generate_latest,
    increment_worker_error,
    set_worker_liveness,
    update_redis_streams_lag,
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

METRICS_STREAM_GROUPS = [
    (settings.REDIS_STREAM_CONTROL_PLANE, settings.REDIS_STREAM_CONTROL_PLANE_GROUP),
    (settings.REDIS_STREAM_AGENT, settings.REDIS_STREAM_AGENT_GROUP),
    (settings.REDIS_STREAM_WORKER, settings.REDIS_STREAM_WORKER_GROUP),
]


def _metrics_handler_factory(worker_name: str):
    class WorkerMetricsHandler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path.startswith("/metrics"):
                payload = generate_latest()
                self.send_response(200)
                self.send_header("Content-Type", CONTENT_TYPE_LATEST)
                self.end_headers()
                self.wfile.write(payload)
            elif self.path.startswith("/health") or self.path.startswith("/liveness"):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                body = {
                    "status": "ok",
                    "service": "worker",
                    "worker": worker_name,
                }
                self.wfile.write(json.dumps(body).encode("utf-8"))
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format, *args):  # noqa: A003
            return

    return WorkerMetricsHandler


def start_metrics_server(port: int, worker_name: str) -> Optional[ThreadingHTTPServer]:
    """Launch a lightweight HTTP server for metrics and health endpoints."""
    try:
        server = ThreadingHTTPServer(("0.0.0.0", port), _metrics_handler_factory(worker_name))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        logger.info("Worker metrics server listening on port %s", port)
        return server
    except Exception as e:
        logger.warning(f"Failed to start metrics server on port {port}: {e}. Continuing without metrics server.")
        return None


class Worker:
    """
    Worker for executing approved actions.

    Polls DB for APPROVED ActionSpecs and executes them using tool runners.
    """

    def __init__(
        self,
        poll_interval_sec: int = 5,
        api_base_url: Optional[str] = None
    ):
        """
        Initialize Worker.

        Args:
            poll_interval_sec: Polling interval in seconds
            api_base_url: Control Plane API base URL
        """
        self.poll_interval_sec = poll_interval_sec
        # Use Docker service name if in container, otherwise localhost
        api_host = os.getenv("API_HOST", "securityflash-api")
        api_port = os.getenv("API_PORT", "8000")
        self.api_base_url = api_base_url or f"http://{api_host}:{api_port}/api/v1"
        self.running = True
        self.worker_name = os.getenv("WORKER_NAME", "securityflash-worker")
        self.metrics_port = int(os.getenv("WORKER_METRICS_PORT", settings.WORKER_METRICS_PORT))
        self.metrics_server: Optional[ThreadingHTTPServer] = start_metrics_server(
            self.metrics_port, self.worker_name
        )
        self.redis_metrics_thread = threading.Thread(
            target=self._redis_metrics_loop, daemon=True
        )

        # Handle graceful shutdown
        signal.signal(signal.SIGTERM, self._handle_shutdown)
        signal.signal(signal.SIGINT, self._handle_shutdown)

        logger.info("Worker initialized")
        logger.info(f"Poll interval: {poll_interval_sec}s")
        logger.info(f"API base URL: {self.api_base_url}")
        logger.info(f"Supported tools: {RunnerFactory.get_supported_tools()}")
        logger.info(f"Metrics port: {self.metrics_port}")

    def _handle_shutdown(self, signum, frame):
        """Handle shutdown signal."""
        logger.info(f"Received signal {signum}, shutting down gracefully...")
        self.running = False
        set_worker_liveness(self.worker_name, False)
        self._shutdown_metrics()

    def _shutdown_metrics(self):
        """Stop the metrics HTTP server."""
        if self.metrics_server:
            try:
                self.metrics_server.shutdown()
            finally:
                self.metrics_server = None

    def _redis_metrics_loop(self):
        """Continuously publish Redis Stream lag metrics."""
        while self.running:
            try:
                update_redis_streams_lag(settings.REDIS_URL, METRICS_STREAM_GROUPS)
            except Exception as exc:
                logger.debug("Redis metrics loop failed: %s", exc, exc_info=True)
            time.sleep(settings.REDIS_METRICS_INTERVAL_SEC)

    def start(self):
        """
        Start worker main loop.

        Polls DB for APPROVED actions and executes them.
        """
        logger.info("Worker starting main loop")
        set_worker_liveness(self.worker_name, True)
        self.redis_metrics_thread.start()

        while self.running:
            try:
                self._poll_and_execute()
                time.sleep(self.poll_interval_sec)

            except KeyboardInterrupt:
                logger.info("Worker interrupted by user")
                break

            except Exception as e:
                logger.error(f"Error in worker loop: {e}", exc_info=True)
                increment_worker_error(self.worker_name)
                time.sleep(self.poll_interval_sec)

        logger.info("Worker stopped")
        set_worker_liveness(self.worker_name, False)
        self._shutdown_metrics()

    def _poll_and_execute(self):
        """
        Poll DB for approved actions and execute them.

        Logic:
        1. Ensure swarm_agents exist for RUNNING runs
        2. Update swarm_metrics heartbeat
        3. Query for ActionSpecs where status=APPROVED and run.status=RUNNING
        4. For each action:
           a. Update status to EXECUTING
           b. Execute using tool runner
           c. Store evidence (stdout/stderr/artifacts)
           d. Update status to EXECUTED or FAILED
        """
        db: Session = SessionLocal()

        try:
            # Ensure swarm agents exist for running runs
            self._ensure_swarm_agents(db)
            
            # Query for approved actions in running runs
            approved_actions = db.query(ActionSpec).join(Run).filter(
                ActionSpec.status == ActionStatus.APPROVED,
                Run.status == RunStatus.RUNNING
            ).limit(10).all()  # Process up to 10 actions per poll

            if not approved_actions:
                logger.debug("No approved actions to execute")
                return

            logger.info(f"Found {len(approved_actions)} approved actions to execute")

            for action_spec in approved_actions:
                try:
                    self._execute_action(db, action_spec)
                except Exception as e:
                    logger.error(f"Failed to execute action {action_spec.id}: {e}", exc_info=True)
                    increment_worker_error(self.worker_name)

        finally:
            db.close()
    
    def _ensure_swarm_agents(self, db: Session):
        """
        Ensure swarm_agents exist for all RUNNING runs.
        Creates agents if they don't exist and updates swarm_metrics.
        """
        try:
            from sqlalchemy import and_
            import uuid
            from datetime import datetime
            
            swarm_size = int(os.getenv("SF_SWARM_SIZE", "10"))
            
            # Find all RUNNING runs
            running_runs = db.query(Run).filter(Run.status == RunStatus.RUNNING).all()
            
            for run in running_runs:
                run_id = run.id  # Keep as UUID, not string
                
                # Check if agents exist
                existing_agents = db.query(SwarmAgent).filter(
                    SwarmAgent.run_id == run_id
                ).all()
                
                # Create agents if needed
                new_agents = []
                if len(existing_agents) < swarm_size:
                    agents_to_create = swarm_size - len(existing_agents)
                    logger.info(f"Creating {agents_to_create} swarm agents for run {run_id}")
                    
                    for i in range(agents_to_create):
                        agent_id = f"worker-{uuid.uuid4().hex[:8]}"
                        agent = SwarmAgent(
                            run_id=run_id,
                            agent_id=agent_id,
                            name=f"worker-agent-{agent_id[:8]}",
                            status=SwarmAgentStatus.IDLE,
                            stats_json={
                                "tasks_by_type": {},
                                "llm_latency_ms": [],
                                "errors": []
                            },
                            agent_metadata={
                                "hostname": os.getenv("HOSTNAME", "worker-service"),
                                "started_at": datetime.utcnow().isoformat(),
                                "worker_service": True
                            }
                        )
                        db.add(agent)
                        new_agents.append(agent)
                        
                        from apps.api.services.audit_service import audit_log
                        audit_log(
                            db=db,
                            run_id=run_id,
                            event_type="SWARM_AGENT_REGISTERED",
                            actor=agent_id,
                            details={"agent_id": agent_id, "name": agent.name, "source": "worker"}
                        )
                    
                    db.commit()
                    logger.info(f"✅ Created {agents_to_create} agents for run {run_id}")
                    # Re-fetch all agents after commit to include new ones
                    existing_agents = db.query(SwarmAgent).filter(
                        SwarmAgent.run_id == run_id
                    ).all()
                
                # Update swarm_metrics heartbeat
                metrics = db.query(SwarmMetrics).filter(SwarmMetrics.run_id == run_id).first()
                if not metrics:
                    metrics = SwarmMetrics(run_id=run_id)
                    db.add(metrics)
                
                # Update agent heartbeats (last_heartbeat_at) for all agents
                for agent in existing_agents:
                    agent.last_heartbeat_at = datetime.utcnow()
                
                # Count agents
                metrics.agents_active = db.query(SwarmAgent).filter(
                    and_(
                        SwarmAgent.run_id == run_id,
                        SwarmAgent.status == SwarmAgentStatus.WORKING
                    )
                ).count()
                
                metrics.agents_idle = db.query(SwarmAgent).filter(
                    and_(
                        SwarmAgent.run_id == run_id,
                        SwarmAgent.status == SwarmAgentStatus.IDLE
                    )
                ).count()
                
                metrics.agents_error = db.query(SwarmAgent).filter(
                    and_(
                        SwarmAgent.run_id == run_id,
                        SwarmAgent.status == SwarmAgentStatus.ERROR
                    )
                ).count()
                
                # Count tasks
                metrics.tasks_queued = db.query(SwarmTask).filter(
                    and_(
                        SwarmTask.run_id == run_id,
                        SwarmTask.status == SwarmTaskStatus.QUEUED
                    )
                ).count()
                
                metrics.tasks_running = db.query(SwarmTask).filter(
                    and_(
                        SwarmTask.run_id == run_id,
                        SwarmTask.status == SwarmTaskStatus.RUNNING
                    )
                ).count()
                
                metrics.tasks_completed = db.query(SwarmTask).filter(
                    and_(
                        SwarmTask.run_id == run_id,
                        SwarmTask.status == SwarmTaskStatus.DONE
                    )
                ).count()
                
                metrics.last_updated = datetime.utcnow()
                db.commit()
                
                logger.debug(f"Updated swarm metrics for run {run_id}: {metrics.agents_active} active, {metrics.agents_idle} idle, {metrics.tasks_queued} queued")
                
        except Exception as e:
            logger.error(f"Error ensuring swarm agents: {e}", exc_info=True)
            db.rollback()

    def _execute_action(self, db: Session, action_spec: ActionSpec):
        """
        Execute a single action.

        Args:
            db: Database session
            action_spec: ActionSpec to execute
        """
        action_id = str(action_spec.id)
        tool = action_spec.action_json.get("tool")
        target = action_spec.action_json.get("target")

        logger.info(f"Executing action {action_id[:8]}...: {tool} on {target}")

        # Check if tool is supported
        if not RunnerFactory.is_tool_supported(tool):
            logger.error(f"Tool {tool} not supported by worker")
            self._update_action_status(
                action_id=action_id,
                status="FAILED",
                reason=f"Tool {tool} not supported by worker"
            )
            return

        # PHASE 2/3: SAFETY GATE - Refuse manual-only tools
        tool_spec = TOOL_REGISTRY.get(tool)
        if tool_spec and tool_spec.manual_only:
            logger.error(
                f"CRITICAL SAFETY VIOLATION: Worker refusing manual-only tool {tool} "
                f"(action {action_id[:8]}...)"
            )
            self._update_action_status(
                action_id=action_id,
                status="FAILED",
                reason=f"Tool {tool} is manual-only. Worker cannot execute. "
                       f"Use ValidationPack for human execution."
            )
            return

        # PHASE 2/3: SAFETY GATE - Refuse high-risk validation actions
        action_category = action_spec.action_json.get("category", "")
        if action_category == "VALIDATION_HIGH_RISK":
            logger.error(
                f"CRITICAL SAFETY VIOLATION: Worker refusing high-risk validation "
                f"(action {action_id[:8]}...)"
            )
            self._update_action_status(
                action_id=action_id,
                status="FAILED",
                reason="High-risk validation actions require human execution via ValidationPack."
            )
            return

        # PHASE 2: Create Execution record BEFORE running tool
        run = db.query(Run).filter(Run.id == action_spec.run_id).first()
        tool_spec = TOOL_REGISTRY.get(tool)

        execution = Execution(
            run_id=action_spec.run_id,
            project_id=run.project_id,
            scope_id=run.scope_id,
            action_spec_id=action_spec.id,
            tool_name=tool,
            tool_version=tool_spec.version if tool_spec else None,
            status=ExecutionStatus.STARTED,
            started_at=datetime.utcnow(),
            metadata_json={
                "target": target,
                "arguments": action_spec.action_json.get("arguments", {}),
                "justification": action_spec.action_json.get("justification", "")
            }
        )

        db.add(execution)

        # Update status to EXECUTING
        action_spec.status = ActionStatus.EXECUTING
        db.commit()
        db.refresh(execution)

        # Emit timeline event
        audit_log(
            db=db,
            run_id=action_spec.run_id,
            event_type="EXECUTION_STARTED",
            actor="worker",
            details={
                "action_id": action_id,
                "execution_id": str(execution.id),
                "tool": tool,
                "target": target
            }
        )

        try:
            # Get runner for tool
            runner = RunnerFactory.get_runner(tool)
            if not runner:
                raise Exception(f"Failed to create runner for tool {tool}")

            # Execute tool in per-run isolated environment
            logger.info(f"Running {tool} runner in isolated environment for run {action_spec.run_id}...")
            start_time = time.time()
            
            # Pass run_id to runner for environment execution
            action_json_with_run = action_spec.action_json.copy()
            action_json_with_run["_run_id"] = str(action_spec.run_id)
            
            result = runner.run(action_json_with_run)
            execution_time = time.time() - start_time

            logger.info(
                f"Execution completed: success={result.success}, "
                f"exit_code={result.exit_code}, "
                f"time={execution_time:.2f}s"
            )

            # Store evidence
            evidence = self._store_evidence(db, action_spec, result)

            # PHASE 2: Update Execution record
            execution.finished_at = datetime.utcnow()
            execution.exit_code = result.exit_code

            # Update action status
            if result.success:
                execution.status = ExecutionStatus.FINISHED
                execution.stdout_evidence_id = evidence.id if evidence else None
                execution.summary_json = {
                    "success": True,
                    "artifacts_count": len(result.artifacts),
                    "execution_time_sec": execution_time
                }
                execution.metadata_json = {
                    **execution.metadata_json,
                    "runtime_sec": execution_time,
                    "caps_applied": True,
                    "output_size_kb": len(result.stdout.encode('utf-8')) / 1024
                }

                action_spec.status = ActionStatus.EXECUTED

                # Update via API to trigger timeline event
                self._update_action_status(
                    action_id=action_id,
                    status="EXECUTED",
                    evidence_id=str(evidence.id) if evidence else None,
                    metadata={
                        "execution_id": str(execution.id),
                        "execution_time_sec": execution_time,
                        "exit_code": result.exit_code,
                        "artifacts_count": len(result.artifacts)
                    }
                )
            else:
                execution.status = ExecutionStatus.FAILED
                execution.summary_json = {
                    "success": False,
                    "error_message": result.error_message,
                    "execution_time_sec": execution_time
                }

                action_spec.status = ActionStatus.FAILED

                # Update via API to trigger timeline event
                self._update_action_status(
                    action_id=action_id,
                    status="FAILED",
                    reason=result.error_message or result.stderr,
                    metadata={
                        "execution_id": str(execution.id),
                        "execution_time_sec": execution_time,
                        "exit_code": result.exit_code
                    }
                )

            db.commit()

            logger.info(f"Action {action_id[:8]}... completed: {action_spec.status.value}")
            logger.info(f"Execution {str(execution.id)[:8]}... status: {execution.status.value}")

            # PHASE 2: Run auto-findings analyzer
            if result.success:
                try:
                    from apps.analysis.postprocessors import PostExecutionAnalyzer
                    auto_findings = PostExecutionAnalyzer.analyze_execution(db, execution)
                    if auto_findings:
                        logger.info(f"Created {len(auto_findings)} auto-findings from execution {str(execution.id)[:8]}")
                except Exception as analyzer_error:
                    logger.error(f"Auto-analyzer failed for execution {str(execution.id)}: {analyzer_error}", exc_info=True)

        except Exception as e:
            logger.error(f"Execution failed for action {action_id}: {e}", exc_info=True)
            increment_worker_error(self.worker_name)

            # PHASE 2: Mark execution as FAILED
            execution.status = ExecutionStatus.FAILED
            execution.finished_at = datetime.utcnow()
            execution.summary_json = {
                "success": False,
                "error_message": str(e)
            }

            # Mark as FAILED
            action_spec.status = ActionStatus.FAILED
            db.commit()

            # Update via API to trigger timeline event
            self._update_action_status(
                action_id=action_id,
                status="FAILED",
                reason=str(e),
                metadata={"execution_id": str(execution.id)}
            )

    def _store_evidence(
        self,
        db: Session,
        action_spec: ActionSpec,
        result
    ) -> Optional[Evidence]:
        """
        Store tool execution results as Evidence.

        Args:
            db: Database session
            action_spec: ActionSpec that was executed
            result: ToolResult from runner

        Returns:
            Evidence instance or None
        """
        try:
            tool = action_spec.action_json.get("tool")
            target = action_spec.action_json.get("target")

            # Build evidence metadata (stored in evidence_metadata JSONB field)
            evidence_metadata = {
                "tool": tool,
                "target": target,
                "action_spec_id": str(action_spec.id),
                "stdout": result.stdout,
                "stderr": result.stderr,
                "exit_code": result.exit_code,
                "execution_time_sec": result.execution_time_sec,
                "artifacts": result.artifacts
            }

            # Compute hash of evidence content
            import hashlib
            evidence_content = f"{result.stdout}{result.stderr}{json.dumps(result.artifacts)}"
            artifact_hash = hashlib.sha256(evidence_content.encode('utf-8')).hexdigest()

            # Create artifact URI (for now, use a placeholder - in production, upload to MinIO)
            artifact_uri = f"s3://{settings.MINIO_BUCKET}/evidence/{action_spec.run_id}/{artifact_hash[:16]}.json"

            # Create Evidence record
            evidence = Evidence(
                run_id=action_spec.run_id,
                evidence_type=f"{tool}_output",
                artifact_uri=artifact_uri,
                artifact_hash=artifact_hash,
                generated_by="worker",
                generated_at=datetime.utcnow(),
                evidence_metadata=evidence_metadata
            )

            db.add(evidence)
            db.commit()
            db.refresh(evidence)

            logger.info(f"Evidence stored: {evidence.id}")

            # Emit timeline event
            audit_log(
                db=db,
                run_id=action_spec.run_id,
                event_type="EVIDENCE_ADDED",
                actor="worker",
                details={
                    "evidence_id": str(evidence.id),
                    "action_id": str(action_spec.id),
                    "tool": tool,
                    "target": target,
                    "artifacts_count": len(result.artifacts)
                }
            )

            return evidence

        except Exception as e:
            logger.error(f"Failed to store evidence: {e}", exc_info=True)
            return None

    def _update_action_status(
        self,
        action_id: str,
        status: str,
        reason: Optional[str] = None,
        evidence_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Update action status via API.

        This triggers timeline events and state validation.

        Args:
            action_id: ActionSpec ID
            status: New status (EXECUTING, EXECUTED, FAILED)
            reason: Optional failure reason
            evidence_id: Optional evidence ID
            metadata: Optional metadata dict
        """
        try:
            url = f"{self.api_base_url}/action-specs/{action_id}/status"

            payload = {
                "status": status,
                "reason": reason,
                "evidence_id": evidence_id,
                "metadata": metadata
            }

            response = requests.patch(url, json=payload, timeout=10)
            response.raise_for_status()

            logger.info(f"Action status updated via API: {action_id[:8]}... -> {status}")

        except Exception as e:
            logger.error(f"Failed to update action status via API: {e}")


def main():
    """Main entry point for worker."""
    logger.info("=" * 80)
    logger.info("Worker main() called")
    logger.info("=" * 80)
    
    try:
        logger.info("Creating Worker instance...")
        poll_interval = int(os.getenv("WORKER_POLL_INTERVAL_SEC", "5"))
        logger.info(f"Poll interval: {poll_interval}s")
        
        worker = Worker(
            poll_interval_sec=poll_interval,
            api_base_url=None  # Use default from settings
        )
        logger.info("✅ Worker instance created successfully")
        
        logger.info("Starting worker main loop...")
        worker.start()
        logger.info("Worker main loop exited (this should not happen)")
    except Exception as e:
        logger.error(f"❌ Failed to start worker: {e}", exc_info=True)
        import traceback
        logger.error(f"Full traceback:\n{traceback.format_exc()}")
        raise


if __name__ == "__main__":
    main()
