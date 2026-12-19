"""
HTTP-Only Agent Worker - No direct database access.

All operations go through Control Plane HTTP API.
"""
import logging
import uuid
import os
import sys
import time
from datetime import datetime
from typing import List, Dict, Any, Optional

from apps.llm.provider_factory import LLMProviderFactory
from apps.llm.base import LLMProvider
from apps.clients.control_plane_client import ControlPlaneClient
from apps.swarm.llm_rate_limiter import get_rate_limiter
from apps.swarm.tasks.discover_targets_planner import DiscoverTargetsPlanner
from apps.swarm.tasks.enumerate_http_planner import EnumerateHttpPlanner
from apps.swarm.tasks.crawl_endpoints_planner import CrawlEndpointsPlanner
from apps.swarm.tasks.fuzz_params_planner import FuzzParamsPlanner
from apps.swarm.tasks.analyze_evidence_planner import AnalyzeEvidencePlanner
from apps.workers.runners.runner_factory import RunnerFactory
from apps.workers.runners.base import ToolResult

logger = logging.getLogger(__name__)

# Task type mapping (string to enum-like)
TASK_TYPES = {
    "DISCOVER_TARGETS": "DISCOVER_TARGETS",
    "ENUMERATE_HTTP": "ENUMERATE_HTTP",
    "CRAWL_ENDPOINTS": "CRAWL_ENDPOINTS",
    "FUZZ_PARAMS": "FUZZ_PARAMS",
    "ANALYZE_EVIDENCE": "ANALYZE_EVIDENCE"
}


class AgentWorkerHTTP:
    """
    HTTP-only agent worker - no database access.
    
    All operations go through Control Plane HTTP API.
    """

    def __init__(
        self,
        agent_id: str,
        run_id: str,
        control_plane_client: ControlPlaneClient,
        llm_provider: Optional[LLMProvider] = None,
        agent_service_id: Optional[str] = None
    ):
        self.agent_id = agent_id
        self.run_id = run_id
        self.control_plane = control_plane_client
        self.llm_provider = llm_provider or LLMProviderFactory.create_provider()
        self.rate_limiter = get_rate_limiter(
            calls_per_minute=int(os.getenv("VEXT_MAX_LLM_CALLS_PER_MINUTE", "60"))
        )
        self.running = False
        self.agent_service_id = agent_service_id or os.getenv("AGENT_SERVICE_ID", "unknown")
        
        # Initialize task planners
        self.planners = {
            "DISCOVER_TARGETS": DiscoverTargetsPlanner(self.llm_provider, self.control_plane),
            "ENUMERATE_HTTP": EnumerateHttpPlanner(self.llm_provider, self.control_plane),
            "CRAWL_ENDPOINTS": CrawlEndpointsPlanner(self.llm_provider, self.control_plane),
            "FUZZ_PARAMS": FuzzParamsPlanner(self.llm_provider, self.control_plane),
            "ANALYZE_EVIDENCE": AnalyzeEvidencePlanner(self.llm_provider, self.control_plane),
        }

    def register_agent(self) -> Dict[str, Any]:
        """Register this agent for the run via HTTP API."""
        try:
            result = self.control_plane.register_agent_for_run(
                run_id=self.run_id,
                agent_id=self.agent_id,
                agent_metadata={
                    "hostname": os.getenv("HOSTNAME", "unknown"),
                    "started_at": datetime.utcnow().isoformat(),
                    "python_version": sys.version,
                    "agent_service_id": os.getenv("AGENT_SERVICE_ID", "unknown")
                }
            )
            logger.info(f"✅ Agent {self.agent_id} registered for run {self.run_id}")
            return result
        except Exception as e:
            logger.error(f"❌ Failed to register agent: {e}", exc_info=True)
            raise

    def claim_task(self, max_tasks: int = 1) -> List[Dict[str, Any]]:
        """
        Claim QUEUED tasks atomically via HTTP API.
        
        Args:
            max_tasks: Maximum number of tasks to claim (default: 1)
        
        Returns:
            List of claimed task dicts (empty if none available)
        """
        try:
            tasks = self.control_plane.claim_task(
                run_id=self.run_id,
                agent_id=self.agent_id,
                max_tasks=max_tasks
            )
            
            if tasks:
                for task in tasks:
                    task_id = task.get("id")
                    logger.info(
                        f"CLAIM_TASK run={self.run_id} agent={self.agent_id} task={task_id}"
                    )
            
            return tasks
        except Exception as e:
            logger.warning(f"Error claiming tasks: {e}")
            return []

    def process_task(self, task: Dict[str, Any], timeout_seconds: Optional[int] = None) -> Dict[str, Any]:
        """
        Process a task: generate proposals and create ActionSpecs.
        
        Args:
            task: Task dict from API
        
        Returns:
            Processing result
        """
        start_time = time.time()
        task_id = task.get("id")
        task_type = task.get("task_type")
        target_key = task.get("target_key")
        
        logger.info(f"Processing task {task_id} (type={task_type}, target={target_key})")
        
        # Get planner for task type
        planner = self.planners.get(task_type)
        if not planner:
            logger.warning(f"No planner for task type {task_type}")
            return {
                "task_id": task_id,
                "proposals_created": 0,
                "error": f"Unknown task type: {task_type}"
            }
        
        # Get run context via HTTP
        try:
            run_context = self.control_plane.get_run_context(self.run_id)
            if not run_context:
                logger.error(f"Could not get run context for run {self.run_id}")
                return {
                    "task_id": task_id,
                    "proposals_created": 0,
                    "error": "Could not get run context"
                }
        except Exception as e:
            logger.error(f"Error getting run context: {e}", exc_info=True)
            return {
                "task_id": task_id,
                "proposals_created": 0,
                "error": str(e)
            }
        
        # Create a task-like object for the planner
        class TaskProxy:
            def __init__(self, task_dict):
                self.id = task_dict.get("id")
                self.task_type = task_dict.get("task_type")
                self.target_key = task_dict.get("target_key")
                self.input_json = task_dict.get("input_json", {})
        
        task_proxy = TaskProxy(task)
        
        # Acquire rate limiter token
        if not self.rate_limiter.acquire(wait=True, timeout=30.0):
            raise TimeoutError("Rate limiter timeout - too many concurrent LLM calls")
        
        # Call planner
        llm_start = time.time()
        try:
            proposals = planner.plan(
                task=task_proxy,
                run_context=run_context,
                max_proposals=3
            )
        except Exception as e:
            logger.error(f"Planner failed for task {task_id}: {e}", exc_info=True)
            proposals = []
        
        llm_latency_ms = int((time.time() - llm_start) * 1000)
        
        # Ensure we have at least one proposal
        if not proposals:
            logger.warning(f"No proposals generated for task {task_id}, creating fallback")
            # Create fallback proposal based on task type
            target = target_key.replace("domain:", "").replace("url:", "").replace("target:", "")
            if task_type == "DISCOVER_TARGETS":
                proposals = [{
                    "tool_name": "amass",
                    "target": target,
                    "args": {"domain": target},
                    "justification": f"Enumerate subdomains for {target}",
                    "risk_tier": "A",
                    "expected_artifacts": ["amass_results.json"],
                    "correlation_id": f"discover-{task_id}"
                }]
            elif task_type == "ENUMERATE_HTTP":
                http_target = target if target.startswith("http") else f"https://{target}"
                proposals = [{
                    "tool_name": "httpx",
                    "target": http_target,
                    "args": {"url": http_target, "timeout": 10},
                    "justification": f"Probe HTTP endpoint {http_target}",
                    "risk_tier": "A",
                    "expected_artifacts": ["httpx_output.json"],
                    "correlation_id": f"httpx-{task_id}"
                }]
            else:
                proposals = [{
                    "tool_name": "httpx",
                    "target": target if target.startswith("http") else f"https://{target}",
                    "args": {"url": target if target.startswith("http") else f"https://{target}", "timeout": 10},
                    "justification": f"Initial recon for {target}",
                    "risk_tier": "A",
                    "expected_artifacts": ["httpx_output.json"],
                    "correlation_id": f"fallback-{task_id}"
                }]
        
        # Create ActionSpecs via HTTP
        created_action_specs = []
        evidence_ids = []  # Track evidence IDs from executed tools
        for proposal in proposals:
            try:
                # Extract clean target
                target = proposal.get("target", "")
                if target.startswith("domain:"):
                    target = target.replace("domain:", "")
                elif target.startswith("url:"):
                    target = target.replace("url:", "")
                elif target.startswith("target:"):
                    target = target.replace("target:", "")
                
                # Map proposal format to ActionSpecCreate schema
                tool_name = proposal.get("tool_name") or proposal.get("tool")
                action_spec_data = {
                    "tool": tool_name,
                    "target": target,
                    "arguments": proposal.get("args") or proposal.get("arguments", {}),
                    "justification": proposal.get("justification", ""),
                    "expected_evidence_type": "text"
                }
                
                # Create ActionSpec via Control Plane API
                action_spec = self.control_plane.create_action_spec(
                    run_id=self.run_id,
                    payload={
                        "proposed_by": self.agent_id,
                        "action_json": action_spec_data
                    }
                )
                logger.info(f"✅ Created ActionSpec {action_spec.get('id')} via Control Plane API")
                created_action_specs.append(action_spec)
                
                # If ActionSpec is auto-approved (Tier A), execute it immediately
                action_spec_status = action_spec.get('status', '')
                if action_spec_status == 'APPROVED':
                    logger.info(f"ActionSpec {action_spec.get('id')} is APPROVED, executing tool {tool_name}...")
                    try:
                        evidence_id = self._execute_approved_action_spec(action_spec, action_spec_data)
                        if evidence_id:
                            evidence_ids.append(evidence_id)
                    except Exception as exec_error:
                        logger.error(f"Failed to execute ActionSpec {action_spec.get('id')}: {exec_error}", exc_info=True)
                
            except Exception as e:
                logger.error(f"Failed to create ActionSpec for proposal: {e}", exc_info=True)
        
        return {
            "task_id": task_id,
            "proposals_created": len(created_action_specs),
            "action_spec_ids": [a.get("id") for a in created_action_specs],
            "evidence_ids": evidence_ids,
            "processing_time_sec": time.time() - start_time
        }

    def _execute_approved_action_spec(self, action_spec: Dict[str, Any], action_spec_data: Dict[str, Any]) -> Optional[str]:
        """
        Execute an approved ActionSpec: run tool, create evidence, update status.
        
        Args:
            action_spec: ActionSpec dict from API
            action_spec_data: Original action spec data
            
        Returns:
            Evidence ID if created, None otherwise
        """
        action_spec_id = action_spec.get('id')
        tool_name = action_spec_data.get('tool')
        target = action_spec_data.get('target')
        
        # Structured logging
        logger.info(f"EXECUTE_TOOL run={self.run_id} agent={self.agent_id} task={action_spec.get('task_id', 'unknown')} tool={tool_name}")
        
        try:
            # Get runner for tool
            runner = RunnerFactory.get_runner(tool_name)
            if not runner:
                logger.error(f"No runner found for tool {tool_name}")
                # Update ActionSpec status to FAILED
                try:
                    self.control_plane.update_action_spec_status(
                        run_id=self.run_id,
                        action_spec_id=action_spec_id,
                        status="FAILED",
                        reason=f"Tool {tool_name} not supported"
                    )
                except Exception as e:
                    logger.error(f"Failed to update ActionSpec status: {e}")
                return None
            
            # Prepare action JSON for runner
            action_json = {
                "tool": tool_name,
                "target": target,
                "arguments": action_spec_data.get("arguments", {}),
                "_run_id": self.run_id
            }
            
            # Update ActionSpec status to EXECUTING
            try:
                self.control_plane.update_action_spec_status(
                    run_id=self.run_id,
                    action_spec_id=action_spec_id,
                    status="EXECUTING"
                )
            except Exception as e:
                logger.warning(f"Failed to update ActionSpec to EXECUTING: {e}")
            
            # EXECUTION STARTED EVIDENCE: Create evidence immediately when tool begins
            # This provides definitive proof that tools are actually running
            import os
            heartbeat_evidence_id = None
            workspace_path = os.getcwd()
            python_path = os.environ.get("PYTHON_PATH", os.sys.executable)
            
            try:
                heartbeat_data = {
                    "tool_used": tool_name,
                    "tool_name": tool_name,
                    "target": target,
                    "action_spec_id": action_spec_id,
                    "task_id": action_spec.get('task_id'),
                    "status": "STARTED",
                    "started_at": datetime.utcnow().isoformat(),
                    "runner": runner.__class__.__name__ if runner else None,
                    "workspace_path": workspace_path,
                    "python_path": python_path,
                    "arguments": action_spec_data.get("arguments", {})
                }
                heartbeat_evidence = self.control_plane.create_evidence(
                    run_id=self.run_id,
                    evidence_data={
                        "evidence_type": "execution_started",
                        "artifact_uri": f"execution://{tool_name}/{target}",
                        "artifact_hash": f"execution-start-{action_spec_id}",
                        "generated_by": self.agent_id,
                        "metadata": heartbeat_data
                    }
                )
                heartbeat_evidence_id = heartbeat_evidence.get("id")
                logger.info(f"EXECUTE_TOOL run={self.run_id} agent={self.agent_id} task={action_spec.get('task_id', 'unknown')} tool={tool_name} workspace={workspace_path} python={python_path} evidence_id={heartbeat_evidence_id}")
            except Exception as e:
                logger.warning(f"Failed to create execution started evidence: {e}")
                # Log anyway for observability
                logger.info(f"EXECUTE_TOOL run={self.run_id} agent={self.agent_id} task={action_spec.get('task_id', 'unknown')} tool={tool_name} workspace={workspace_path} python={python_path} evidence_error={str(e)}")
            
            # Execute tool
            logger.info(f"Executing tool {tool_name} for target {target}...")
            start_time = time.time()
            result = runner.run(action_json)
            execution_time = time.time() - start_time
            
            logger.info(
                f"Tool execution completed: success={result.success}, "
                f"exit_code={result.exit_code}, time={execution_time:.2f}s"
            )
            
            # Create evidence via Control Plane API (completion evidence)
            evidence_data = {
                "tool_used": tool_name,
                "tool_name": tool_name,
                "target": target,
                "action_spec_id": action_spec_id,
                "task_id": action_spec.get('task_id'),
                "status": "COMPLETED" if result.success else "FAILED",
                "started_at": datetime.utcnow().isoformat(),
                "completed_at": datetime.utcnow().isoformat(),
                "execution_time_sec": execution_time,
                "tool_result": {
                    "success": result.success,
                    "stdout": result.stdout[:10000] if result.stdout else "",  # Cap at 10KB
                    "stderr": result.stderr[:10000] if result.stderr else "",
                    "exit_code": result.exit_code,
                    "error_message": result.error_message
                },
                "action_spec": action_spec_data,
                "artifacts": result.artifacts[:10],  # Limit artifacts
                "heartbeat_evidence_id": heartbeat_evidence_id  # Link to heartbeat
            }
            
            evidence = self.control_plane.create_evidence(
                run_id=self.run_id,
                evidence_data=evidence_data
            )
            evidence_id = evidence.get('id')
            logger.info(f"✅ Created Evidence {evidence_id} for tool {tool_name}")
            
            # Update ActionSpec status to EXECUTED or FAILED
            final_status = "EXECUTED" if result.success else "FAILED"
            reason = None if result.success else (result.error_message or "Tool execution failed")
            
            try:
                self.control_plane.update_action_spec_status(
                    run_id=self.run_id,
                    action_spec_id=action_spec_id,
                    status=final_status,
                    reason=reason,
                    evidence_id=evidence_id
                )
            except Exception as e:
                logger.error(f"Failed to update ActionSpec status to {final_status}: {e}")
            
            return evidence_id
            
        except Exception as e:
            logger.error(f"Error executing ActionSpec {action_spec_id}: {e}", exc_info=True)
            # Update ActionSpec status to FAILED
            try:
                self.control_plane.update_action_spec_status(
                    run_id=self.run_id,
                    action_spec_id=action_spec_id,
                    status="FAILED",
                    reason=str(e)
                )
            except Exception as update_error:
                logger.error(f"Failed to update ActionSpec status: {update_error}")
            return None

    def _check_lease_ownership(self) -> bool:
        """
        Check if this worker instance owns the run lease.
        
        Returns:
            True if this worker owns the lease, False otherwise
        """
        try:
            run = self.control_plane.get_run(self.run_id)
            claimed_by = run.get("claimed_by")
            lease_expires_at_str = run.get("lease_expires_at")
            
            if not claimed_by:
                # No lease, can proceed
                return True
            
            if claimed_by != self.agent_service_id:
                # Lease owned by different service
                from datetime import datetime
                if lease_expires_at_str:
                    try:
                        lease_expires_at = datetime.fromisoformat(lease_expires_at_str.replace('Z', '+00:00'))
                        now = datetime.now(lease_expires_at.tzinfo)
                        ttl_seconds = int((lease_expires_at - now).total_seconds())
                        logger.warning(
                            f"⚠️  Run {self.run_id} lease owned by {claimed_by} (this worker: {self.agent_service_id}), "
                            f"lease expires at {lease_expires_at_str}, ttl={ttl_seconds}s. Backing off."
                        )
                    except Exception:
                        logger.warning(
                            f"⚠️  Run {self.run_id} lease owned by {claimed_by} (this worker: {self.agent_service_id}). "
                            f"Lease expires at {lease_expires_at_str}. Backing off."
                        )
                else:
                    logger.warning(
                        f"⚠️  Run {self.run_id} lease owned by {claimed_by} (this worker: {self.agent_service_id}). "
                        f"Backing off."
                    )
                return False
            
            # Lease owned by this service
            return True
            
        except Exception as e:
            logger.error(f"Error checking lease ownership: {e}", exc_info=True)
            return False
    
    def run_loop(self, poll_interval: int = 3):
        """
        Main worker loop: claim tasks and process them via HTTP.
        
        Only proceeds if this worker instance owns the run lease.
        """
        self.running = True
        logger.info(f"Agent worker {self.agent_id} starting for run {self.run_id}")
        
        # Register agent via HTTP
        try:
            self.register_agent()
        except Exception as e:
            logger.error(f"Failed to register agent: {e}")
            return
        
        last_heartbeat = time.time()
        last_lease_check = time.time()
        heartbeat_interval = 30  # Send heartbeat every 30 seconds (required for liveness)
        lease_check_interval = 60  # Check lease ownership every 60 seconds
        
        while self.running:
            try:
                # Check kill switch via HTTP
                try:
                    run = self.control_plane.get_run(self.run_id)
                    if run.get("kill_switch_activated_at") or run.get("status") == "ABORTED":
                        logger.info(f"Kill switch active, stopping agent {self.agent_id}")
                        break
                except Exception as e:
                    logger.warning(f"Error checking run status: {e}")
                
                # Check lease ownership periodically
                current_time = time.time()
                if current_time - last_lease_check >= lease_check_interval:
                    if not self._check_lease_ownership():
                        # Don't own lease, back off and wait
                        logger.info(
                            f"Agent {self.agent_id} does not own run {self.run_id} lease, "
                            f"backing off for {lease_check_interval}s"
                        )
                        time.sleep(lease_check_interval)
                        last_lease_check = current_time
                        continue
                    last_lease_check = current_time
                
                # Send heartbeat periodically (also renews lease)
                if current_time - last_heartbeat >= heartbeat_interval:
                    try:
                        self.control_plane.send_heartbeat(
                            run_id=self.run_id,
                            agent_id=self.agent_id,
                            status="IDLE"
                        )
                        last_heartbeat = current_time
                    except Exception as e:
                        logger.warning(f"Error sending heartbeat: {e}")
                
                # Only claim tasks if we own the lease
                if not self._check_lease_ownership():
                    logger.debug(
                        f"Agent {self.agent_id} does not own run {self.run_id} lease, "
                        f"skipping task claim"
                    )
                    time.sleep(poll_interval)
                    continue
                
                # Claim tasks via HTTP (claim up to 1 task at a time for now)
                claimed_tasks = self.claim_task(max_tasks=1)
                
                if claimed_tasks:
                    # Process each claimed task
                    for task in claimed_tasks:
                        task_id = task.get('id')
                        logger.info(f"✅ Agent {self.agent_id} claimed task {task_id} (type={task.get('task_type')}, target={task.get('target_key')})")
                        
                        # Update heartbeat with WORKING status
                        try:
                            self.control_plane.send_heartbeat(
                                run_id=self.run_id,
                                agent_id=self.agent_id,
                                status="WORKING",
                                current_task_id=task_id
                            )
                        except Exception as e:
                            logger.warning(f"Error updating heartbeat: {e}")
                        
                        # Process the task
                        try:
                            result = self.process_task(task)
                            proposals_created = result.get('proposals_created', 0)
                            evidence_ids = result.get('evidence_ids', [])
                            logger.info(f"✅ Task {task_id} completed: {proposals_created} proposals created, {len(evidence_ids)} evidence records")
                            
                            # Mark task as complete
                            try:
                                self.control_plane.complete_task(
                                    run_id=self.run_id,
                                    task_id=task_id,
                                    status="DONE",
                                    summary=f"Completed {task.get('task_type')} task for {task.get('target_key')}",
                                    proposals_created=proposals_created,
                                    referenced_evidence_ids=evidence_ids
                                )
                                logger.info(f"COMPLETE_TASK run={self.run_id} agent={self.agent_id} task={task_id} status=DONE proposals={proposals_created} evidence_count={len(evidence_ids)}")
                            except Exception as e:
                                logger.error(f"Error marking task {task_id} as complete: {e}", exc_info=True)
                            
                            last_heartbeat = time.time()  # Reset heartbeat timer after task
                        except Exception as e:
                            logger.error(f"Error processing task {task_id}: {e}", exc_info=True)
                            
                            # Mark task as FAILED
                            try:
                                self.control_plane.complete_task(
                                    run_id=self.run_id,
                                    task_id=task_id,
                                    status="FAILED",
                                    error_text=str(e)
                                )
                                logger.info(f"COMPLETE_TASK run={self.run_id} agent={self.agent_id} task={task_id} status=FAILED")
                            except Exception as complete_error:
                                logger.error(f"Error marking task {task_id} as failed: {complete_error}", exc_info=True)
                            
                            # Update heartbeat with ERROR status
                            try:
                                self.control_plane.send_heartbeat(
                                    run_id=self.run_id,
                                    agent_id=self.agent_id,
                                    status="ERROR"
                                )
                            except:
                                pass
                else:
                    # No tasks available, log periodically
                    if int(time.time()) % 30 < poll_interval:
                        logger.debug(f"Agent {self.agent_id} polling for tasks (run {self.run_id}) - no tasks available")
                    time.sleep(poll_interval)
                
            except KeyboardInterrupt:
                logger.info(f"Agent worker {self.agent_id} interrupted")
                break
            except Exception as e:
                logger.error(f"Error in agent worker loop: {e}", exc_info=True)
                time.sleep(poll_interval)
        
        # Mark agent as stopped
        try:
            self.control_plane.send_heartbeat(
                run_id=self.run_id,
                agent_id=self.agent_id,
                status="STOPPED"
            )
        except:
            pass
        
        logger.info(f"Agent worker {self.agent_id} stopped")

    def stop(self):
        """Stop the worker."""
        self.running = False


def main():
    """Entry point for HTTP-only agent worker."""
    # Auto-discover active runs if "auto" is passed
    if len(sys.argv) >= 2 and sys.argv[1] == "auto":
        import threading
        
        logger.info("=" * 80)
        logger.info("Agent Runtime - Auto-Discovery Mode (HTTP-Only)")
        logger.info("=" * 80)
        logger.info("Polling for active runs via Control Plane API...")
        
        # Validate environment
        if not os.getenv("CONTROL_PLANE_INTERNAL_URL"):
            logger.error("❌ CONTROL_PLANE_INTERNAL_URL is required")
            sys.exit(1)
        if not os.getenv("INTERNAL_SERVICE_TOKEN"):
            logger.error("❌ INTERNAL_SERVICE_TOKEN is required")
            sys.exit(1)
        
        # Initialize control plane client
        try:
            control_plane_client = ControlPlaneClient()
            logger.info(f"✅ Control plane client initialized: {control_plane_client.base_url}")
        except Exception as e:
            logger.error(f"❌ Failed to initialize control plane client: {e}")
            sys.exit(1)
        
        swarm_size = int(os.getenv("VEXT_SWARM_SIZE", "10"))
        agent_service_id = os.getenv("AGENT_SERVICE_ID", f"agents-service-{uuid.uuid4().hex[:8]}")
        logger.info(f"Target swarm size per run: {swarm_size}")
        logger.info(f"Agent service ID: {agent_service_id}")
        
        # Track active agent threads
        active_agent_threads = {}  # run_id -> [thread objects]
        
        cycle_count = 0
        while True:
            cycle_count += 1
            cycle_start = time.time()
            
            try:
                logger.info(f"runtime_cycle_start cycle={cycle_count}")
                
                # Get active runs via HTTP
                queued_runs = control_plane_client.get_queued_runs()
                running_runs = control_plane_client.get_running_runs()
                active_runs = queued_runs + running_runs
                
                logger.info(f"active_runs_count={len(active_runs)} queued_runs={len(queued_runs)} running_runs={len(running_runs)}")
                
                if not active_runs:
                    logger.debug("No active runs found, waiting...")
                    time.sleep(10)
                    continue
                
                # For each active run, ensure we have enough agents
                for run in active_runs:
                    run_id = run.get("id")
                    run_status = run.get("status")
                    
                    # If run is QUEUED, try to claim it
                    if run_status == "QUEUED":
                        try:
                            claim_result = control_plane_client.claim_run(run_id, agent_service_id)
                            claim_status = claim_result.get("status")
                            
                            if claim_status == "granted":
                                logger.info(f"✅ Claimed QUEUED run {run_id}: granted, lease_expires_at={claim_result.get('lease_expires_at')}")
                                # Refresh run status
                                run_status = claim_result.get("run_status", run_status)
                            elif claim_status == "denied":
                                # Check if we own the lease
                                claimed_by = claim_result.get("claimed_by")
                                lease_expires_at = claim_result.get("lease_expires_at")
                                ttl_seconds = claim_result.get("ttl_seconds", 0)
                                
                                if claimed_by == agent_service_id:
                                    # We own it, proceed
                                    logger.info(
                                        f"✅ Run {run_id} already claimed by this worker ({agent_service_id}), "
                                        f"lease_expires_at={lease_expires_at}, ttl={ttl_seconds}s. Proceeding."
                                    )
                                    run_status = claim_result.get("run_status", run_status)
                                else:
                                    # Owned by different service, back off
                                    logger.warning(
                                        f"⚠️  Run {run_id} claim denied: owned by {claimed_by} "
                                        f"(this worker: {agent_service_id}), lease_expires_at={lease_expires_at}, "
                                        f"ttl={ttl_seconds}s. Backing off."
                                    )
                                    # Skip this run, don't create agents
                                    continue
                            else:
                                logger.warning(f"⚠️  Unexpected claim status for run {run_id}: {claim_status}")
                        except Exception as e:
                            logger.warning(f"⚠️  Failed to claim run {run_id}: {e}")
                    
                    # Verify we own the lease before proceeding
                    try:
                        run_details = control_plane_client.get_run(run_id)
                        claimed_by = run_details.get("claimed_by")
                        
                        if claimed_by and claimed_by != agent_service_id:
                            # Don't own lease, skip this run
                            lease_expires_at = run_details.get("lease_expires_at")
                            logger.debug(
                                f"Run {run_id} lease owned by {claimed_by} (this worker: {agent_service_id}), "
                                f"lease_expires_at={lease_expires_at}. Skipping agent creation."
                            )
                            continue
                    except Exception as e:
                        logger.warning(f"Error checking lease ownership for run {run_id}: {e}")
                        # Continue anyway, let individual agents check
                    
                    # Get existing agents for this run via HTTP
                    try:
                        agents_response = control_plane_client._request_with_retry(
                            "GET",
                            f"{control_plane_client.base_url}/runs/{run_id}/swarm/agents",
                            max_retries=1
                        )
                        agents_data = agents_response.json()
                        # Handle both list and dict response formats
                        if isinstance(agents_data, list):
                            # Count only alive agents
                            existing_count = sum(1 for a in agents_data if a.get("is_alive", False))
                        elif isinstance(agents_data, dict):
                            # Response has structure like {"agents": [...], "total": N, "alive_count": N}
                            existing_count = agents_data.get("alive_count", agents_data.get("total", 0))
                        else:
                            existing_count = 0
                        logger.debug(f"Run {run_id}: {existing_count} alive agents found (total may be higher)")
                    except Exception as e:
                        logger.warning(f"Error getting agents for run {run_id}: {e}")
                        existing_count = 0
                    
                    # Clean up dead threads
                    if run_id in active_agent_threads:
                        active_agent_threads[run_id] = [
                            t for t in active_agent_threads[run_id] if t.is_alive()
                        ]
                    
                    current_threads = len(active_agent_threads.get(run_id, []))
                    agents_needed = swarm_size - max(existing_count, current_threads)
                    
                    if agents_needed > 0:
                        logger.info(f"Run {run_id} (status={run_status}): {existing_count} agents exist, {current_threads} threads, need {agents_needed} more")
                        
                        # Create new agents
                        for i in range(min(agents_needed, 5)):  # Create up to 5 at a time
                            agent_id = f"agent-{uuid.uuid4().hex[:8]}"
                            
                            logger.info(f"Creating agent {agent_id} for run {run_id} (status={run_status})")
                            
                            # Create worker (HTTP-only, no DB)
                            worker = AgentWorkerHTTP(
                                agent_id=agent_id,
                                run_id=run_id,
                                control_plane_client=control_plane_client,
                                agent_service_id=agent_service_id  # Pass agent_service_id for lease checks
                            )
                            
                            # Run loop in a separate thread
                            def run_worker(w):
                                try:
                                    w.run_loop()
                                except Exception as e:
                                    logger.error(f"Agent worker {w.agent_id} crashed: {e}", exc_info=True)
                            
                            worker_thread = threading.Thread(
                                target=run_worker,
                                args=(worker,),
                                daemon=True,
                                name=f"agent-{agent_id}"
                            )
                            worker_thread.start()
                            
                            # Track thread
                            if run_id not in active_agent_threads:
                                active_agent_threads[run_id] = []
                            active_agent_threads[run_id].append(worker_thread)
                            
                            logger.info(f"Started agent worker thread for agent {agent_id} (run {run_id})")
                            
                            # Small delay between agent creation
                            time.sleep(0.5)
                
                # Calculate cycle metrics
                cycle_duration = time.time() - cycle_start
                logger.info(f"runtime_cycle_complete cycle={cycle_count} duration_sec={cycle_duration:.2f}")
                
                # Wait before next check
                time.sleep(5)
                
            except KeyboardInterrupt:
                logger.info("Agent worker interrupted")
                break
            except Exception as e:
                logger.error(f"runtime_cycle_error cycle={cycle_count} error={str(e)}", exc_info=True)
                time.sleep(10)
        
        return
    
    # Single run mode
    if len(sys.argv) < 2:
        print("Usage: python -m apps.swarm.agent_worker_http <run_id> [agent_id]")
        print("       python -m apps.swarm.agent_worker_http auto  # Auto-discover active runs")
        sys.exit(1)
    
    run_id = sys.argv[1]
    agent_id = sys.argv[2] if len(sys.argv) > 2 else f"agent-{uuid.uuid4().hex[:8]}"
    
    # Validate environment
    if not os.getenv("CONTROL_PLANE_INTERNAL_URL"):
        logger.error("❌ CONTROL_PLANE_INTERNAL_URL is required")
        sys.exit(1)
    if not os.getenv("INTERNAL_SERVICE_TOKEN"):
        logger.error("❌ INTERNAL_SERVICE_TOKEN is required")
        sys.exit(1)
    
    # Initialize control plane client
    try:
        control_plane_client = ControlPlaneClient()
    except Exception as e:
        logger.error(f"❌ Failed to initialize control plane client: {e}")
        sys.exit(1)
    
    # Create worker (HTTP-only, no DB)
    worker = AgentWorkerHTTP(
        agent_id=agent_id,
        run_id=run_id,
        control_plane_client=control_plane_client
    )
    
    # Run loop
    try:
        worker.run_loop()
    except KeyboardInterrupt:
        logger.info("Agent worker interrupted")


if __name__ == "__main__":
    main()
