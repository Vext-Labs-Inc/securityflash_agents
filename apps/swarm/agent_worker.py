"""
Enhanced Agent Worker - supports 70+ concurrent agents with atomic task claiming.
"""
import logging
import uuid
import os
import sys
import time
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional

from sqlalchemy.orm import Session

from apps.api.models.swarm_task import SwarmTask, SwarmTaskStatus, SwarmTaskType
from apps.api.models.swarm_agent import SwarmAgent, SwarmAgentStatus
from apps.api.models.run import Run, RunStatus
from apps.api.models.action_spec import ActionSpec, ActionStatus
from apps.api.models.llm_call import LLMCall
from apps.api.models.evidence import Evidence
from apps.llm.provider_factory import LLMProviderFactory
from apps.llm.base import LLMProvider
from apps.clients.control_plane_client import ControlPlaneClient
from apps.swarm.orchestrator import SwarmOrchestratorEnhanced
from apps.swarm.llm_rate_limiter import get_rate_limiter
from apps.swarm.tasks.discover_targets_planner import DiscoverTargetsPlanner
from apps.swarm.tasks.enumerate_http_planner import EnumerateHttpPlanner
from apps.swarm.tasks.crawl_endpoints_planner import CrawlEndpointsPlanner
from apps.swarm.tasks.fuzz_params_planner import FuzzParamsPlanner
from apps.swarm.tasks.analyze_evidence_planner import AnalyzeEvidencePlanner
from apps.api.services.audit_service import audit_log

logger = logging.getLogger(__name__)


class AgentWorkerEnhanced:
    """
    Enhanced agent worker for 70+ concurrent agents.
    
    Features:
    - Atomic task claiming
    - Task-specific planners
    - LLM rate limiting
    - Retry logic
    - Better error handling
    """

    def __init__(
        self,
        agent_id: str,
        run_id: str,
        db: Session,
        llm_provider: Optional[LLMProvider] = None,
        control_plane_client: Optional[ControlPlaneClient] = None
    ):
        self.agent_id = agent_id
        self.run_id = run_id
        self.db = db
        self.llm_provider = llm_provider or LLMProviderFactory.create_provider()
        # Control plane client must be initialized with internal URL and token
        # If not provided, create one (will use CONTROL_PLANE_INTERNAL_URL from env)
        self.control_plane = control_plane_client or ControlPlaneClient()
        self.orchestrator = SwarmOrchestratorEnhanced(db=db)
        self.rate_limiter = get_rate_limiter(
            calls_per_minute=int(os.getenv("VEXT_MAX_LLM_CALLS_PER_MINUTE", "60"))
        )
        self.running = False
        
        # Initialize task planners
        self.planners = {
            SwarmTaskType.DISCOVER_TARGETS: DiscoverTargetsPlanner(self.llm_provider, self.control_plane),
            SwarmTaskType.ENUMERATE_HTTP: EnumerateHttpPlanner(self.llm_provider, self.control_plane),
            SwarmTaskType.CRAWL_ENDPOINTS: CrawlEndpointsPlanner(self.llm_provider, self.control_plane),
            SwarmTaskType.FUZZ_PARAMS: FuzzParamsPlanner(self.llm_provider, self.control_plane),
            SwarmTaskType.ANALYZE_EVIDENCE: AnalyzeEvidencePlanner(self.llm_provider, self.control_plane),
        }

    def register_agent(self) -> SwarmAgent:
        """Register this agent in the swarm."""
        agent = self.db.query(SwarmAgent).filter(
            SwarmAgent.agent_id == self.agent_id,
            SwarmAgent.run_id == self.run_id
        ).first()

        if not agent:
            agent = SwarmAgent(
                run_id=self.run_id,
                agent_id=self.agent_id,
                name=f"agent-{self.agent_id[:8]}",
                status=SwarmAgentStatus.IDLE,
                stats_json={
                    "tasks_by_type": {},
                    "llm_latency_ms": [],
                    "errors": []
                },
                agent_metadata={
                    "hostname": os.getenv("HOSTNAME", "unknown"),
                    "started_at": datetime.utcnow().isoformat(),
                    "python_version": os.sys.version if hasattr(os, 'sys') else "unknown"
                }
            )
            self.db.add(agent)
            self.db.commit()
            self.db.refresh(agent)

            audit_log(
                db=self.db,
                run_id=self.run_id,
                event_type="SWARM_AGENT_REGISTERED",
                actor=self.agent_id,
                details={"agent_id": self.agent_id, "name": agent.name}
            )

        return agent

    def claim_task(self) -> Optional[SwarmTask]:
        """
        Atomically claim a task using the orchestrator's atomic claim method.
        """
        try:
            # Update heartbeat
            agent = self.db.query(SwarmAgent).filter(
                SwarmAgent.agent_id == self.agent_id,
                SwarmAgent.run_id == self.run_id
            ).first()

            if not agent:
                logger.error(f"Agent {self.agent_id} not registered")
                return None

            agent.last_heartbeat_at = datetime.utcnow()

            # Check kill switch
            run = self.db.query(Run).filter(Run.id == self.run_id).first()
            if not run:
                logger.error(f"Run {self.run_id} not found")
                return None

            if run.kill_switch_activated_at or run.status == RunStatus.ABORTED:
                logger.info(f"Kill switch active for run {self.run_id}, stopping agent")
                agent.status = SwarmAgentStatus.STOPPED
                self.db.commit()
                return None

            # Atomically claim a task
            task = self.orchestrator.claim_task_atomic(self.run_id, self.agent_id)
            
            if task:
                agent.status = SwarmAgentStatus.WORKING
                agent.current_task_id = task.id
                self.db.commit()

            return task
        except Exception as e:
            logger.error(f"Error in claim_task: {e}", exc_info=True)
            # CRITICAL: Rollback failed transaction
            try:
                self.db.rollback()
            except Exception:
                pass  # Already rolled back or no transaction
            return None

    def process_task(self, task: SwarmTask) -> Dict[str, Any]:
        """
        Process a task: use task-specific planner, produce ActionSpecs, mark complete.
        """
        start_time = time.time()
        
        try:
            logger.info(f"Processing task {task.id} (type={task.task_type.value}, target={task.target_key})")

            # Get task-specific planner
            planner = self.planners.get(task.task_type)
            if not planner:
                raise ValueError(f"No planner for task type {task.task_type.value}")

            # Get run context (with fallback if API fails)
            run_context = None
            try:
                run_context = self.control_plane.get_run_context(self.run_id)
            except Exception as e:
                logger.warning(f"Failed to get run context from Control Plane: {e}, using minimal context")
                # Create minimal context from DB
                try:
                    run = self.db.query(Run).filter(Run.id == self.run_id).first()
                    if run:
                        from apps.api.models.scope import Scope
                        scope = self.db.query(Scope).filter(Scope.id == run.scope_id).first()
                        run_context = {
                            "run": {
                                "id": str(run.id),
                                "status": run.status.value,
                                "scope_id": str(run.scope_id)
                            },
                            "scope": {
                                "scope_json": scope.scope_json if scope else {}
                            } if scope else None,
                            "executions": [],
                            "findings": [],
                            "evidence": [],
                            "evidence_summary": {}
                        }
                except Exception as db_error:
                    logger.error(f"Error creating minimal run context from DB: {db_error}", exc_info=True)
                    self.db.rollback()
                    # Create a minimal context without DB queries
                    run_context = {
                        "run": {"id": str(self.run_id), "status": "RUNNING", "scope_id": ""},
                        "scope": {"scope_json": {}},
                        "executions": [],
                        "findings": [],
                        "evidence": [],
                        "evidence_summary": {}
                    }
            
            if not run_context:
                raise ValueError(f"Could not get run context for run {self.run_id}")
            
            # Acquire rate limiter token before calling LLM
            if not self.rate_limiter.acquire(wait=True, timeout=30.0):
                raise TimeoutError("Rate limiter timeout - too many concurrent LLM calls")

            # Call planner to get proposals
            llm_start = time.time()
            try:
                proposals = planner.plan(
                    task=task,
                    run_context=run_context,
                    max_proposals=3
                )
            except Exception as e:
                logger.error(f"Planner failed for task {task.id}: {e}", exc_info=True)
                # Fallback: create at least one proposal using direct tool call
                proposals = []
                if task.task_type == SwarmTaskType.DISCOVER_TARGETS:
                    proposals.append({
                        "tool_name": "amass",
                        "target": task.target_key.replace("domain:", "").replace("url:", "").replace("target:", ""),
                        "args": {"domain": task.target_key.replace("domain:", "").replace("url:", "").replace("target:", "")},
                        "justification": f"Enumerate subdomains for {task.target_key}",
                        "risk_tier": "A",
                        "expected_artifacts": ["amass_results.json"],
                        "correlation_id": f"discover-{task.id}"
                    })
                elif task.task_type == SwarmTaskType.ENUMERATE_HTTP:
                    target = task.target_key.replace("domain:", "").replace("url:", "").replace("target:", "")
                    if not target.startswith("http"):
                        target = f"https://{target}"
                    proposals.append({
                        "tool_name": "httpx",
                        "target": target,
                        "args": {"url": target, "timeout": 10},
                        "justification": f"Probe HTTP endpoint {target}",
                        "risk_tier": "A",
                        "expected_artifacts": ["httpx_output.json"],
                        "correlation_id": f"httpx-{task.id}"
                    })
                elif task.task_type == SwarmTaskType.CRAWL_ENDPOINTS:
                    target = task.target_key.replace("domain:", "").replace("url:", "").replace("target:", "")
                    if not target.startswith("http"):
                        target = f"https://{target}"
                    proposals.append({
                        "tool_name": "gospider",
                        "target": target,
                        "args": {"target": target, "depth": 2},
                        "justification": f"Crawl endpoints from {target} (gospider)",
                        "risk_tier": "A",
                        "expected_artifacts": ["gospider_output.txt"],
                        "correlation_id": f"gospider-{task.id}"
                    })
                logger.info(f"Created {len(proposals)} fallback proposal(s) for task {task.id}")
            
            llm_latency_ms = int((time.time() - llm_start) * 1000)

            # Ensure we have at least one proposal (fallback if planner returned empty)
            if not proposals:
                logger.warning(f"No proposals generated for task {task.id}, creating fallback proposal")
                # Extract clean target from task.target_key
                target = task.target_key
                if target.startswith("domain:"):
                    target = target.replace("domain:", "")
                elif target.startswith("url:"):
                    target = target.replace("url:", "")
                elif target.startswith("target:"):
                    target = target.replace("target:", "")
                
                # Create at least one fallback proposal to ensure progress
                if task.task_type == SwarmTaskType.DISCOVER_TARGETS:
                    proposals = [{
                        "tool_name": "amass",
                        "target": target,
                        "args": {"domain": target},
                        "justification": f"Enumerate subdomains for {target} using amass",
                        "risk_tier": "A",
                        "expected_artifacts": ["amass_results.json"],
                        "correlation_id": f"discover-{task.id}"
                    }]
                elif task.task_type == SwarmTaskType.ENUMERATE_HTTP:
                    http_target = target if target.startswith("http") else f"https://{target}"
                    proposals = [{
                        "tool_name": "httpx",
                        "target": http_target,
                        "args": {"url": http_target, "timeout": 10},
                        "justification": f"Probe HTTP endpoint {http_target}",
                        "risk_tier": "A",
                        "expected_artifacts": ["httpx_output.json"],
                        "correlation_id": f"httpx-{task.id}"
                    }]
                elif task.task_type == SwarmTaskType.CRAWL_ENDPOINTS:
                    crawl_target = target if target.startswith("http") else f"https://{target}"
                    proposals = [{
                        "tool_name": "gospider",
                        "target": crawl_target,
                        "args": {"target": crawl_target, "depth": 2},
                        "justification": f"Crawl endpoints from {crawl_target} (gospider)",
                        "risk_tier": "A",
                        "expected_artifacts": ["gospider_output.txt"],
                        "correlation_id": f"gospider-{task.id}"
                    }]
                else:
                    # Generic fallback
                    proposals = [{
                        "tool_name": "httpx",
                        "target": target if target.startswith("http") else f"https://{target}",
                        "args": {"url": target if target.startswith("http") else f"https://{target}", "timeout": 10},
                        "justification": f"Initial recon for {target}",
                        "risk_tier": "A",
                        "expected_artifacts": ["httpx_output.json"],
                        "correlation_id": f"fallback-{task.id}"
                    }]
                logger.info(f"Created {len(proposals)} fallback proposal(s) for task {task.id}")

            # Create ActionSpecs (PENDING_REVIEW)
            # Also check for exploit indicators and generate validation packs
            created_action_specs = []
            referenced_evidence_ids = []
            
            # Check for exploit indicators in evidence (optional - NeuroSploit may not be available)
            neurosploit = None
            try:
                from apps.integrations.neurosploit_adapter import get_neurosploit_adapter
                neurosploit = get_neurosploit_adapter()
            except ImportError:
                logger.debug("NeuroSploit adapter not available - skipping exploit detection")
            except Exception as e:
                logger.warning(f"NeuroSploit adapter failed: {e}")
            
            evidence_summary = run_context.get("evidence_summary", {})
            exploit_indicators = [
                "vulnerability", "exploit", "rce", "sql injection", "xss",
                "command injection", "path traversal", "ssrf", "lfi", "rfi"
            ]
            
            evidence_text = str(evidence_summary).lower()
            has_exploit_indicators = any(indicator in evidence_text for indicator in exploit_indicators)
            
            # Generate validation pack if exploit detected (only if NeuroSploit is available)
            if has_exploit_indicators and neurosploit:
                try:
                    validation_pack = neurosploit.generate_validation_pack(
                        module_name="exploit_detected",
                        target=task.target_key,
                        evidence={"evidence_ids": referenced_evidence_ids},
                        finding_description=f"Potential exploit opportunity detected for {task.target_key}"
                    )
                    
                    if validation_pack:
                        # Create validation pack via Control Plane
                        from apps.api.models.validation_pack import ValidationRiskLevel
                        
                        # Convert to ValidationPackCreate schema format
                        command_templates = []
                        for i, cmd in enumerate(validation_pack.get("reproduction_commands", [])):
                            command_templates.append({
                                "label": f"Step {i+1}",
                                "command": cmd,
                                "params_schema": {},
                                "safety_notes": "Manual validation required - do not execute automatically"
                            })
                        
                        pack_payload = {
                            "title": validation_pack.get("title", f"Validation: {task.target_key}"),
                            "risk_level": ValidationRiskLevel.HIGH.value,  # Exploits are always high risk
                            "instructions_md": validation_pack.get("description", ""),
                            "command_templates": command_templates,
                            "stop_conditions": [],
                            "required_evidence": [validation_pack.get("expected_results", "")],
                            "created_by": self.agent_id
                        }
                        
                        # Create validation pack via Control Plane
                        try:
                            created_pack = self.control_plane.create_validation_pack(
                                run_id=self.run_id,
                                payload=pack_payload
                            )
                            logger.info(f"Created validation pack {created_pack.get('id')} for exploit on {task.target_key}")
                        except Exception as e:
                            logger.error(f"Failed to create validation pack: {e}", exc_info=True)
                        
                except Exception as e:
                    logger.error(f"Failed to generate validation pack: {e}", exc_info=True)

            for proposal in proposals:
                try:
                    # Validate tool args (skip if method doesn't exist or fails)
                    if hasattr(planner, '_validate_tool_args'):
                        try:
                            if not planner._validate_tool_args(proposal.get("tool_name"), proposal.get("args", {})):
                                logger.warning(f"Skipping invalid proposal: {proposal.get('tool_name')}")
                                continue
                        except Exception as e:
                            logger.warning(f"Tool validation failed, proceeding anyway: {e}")

                    # Extract clean target from proposal (handle domain:/url: prefixes)
                    target = proposal.get("target", "")
                    if target.startswith("domain:"):
                        target = target.replace("domain:", "")
                    elif target.startswith("url:"):
                        target = target.replace("url:", "")
                    elif target.startswith("target:"):
                        target = target.replace("target:", "")

                    # Create ActionSpec via Control Plane API
                    # Map proposal format to ActionSpecCreate schema
                    tool_name = proposal.get("tool_name") or proposal.get("tool")
                    action_spec_data = {
                        "tool": tool_name,
                        "target": target,
                        "arguments": proposal.get("args") or proposal.get("arguments", {}),
                        "justification": proposal.get("justification", ""),
                        "expected_evidence_type": "text"  # Default evidence type
                    }

                    try:
                        action_spec = self.control_plane.create_action_spec(
                            run_id=self.run_id,
                            payload={
                                "proposed_by": self.agent_id,
                                "action_json": action_spec_data
                            }
                        )
                        logger.info(f"✅ Created ActionSpec {action_spec.get('id')} via Control Plane API")
                    except Exception as e:
                        logger.error(f"Failed to create ActionSpec via Control Plane API: {e}", exc_info=True)
                        # Fallback: create ActionSpec directly in DB
                        from apps.api.models.action_spec import ActionSpec, ActionStatus
                        from apps.api.models.run import Run
                        run = self.db.query(Run).filter(Run.id == self.run_id).first()
                        if not run or run.status != RunStatus.RUNNING:
                            logger.error(f"Run {self.run_id} not RUNNING, cannot create ActionSpec")
                            continue
                        
                        action_spec = ActionSpec(
                            run_id=self.run_id,
                            proposed_by=self.agent_id,
                            action_json=action_spec_data,
                            status=ActionStatus.PENDING_REVIEW
                        )
                        self.db.add(action_spec)
                        self.db.commit()
                        self.db.refresh(action_spec)
                        action_spec = {"id": str(action_spec.id), "status": action_spec.status}
                        logger.info(f"✅ Created ActionSpec {action_spec['id']} directly in DB (fallback)")

                    created_action_specs.append(action_spec)

                    # Log LLM call
                    llm_call = LLMCall(
                        run_id=self.run_id,
                        agent_id=self.agent_id,
                        model_name=self.llm_provider.model if hasattr(self.llm_provider, 'model') else "ollama",
                        prompt_tokens=0,  # Approximate
                        completion_tokens=0,  # Approximate
                        total_tokens=0,
                        cost_usd=0.0,
                        response_metadata={
                            "proposal": proposal,
                            "task_type": task.task_type.value,
                            "latency_ms": llm_latency_ms
                        }
                    )
                    self.db.add(llm_call)

                    # Update agent metrics
                    agent = self.db.query(SwarmAgent).filter(
                        SwarmAgent.agent_id == self.agent_id
                    ).first()
                    if agent:
                        agent.proposals_created += 1
                        agent.llm_calls_made += 1
                        
                        # Update stats_json
                        stats = agent.stats_json or {}
                        tasks_by_type = stats.get("tasks_by_type", {})
                        task_type_str = task.task_type.value
                        tasks_by_type[task_type_str] = tasks_by_type.get(task_type_str, 0) + 1
                        
                        llm_latency_list = stats.get("llm_latency_ms", [])
                        llm_latency_list.append(llm_latency_ms)
                        # Keep only last 100 latencies
                        if len(llm_latency_list) > 100:
                            llm_latency_list = llm_latency_list[-100:]
                        
                        stats["tasks_by_type"] = tasks_by_type
                        stats["llm_latency_ms"] = llm_latency_list
                        agent.stats_json = stats

                    logger.info(f"Created ActionSpec {action_spec.get('id')} for task {task.id}")

                except Exception as e:
                    logger.error(f"Failed to create ActionSpec for proposal: {e}", exc_info=True)

            # Get referenced evidence (from recent executions)
            recent_evidence = self.db.query(Evidence).filter(
                Evidence.run_id == self.run_id
            ).order_by(Evidence.created_at.desc()).limit(10).all()
            
            referenced_evidence_ids = [str(e.id) for e in recent_evidence[:3]]

            # Mark task complete
            task.status = SwarmTaskStatus.DONE
            task.summary = f"Created {len(created_action_specs)} ActionSpec proposals for {task.target_key}"
            task.referenced_evidence_ids = referenced_evidence_ids
            task.proposals_created = len(created_action_specs)
            task.finished_at = datetime.utcnow()
            task.output_json = {
                "proposals_created": len(created_action_specs),
                "action_spec_ids": [a.get("id") for a in created_action_specs],
                "evidence_referenced": referenced_evidence_ids,
                "processing_time_sec": time.time() - start_time
            }
            task.updated_at = datetime.utcnow()

            # Update agent
            agent = self.db.query(SwarmAgent).filter(
                SwarmAgent.agent_id == self.agent_id
            ).first()
            if agent:
                agent.status = SwarmAgentStatus.IDLE
                agent.current_task_id = None
                agent.tasks_completed += 1
                delta = 1.0 if len(created_action_specs) > 0 else 0.2
                agent.utility_score = float(agent.utility_score or 0.0) + delta
                breakdown = agent.utility_breakdown or {}
                breakdown["task_success"] = float(breakdown.get("task_success", 0.0)) + delta
                agent.utility_breakdown = breakdown

            self.db.commit()

            # Emit timeline event
            audit_log(
                db=self.db,
                run_id=self.run_id,
                event_type="SWARM_TASK_COMPLETED",
                actor=self.agent_id,
                details={
                    "task_id": str(task.id),
                    "task_type": task.task_type.value,
                    "proposals_created": len(created_action_specs),
                    "evidence_referenced": len(referenced_evidence_ids),
                    "processing_time_sec": time.time() - start_time
                }
            )

            return {
                "task_id": str(task.id),
                "proposals_created": len(created_action_specs),
                "action_spec_ids": [a.get("id") for a in created_action_specs],
                "evidence_referenced": referenced_evidence_ids,
                "summary": task.summary
            }

        except Exception as e:
            logger.error(f"Error processing task {task.id}: {e}", exc_info=True)
            
            # CRITICAL: Rollback the failed transaction first
            try:
                self.db.rollback()
            except Exception:
                pass  # Already rolled back or no transaction
            
            # Re-fetch task and agent in a fresh transaction
            try:
                task = self.db.query(SwarmTask).filter(SwarmTask.id == task.id).first()
                if not task:
                    logger.error(f"Task {task.id} not found after rollback")
                    return {"task_id": str(task.id), "error": "Task not found after rollback", "summary": "Failed"}
                
                # Mark task as failed (with retry logic)
                task.attempts += 1
                task.error_text = str(e)[:2000]
                task.updated_at = datetime.utcnow()

                # Retry up to 2 times
                if task.attempts < 3:
                    task.status = SwarmTaskStatus.QUEUED  # Re-queue for retry
                    task.assigned_agent_id = None
                    task.locked_by_agent_id = None
                    task.locked_at = None
                    task.started_at = None
                    logger.info(f"Task {task.id} will be retried (attempt {task.attempts}/3)")
                else:
                    task.status = SwarmTaskStatus.FAILED
                    task.finished_at = datetime.utcnow()
                    logger.error(f"Task {task.id} failed after {task.attempts} attempts")

                agent = self.db.query(SwarmAgent).filter(
                    SwarmAgent.agent_id == self.agent_id,
                    SwarmAgent.run_id == self.run_id
                ).first()
                if agent:
                    agent.status = SwarmAgentStatus.ERROR if task.attempts >= 3 else SwarmAgentStatus.IDLE
                    agent.current_task_id = None
                    agent.last_error = str(e)[:2000]
                    delta = -1.0 if task.attempts >= 3 else -0.3
                    agent.utility_score = float(agent.utility_score or 0.0) + delta
                    breakdown = agent.utility_breakdown or {}
                    breakdown["task_failure"] = float(breakdown.get("task_failure", 0.0)) + delta
                    agent.utility_breakdown = breakdown
                    
                    # Update stats_json with error
                    stats = agent.stats_json or {}
                    errors = stats.get("errors", [])
                    errors.append({
                        "task_id": str(task.id),
                        "error": str(e)[:500],
                        "timestamp": datetime.utcnow().isoformat()
                    })
                    # Keep only last 50 errors
                    if len(errors) > 50:
                        errors = errors[-50:]
                    stats["errors"] = errors
                    agent.stats_json = stats

                self.db.commit()
            except Exception as commit_error:
                logger.error(f"Error committing task failure: {commit_error}", exc_info=True)
                self.db.rollback()
                # Re-raise to trigger outer exception handler
                raise

            audit_log(
                db=self.db,
                run_id=self.run_id,
                event_type="SWARM_TASK_FAILED" if task.attempts >= 3 else "SWARM_TASK_RETRY",
                actor=self.agent_id,
                details={
                    "task_id": str(task.id),
                    "error": str(e)[:500],
                    "attempts": task.attempts
                }
            )

            if task.attempts >= 3:
                raise  # Re-raise if max attempts reached

    def run_loop(self, poll_interval: int = 3):
        """Main worker loop: claim tasks and process them."""
        self.running = True
        logger.info(f"Agent worker {self.agent_id} starting for run {self.run_id}")

        # Register agent
        agent = self.register_agent()
        logger.info(f"Agent {self.agent_id} registered for run {self.run_id}")

        last_heartbeat = time.time()
        heartbeat_interval = 30  # Update heartbeat every 30 seconds even when idle

        while self.running:
            try:
                # Check kill switch
                run = self.db.query(Run).filter(Run.id == self.run_id).first()
                if run and (run.kill_switch_activated_at or run.status == RunStatus.ABORTED):
                    logger.info(f"Kill switch active, stopping agent {self.agent_id}")
                    break

                # Update heartbeat periodically even when idle
                current_time = time.time()
                if current_time - last_heartbeat >= heartbeat_interval:
                    try:
                        agent = self.db.query(SwarmAgent).filter(
                            SwarmAgent.agent_id == self.agent_id,
                            SwarmAgent.run_id == self.run_id
                        ).first()
                        if agent:
                            agent.last_heartbeat_at = datetime.utcnow()
                            self.db.commit()
                            last_heartbeat = current_time
                    except Exception as e:
                        logger.error(f"Error updating heartbeat: {e}", exc_info=True)
                        self.db.rollback()  # CRITICAL: Rollback failed transaction
                        time.sleep(poll_interval)
                        continue

                # Claim a task (atomic)
                try:
                    task = self.claim_task()
                except Exception as e:
                    logger.error(f"Poll failed (exception) for agent {self.agent_id}: {e}", exc_info=True)
                    self.db.rollback()  # CRITICAL: Rollback failed transaction
                    time.sleep(poll_interval)
                    continue
                
                if task:
                    logger.info(f"✅ Agent {self.agent_id} claimed task {task.id} (type={task.task_type.value}, target={task.target_key})")
                    # Process the task
                    try:
                        result = self.process_task(task)
                        logger.info(f"✅ Task {task.id} completed: {result['summary']}")
                        last_heartbeat = time.time()  # Reset heartbeat timer after task
                    except Exception as e:
                        logger.error(f"Error processing task {task.id}: {e}", exc_info=True)
                        # process_task should handle its own rollback, but ensure we're in a clean state
                        try:
                            self.db.rollback()
                        except Exception:
                            pass  # Already rolled back or no transaction
                        time.sleep(poll_interval)
                else:
                    # No tasks available, log periodically (every 30 seconds)
                    if int(time.time()) % 30 < poll_interval:
                        logger.debug(f"Agent {self.agent_id} polling for tasks (run {self.run_id}) - no tasks available")
                    time.sleep(poll_interval)

            except KeyboardInterrupt:
                logger.info(f"Agent worker {self.agent_id} interrupted")
                break
            except Exception as e:
                logger.error(f"Error in agent worker loop: {e}", exc_info=True)
                # CRITICAL: Rollback any failed transaction before continuing
                try:
                    self.db.rollback()
                except Exception:
                    pass  # Already rolled back or no transaction
                time.sleep(poll_interval)

        # Mark agent as stopped
        agent = self.db.query(SwarmAgent).filter(
            SwarmAgent.agent_id == self.agent_id
        ).first()
        if agent:
            agent.status = SwarmAgentStatus.STOPPED
            self.db.commit()

        logger.info(f"Agent worker {self.agent_id} stopped")

    def stop(self):
        """Stop the worker."""
        self.running = False


def main():
    """Entry point for enhanced agent worker."""
    # Auto-discover active runs if "auto" is passed
    if len(sys.argv) >= 2 and sys.argv[1] == "auto":
        from apps.api.db.session import SessionLocal
        import threading
        
        logger.info("=" * 80)
        logger.info("Agent Runtime - Auto-Discovery Mode")
        logger.info("=" * 80)
        logger.info("Polling for active runs and creating agents...")
        
        swarm_size = int(os.getenv("VEXT_SWARM_SIZE", "10"))
        logger.info(f"Target swarm size per run: {swarm_size}")
        
        # Track active agent threads
        active_agent_threads = {}  # run_id -> [thread objects]
        
        cycle_count = 0
        while True:
            cycle_count += 1
            cycle_start = time.time()
            db = SessionLocal()
            try:
                logger.info(f"runtime_cycle_start cycle={cycle_count}")
                
                # Find active runs (both RUNNING and QUEUED - agents can work on QUEUED runs too)
                active_runs = db.query(Run).filter(
                    Run.status.in_([RunStatus.RUNNING, RunStatus.QUEUED])
                ).all()
                
                logger.info(f"active_runs_count={len(active_runs)} queued_runs={sum(1 for r in active_runs if r.status == RunStatus.QUEUED)} running_runs={sum(1 for r in active_runs if r.status == RunStatus.RUNNING)}")
                
                if not active_runs:
                    logger.debug("No active runs found, waiting...")
                    time.sleep(10)
                    continue
                
                # For each active run, ensure we have enough agents
                for run in active_runs:
                    run_id = str(run.id)
                    
                    # If run is QUEUED and we have agents ready, try to claim it
                    if run.status == RunStatus.QUEUED:
                        # Check if we have agents for this run
                        existing_agents = db.query(SwarmAgent).filter(
                            SwarmAgent.run_id == run_id,
                            SwarmAgent.status.in_([SwarmAgentStatus.IDLE, SwarmAgentStatus.WORKING])
                        ).count()
                        
                        current_threads = len(active_agent_threads.get(run_id, []))
                        total_agents = max(existing_agents, current_threads)
                        
                        # If we have agents but run is still QUEUED, try to claim it
                        if total_agents > 0:
                            try:
                                from apps.clients.control_plane_client import ControlPlaneClient
                                # Get agent service ID from entrypoint or env
                                agent_service_id = os.getenv("AGENT_SERVICE_ID", f"agents-service-{uuid.uuid4().hex[:8]}")
                                client = ControlPlaneClient()
                                claim_result = client.claim_run(run_id, agent_service_id)
                                logger.info(f"✅ Claimed QUEUED run {run_id}: {claim_result.get('status')}")
                                # Refresh run status from DB
                                db.refresh(run)
                            except Exception as e:
                                logger.warning(f"⚠️  Failed to claim run {run_id}: {e}")
                                # Continue - will retry next cycle
                    
                    # Check existing agents for this run
                    existing_agents = db.query(SwarmAgent).filter(
                        SwarmAgent.run_id == run_id,
                        SwarmAgent.status.in_([SwarmAgentStatus.IDLE, SwarmAgentStatus.WORKING])
                    ).count()
                    
                    # Clean up dead threads
                    if run_id in active_agent_threads:
                        active_agent_threads[run_id] = [
                            t for t in active_agent_threads[run_id] if t.is_alive()
                        ]
                    
                    current_threads = len(active_agent_threads.get(run_id, []))
                    agents_needed = swarm_size - max(existing_agents, current_threads)
                    
                    if agents_needed > 0:
                        logger.info(f"Run {run_id} (status={run.status.value}): {existing_agents} agents exist, {current_threads} threads, need {agents_needed} more")
                        
                        # Create new agents
                        for i in range(min(agents_needed, 5)):  # Create up to 5 at a time
                            agent_id = f"agent-{uuid.uuid4().hex[:8]}"
                            
                            logger.info(f"Creating agent {agent_id} for run {run_id} (status={run.status.value})")
                            
                            # Create worker
                            worker = AgentWorkerEnhanced(
                                agent_id=agent_id,
                                run_id=run_id,
                                db=db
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
                proposals_created = 0
                action_specs_submitted = 0
                
                # Count proposals/action specs created in this cycle (approximate from agent stats)
                for run in active_runs:
                    run_id = str(run.id)
                    agents = db.query(SwarmAgent).filter(SwarmAgent.run_id == run_id).all()
                    for agent in agents:
                        proposals_created += agent.proposals_created or 0
                
                logger.info(f"runtime_cycle_complete cycle={cycle_count} duration_sec={cycle_duration:.2f} proposals_created={proposals_created} submitted_action_spec_count={action_specs_submitted}")
                
                # Wait before next check
                time.sleep(5)
                
            except KeyboardInterrupt:
                logger.info("Agent worker interrupted")
                break
            except Exception as e:
                logger.error(f"runtime_cycle_error cycle={cycle_count} error={str(e)}", exc_info=True)
                time.sleep(10)
            finally:
                db.close()
        
        return

    if len(sys.argv) < 2:
        print("Usage: python -m apps.agents.swarm.agent_worker <run_id> [agent_id]")
        print("       python -m apps.agents.swarm.agent_worker auto  # Auto-discover active runs")
        sys.exit(1)

    run_id = sys.argv[1]
    agent_id = sys.argv[2] if len(sys.argv) > 2 else f"agent-{uuid.uuid4().hex[:8]}"

    # Setup database
    from apps.api.db.session import SessionLocal
    db = SessionLocal()

    # Create worker
    worker = AgentWorkerEnhanced(
        agent_id=agent_id,
        run_id=run_id,
        db=db
    )

    # Run loop
    try:
        worker.run_loop()
    finally:
        db.close()


if __name__ == "__main__":
    main()
