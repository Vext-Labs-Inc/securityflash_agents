"""
Enhanced Swarm Orchestrator - supports 70+ concurrent agents with atomic task claiming.
"""
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
import logging
import uuid
import hashlib
import json
import os

from sqlalchemy.orm import Session
from sqlalchemy import and_, or_, func as sql_func

# Import all models to ensure SQLAlchemy relationships can resolve
from apps.api.models.project import Project
from apps.api.models.scope import Scope
from apps.api.models.run import Run, RunStatus
from apps.api.models.action_spec import ActionSpec
from apps.api.models.evidence import Evidence
from apps.api.models.swarm_task import SwarmTask, SwarmTaskStatus, SwarmTaskType
from apps.api.models.swarm_lock import SwarmLock
from apps.api.models.swarm_budget import SwarmBudget
from apps.api.models.swarm_agent import SwarmAgent, SwarmAgentStatus
from apps.api.services.audit_service import audit_log
from apps.agents.swarm.scheduler import score_task, priority_from_score

# Import specialized agent roles
from apps.unified_agent.agent_roles import (
    AgentRoleType,
    AGENT_ROLE_REGISTRY,
    get_role_spec,
    get_role_by_number,
    get_roles_for_task_type,
    assign_roles_for_program,
)

logger = logging.getLogger(__name__)


class SwarmOrchestratorEnhanced:
    """
    Enhanced orchestrator for 70+ concurrent agents.
    
    Features:
    - Atomic task claiming (SELECT FOR UPDATE SKIP LOCKED)
    - Per-run isolation
    - Budget enforcement
    - LLM rate limiting
    - Kill switch support
    """

    def __init__(self, db: Session, orchestrator_id: str = "swarm-orchestrator"):
        self.db = db
        self.orchestrator_id = orchestrator_id
        self.max_workers = int(os.getenv("VEXT_SWARM_WORKERS", "70"))

    def _apply_scheduler(
        self,
        tools: List[str],
        task_type: SwarmTaskType,
        input_json: Dict[str, Any],
        fallback_priority: int,
    ) -> int:
        tool = tools[0] if tools else None
        score, debug = score_task(
            tool_name=tool,
            task_type=task_type.value if hasattr(task_type, "value") else str(task_type),
            category=input_json.get("category"),
            signals=input_json.get("signals"),
        )
        cost_estimate = (debug.get("estimated_minutes") or 0) + (debug.get("tool_cost_units") or 0)
        expected_yield = (debug.get("p_validated") or 0) * (debug.get("impact_weight") or 0)
        input_json["scheduler"] = {
            "score": score,
            "debug": debug,
            "cost_estimate": cost_estimate,
            "expected_yield": expected_yield,
        }
        input_json.setdefault("cost_estimate", cost_estimate)
        input_json.setdefault("expected_yield", expected_yield)
        scheduled_priority = priority_from_score(score)
        return min(fallback_priority, scheduled_priority)

    def start_swarm(self, run_id: str) -> Dict[str, Any]:
        """
        Start swarm for a run: bootstrap tasks and prepare for agent workers.
        """
        run = self.db.query(Run).filter(Run.id == run_id).first()
        if not run:
            raise ValueError(f"Run {run_id} not found")

        if run.status != RunStatus.RUNNING:
            raise ValueError(f"Run {run_id} must be RUNNING to start swarm (current: {run.status})")

        # Check if swarm already started
        existing_tasks = self.db.query(SwarmTask).filter(
            SwarmTask.run_id == run_id
        ).count()
        
        if existing_tasks > 0:
            logger.info(f"Swarm already has {existing_tasks} tasks for run {run_id}")
            return {"status": "already_started", "tasks_count": existing_tasks}

        # Bootstrap initial tasks
        tasks = self.bootstrap_tasks(run_id)

        # Create budget
        budget = self._get_or_create_budget(run_id)

        # Emit timeline event
        audit_log(
            db=self.db,
            run_id=run_id,
            event_type="SWARM_STARTED",
            actor=self.orchestrator_id,
            details={
                "run_id": run_id,
                "tasks_bootstrapped": len(tasks),
                "max_workers": self.max_workers,
                "max_concurrent_tasks": budget.max_concurrent_tasks
            }
        )

        logger.info(f"Swarm started for run {run_id}: {len(tasks)} tasks bootstrapped")
        return {
            "status": "started",
            "tasks_count": len(tasks),
            "max_workers": self.max_workers
        }

    def stop_swarm(self, run_id: str) -> Dict[str, Any]:
        """
        Stop swarm: cancel queued tasks, mark agents as stopped.
        """
        run = self.db.query(Run).filter(Run.id == run_id).first()
        if not run:
            raise ValueError(f"Run {run_id} not found")

        # Cancel queued tasks
        cancelled_count = self._cancel_queued_tasks(run_id)

        # Mark running tasks as cancelled
        running_tasks = self.db.query(SwarmTask).filter(
            SwarmTask.run_id == run_id,
            SwarmTask.status == SwarmTaskStatus.RUNNING
        ).all()
        
        for task in running_tasks:
            task.status = SwarmTaskStatus.CANCELLED
            task.finished_at = datetime.utcnow()
            task.updated_at = datetime.utcnow()
        
        # Mark all agents as stopped
        agents = self.db.query(SwarmAgent).filter(
            SwarmAgent.run_id == run_id,
            SwarmAgent.status.in_([SwarmAgentStatus.IDLE, SwarmAgentStatus.WORKING])
        ).all()
        
        for agent in agents:
            agent.status = SwarmAgentStatus.STOPPED
            agent.current_task_id = None

        self.db.commit()

        # Emit timeline event
        audit_log(
            db=self.db,
            run_id=run_id,
            event_type="SWARM_STOPPED",
            actor=self.orchestrator_id,
            details={
                "cancelled_tasks": cancelled_count + len(running_tasks),
                "stopped_agents": len(agents)
            }
        )

        logger.info(f"Swarm stopped for run {run_id}: {cancelled_count + len(running_tasks)} tasks cancelled, {len(agents)} agents stopped")
        return {
            "status": "stopped",
            "cancelled_tasks": cancelled_count + len(running_tasks),
            "stopped_agents": len(agents)
        }

    def bootstrap_tasks(self, run_id: str) -> List[SwarmTask]:
        """
        Bootstrap initial tasks when a run starts.
        Creates: DISCOVER_TARGETS, ENUMERATE_HTTP, CRAWL_ENDPOINTS
        """
        run = self.db.query(Run).filter(Run.id == run_id).first()
        if not run:
            raise ValueError(f"Run {run_id} not found")

        # Get scope - REQUIRED for task bootstrapping
        scope = self.db.query(Scope).filter(Scope.id == run.scope_id).first()
        if not scope:
            raise ValueError(f"Scope {run.scope_id} not found for run {run_id}")
        
        scope_json = scope.scope_json or {}
        
        # Validate scope has targets - CRITICAL: scope must be configured
        targets_raw = scope_json.get("targets", [])
        if not targets_raw or len(targets_raw) == 0:
            raise ValueError(
                f"Scope {run.scope_id} for run {run_id} has no targets configured. "
                f"Please configure scope with at least one target before starting the run."
            )

        # Extract targets from scope
        targets_raw = scope_json.get("targets", [])
        
        # Normalize targets: extract value from Target objects or use string directly
        targets = []
        for target in targets_raw:
            target_value = None
            if isinstance(target, dict):
                # Target object with type, value, criticality
                target_value = target.get("value") or target.get("target")
            elif isinstance(target, str):
                # Check if it's a string representation of a dict (from JSON serialization)
                if target.strip().startswith("{") and target.strip().endswith("}"):
                    try:
                        import json
                        target_dict = json.loads(target.replace("'", '"'))
                        target_value = target_dict.get("value") or target_dict.get("target")
                    except (json.JSONDecodeError, AttributeError):
                        # Not valid JSON, treat as plain string
                        target_value = target
                else:
                    # Already a string
                    target_value = target
            else:
                # Fallback: convert to string
                target_value = str(target)
            
            if target_value and target_value.strip():
                targets.append(target_value.strip())
        
        if not targets:
            # Try to get target_url from project as fallback
            project = self.db.query(Project).filter(Project.id == run.project_id).first()
            if project and project.target_url:
                targets = [project.target_url]
                logger.info(f"Using project target_url as fallback: {project.target_url}")
            else:
                # No targets found - this should have been caught above, but double-check
                raise ValueError(
                    f"No targets found in scope for run {run_id}. "
                    f"Scope must have at least one target configured."
                )

        # Create initial tasks
        tasks = []
        priority = 1  # Lower = higher priority
        
        # 1. DISCOVER_TARGETS - for each target domain/IP
        for target_str in targets:
            if not target_str or target_str.strip() == "":
                continue
                
            dedupe_key = self._make_dedupe_key("amass", target_str, {})
            if not self._task_exists(run_id, dedupe_key):
                # Normalize target_key to stable string format: "url:https://example.com" or "domain:example.com"
                # Put full target object in input_json
                if target_str.startswith("http://") or target_str.startswith("https://"):
                    target_key = f"url:{target_str}"
                elif "." in target_str and not target_str.startswith("/"):
                    target_key = f"domain:{target_str}"
                else:
                    target_key = f"target:{target_str}"
                
                input_json = {
                    "target": target_str,
                    "target_type": "domain" if "." in target_str else "url",
                    "tools": ["amass"],
                    "scope": scope_json
                }
                scheduled_priority = self._apply_scheduler(
                    input_json["tools"],
                    SwarmTaskType.DISCOVER_TARGETS,
                    input_json,
                    priority,
                )
                task = SwarmTask(
                    run_id=run_id,
                    task_type=SwarmTaskType.DISCOVER_TARGETS,
                    target_key=target_key,  # Stable string format
                    objective=f"Discover subdomains and attack surface for {target_str}",
                    status=SwarmTaskStatus.QUEUED,
                    priority=scheduled_priority,
                    dedupe_key=dedupe_key,
                    input_json=input_json
                )
                self.db.add(task)
                tasks.append(task)
                priority += 1

        # 2. ENUMERATE_HTTP - for discovered domains
        for target_str in targets:
            if not target_str or target_str.strip() == "":
                continue
                
            dedupe_key = self._make_dedupe_key("httpx", target_str, {"probe": True})
            if not self._task_exists(run_id, dedupe_key):
                # Normalize target_key to stable string format
                if target_str.startswith("http://") or target_str.startswith("https://"):
                    target_key = f"url:{target_str}"
                elif "." in target_str and not target_str.startswith("/"):
                    target_key = f"domain:{target_str}"
                else:
                    target_key = f"target:{target_str}"
                
                input_json = {
                    "target": target_str,
                    "target_type": "domain" if "." in target_str else "url",
                    "tools": ["httpx"],
                    "scope": scope_json
                }
                scheduled_priority = self._apply_scheduler(
                    input_json["tools"],
                    SwarmTaskType.ENUMERATE_HTTP,
                    input_json,
                    priority,
                )
                task = SwarmTask(
                    run_id=run_id,
                    task_type=SwarmTaskType.ENUMERATE_HTTP,
                    target_key=target_key,  # Stable string format
                    objective=f"Enumerate HTTP endpoints and services for {target_str}",
                    status=SwarmTaskStatus.QUEUED,
                    priority=scheduled_priority,
                    dedupe_key=dedupe_key,
                    input_json=input_json
                )
                self.db.add(task)
                tasks.append(task)
                priority += 1

        # 3. CRAWL_ENDPOINTS - for discovered HTTP services
        for target_str in targets:
            if not target_str or target_str.strip() == "":
                continue
                
            dedupe_key = self._make_dedupe_key("gospider", target_str, {"crawl": True})
            if not self._task_exists(run_id, dedupe_key):
                # Normalize target_key to stable string format: "url:https://example.com" or "domain:example.com"
                if target_str.startswith("http://") or target_str.startswith("https://"):
                    target_key = f"url:{target_str}"
                elif "." in target_str and not target_str.startswith("/"):
                    target_key = f"domain:{target_str}"
                else:
                    target_key = f"target:{target_str}"
                
                input_json = {
                    "target": target_str,
                    "target_type": "domain" if "." in target_str else "url",
                    "tools": ["gospider", "hakrawler"],
                    "scope": scope_json
                }
                scheduled_priority = self._apply_scheduler(
                    input_json["tools"],
                    SwarmTaskType.CRAWL_ENDPOINTS,
                    input_json,
                    priority,
                )
                task = SwarmTask(
                    run_id=run_id,
                    task_type=SwarmTaskType.CRAWL_ENDPOINTS,
                    target_key=target_key,  # Stable string format
                    objective=f"Crawl and discover endpoints for {target_str}",
                    status=SwarmTaskStatus.QUEUED,
                    priority=scheduled_priority,
                    dedupe_key=dedupe_key,
                    input_json=input_json
                )
                self.db.add(task)
                tasks.append(task)
                priority += 1

        self.db.commit()

        # Emit timeline events
        for task in tasks:
            audit_log(
                db=self.db,
                run_id=run_id,
                event_type="SWARM_TASK_QUEUED",
                actor=self.orchestrator_id,
                details={
                    "task_id": str(task.id),
                    "task_type": task.task_type.value,
                    "target_key": task.target_key,
                    "priority": task.priority
                }
            )

        logger.info(f"Bootstrapped {len(tasks)} tasks for run {run_id}")
        return tasks

    def claim_task_atomic(self, run_id: str, agent_id: str) -> Optional[SwarmTask]:
        """
        Atomically claim a task using SELECT FOR UPDATE SKIP LOCKED.
        This prevents duplicate task claims across 70+ concurrent agents.
        """
        # Use PostgreSQL's SKIP LOCKED to atomically claim a task
        # This ensures only one agent gets each task, even with 70+ concurrent workers
        
        # Log available tasks for debugging
        try:
            queued_count = self.db.query(SwarmTask).filter(
                SwarmTask.run_id == run_id,
                SwarmTask.status == SwarmTaskStatus.QUEUED
            ).count()
            
            if queued_count == 0:
                logger.debug(f"Polled successfully, 0 tasks available for run {run_id} (agent {agent_id})")
                return None
            
            logger.info(f"Polled successfully, found {queued_count} queued tasks for run {run_id}, attempting to claim...")
        except Exception as e:
            logger.error(f"Poll failed (exception) for run {run_id} (agent {agent_id}): {e}", exc_info=True)
            self.db.rollback()
            return None
        
        agent = self.db.query(SwarmAgent).filter(
            SwarmAgent.run_id == run_id,
            SwarmAgent.agent_id == agent_id,
        ).first()
        agent_caps = set()
        if agent and isinstance(agent.agent_metadata, dict):
            caps = agent.agent_metadata.get("capabilities") or agent.agent_metadata.get("tools") or []
            if isinstance(caps, list):
                agent_caps = set(str(c) for c in caps)

        task_candidates = (
            self.db.query(SwarmTask)
            .filter(
                and_(
                    SwarmTask.run_id == run_id,
                    SwarmTask.status == SwarmTaskStatus.QUEUED
                )
            )
            .order_by(
                SwarmTask.priority.asc(),
                (SwarmTask.expected_yield / (SwarmTask.cost_estimate + 1)).desc().nullslast(),
                SwarmTask.created_at.asc()
            )
            .with_for_update(skip_locked=True)
            .limit(10)
            .all()
        )

        def _task_cost(task: SwarmTask) -> float:
            if task.cost_estimate is not None:
                return float(task.cost_estimate)
            if isinstance(task.input_json, dict):
                return float(task.input_json.get("cost_estimate") or 0)
            return 0.0

        def _task_caps(task: SwarmTask) -> set:
            required = task.required_capabilities
            if required is None and isinstance(task.input_json, dict):
                required = task.input_json.get("required_capabilities") or task.input_json.get("tools")
            if isinstance(required, list):
                return set(str(c) for c in required)
            return set()

        task = None
        for candidate in task_candidates:
            required_caps = _task_caps(candidate)
            if required_caps and agent_caps and not required_caps.issubset(agent_caps):
                continue
            if agent and agent.utility_score < -1.0 and _task_cost(candidate) > 3.0:
                continue
            task = candidate
            break

        if not task:
            logger.debug(f"No task available after lock (may be claimed by another agent)")
            return None

        # Check kill switch
        run = self.db.query(Run).filter(Run.id == run_id).first()
        if run and (run.kill_switch_activated_at or run.status == RunStatus.ABORTED):
            logger.debug(f"Run {run_id} has kill switch active or is ABORTED")
            return None

        # Check budgets
        budget = self._get_or_create_budget(run_id)
        if not self._check_budgets_for_task(run_id, budget):
            logger.debug(f"Budget check failed for run {run_id} (agent {agent_id})")
            return None

        # Acquire dedupe lock
        lock_key = f"{run_id}:{task.dedupe_key}"
        if not self._acquire_lock(run_id, lock_key, agent_id):
            logger.debug(f"Task {task.id} dedupe lock already held")
            return None

        # Claim the task
        now = datetime.utcnow()
        task.status = SwarmTaskStatus.RUNNING
        task.assigned_agent_id = agent_id
        task.locked_by_agent_id = agent_id
        task.locked_at = now
        task.started_at = now
        task.attempts += 1
        task.updated_at = now

        self.db.commit()
        self.db.refresh(task)

        # Emit timeline event
        audit_log(
            db=self.db,
            run_id=run_id,
            event_type="SWARM_TASK_ASSIGNED",
            actor=agent_id,
            details={
                "task_id": str(task.id),
                "task_type": task.task_type.value,
                "target_key": task.target_key,
                "priority": task.priority
            }
        )

        logger.info(f"Task {task.id} atomically claimed by agent {agent_id}")
        return task

    def _check_budgets_for_task(self, run_id: str, budget) -> bool:
        """Check if budgets allow claiming a new task."""
        try:
            # Check max concurrent tasks
            running_count = self.db.query(SwarmTask).filter(
                SwarmTask.run_id == run_id,
                SwarmTask.status == SwarmTaskStatus.RUNNING
            ).count()
            
            # Use max_concurrent_tasks if available, fallback to max_tasks_running for backward compatibility
            max_concurrent = getattr(budget, 'max_concurrent_tasks', None) or getattr(budget, 'max_tasks_running', 70)
            
            if running_count >= max_concurrent:
                logger.debug(f"Budget limit: {running_count}/{max_concurrent} tasks running")
                return False

            # Check max action specs total
            from apps.api.models.action_spec import ActionSpec
            action_specs_count = self.db.query(ActionSpec).filter(
                ActionSpec.run_id == run_id
            ).count()
            
            # Use max_action_specs_total if available, fallback to reasonable default
            max_action_specs = getattr(budget, 'max_action_specs_total', None) or 250
            
            if action_specs_count >= max_action_specs:
                logger.debug(f"Budget limit: {action_specs_count}/{max_action_specs} action specs")
                return False

            # Check max runtime
            run = self.db.query(Run).filter(Run.id == run_id).first()
            if run and run.started_at:
                runtime_minutes = (datetime.utcnow() - run.started_at).total_seconds() / 60
                max_runtime = getattr(budget, 'max_runtime_minutes', None) or 90
                if runtime_minutes >= max_runtime:
                    logger.debug(f"Budget limit: {runtime_minutes:.1f}/{max_runtime} minutes runtime")
                    return False

            # Log budget status for debugging
            logger.debug(f"Budget check passed: running={running_count}/{max_concurrent}, action_specs={action_specs_count}/{max_action_specs}")
            return True
        except Exception as e:
            logger.error(f"Error checking budgets: {e}", exc_info=True)
            # On error, allow task claiming (fail open) but log the error
            return True

    def _make_dedupe_key(self, tool: str, target: str, args: Dict[str, Any]) -> str:
        """Create dedupe key from (tool, target, args_hash)."""
        technique_id = args.get("technique_id") if isinstance(args, dict) else None
        if technique_id:
            endpoint = args.get("endpoint") or target
            auth_state = args.get("auth_state", "unknown")
            base = {
                "technique_id": technique_id,
                "endpoint": endpoint,
                "auth_state": auth_state,
            }
            args_str = json.dumps(base, sort_keys=True)
            args_hash = hashlib.sha256(args_str.encode()).hexdigest()[:16]
            return f"technique:{technique_id}:{args_hash}"
        args_str = json.dumps(args, sort_keys=True)
        args_hash = hashlib.sha256(args_str.encode()).hexdigest()[:16]
        return f"{tool}:{target}:{args_hash}"

    def _task_exists(self, run_id: str, dedupe_key: str) -> bool:
        """Check if a task with this dedupe_key already exists for this run."""
        existing = self.db.query(SwarmTask).filter(
            SwarmTask.run_id == run_id,
            SwarmTask.dedupe_key == dedupe_key
        ).first()
        return existing is not None

    def _acquire_lock(self, run_id: str, lock_key: str, agent_id: str, ttl_seconds: int = 600) -> bool:
        """Acquire dedupe lock (run-scoped)."""
        
        existing = self.db.query(SwarmLock).filter(
            SwarmLock.run_id == run_id,
            SwarmLock.lock_key == lock_key
        ).first()
        
        now = datetime.utcnow()
        
        if existing:
            if existing.expires_at > now:
                return False  # Lock still held
            # Expired lock, delete it
            self.db.delete(existing)
            self.db.commit()

        lock = SwarmLock(
            id=uuid.uuid4(),
            run_id=run_id,
            lock_key=lock_key,
            acquired_by_agent_id=agent_id,
            acquired_at=now,
            expires_at=now + timedelta(seconds=ttl_seconds)
        )
        self.db.add(lock)
        self.db.commit()
        return True

    def _cancel_queued_tasks(self, run_id: str) -> int:
        """Cancel all queued tasks (kill switch)."""
        queued = self.db.query(SwarmTask).filter(
            SwarmTask.run_id == run_id,
            SwarmTask.status == SwarmTaskStatus.QUEUED
        ).all()
        
        for task in queued:
            task.status = SwarmTaskStatus.CANCELLED
            task.finished_at = datetime.utcnow()
            task.updated_at = datetime.utcnow()

        self.db.commit()

        if queued:
            audit_log(
                db=self.db,
                run_id=run_id,
                event_type="SWARM_TASKS_CANCELLED_KILL_SWITCH",
                actor=self.orchestrator_id,
                details={"count": len(queued)}
            )

        return len(queued)

    def _get_or_create_budget(self, run_id: str) -> SwarmBudget:
        """Get or create budget for run."""
        budget = self.db.query(SwarmBudget).filter(SwarmBudget.run_id == run_id).first()
        if not budget:
            budget = SwarmBudget(run_id=run_id)
            self.db.add(budget)
            self.db.commit()
            self.db.refresh(budget)
        return budget

    # ===== Specialized Role Assignment =====

    def assign_agent_role(
        self,
        run_id: str,
        agent_id: str,
        preferred_role: Optional[AgentRoleType] = None
    ) -> Optional[AgentRoleType]:
        """
        Assign a specialized role to an agent.

        Uses round-robin assignment to ensure all 15 roles are covered
        before duplicating any role.

        Args:
            run_id: The run this agent is joining
            agent_id: The agent's unique ID
            preferred_role: Optional preferred role (honored if not yet filled)

        Returns:
            The assigned role type, or None if assignment fails
        """
        # Get current role coverage for this run
        coverage = self.get_swarm_coverage(run_id)
        assigned_roles = coverage.get("assigned_roles", {})
        missing_roles = coverage.get("missing_roles", [])

        assigned_role = None

        # If preferred role is available, use it
        if preferred_role and preferred_role.value in missing_roles:
            assigned_role = preferred_role
        elif missing_roles:
            # Assign first missing role (maintains order: AUTH_LOGIN first, COORDINATOR last)
            assigned_role = AgentRoleType(missing_roles[0])
        else:
            # All roles filled, duplicate a high-value role
            priority_roles = [
                AgentRoleType.API_HUNTER,
                AgentRoleType.INJECTION,
                AgentRoleType.XSS_SPECIALIST,
                AgentRoleType.IDOR_HUNTER,
                AgentRoleType.API_FUZZER,
                AgentRoleType.AUTH_LOGIN,
            ]
            # Pick the priority role with fewest agents
            role_counts = {r: assigned_roles.get(r.value, 0) for r in priority_roles}
            assigned_role = min(role_counts, key=role_counts.get)

        if not assigned_role:
            logger.error(f"Could not assign role to agent {agent_id}")
            return None

        # Get or create the agent record
        agent = self.db.query(SwarmAgent).filter(
            SwarmAgent.id == agent_id,
            SwarmAgent.run_id == run_id
        ).first()

        if not agent:
            # Create new agent record
            agent = SwarmAgent(
                id=agent_id,
                run_id=run_id,
                status=SwarmAgentStatus.IDLE
            )
            self.db.add(agent)

        # Assign role
        role_spec = get_role_spec(assigned_role)
        agent.role = assigned_role.value
        agent.role_config = {
            "name": role_spec.name,
            "agent_number": role_spec.agent_number,
            "priority_tools": role_spec.priority_tools,
            "vulnerability_focus": role_spec.vulnerability_focus,
            "produces_discoveries": role_spec.produces_discoveries,
            "consumes_discoveries": role_spec.consumes_discoveries,
        }
        agent.attacker_number = role_spec.agent_number

        self.db.commit()

        # Emit audit log
        audit_log(
            db=self.db,
            run_id=run_id,
            event_type="AGENT_ROLE_ASSIGNED",
            actor=self.orchestrator_id,
            details={
                "agent_id": agent_id,
                "role": assigned_role.value,
                "role_name": role_spec.name,
                "agent_number": role_spec.agent_number
            }
        )

        logger.info(f"Assigned role {assigned_role.value} (#{role_spec.agent_number}) to agent {agent_id}")
        return assigned_role

    def get_swarm_coverage(self, run_id: str) -> Dict[str, Any]:
        """
        Get role coverage for a run's swarm.

        Returns which roles are filled, which are missing, and agent counts.
        """
        # Get all agents for this run
        agents = self.db.query(SwarmAgent).filter(
            SwarmAgent.run_id == run_id,
            SwarmAgent.status.in_([SwarmAgentStatus.IDLE, SwarmAgentStatus.WORKING])
        ).all()

        # Count agents per role
        role_counts: Dict[str, int] = {}
        for agent in agents:
            if agent.role:
                role_counts[agent.role] = role_counts.get(agent.role, 0) + 1

        # Determine which roles are filled and missing
        all_roles = [r.value for r in AgentRoleType]
        filled_roles = [r for r in all_roles if role_counts.get(r, 0) > 0]
        missing_roles = [r for r in all_roles if role_counts.get(r, 0) == 0]

        # Calculate coverage percentage
        coverage_pct = (len(filled_roles) / len(all_roles)) * 100 if all_roles else 0

        return {
            "run_id": run_id,
            "total_agents": len(agents),
            "assigned_roles": role_counts,
            "filled_roles": filled_roles,
            "missing_roles": missing_roles,
            "coverage_percentage": round(coverage_pct, 1),
            "all_roles_covered": len(missing_roles) == 0,
            "total_roles": len(all_roles)
        }

    def bootstrap_specialized_tasks(self, run_id: str) -> List[SwarmTask]:
        """
        Bootstrap role-specific initial tasks for all agents.

        Creates tasks that each specialized role should start with,
        leveraging their specific expertise.
        """
        run = self.db.query(Run).filter(Run.id == run_id).first()
        if not run:
            raise ValueError(f"Run {run_id} not found")

        # Get scope
        scope = self.db.query(Scope).filter(Scope.id == run.scope_id).first()
        if not scope:
            return []

        scope_json = scope.scope_json or {}
        targets = self._extract_targets_from_scope(scope_json, run)

        if not targets:
            return []

        tasks = []
        priority = 100  # Start after bootstrap tasks

        # Create role-specific initial tasks
        role_initial_tasks = {
            AgentRoleType.RECON: [
                (SwarmTaskType.DISCOVER_TARGETS, "Deep subdomain enumeration and recon", ["amass"]),
            ],
            AgentRoleType.API_HUNTER: [
                (SwarmTaskType.CRAWL_ENDPOINTS, "Comprehensive API endpoint discovery", ["gospider", "hakrawler", "gau", "waybackurls"]),
            ],
            AgentRoleType.INFRASTRUCTURE: [
                (SwarmTaskType.ENUMERATE_HTTP, "Security header and TLS analysis", ["httpx", "sslyze"]),
            ],
            AgentRoleType.AUTH_LOGIN: [
                (SwarmTaskType.AUTH_TEST, "Login flow analysis (no credential guessing)", ["browser", "nuclei"]),
            ],
            AgentRoleType.INJECTION: [
                (SwarmTaskType.INJECTION_TEST, "SQL injection point discovery", ["sqlmap", "nuclei"]),
            ],
            AgentRoleType.XSS_SPECIALIST: [
                (SwarmTaskType.XSS_TEST, "XSS sink and reflection point mapping", ["nuclei", "httpx", "paramspider"]),
            ],
        }

        for target in targets:
            for role_type, task_defs in role_initial_tasks.items():
                for task_type, objective, tools in task_defs:
                    # Normalize target key
                    if target.startswith("http://") or target.startswith("https://"):
                        target_key = f"url:{target}"
                    elif "." in target:
                        target_key = f"domain:{target}"
                    else:
                        target_key = f"target:{target}"

                    dedupe_key = self._make_dedupe_key(
                        f"role_{role_type.value}",
                        target,
                        {"initial": True}
                    )

                    if self._task_exists(run_id, dedupe_key):
                        continue

                    input_json = {
                        "target": target,
                        "tools": tools,
                        "scope": scope_json,
                        "role_specific": True,
                        "target_role": role_type.value
                    }
                    scheduled_priority = self._apply_scheduler(
                        input_json["tools"],
                        task_type,
                        input_json,
                        priority,
                    )
                    task = SwarmTask(
                        run_id=run_id,
                        task_type=task_type,
                        target_key=target_key,
                        objective=f"[{role_type.value}] {objective} for {target}",
                        status=SwarmTaskStatus.QUEUED,
                        priority=scheduled_priority,
                        dedupe_key=dedupe_key,
                        target_role=role_type.value,  # Task targets specific role
                        input_json=input_json
                    )
                    self.db.add(task)
                    tasks.append(task)
                    priority += 1

        self.db.commit()

        logger.info(f"Bootstrapped {len(tasks)} specialized role tasks for run {run_id}")
        return tasks

    def _extract_targets_from_scope(self, scope_json: dict, run: Run) -> List[str]:
        """Extract normalized target strings from scope JSON."""
        targets_raw = scope_json.get("targets", [])
        targets = []

        for target in targets_raw:
            target_value = None
            if isinstance(target, dict):
                target_value = target.get("value") or target.get("target")
            elif isinstance(target, str):
                if target.strip().startswith("{") and target.strip().endswith("}"):
                    try:
                        target_dict = json.loads(target.replace("'", '"'))
                        target_value = target_dict.get("value") or target_dict.get("target")
                    except (json.JSONDecodeError, AttributeError):
                        target_value = target
                else:
                    target_value = target
            else:
                target_value = str(target)

            if target_value and target_value.strip():
                targets.append(target_value.strip())

        # Fallback to project target_url
        if not targets:
            project = self.db.query(Project).filter(Project.id == run.project_id).first()
            if project and project.target_url:
                targets = [project.target_url]

        return targets

    def claim_task_for_role(
        self,
        run_id: str,
        agent_id: str,
        role: AgentRoleType
    ) -> Optional[SwarmTask]:
        """
        Atomically claim a task that matches the agent's role.

        Prioritizes tasks that target this specific role, then falls back
        to tasks matching the role's claimable task types.
        """
        role_spec = get_role_spec(role)
        if not role_spec:
            return self.claim_task_atomic(run_id, agent_id)

        # First try: tasks specifically targeting this role
        task = self.db.query(SwarmTask).filter(
            and_(
                SwarmTask.run_id == run_id,
                SwarmTask.status == SwarmTaskStatus.QUEUED,
                SwarmTask.target_role == role.value
            )
        ).order_by(
            SwarmTask.priority.asc(),
            SwarmTask.created_at.asc()
        ).with_for_update(skip_locked=True).first()

        if not task:
            # Second try: tasks matching role's claimable types
            claimable_types = [t for t in role_spec.claimable_task_types]

            # Convert string task types to enum values
            type_filters = []
            for task_type_str in claimable_types:
                try:
                    task_type = SwarmTaskType(task_type_str)
                    type_filters.append(SwarmTask.task_type == task_type)
                except ValueError:
                    # Skip invalid task types
                    pass

            if type_filters:
                task = self.db.query(SwarmTask).filter(
                    and_(
                        SwarmTask.run_id == run_id,
                        SwarmTask.status == SwarmTaskStatus.QUEUED,
                        or_(*type_filters)
                    )
                ).order_by(
                    SwarmTask.priority.asc(),
                    SwarmTask.created_at.asc()
                ).with_for_update(skip_locked=True).first()

        if not task:
            # Third try: any available task
            return self.claim_task_atomic(run_id, agent_id)

        # Standard task claiming logic
        run = self.db.query(Run).filter(Run.id == run_id).first()
        if run and (run.kill_switch_activated_at or run.status == RunStatus.ABORTED):
            return None

        budget = self._get_or_create_budget(run_id)
        if not self._check_budgets_for_task(run_id, budget):
            return None

        lock_key = f"{run_id}:{task.dedupe_key}"
        if not self._acquire_lock(run_id, lock_key, agent_id):
            return None

        # Claim the task
        now = datetime.utcnow()
        task.status = SwarmTaskStatus.RUNNING
        task.assigned_agent_id = agent_id
        task.locked_by_agent_id = agent_id
        task.locked_at = now
        task.started_at = now
        task.attempts += 1
        task.updated_at = now

        self.db.commit()
        self.db.refresh(task)

        audit_log(
            db=self.db,
            run_id=run_id,
            event_type="SWARM_TASK_ASSIGNED",
            actor=agent_id,
            details={
                "task_id": str(task.id),
                "task_type": task.task_type.value,
                "target_key": task.target_key,
                "agent_role": role.value
            }
        )

        logger.info(f"Task {task.id} claimed by {role.value} agent {agent_id}")
        return task
