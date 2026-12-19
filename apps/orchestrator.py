"""
Swarm Orchestrator - manages per-run swarm with task bootstrapping, dispatch, and budgets.
"""
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
import logging
import uuid
import hashlib
import json

from sqlalchemy.orm import Session
from sqlalchemy.exc import ProgrammingError

from apps.api.models.swarm_task import SwarmTask, SwarmTaskStatus, SwarmTaskType
from apps.api.models.swarm_lock import SwarmLock
from apps.api.models.swarm_budget import SwarmBudget
from apps.api.models.swarm_agent import SwarmAgent, SwarmAgentStatus
from apps.api.models.swarm_metrics import SwarmMetrics
from apps.api.models.run import Run, RunStatus
from apps.api.models.scope import Scope
from apps.api.services.audit_service import audit_log

logger = logging.getLogger(__name__)


class SwarmOrchestrator:
    """
    Orchestrates per-run swarm with:
    - Task bootstrapping on run start
    - Task dispatch to agent workers
    - Dedupe locks by (tool, target, args_hash)
    - Budget enforcement (max proposals/hour, max active tasks, max LLM calls)
    - Timeline event emission
    """

    def __init__(self, db: Session, orchestrator_id: str = "swarm-orchestrator"):
        self.db = db
        self.orchestrator_id = orchestrator_id

    def bootstrap_tasks(self, run_id: str) -> List[SwarmTask]:
        """
        Bootstrap initial tasks when a run starts.
        Creates: DISCOVER_TARGETS, ENUMERATE_HTTP, CRAWL_ENDPOINTS
        """
        run = self.db.query(Run).filter(Run.id == run_id).first()
        if not run:
            raise ValueError(f"Run {run_id} not found")

        scope = self.db.query(Scope).filter(Scope.id == run.scope_id).first()
        if not scope:
            raise ValueError(f"Scope {run.scope_id} not found for run {run_id}")

        # Extract targets from scope
        scope_json = scope.scope_json or {}
        targets = scope_json.get("targets", [])
        if not targets:
            logger.warning(f"No targets found in scope for run {run_id}")
            return []

        # Create initial tasks
        tasks = []
        
        # 1. DISCOVER_TARGETS - for each target domain/IP
        for target in targets:
            target_str = str(target) if isinstance(target, dict) else target
            dedupe_key = self._make_dedupe_key("amass", target_str, {})
            if not self._task_exists(run_id, dedupe_key):
                task = SwarmTask(
                    run_id=run_id,
                    task_type=SwarmTaskType.DISCOVER_TARGETS,
                    target_key=target_str,
                    objective=f"Discover subdomains and attack surface for {target_str}",
                    status=SwarmTaskStatus.QUEUED,
                    dedupe_key=dedupe_key
                )
                self.db.add(task)
                tasks.append(task)

        # 2. ENUMERATE_HTTP - for discovered domains (will be created after DISCOVER_TARGETS completes)
        # This is a placeholder task that agents will spawn more specific tasks from
        for target in targets:
            target_str = str(target) if isinstance(target, dict) else target
            dedupe_key = self._make_dedupe_key("httpx", target_str, {"probe": True})
            if not self._task_exists(run_id, dedupe_key):
                task = SwarmTask(
                    run_id=run_id,
                    task_type=SwarmTaskType.ENUMERATE_HTTP,
                    target_key=target_str,
                    objective=f"Enumerate HTTP endpoints and services for {target_str}",
                    status=SwarmTaskStatus.QUEUED,
                    dedupe_key=dedupe_key
                )
                self.db.add(task)
                tasks.append(task)

        # 3. CRAWL_ENDPOINTS - for discovered HTTP services
        for target in targets:
            target_str = str(target) if isinstance(target, dict) else target
            dedupe_key = self._make_dedupe_key("gospider", target_str, {"crawl": True})
            if not self._task_exists(run_id, dedupe_key):
                task = SwarmTask(
                    run_id=run_id,
                    task_type=SwarmTaskType.CRAWL_ENDPOINTS,
                    target_key=target_str,
                    objective=f"Crawl and discover endpoints for {target_str}",
                    status=SwarmTaskStatus.QUEUED,
                    dedupe_key=dedupe_key
                )
                self.db.add(task)
                tasks.append(task)

        self.db.commit()

        # Emit timeline events
        for task in tasks:
            audit_log(
                db=self.db,
                run_id=run_id,
                event_type="SWARM_TASK_CREATED",
                actor=self.orchestrator_id,
                details={
                    "task_id": str(task.id),
                    "task_type": task.task_type.value,
                    "target_key": task.target_key,
                    "objective": task.objective
                }
            )

        logger.info(f"Bootstrapped {len(tasks)} tasks for run {run_id}")
        return tasks

    def _make_dedupe_key(self, tool: str, target: str, args: Dict[str, Any]) -> str:
        """Create dedupe key from (tool, target, args_hash)."""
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

    def dispatch_tasks(self, run_id: str, max_tasks: Optional[int] = None) -> List[SwarmTask]:
        """
        Dispatch queued tasks to available agent workers.
        Respects budgets and kill switch.
        """
        run = self.db.query(Run).filter(Run.id == run_id).first()
        if not run:
            logger.warning(f"Run {run_id} not found")
            return []

        # Check kill switch
        if run.kill_switch_activated_at or run.status == RunStatus.ABORTED:
            self._cancel_queued_tasks(run_id)
            return []

        # Get or create budget
        budget = self._get_or_create_budget(run_id)
        
        # Check budgets
        if not self._check_budgets(run_id, budget):
            return []

        # Get available agents
        available_agents = self.db.query(SwarmAgent).filter(
            SwarmAgent.run_id == run_id,
            SwarmAgent.status == SwarmAgentStatus.IDLE
        ).all()

        if not available_agents:
            logger.debug(f"No available agents for run {run_id}")
            return []

        # Get queued tasks
        queued_tasks = self.db.query(SwarmTask).filter(
            SwarmTask.run_id == run_id,
            SwarmTask.status == SwarmTaskStatus.QUEUED
        ).order_by(SwarmTask.created_at.asc()).limit(max_tasks or budget.max_tasks_running).all()

        dispatched = []
        for task, agent in zip(queued_tasks, available_agents * (len(queued_tasks) // len(available_agents) + 1)):
            # Check dedupe lock
            lock_key = f"{run_id}:{task.dedupe_key}"
            if not self._acquire_lock(run_id, lock_key):
                logger.debug(f"Task {task.id} already locked (dedupe)")
                continue

            # Assign task to agent
            task.status = SwarmTaskStatus.RUNNING
            task.assigned_agent_id = agent.agent_id
            task.updated_at = datetime.utcnow()
            
            agent.status = SwarmAgentStatus.WORKING
            agent.current_task_id = task.id
            agent.last_heartbeat = datetime.utcnow()

            self.db.commit()

            # Emit timeline event
            audit_log(
                db=self.db,
                run_id=run_id,
                event_type="SWARM_TASK_ASSIGNED",
                actor=self.orchestrator_id,
                details={
                    "task_id": str(task.id),
                    "task_type": task.task_type.value,
                    "target_key": task.target_key,
                    "assigned_agent_id": agent.agent_id
                }
            )

            dispatched.append(task)
            logger.info(f"Dispatched task {task.id} to agent {agent.agent_id}")

        return dispatched

    def _cancel_queued_tasks(self, run_id: str) -> int:
        """Cancel all queued tasks (kill switch)."""
        queued = self.db.query(SwarmTask).filter(
            SwarmTask.run_id == run_id,
            SwarmTask.status == SwarmTaskStatus.QUEUED
        ).all()
        
        for task in queued:
            task.status = SwarmTaskStatus.CANCELLED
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

    def _check_budgets(self, run_id: str, budget: SwarmBudget) -> bool:
        """Check if budgets allow more work."""
        # Check max tasks running
        running_count = self.db.query(SwarmTask).filter(
            SwarmTask.run_id == run_id,
            SwarmTask.status == SwarmTaskStatus.RUNNING
        ).count()
        
        if running_count >= budget.max_tasks_running:
            logger.debug(f"Budget limit: {running_count}/{budget.max_tasks_running} tasks running")
            return False

        # Check max tasks total
        total_tasks = self.db.query(SwarmTask).filter(
            SwarmTask.run_id == run_id
        ).count()
        
        if total_tasks >= budget.max_tasks_total:
            logger.debug(f"Budget limit: {total_tasks}/{budget.max_tasks_total} total tasks")
            return False

        # Check LLM calls per hour (approximate)
        # This is a simplified check - in production, track per-hour windows
        if budget.used_tokens > budget.tokens_budget and budget.tokens_budget > 0:
            logger.debug(f"Budget limit: tokens used {budget.used_tokens}/{budget.tokens_budget}")
            return False

        return True

    def _acquire_lock(self, run_id: str, lock_key: str, ttl_seconds: int = 300) -> bool:
        """Acquire dedupe lock."""
        existing = self.db.query(SwarmLock).filter(SwarmLock.lock_key == lock_key).first()
        now = datetime.utcnow()
        
        if existing and existing.expires_at > now:
            return False  # Lock already held
        
        if existing:
            self.db.delete(existing)
            self.db.commit()

        lock = SwarmLock(
            id=uuid.uuid4(),
            lock_key=lock_key,
            run_id=run_id,
            owner_agent_id=self.orchestrator_id,
            expires_at=now + timedelta(seconds=ttl_seconds)
        )
        self.db.add(lock)
        self.db.commit()
        return True

    def update_metrics(self, run_id: str):
        """Update swarm metrics for a run."""
        metrics = self.db.query(SwarmMetrics).filter(SwarmMetrics.run_id == run_id).first()
        if not metrics:
            metrics = SwarmMetrics(run_id=run_id)
            self.db.add(metrics)

        # Task metrics
        metrics.tasks_queued = self.db.query(SwarmTask).filter(
            SwarmTask.run_id == run_id,
            SwarmTask.status == SwarmTaskStatus.QUEUED
        ).count()
        
        metrics.tasks_running = self.db.query(SwarmTask).filter(
            SwarmTask.run_id == run_id,
            SwarmTask.status == SwarmTaskStatus.RUNNING
        ).count()
        
        metrics.tasks_completed = self.db.query(SwarmTask).filter(
            SwarmTask.run_id == run_id,
            SwarmTask.status == SwarmTaskStatus.DONE
        ).count()
        
        metrics.tasks_failed = self.db.query(SwarmTask).filter(
            SwarmTask.run_id == run_id,
            SwarmTask.status == SwarmTaskStatus.FAILED
        ).count()
        
        metrics.tasks_cancelled = self.db.query(SwarmTask).filter(
            SwarmTask.run_id == run_id,
            SwarmTask.status == SwarmTaskStatus.CANCELLED
        ).count()

        # Agent metrics
        metrics.agents_active = self.db.query(SwarmAgent).filter(
            SwarmAgent.run_id == run_id,
            SwarmAgent.status.in_([SwarmAgentStatus.IDLE, SwarmAgentStatus.WORKING])
        ).count()
        
        metrics.agents_idle = self.db.query(SwarmAgent).filter(
            SwarmAgent.run_id == run_id,
            SwarmAgent.status == SwarmAgentStatus.IDLE
        ).count()
        
        metrics.agents_error = self.db.query(SwarmAgent).filter(
            SwarmAgent.run_id == run_id,
            SwarmAgent.status == SwarmAgentStatus.ERROR
        ).count()

        # Proposal metrics (from ActionSpecs)
        from apps.api.models.action_spec import ActionSpec, ActionStatus
        metrics.proposals_created = self.db.query(ActionSpec).filter(
            ActionSpec.run_id == run_id
        ).count()
        
        metrics.proposals_approved = self.db.query(ActionSpec).filter(
            ActionSpec.run_id == run_id,
            ActionSpec.status == ActionStatus.APPROVED
        ).count()
        
        metrics.proposals_rejected = self.db.query(ActionSpec).filter(
            ActionSpec.run_id == run_id,
            ActionSpec.status == ActionStatus.REJECTED
        ).count()

        # Execution metrics
        from apps.api.models.execution import Execution, ExecutionStatus
        metrics.active_executions = self.db.query(Execution).filter(
            Execution.run_id == run_id,
            Execution.status.in_(ExecutionStatus.active_statuses())
        ).count()

        # Dedupe metrics (simplified - count locks as dedupe hits)
        total_tasks = metrics.tasks_queued + metrics.tasks_running + metrics.tasks_completed
        try:
            lock_count = self.db.query(SwarmLock).filter(SwarmLock.run_id == run_id).count()
        except ProgrammingError:
            logger.exception("Database schema out of date", extra={"run_id": run_id})
            raise
        metrics.dedupe_hits = max(0, lock_count - total_tasks)
        if total_tasks + metrics.dedupe_hits > 0:
            metrics.dedupe_rate = metrics.dedupe_hits / (total_tasks + metrics.dedupe_hits)
        else:
            metrics.dedupe_rate = 0.0

        # LLM metrics (from LLMCall model)
        from apps.api.models.llm_call import LLMCall
        metrics.llm_calls_total = self.db.query(LLMCall).filter(
            LLMCall.run_id == run_id
        ).count()

        # Calculate LLM calls per hour (simplified - last hour)
        one_hour_ago = datetime.utcnow() - timedelta(hours=1)
        recent_calls = self.db.query(LLMCall).filter(
            LLMCall.run_id == run_id,
            LLMCall.created_at >= one_hour_ago
        ).count()
        metrics.llm_calls_per_hour = float(recent_calls)

        metrics.last_updated = datetime.utcnow()
        self.db.commit()
        self.db.refresh(metrics)

        return metrics
