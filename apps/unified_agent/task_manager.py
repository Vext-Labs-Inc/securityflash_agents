"""
TaskManager — Decoupled task lifecycle that outlives individual agents.

Tasks are stored in Redis so they persist even when the creating agent dies.
Other agents can claim orphaned tasks and continue the work. This is critical
for temporal campaigns where one agent plants a payload and a different agent
(possibly spawned later) checks the trigger.

Redis keys:
  tasks:{run_id}:{task_id}    — JSON hash of a single Task
  task_index:{run_id}         — sorted set of task_ids by created_at
  task_claims:{run_id}        — hash mapping task_id -> agent_id (current owner)
  agent_heartbeat:{run_id}:{agent_id} — TTL key for liveness detection

Design:
  - Tasks decouple intent from execution: any agent can pick up any task.
  - Heartbeats detect dead agents: if an agent's heartbeat key expires,
    its claimed tasks become orphaned and claimable by others.
  - Idempotent completion: completing an already-completed task is a no-op.
  - No ORM — pure Redis for speed and agent-process portability.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)

_TASK_TTL_S = 7200  # 2 hours
_HEARTBEAT_TTL_S = 30  # agent must refresh every 30s
_ORPHAN_GRACE_S = 60  # wait 60s after heartbeat expiry before declaring orphan


class TaskStatus(str, Enum):
    PENDING = "pending"
    CLAIMED = "claimed"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Task:
    """A decoupled task that persists independently of any agent."""
    id: str = ""
    type: str = ""                     # e.g. "temporal_trigger_check", "payload_plant", "chain_verify"
    target: str = ""                   # URL or endpoint
    params: Dict[str, Any] = field(default_factory=dict)
    status: str = TaskStatus.PENDING
    created_by_agent: str = ""
    assigned_to_agent: str = ""
    result: Optional[Dict[str, Any]] = None
    error: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0
    claimed_at: float = 0.0
    completed_at: float = 0.0

    def __post_init__(self):
        if not self.id:
            self.id = f"task-{uuid4().hex[:12]}"
        if not self.created_at:
            self.created_at = time.time()
        if not self.updated_at:
            self.updated_at = self.created_at

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if d["result"] is not None:
            d["result"] = json.dumps(d["result"], default=str)
        if d["params"]:
            d["params"] = json.dumps(d["params"], default=str)
        return {k: str(v) if v is not None else "" for k, v in d.items()}

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Task":
        params = raw.get("params", "{}")
        if isinstance(params, str):
            try:
                params = json.loads(params)
            except (json.JSONDecodeError, TypeError):
                params = {}
        result = raw.get("result", "")
        if isinstance(result, str) and result:
            try:
                result = json.loads(result)
            except (json.JSONDecodeError, TypeError):
                result = None
        else:
            result = None
        return cls(
            id=raw.get("id", ""),
            type=raw.get("type", ""),
            target=raw.get("target", ""),
            params=params,
            status=raw.get("status", TaskStatus.PENDING),
            created_by_agent=raw.get("created_by_agent", ""),
            assigned_to_agent=raw.get("assigned_to_agent", ""),
            result=result,
            error=raw.get("error", ""),
            created_at=float(raw.get("created_at", 0)),
            updated_at=float(raw.get("updated_at", 0)),
            claimed_at=float(raw.get("claimed_at", 0)),
            completed_at=float(raw.get("completed_at", 0)),
        )


class TaskManager:
    """
    Manages decoupled tasks in Redis that outlive individual agents.

    Usage::

        tm = TaskManager(run_id="abc", agent_id="xss-01", redis_client=r)

        # Agent A creates a temporal campaign task
        task = tm.create_task(
            task_type="temporal_trigger_check",
            target="https://example.com/api/callback",
            params={"payload_id": "p-abc123", "planted_at": time.time()},
        )

        # Agent A dies. Agent B starts and looks for orphaned tasks.
        orphans = tm.get_orphaned_tasks()
        for t in orphans:
            if tm.claim_task(t.id):
                # execute task ...
                tm.complete_task(t.id, result={"triggered": True, "evidence": "..."})

    Parameters
    ----------
    run_id : str
        Current run ID (scopes all Redis keys).
    agent_id : str
        This agent's ID (for claiming and heartbeat).
    redis_client :
        A redis.Redis instance (decode_responses=True).
    """

    def __init__(self, run_id: str, agent_id: str, redis_client: Any):
        self._run_id = run_id
        self._agent_id = agent_id
        self._redis = redis_client

    # ------------------------------------------------------------------
    # Heartbeat — agents must call this periodically
    # ------------------------------------------------------------------

    def heartbeat(self) -> None:
        """Refresh this agent's liveness key. Call every ~10s."""
        if not self._redis:
            return
        try:
            key = f"agent_heartbeat:{self._run_id}:{self._agent_id}"
            self._redis.setex(key, _HEARTBEAT_TTL_S, str(time.time()))
        except Exception as exc:
            logger.debug("TaskManager heartbeat failed: %s", exc)

    def is_agent_alive(self, agent_id: str) -> bool:
        """Check if an agent's heartbeat key exists."""
        if not self._redis:
            return False
        try:
            key = f"agent_heartbeat:{self._run_id}:{agent_id}"
            return self._redis.exists(key) > 0
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Task CRUD
    # ------------------------------------------------------------------

    def create_task(
        self,
        task_type: str,
        target: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Task:
        """Create a new pending task. Persists to Redis immediately."""
        task = Task(
            type=task_type,
            target=target,
            params=params or {},
            status=TaskStatus.PENDING,
            created_by_agent=self._agent_id,
        )

        if self._redis:
            try:
                task_key = f"tasks:{self._run_id}:{task.id}"
                self._redis.hset(task_key, mapping=task.to_dict())
                self._redis.expire(task_key, _TASK_TTL_S)

                # Index for listing
                index_key = f"task_index:{self._run_id}"
                self._redis.zadd(index_key, {task.id: task.created_at})
                self._redis.expire(index_key, _TASK_TTL_S)

                logger.info(
                    "TaskManager: created task %s type=%s target=%s",
                    task.id, task_type, target[:80],
                )
            except Exception as exc:
                logger.warning("TaskManager: Redis write failed for create: %s", exc)

        return task

    def claim_task(self, task_id: str) -> bool:
        """Claim a pending/orphaned task for this agent. Returns True if claimed."""
        if not self._redis:
            return False

        try:
            task_key = f"tasks:{self._run_id}:{task_id}"
            claims_key = f"task_claims:{self._run_id}"

            # Atomic check-and-claim via pipeline
            pipe = self._redis.pipeline(transaction=True)
            pipe.hget(task_key, "status")
            pipe.hget(task_key, "assigned_to_agent")
            results = pipe.execute()

            status = results[0]
            current_owner = results[1]

            # Only claim if pending, or if current owner is dead
            if status == TaskStatus.COMPLETED:
                return False
            if status == TaskStatus.FAILED:
                return False

            if current_owner and current_owner != self._agent_id:
                if self.is_agent_alive(current_owner):
                    return False  # still owned by a live agent

            now = time.time()
            pipe = self._redis.pipeline(transaction=True)
            pipe.hset(task_key, mapping={
                "status": TaskStatus.CLAIMED,
                "assigned_to_agent": self._agent_id,
                "claimed_at": str(now),
                "updated_at": str(now),
            })
            pipe.hset(claims_key, task_id, self._agent_id)
            pipe.expire(task_key, _TASK_TTL_S)
            pipe.expire(claims_key, _TASK_TTL_S)
            pipe.execute()

            logger.info("TaskManager: claimed task %s", task_id)
            return True

        except Exception as exc:
            logger.warning("TaskManager: claim failed for %s: %s", task_id, exc)
            return False

    def complete_task(
        self,
        task_id: str,
        result: Optional[Dict[str, Any]] = None,
        error: str = "",
    ) -> bool:
        """Mark a task as completed (or failed if error is set)."""
        if not self._redis:
            return False

        try:
            task_key = f"tasks:{self._run_id}:{task_id}"
            now = time.time()
            status = TaskStatus.FAILED if error else TaskStatus.COMPLETED

            updates: Dict[str, str] = {
                "status": status,
                "updated_at": str(now),
                "completed_at": str(now),
                "error": error,
            }
            if result is not None:
                updates["result"] = json.dumps(result, default=str)

            self._redis.hset(task_key, mapping=updates)

            logger.info(
                "TaskManager: task %s -> %s%s",
                task_id, status,
                f" error={error[:80]}" if error else "",
            )
            return True

        except Exception as exc:
            logger.warning("TaskManager: complete failed for %s: %s", task_id, exc)
            return False

    def get_task(self, task_id: str) -> Optional[Task]:
        """Retrieve a single task by ID."""
        if not self._redis:
            return None
        try:
            task_key = f"tasks:{self._run_id}:{task_id}"
            raw = self._redis.hgetall(task_key)
            if not raw:
                return None
            return Task.from_dict(raw)
        except Exception as exc:
            logger.debug("TaskManager: get_task failed: %s", exc)
            return None

    def get_pending_tasks(self, task_type: Optional[str] = None) -> List[Task]:
        """List all pending (unclaimed) tasks, optionally filtered by type."""
        return self._list_tasks_by_status(TaskStatus.PENDING, task_type)

    def get_orphaned_tasks(self) -> List[Task]:
        """Find tasks where the assigned agent is dead (heartbeat expired).

        These tasks can be claimed by any live agent.
        """
        if not self._redis:
            return []

        orphans: List[Task] = []
        try:
            claims_key = f"task_claims:{self._run_id}"
            claims = self._redis.hgetall(claims_key)
            if not claims:
                return []

            for task_id, owner_agent_id in claims.items():
                if self.is_agent_alive(owner_agent_id):
                    continue
                # Owner is dead — check if task is still in-progress
                task = self.get_task(task_id)
                if task and task.status in (TaskStatus.CLAIMED, TaskStatus.RUNNING):
                    orphans.append(task)

        except Exception as exc:
            logger.debug("TaskManager: get_orphaned_tasks failed: %s", exc)

        if orphans:
            logger.info("TaskManager: found %d orphaned tasks", len(orphans))
        return orphans

    def list_tasks(self, limit: int = 100) -> List[Task]:
        """List all tasks for this run (most recent first)."""
        if not self._redis:
            return []

        tasks: List[Task] = []
        try:
            index_key = f"task_index:{self._run_id}"
            task_ids = self._redis.zrevrange(index_key, 0, limit - 1)
            for tid in task_ids:
                task = self.get_task(tid)
                if task:
                    tasks.append(task)
        except Exception as exc:
            logger.debug("TaskManager: list_tasks failed: %s", exc)
        return tasks

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _list_tasks_by_status(
        self, status: str, task_type: Optional[str] = None,
    ) -> List[Task]:
        """List tasks filtered by status and optionally type."""
        all_tasks = self.list_tasks(limit=500)
        results = []
        for t in all_tasks:
            if t.status != status:
                continue
            if task_type and t.type != task_type:
                continue
            results.append(t)
        return results
