"""
Goal decomposition and tracking system for VEXT agents.

Provides hierarchical goal tracking that survives context compaction,
giving agents a persistent structure of what they are trying to achieve,
what has been done, and what remains.

Feature flag: VEXT_GOAL_TREE_ENABLED (default false)
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)

GOAL_TREE_ENABLED = os.environ.get("VEXT_GOAL_TREE_ENABLED", "false").lower() == "true"

# Goal statuses
STATUS_ACTIVE = "ACTIVE"
STATUS_COMPLETED = "COMPLETED"
STATUS_BLOCKED = "BLOCKED"
STATUS_ABANDONED = "ABANDONED"


@dataclass
class GoalNode:
    goal_id: str
    description: str
    parent_id: Optional[str] = None
    status: str = STATUS_ACTIVE
    subgoals: List[str] = field(default_factory=list)
    preconditions: Dict[str, Any] = field(default_factory=dict)
    postconditions: Dict[str, Any] = field(default_factory=dict)
    assigned_agent_id: Optional[str] = None
    priority: float = 0.5
    created_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None
    evidence: Optional[str] = None

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str) -> GoalNode:
        data = json.loads(raw)
        return cls(**data)

    @property
    def is_leaf(self) -> bool:
        return len(self.subgoals) == 0

    @property
    def is_terminal(self) -> bool:
        return self.status in (STATUS_COMPLETED, STATUS_ABANDONED)


class GoalTree:
    """
    Hierarchical goal tracker backed by Redis.

    Storage layout:
        goals:{run_id}:nodes   — Redis hash, field=goal_id, value=GoalNode JSON
        goals:{run_id}:root    — Redis string, the root goal_id
        goals:{run_id}:achieved — Redis stream, cross-agent achievement feed
    """

    def __init__(self, run_id: str, redis_url: str = None):
        self.run_id = run_id
        self._nodes_key = f"goals:{run_id}:nodes"
        self._root_key = f"goals:{run_id}:root"
        self._stream_key = f"goals:{run_id}:achieved"
        self._redis = None
        self._redis_url = redis_url

    # ------------------------------------------------------------------
    # Redis connection (lazy)
    # ------------------------------------------------------------------

    def _get_redis(self):
        if self._redis is not None:
            return self._redis
        try:
            import redis as redis_lib

            url = self._redis_url or os.environ.get("REDIS_URL", "redis://localhost:6379/0")
            self._redis = redis_lib.Redis.from_url(url, decode_responses=True)
            self._redis.ping()
        except Exception as exc:
            logger.warning("GoalTree: Redis unavailable (%s), falling back to in-memory", exc)
            self._redis = _InMemoryRedis()
        return self._redis

    # ------------------------------------------------------------------
    # Core CRUD
    # ------------------------------------------------------------------

    def add_goal(
        self,
        description: str,
        parent_id: Optional[str] = None,
        preconditions: Optional[Dict] = None,
        priority: float = 0.5,
    ) -> str:
        """Create a new goal node and attach it to the tree. Returns goal_id."""
        goal_id = uuid4().hex[:12]
        node = GoalNode(
            goal_id=goal_id,
            description=description,
            parent_id=parent_id,
            preconditions=preconditions or {},
            priority=priority,
        )
        r = self._get_redis()
        r.hset(self._nodes_key, goal_id, node.to_json())

        # Link to parent
        if parent_id:
            parent = self._load_node(parent_id)
            if parent:
                parent.subgoals.append(goal_id)
                r.hset(self._nodes_key, parent_id, parent.to_json())

        return goal_id

    def _load_node(self, goal_id: str) -> Optional[GoalNode]:
        raw = self._get_redis().hget(self._nodes_key, goal_id)
        if raw is None:
            return None
        return GoalNode.from_json(raw)

    def _save_node(self, node: GoalNode) -> None:
        self._get_redis().hset(self._nodes_key, node.goal_id, node.to_json())

    def _all_nodes(self) -> List[GoalNode]:
        r = self._get_redis()
        raw_map = r.hgetall(self._nodes_key)
        return [GoalNode.from_json(v) for v in raw_map.values()]

    # ------------------------------------------------------------------
    # Static decomposition — standard pentesting goal tree
    # ------------------------------------------------------------------

    def decompose_static(self, target_domain: str) -> str:
        """
        Create a standard pentesting goal tree for a target.

        Returns the root goal_id.
        """
        root_id = self.add_goal(
            description=f"Find exploitable vulns in {target_domain}",
            priority=1.0,
        )
        self._get_redis().set(self._root_key, root_id)

        # L1: Map attack surface (RECON)
        recon_id = self.add_goal(
            description="Map attack surface",
            parent_id=root_id,
            priority=0.9,
        )
        # L2 recon sub-goals
        self.add_goal(
            description="Enumerate subdomains and DNS records",
            parent_id=recon_id,
            priority=0.9,
        )
        self.add_goal(
            description="Discover web endpoints and API routes",
            parent_id=recon_id,
            priority=0.85,
        )
        self.add_goal(
            description="Identify technology stack and versions",
            parent_id=recon_id,
            priority=0.8,
        )
        self.add_goal(
            description="Find exposed credentials or secrets in public sources",
            parent_id=recon_id,
            priority=0.7,
        )

        # L1: Find injection points (SCAN)
        scan_id = self.add_goal(
            description="Find injection points",
            parent_id=root_id,
            preconditions={"requires_completed": recon_id},
            priority=0.8,
        )
        # L2 scan sub-goals
        self.add_goal(
            description="Test for SQL injection on discovered parameters",
            parent_id=scan_id,
            preconditions={"requires_completed": recon_id},
            priority=0.85,
        )
        self.add_goal(
            description="Test for XSS on user-facing inputs",
            parent_id=scan_id,
            preconditions={"requires_completed": recon_id},
            priority=0.8,
        )
        self.add_goal(
            description="Test for SSRF on URL-accepting parameters",
            parent_id=scan_id,
            preconditions={"requires_completed": recon_id},
            priority=0.75,
        )
        self.add_goal(
            description="Test for command injection on system-interacting endpoints",
            parent_id=scan_id,
            preconditions={"requires_completed": recon_id},
            priority=0.75,
        )
        self.add_goal(
            description="Test for authentication and authorization flaws",
            parent_id=scan_id,
            priority=0.8,
        )

        # L1: Prove impact (EXPLOIT)
        exploit_id = self.add_goal(
            description="Prove impact",
            parent_id=root_id,
            preconditions={"requires_completed": scan_id},
            priority=0.7,
        )
        # L2 exploit sub-goals
        self.add_goal(
            description="Develop working exploit for confirmed injection points",
            parent_id=exploit_id,
            preconditions={"requires_completed": scan_id},
            priority=0.8,
        )
        self.add_goal(
            description="Demonstrate data exfiltration or privilege escalation",
            parent_id=exploit_id,
            preconditions={"requires_completed": scan_id},
            priority=0.75,
        )
        self.add_goal(
            description="Chain vulnerabilities for maximum impact",
            parent_id=exploit_id,
            preconditions={"requires_completed": scan_id},
            priority=0.7,
        )

        return root_id

    # ------------------------------------------------------------------
    # Goal selection
    # ------------------------------------------------------------------

    def get_active_leaf(self, agent_id: Optional[str] = None) -> Optional[GoalNode]:
        """
        Return the highest-priority incomplete leaf goal.

        Optionally filter to goals assigned to a specific agent.
        A goal is eligible if it is ACTIVE, is a leaf, and all its
        preconditions are satisfied.
        """
        candidates: List[GoalNode] = []
        for node in self._all_nodes():
            if node.status != STATUS_ACTIVE:
                continue
            if not node.is_leaf:
                continue
            if agent_id is not None and node.assigned_agent_id is not None:
                if node.assigned_agent_id != agent_id:
                    continue
            if not self._preconditions_met(node):
                continue
            candidates.append(node)

        if not candidates:
            return None

        candidates.sort(key=lambda n: -n.priority)
        return candidates[0]

    def _preconditions_met(self, node: GoalNode) -> bool:
        """Check if a goal's preconditions are satisfied."""
        required_id = node.preconditions.get("requires_completed")
        if required_id:
            dep = self._load_node(required_id)
            if dep is None or dep.status != STATUS_COMPLETED:
                return False
        return True

    # ------------------------------------------------------------------
    # Status transitions
    # ------------------------------------------------------------------

    def mark_completed(self, goal_id: str, evidence: str = "") -> None:
        """
        Mark a goal as completed. If all sibling sub-goals of its parent
        are complete, auto-complete the parent as well.
        """
        node = self._load_node(goal_id)
        if node is None:
            logger.warning("GoalTree: cannot complete unknown goal %s", goal_id)
            return

        node.status = STATUS_COMPLETED
        node.completed_at = time.time()
        node.evidence = evidence
        self._save_node(node)
        logger.info("GoalTree: completed goal %s — %s", goal_id, node.description)

        # Auto-complete parent if all children are done
        if node.parent_id:
            self._maybe_complete_parent(node.parent_id)

    def _maybe_complete_parent(self, parent_id: str) -> None:
        parent = self._load_node(parent_id)
        if parent is None or parent.status != STATUS_ACTIVE:
            return
        for child_id in parent.subgoals:
            child = self._load_node(child_id)
            if child is None:
                continue
            if child.status not in (STATUS_COMPLETED, STATUS_ABANDONED):
                return
        # All children terminal — auto-complete
        parent.status = STATUS_COMPLETED
        parent.completed_at = time.time()
        parent.evidence = "All sub-goals completed"
        self._save_node(parent)
        logger.info("GoalTree: auto-completed parent %s — %s", parent_id, parent.description)
        if parent.parent_id:
            self._maybe_complete_parent(parent.parent_id)

    def mark_blocked(self, goal_id: str, reason: str = "") -> None:
        """Mark a goal as blocked."""
        node = self._load_node(goal_id)
        if node is None:
            return
        node.status = STATUS_BLOCKED
        node.evidence = reason
        self._save_node(node)
        logger.info("GoalTree: blocked goal %s — %s (reason: %s)", goal_id, node.description, reason)

    # ------------------------------------------------------------------
    # Replanning
    # ------------------------------------------------------------------

    def replan(self, goal_id: str, failure_reason: str) -> str:
        """
        Mark the goal as blocked and create an alternative sibling sub-goal
        under the same parent. Returns the new goal_id.
        """
        node = self._load_node(goal_id)
        if node is None:
            logger.warning("GoalTree: cannot replan unknown goal %s", goal_id)
            return ""

        self.mark_blocked(goal_id, reason=failure_reason)

        alt_desc = f"[ALT] {node.description} (after: {failure_reason[:80]})"
        new_id = self.add_goal(
            description=alt_desc,
            parent_id=node.parent_id,
            preconditions=node.preconditions,
            priority=max(node.priority - 0.05, 0.1),
        )
        logger.info("GoalTree: replanned %s -> %s", goal_id, new_id)
        return new_id

    # ------------------------------------------------------------------
    # Summary (for context compaction injection)
    # ------------------------------------------------------------------

    def get_summary(self, max_tokens: int = 500) -> str:
        """
        Compact summary of the goal tree for injection into compacted context.

        Estimates ~4 chars per token. Prioritizes active goals, then recently
        completed ones.
        """
        max_chars = max_tokens * 4
        nodes = self._all_nodes()
        if not nodes:
            return "No goals defined."

        active = [n for n in nodes if n.status == STATUS_ACTIVE]
        completed = sorted(
            [n for n in nodes if n.status == STATUS_COMPLETED],
            key=lambda n: n.completed_at or 0,
            reverse=True,
        )
        blocked = [n for n in nodes if n.status == STATUS_BLOCKED]

        lines: List[str] = []
        lines.append(f"=== Goal Tree ({len(active)} active, {len(completed)} done, {len(blocked)} blocked) ===")

        # Active goals
        if active:
            lines.append("ACTIVE:")
            active.sort(key=lambda n: -n.priority)
            for n in active:
                leaf_tag = " [LEAF]" if n.is_leaf else ""
                lines.append(f"  [{n.priority:.1f}] {n.description}{leaf_tag}")

        # Recently completed (up to 5)
        if completed:
            lines.append("RECENTLY COMPLETED:")
            for n in completed[:5]:
                ev = f" — {n.evidence[:60]}" if n.evidence else ""
                lines.append(f"  [DONE] {n.description}{ev}")

        # Blocked (up to 3)
        if blocked:
            lines.append("BLOCKED:")
            for n in blocked[:3]:
                reason = f" — {n.evidence[:60]}" if n.evidence else ""
                lines.append(f"  [BLOCKED] {n.description}{reason}")

        summary = "\n".join(lines)
        if len(summary) > max_chars:
            summary = summary[: max_chars - 3] + "..."
        return summary

    # ------------------------------------------------------------------
    # Cross-agent achievement streaming
    # ------------------------------------------------------------------

    def publish_achievement(self, goal_id: str, data: Dict) -> None:
        """Publish a completed goal to the achievement stream for other agents."""
        node = self._load_node(goal_id)
        if node is None:
            return
        payload = {
            "goal_id": goal_id,
            "description": node.description,
            "evidence": node.evidence or "",
            "timestamp": str(time.time()),
        }
        payload.update({k: str(v) for k, v in data.items()})
        try:
            r = self._get_redis()
            r.xadd(self._stream_key, payload, maxlen=200)
        except Exception as exc:
            logger.warning("GoalTree: failed to publish achievement: %s", exc)

    def subscribe_achievements(self, agent_id: str) -> List[Dict]:
        """
        Read new achievements from the stream using a consumer group.

        Each agent maintains its own cursor via the consumer group, so agents
        only see achievements they haven't consumed yet.
        """
        group = f"goal_consumers:{self.run_id}"
        r = self._get_redis()
        try:
            try:
                r.xgroup_create(self._stream_key, group, id="0", mkstream=True)
            except Exception:
                pass  # Group already exists

            raw = r.xreadgroup(group, agent_id, {self._stream_key: ">"}, count=50, block=0)
            if not raw:
                return []

            results: List[Dict] = []
            for _stream_name, messages in raw:
                for msg_id, fields in messages:
                    results.append(fields)
                    r.xack(self._stream_key, group, msg_id)
            return results
        except Exception as exc:
            logger.warning("GoalTree: failed to read achievements: %s", exc)
            return []


# --------------------------------------------------------------------------
# In-memory fallback when Redis is unavailable
# --------------------------------------------------------------------------


class _InMemoryRedis:
    """
    Minimal Redis-like shim for local/test use when Redis is unavailable.
    Supports hset/hget/hgetall, set/get, xadd/xreadgroup/xgroup_create/xack.
    NOT thread-safe — only for single-agent fallback.
    """

    def __init__(self):
        self._hashes: Dict[str, Dict[str, str]] = {}
        self._strings: Dict[str, str] = {}
        self._streams: Dict[str, List[tuple]] = {}
        self._cursors: Dict[str, int] = {}

    def ping(self):
        return True

    def hset(self, name: str, key: str, value: str) -> None:
        self._hashes.setdefault(name, {})[key] = value

    def hget(self, name: str, key: str) -> Optional[str]:
        return self._hashes.get(name, {}).get(key)

    def hgetall(self, name: str) -> Dict[str, str]:
        return dict(self._hashes.get(name, {}))

    def set(self, name: str, value: str) -> None:
        self._strings[name] = value

    def get(self, name: str) -> Optional[str]:
        return self._strings.get(name)

    def xadd(self, name: str, fields: Dict, maxlen: int = 0) -> str:
        stream = self._streams.setdefault(name, [])
        msg_id = f"{len(stream)}-0"
        stream.append((msg_id, fields))
        if maxlen and len(stream) > maxlen:
            self._streams[name] = stream[-maxlen:]
        return msg_id

    def xgroup_create(self, name: str, group: str, id: str = "0", mkstream: bool = False) -> None:
        self._streams.setdefault(name, [])

    def xreadgroup(
        self, group: str, consumer: str, streams: Dict, count: int = 50, block: int = 0
    ) -> List:
        results = []
        for stream_name, _ in streams.items():
            data = self._streams.get(stream_name, [])
            cursor_key = f"{group}:{consumer}:{stream_name}"
            cursor = self._cursors.get(cursor_key, 0)
            pending = data[cursor:]
            if pending:
                results.append((stream_name, pending[:count]))
                self._cursors[cursor_key] = cursor + len(pending[:count])
        return results if results else None

    def xack(self, name: str, group: str, msg_id: str) -> None:
        pass
