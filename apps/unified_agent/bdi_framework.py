"""
BDI Framework — Beliefs-Desires-Intentions model for VEXT pentesting agents.

Formalizes agent state into three cleanly separated components:
- Beliefs: What the agent knows about the target, itself, other agents, and past runs
- Desires: What the agent wants to achieve (phase goals, directives, goal tree leaves)
- Intentions: What the agent is currently committed to doing (plan + option)

This makes agent behavior interpretable and debuggable. Instead of scattered state
across autonomous_agent.py, context_manager.py, world_state.py, etc., the BDI
snapshot provides a single view of "why is this agent doing what it's doing?"

Redis storage (all keys expire after 4 hours):
- bdi:{run_id}:{agent_id}:beliefs    — hash
- bdi:{run_id}:{agent_id}:desires    — hash
- bdi:{run_id}:{agent_id}:intentions — hash
- bdi:{run_id}:{agent_id}:snapshots  — list (max 100, logged every 5th iteration)
"""
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

try:
    import redis as redis_lib
except ImportError:
    redis_lib = None
    logger.warning("redis package not available — BDI framework will be local-only")

_TTL_SECONDS = 14400  # 4 hours — matches typical run lifetime
_MAX_SNAPSHOTS = 100
_SNAPSHOT_INTERVAL = 5  # Log snapshot every N iterations
_CONSECUTIVE_FAILURE_THRESHOLD = 5


# ---------------------------------------------------------------------------
# BDI Snapshot dataclass
# ---------------------------------------------------------------------------

@dataclass
class BDISnapshot:
    """Full point-in-time snapshot of an agent's BDI state."""

    agent_id: str = ""
    run_id: str = ""
    timestamp: float = 0.0

    # Known endpoints, tech stack, WAF state, auth state, findings count, failure patterns
    beliefs: Dict[str, Any] = field(default_factory=dict)

    # Active goals, priority-ordered
    desires: List[str] = field(default_factory=list)

    # Current plan, current option, target endpoint
    intentions: Dict[str, Any] = field(default_factory=dict)

    # Active replan triggers
    replan_triggers: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BDISnapshot":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


# ---------------------------------------------------------------------------
# Belief categories (keys within the beliefs hash)
# ---------------------------------------------------------------------------

BELIEF_CATEGORIES = {
    "target_state": {
        "endpoints_discovered": [],
        "tech_stack": [],
        "waf_vendor": None,
        "waf_block_rate": 0.0,
        "auth_states": {},          # endpoint -> auth status
        "parameters_found": 0,
    },
    "agent_state": {
        "phase": None,
        "specialty": None,
        "findings_count": 0,
        "false_positives": 0,
        "tokens_used": 0,
        "iteration": 0,
        "consecutive_failures": 0,
    },
    "environment_state": {
        "other_agent_claims": {},    # endpoint -> agent_id
        "waf_block_rate_global": 0.0,
        "cascade_state": None,       # NORMAL, THROTTLED, BACKED_OFF
        "active_agents": 0,
    },
    "learning_state": {
        "cross_run_patterns": [],
        "technique_effectiveness": {},  # technique -> success_rate
        "hardened_endpoints": [],
        "successful_bypasses": [],
    },
}

# Desire sources
DESIRE_SOURCES = ("phase_config", "goal_tree", "meta_strategist")

# Directive types that trigger replanning
HIGH_PRIORITY_DIRECTIVES = frozenset({"REDIRECT", "CHAIN_OPPORTUNITY", "ABORT", "ESCALATE"})


# ---------------------------------------------------------------------------
# AgentBDI class
# ---------------------------------------------------------------------------

class AgentBDI:
    """
    BDI state manager for a single VEXT agent.

    Maintains beliefs, desires, and intentions in Redis for cross-agent
    visibility and in local dicts for fast access. All Redis values are
    JSON-serialized.
    """

    def __init__(
        self,
        run_id: str,
        agent_id: str,
        redis_url: str = None,
    ):
        self.run_id = run_id
        self.agent_id = agent_id
        self._iteration = 0

        # Local state
        self._beliefs: Dict[str, Any] = {
            cat: dict(defaults) for cat, defaults in BELIEF_CATEGORIES.items()
        }
        self._desires: List[str] = []
        self._intentions: Dict[str, Any] = {
            "current_plan": None,
            "committed_option": None,
            "target_endpoint": None,
            "plan_step_index": 0,
        }
        self._replan_triggers: List[str] = []

        # Redis connection
        self._redis = None
        url = redis_url or os.environ.get("REDIS_URL")
        if url and redis_lib is not None:
            try:
                self._redis = redis_lib.Redis.from_url(
                    url, decode_responses=True, socket_connect_timeout=3
                )
                self._redis.ping()
                logger.info(
                    "BDI framework connected to Redis for agent %s run %s",
                    agent_id, run_id,
                )
            except Exception as exc:
                logger.warning("BDI Redis connection failed: %s — running local-only", exc)
                self._redis = None
        else:
            logger.info("BDI framework running local-only (no Redis URL)")

    # -- Redis key helpers --------------------------------------------------

    def _key(self, component: str) -> str:
        return f"bdi:{self.run_id}:{self.agent_id}:{component}"

    def _sync_to_redis(self, component: str, data: Any) -> None:
        """Write component state to Redis as a JSON-encoded hash field."""
        if self._redis is None:
            return
        try:
            key = self._key(component)
            serialized = json.dumps(data, default=str)
            self._redis.set(key, serialized, ex=_TTL_SECONDS)
        except Exception as exc:
            logger.warning("BDI Redis sync failed for %s: %s", component, exc)

    def _load_from_redis(self, component: str) -> Optional[Any]:
        """Read component state from Redis."""
        if self._redis is None:
            return None
        try:
            raw = self._redis.get(self._key(component))
            if raw:
                return json.loads(raw)
        except Exception as exc:
            logger.warning("BDI Redis load failed for %s: %s", component, exc)
        return None

    # -- Beliefs ------------------------------------------------------------

    def update_beliefs(self, observations: Dict[str, Any]) -> None:
        """
        Update beliefs from observations.

        Observations can contain keys matching belief categories
        (target_state, agent_state, environment_state, learning_state)
        or flat keys that are merged into the appropriate category.

        Typical sources: technique_graph results, world_state entities,
        cross-run learnings from client_memory, telemetry data.
        """
        for category in BELIEF_CATEGORIES:
            if category in observations:
                cat_updates = observations[category]
                if isinstance(cat_updates, dict):
                    self._beliefs[category].update(cat_updates)

        # Flat key handling — auto-route to correct category
        flat_mappings = {
            "endpoints_discovered": "target_state",
            "tech_stack": "target_state",
            "waf_vendor": "target_state",
            "waf_block_rate": "target_state",
            "auth_states": "target_state",
            "parameters_found": "target_state",
            "phase": "agent_state",
            "specialty": "agent_state",
            "findings_count": "agent_state",
            "false_positives": "agent_state",
            "tokens_used": "agent_state",
            "iteration": "agent_state",
            "consecutive_failures": "agent_state",
            "other_agent_claims": "environment_state",
            "waf_block_rate_global": "environment_state",
            "cascade_state": "environment_state",
            "active_agents": "environment_state",
            "cross_run_patterns": "learning_state",
            "technique_effectiveness": "learning_state",
            "hardened_endpoints": "learning_state",
            "successful_bypasses": "learning_state",
        }
        for key, value in observations.items():
            if key in flat_mappings:
                self._beliefs[flat_mappings[key]][key] = value

        # Track iteration
        if "iteration" in observations:
            self._iteration = observations["iteration"]

        self._sync_to_redis("beliefs", self._beliefs)
        logger.debug("BDI beliefs updated: %d observation keys", len(observations))

    def get_beliefs(self) -> Dict[str, Any]:
        """Return current beliefs (local copy)."""
        return dict(self._beliefs)

    # -- Desires ------------------------------------------------------------

    def update_desires(
        self,
        phase: str,
        goals: List[str] = None,
        directives: List[Dict] = None,
    ) -> None:
        """
        Update desires from phase goals, goal tree leaves, and directives.

        Desires are priority-ordered: high-priority directives first,
        then phase goals, then goal tree leaves.
        """
        new_desires: List[str] = []

        # 1. High-priority directives (REDIRECT, CHAIN_OPPORTUNITY, etc.)
        if directives:
            for directive in directives:
                dtype = directive.get("type", "")
                if dtype in HIGH_PRIORITY_DIRECTIVES:
                    desc = directive.get("description", dtype)
                    new_desires.append(f"[DIRECTIVE:{dtype}] {desc}")

        # 2. Phase goals
        if phase:
            new_desires.append(f"[PHASE] Complete {phase} objectives")

        # 3. Goal tree leaves / explicit goals
        if goals:
            for goal in goals:
                new_desires.append(f"[GOAL] {goal}")

        # 4. Lower-priority directives
        if directives:
            for directive in directives:
                dtype = directive.get("type", "")
                if dtype and dtype not in HIGH_PRIORITY_DIRECTIVES:
                    desc = directive.get("description", dtype)
                    new_desires.append(f"[DIRECTIVE:{dtype}] {desc}")

        self._desires = new_desires
        self._sync_to_redis("desires", self._desires)
        logger.debug("BDI desires updated: %d items for phase %s", len(self._desires), phase)

    def get_desires(self) -> List[str]:
        """Return current desires (priority-ordered)."""
        return list(self._desires)

    # -- Intentions ---------------------------------------------------------

    def update_intentions(
        self,
        current_plan: Dict = None,
        committed_option: str = None,
    ) -> None:
        """
        Update intentions from agent planner output and committed option.

        The plan is the structured output from agent_planner.py.
        The committed option is the selected action (e.g., "browser:sqlmap",
        "cli_tool:nuclei", "analyze:reflection").
        """
        if current_plan is not None:
            self._intentions["current_plan"] = current_plan
            # Extract target endpoint from plan if available
            target = (
                current_plan.get("target_endpoint")
                or current_plan.get("target")
                or current_plan.get("url")
            )
            if target:
                self._intentions["target_endpoint"] = target

        if committed_option is not None:
            self._intentions["committed_option"] = committed_option

        self._sync_to_redis("intentions", self._intentions)
        logger.debug("BDI intentions updated: option=%s", committed_option)

    def get_intentions(self) -> Dict[str, Any]:
        """Return current intentions."""
        return dict(self._intentions)

    # -- Replan check -------------------------------------------------------

    def should_replan(self) -> Tuple[bool, str]:
        """
        Check whether the agent should abandon its current plan and replan.

        Returns:
            (should_replan, reason) tuple. reason is empty if no replan needed.

        Triggers:
        1. High-priority directive arrived (REDIRECT, CHAIN_OPPORTUNITY)
        2. Circuit breaker OPEN on current target endpoint
        3. Cross-agent FINDING for related endpoint (opportunity)
        4. Current option terminated (plan exhausted)
        5. 5+ consecutive failures
        """
        self._replan_triggers.clear()

        # 1. High-priority directive in desires
        for desire in self._desires:
            if any(f"[DIRECTIVE:{d}]" in desire for d in HIGH_PRIORITY_DIRECTIVES):
                self._replan_triggers.append(f"high_priority_directive: {desire}")

        # 2. Circuit breaker OPEN on current target
        target = self._intentions.get("target_endpoint")
        if target and self._redis:
            try:
                import hashlib
                ep_hash = hashlib.sha256(target.encode()).hexdigest()[:16]
                cb_key = f"circuit:{self.run_id}:{ep_hash}"
                cb_raw = self._redis.get(cb_key)
                if cb_raw:
                    cb_data = json.loads(cb_raw) if isinstance(cb_raw, str) else {}
                    if cb_data.get("state") == "OPEN":
                        self._replan_triggers.append(
                            f"circuit_breaker_open: {target}"
                        )
            except Exception as exc:
                logger.debug("BDI circuit breaker check failed: %s", exc)

        # 3. Cross-agent finding for related endpoint
        if self._redis and target:
            try:
                findings_key = f"disc:{self.run_id}:findings"
                recent = self._redis.xrevrange(findings_key, count=5)
                for _msg_id, msg_data in (recent or []):
                    finding_ep = msg_data.get("endpoint", "")
                    if finding_ep and finding_ep != target and self._endpoints_related(
                        target, finding_ep
                    ):
                        self._replan_triggers.append(
                            f"cross_agent_finding: {finding_ep}"
                        )
                        break
            except Exception as exc:
                logger.debug("BDI cross-agent finding check failed: %s", exc)

        # 4. Option termination (plan exhausted)
        plan = self._intentions.get("current_plan")
        if plan is None and self._intentions.get("committed_option") is None:
            self._replan_triggers.append("option_terminated: no active plan or option")

        # 5. Consecutive failures
        consecutive = self._beliefs.get("agent_state", {}).get("consecutive_failures", 0)
        if consecutive >= _CONSECUTIVE_FAILURE_THRESHOLD:
            self._replan_triggers.append(
                f"consecutive_failures: {consecutive} >= {_CONSECUTIVE_FAILURE_THRESHOLD}"
            )

        if self._replan_triggers:
            reason = self._replan_triggers[0]
            logger.info(
                "BDI replan triggered for agent %s: %s (%d total triggers)",
                self.agent_id, reason, len(self._replan_triggers),
            )
            return True, reason

        return False, ""

    # -- Snapshot -----------------------------------------------------------

    def snapshot(self) -> BDISnapshot:
        """Create a full BDI state snapshot."""
        # Refresh replan triggers
        self.should_replan()

        snap = BDISnapshot(
            agent_id=self.agent_id,
            run_id=self.run_id,
            timestamp=time.time(),
            beliefs=self.get_beliefs(),
            desires=self.get_desires(),
            intentions=self.get_intentions(),
            replan_triggers=list(self._replan_triggers),
        )

        # Log to Redis every N iterations
        if self._iteration > 0 and self._iteration % _SNAPSHOT_INTERVAL == 0:
            self._persist_snapshot(snap)

        return snap

    def _persist_snapshot(self, snap: BDISnapshot) -> None:
        """Append snapshot to Redis list, capped at _MAX_SNAPSHOTS."""
        if self._redis is None:
            return
        try:
            key = self._key("snapshots")
            serialized = json.dumps(snap.to_dict(), default=str)
            pipe = self._redis.pipeline()
            pipe.rpush(key, serialized)
            pipe.ltrim(key, -_MAX_SNAPSHOTS, -1)
            pipe.expire(key, _TTL_SECONDS)
            pipe.execute()
            logger.debug(
                "BDI snapshot persisted for agent %s iteration %d",
                self.agent_id, self._iteration,
            )
        except Exception as exc:
            logger.warning("BDI snapshot persistence failed: %s", exc)

    # -- Debug view ---------------------------------------------------------

    def get_debug_view(self) -> str:
        """
        Human-readable BDI state for API endpoints and logging.

        Returns a formatted multi-line string suitable for display
        in the VEXT UI or debug API.
        """
        snap = self.snapshot()
        lines = [
            f"=== BDI State: agent={self.agent_id} run={self.run_id} ===",
            f"Timestamp: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(snap.timestamp))}",
            "",
            "--- BELIEFS ---",
        ]

        for category, values in snap.beliefs.items():
            lines.append(f"  [{category}]")
            if isinstance(values, dict):
                for k, v in values.items():
                    display = v
                    if isinstance(v, list) and len(v) > 5:
                        display = f"[{len(v)} items]"
                    elif isinstance(v, dict) and len(v) > 5:
                        display = f"{{{len(v)} entries}}"
                    lines.append(f"    {k}: {display}")
            else:
                lines.append(f"    {values}")

        lines.append("")
        lines.append("--- DESIRES ---")
        for i, desire in enumerate(snap.desires, 1):
            lines.append(f"  {i}. {desire}")
        if not snap.desires:
            lines.append("  (none)")

        lines.append("")
        lines.append("--- INTENTIONS ---")
        for k, v in snap.intentions.items():
            if k == "current_plan" and isinstance(v, dict):
                lines.append(f"  {k}: <plan with {len(v)} keys>")
            else:
                lines.append(f"  {k}: {v}")

        if snap.replan_triggers:
            lines.append("")
            lines.append("--- REPLAN TRIGGERS ---")
            for trigger in snap.replan_triggers:
                lines.append(f"  * {trigger}")

        return "\n".join(lines)

    # -- Helpers ------------------------------------------------------------

    @staticmethod
    def _endpoints_related(ep_a: str, ep_b: str) -> bool:
        """
        Check if two endpoints are related (same base path or parameter overlap).

        Simple heuristic: share the same path prefix up to the last segment.
        E.g., /api/v1/users/123 and /api/v1/users/456 are related.
        """
        try:
            from urllib.parse import urlparse

            parsed_a = urlparse(ep_a)
            parsed_b = urlparse(ep_b)

            # Different hosts are never related
            if parsed_a.netloc and parsed_b.netloc and parsed_a.netloc != parsed_b.netloc:
                return False

            path_a = parsed_a.path.rstrip("/")
            path_b = parsed_b.path.rstrip("/")

            # Same path prefix (drop last segment)
            parts_a = path_a.rsplit("/", 1)
            parts_b = path_b.rsplit("/", 1)

            if len(parts_a) > 1 and len(parts_b) > 1:
                return parts_a[0] == parts_b[0]

            return path_a == path_b
        except Exception:
            return False
