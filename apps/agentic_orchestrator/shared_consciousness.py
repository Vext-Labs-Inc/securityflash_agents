"""
Shared Consciousness — Real-time swarm activity awareness and attempt deduplication.

Extends world_state.py with live agent activity tracking and endpoint-level attempt
history. Agents inject a swarm activity summary into their LLM context every N
iterations so they know what other agents are doing and avoid repeating failed
techniques.

Redis keys:
    consciousness:{run_id}:agents:{agent_id}   — Hash with current activity (300s TTL)
    consciousness:{run_id}:attempts:{ep_hash}   — Set of attempt records per endpoint

Feature flag: controlled by SHARED_CONSCIOUSNESS_INTERVAL env var
    - Default "10" = inject summary every 10 iterations
    - "0" = disabled
"""
import hashlib
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Interval (in agent iterations) at which to inject swarm summary into LLM context
SHARED_CONSCIOUSNESS_INTERVAL = int(
    os.getenv("SHARED_CONSCIOUSNESS_INTERVAL", "10")
)

# TTL for individual agent activity records
_AGENT_ACTIVITY_TTL = 300

# TTL for attempt records (4 hours, matching run lifetime)
_ATTEMPT_TTL = 4 * 60 * 60

# Maximum attempts stored per endpoint
_MAX_ATTEMPTS_PER_ENDPOINT = 200


def _hash_endpoint(endpoint: str) -> str:
    """Generate a short hash for an endpoint URL."""
    return hashlib.sha256(endpoint.encode()).hexdigest()[:12]


class SharedConsciousness:
    """Real-time swarm awareness layer for multi-agent coordination.

    Records what each agent is currently doing and what has been tried
    on each endpoint. Provides formatted summaries for LLM context injection.

    Usage in orchestrator:
        consciousness = SharedConsciousness(redis_client, run_id)
        consciousness.record_agent_activity(agent_id, "xss", "/login", "dalfox", 15)
        summary = consciousness.get_swarm_activity_summary()

    Usage in agents:
        avoid = consciousness.get_avoidance_list("/api/search")
        working = consciousness.get_working_techniques("/api/search")
    """

    def __init__(self, redis_client, run_id: str):
        self._redis = redis_client
        self._run_id = run_id
        self._enabled = SHARED_CONSCIOUSNESS_INTERVAL > 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    def record_agent_activity(
        self,
        agent_id: str,
        specialty: str,
        current_endpoint: str,
        current_action: str,
        iteration: int,
    ) -> bool:
        """Record an agent's current activity for swarm awareness.

        Args:
            agent_id: The agent's identifier.
            specialty: Agent's role/specialty (e.g., "xss", "injection").
            current_endpoint: URL or target being tested.
            current_action: Tool or action being performed.
            iteration: Agent's current iteration number.

        Returns:
            True if the activity was recorded.
        """
        if not self._enabled or not self._redis:
            return False

        hash_key = f"consciousness:{self._run_id}:agents:{agent_id}"

        try:
            self._redis.hset(hash_key, mapping={
                "agent_id": agent_id,
                "specialty": specialty,
                "current_endpoint": current_endpoint[:200],
                "current_action": current_action[:100],
                "iteration": str(iteration),
                "updated_at": str(time.time()),
            })
            self._redis.expire(hash_key, _AGENT_ACTIVITY_TTL)
            return True

        except Exception as e:
            logger.debug("Failed to record agent activity: %s", e)
            return False

    def get_swarm_activity_summary(self) -> str:
        """Build a human-readable summary of all agent activity.

        Returns a formatted string like:
            "Agent-04 (xss) testing /api/login iter 23.
             Agent-07 (injection) found SQLi on /search.
             3 agents idle."
        """
        if not self._enabled or not self._redis:
            return "[Shared consciousness unavailable]"

        try:
            # Scan for all agent activity keys
            pattern = f"consciousness:{self._run_id}:agents:*"
            agents: List[Dict[str, str]] = []

            cursor = 0
            while True:
                cursor, keys = self._redis.scan(
                    cursor=cursor, match=pattern, count=100,
                )
                for key in keys:
                    data = self._redis.hgetall(key)
                    if data:
                        agents.append(data)
                if cursor == 0:
                    break

            if not agents:
                return "[No agent activity recorded]"

            now = time.time()
            active_lines: List[str] = []
            idle_count = 0

            for agent in agents:
                updated = float(agent.get("updated_at", "0"))
                agent_id = agent.get("agent_id", "?")
                specialty = agent.get("specialty", "?")
                endpoint = agent.get("current_endpoint", "?")
                action = agent.get("current_action", "?")
                iteration = agent.get("iteration", "?")

                # Consider agent idle if no update in 120 seconds
                if now - updated > 120:
                    idle_count += 1
                    continue

                # Truncate endpoint for readability
                if len(endpoint) > 60:
                    endpoint = endpoint[:57] + "..."

                active_lines.append(
                    f"{agent_id} ({specialty}) {action} on {endpoint} iter {iteration}"
                )

            # Sort by agent_id for stable output
            active_lines.sort()

            parts: List[str] = []
            parts.append(f"Swarm Activity ({len(agents)} agents):")

            for line in active_lines[:20]:  # Cap at 20 to save tokens
                parts.append(f"  {line}")

            if idle_count > 0:
                parts.append(f"  {idle_count} agent(s) idle")

            if len(active_lines) > 20:
                parts.append(f"  ... and {len(active_lines) - 20} more active agents")

            return "\n".join(parts)

        except Exception as e:
            logger.debug("Failed to build swarm activity summary: %s", e)
            return "[Swarm activity summary error]"

    def record_attempt(
        self,
        endpoint: str,
        action_type: str,
        tool_id: str,
        success: bool,
        agent_id: str,
    ) -> bool:
        """Record an attempt on an endpoint for deduplication.

        Args:
            endpoint: The target endpoint URL.
            action_type: Type of action (e.g., "cli_tool", "browser").
            tool_id: Specific tool or command used.
            success: Whether the attempt succeeded.
            agent_id: Agent that made the attempt.

        Returns:
            True if the attempt was recorded.
        """
        if not self._enabled or not self._redis:
            return False

        ep_hash = _hash_endpoint(endpoint)
        set_key = f"consciousness:{self._run_id}:attempts:{ep_hash}"

        attempt = json.dumps({
            "tool_id": tool_id,
            "action_type": action_type,
            "success": success,
            "agent_id": agent_id,
            "endpoint": endpoint[:200],
            "timestamp": time.time(),
        }, default=str)

        try:
            self._redis.sadd(set_key, attempt)
            self._redis.expire(set_key, _ATTEMPT_TTL)

            # Trim if too large (probabilistic — only check occasionally)
            if self._redis.scard(set_key) > _MAX_ATTEMPTS_PER_ENDPOINT:
                # Remove oldest entries by reading all, sorting, keeping recent
                all_attempts = self._redis.smembers(set_key)
                parsed = []
                for raw in all_attempts:
                    try:
                        entry = json.loads(raw)
                        parsed.append((entry.get("timestamp", 0), raw))
                    except Exception:
                        continue
                parsed.sort(key=lambda x: x[0])
                # Remove oldest half
                to_remove = [raw for _, raw in parsed[:len(parsed) // 2]]
                if to_remove:
                    self._redis.srem(set_key, *to_remove)

            return True

        except Exception as e:
            logger.debug("Failed to record attempt: %s", e)
            return False

    def get_avoidance_list(self, endpoint: str) -> List[str]:
        """Get failed attempts on an endpoint so agents don't repeat them.

        Returns:
            List of tool/technique descriptions that failed on this endpoint.
        """
        if not self._redis:
            return []

        ep_hash = _hash_endpoint(endpoint)
        set_key = f"consciousness:{self._run_id}:attempts:{ep_hash}"

        try:
            all_attempts = self._redis.smembers(set_key)
            if not all_attempts:
                return []

            failed: List[str] = []
            for raw in all_attempts:
                try:
                    entry = json.loads(raw)
                    if not entry.get("success", True):
                        tool_id = entry.get("tool_id", "unknown")
                        agent_id = entry.get("agent_id", "?")
                        failed.append(f"{tool_id} (by {agent_id})")
                except Exception:
                    continue

            # Deduplicate by tool_id
            seen = set()
            unique_failed: List[str] = []
            for desc in failed:
                tool = desc.split(" (")[0]
                if tool not in seen:
                    seen.add(tool)
                    unique_failed.append(desc)

            return unique_failed

        except Exception as e:
            logger.debug("Failed to get avoidance list: %s", e)
            return []

    def get_working_techniques(self, endpoint: str) -> List[str]:
        """Get successful attempts on an endpoint for technique reuse.

        Returns:
            List of tool/technique descriptions that succeeded on this endpoint.
        """
        if not self._redis:
            return []

        ep_hash = _hash_endpoint(endpoint)
        set_key = f"consciousness:{self._run_id}:attempts:{ep_hash}"

        try:
            all_attempts = self._redis.smembers(set_key)
            if not all_attempts:
                return []

            succeeded: List[str] = []
            for raw in all_attempts:
                try:
                    entry = json.loads(raw)
                    if entry.get("success", False):
                        tool_id = entry.get("tool_id", "unknown")
                        agent_id = entry.get("agent_id", "?")
                        succeeded.append(f"{tool_id} (by {agent_id})")
                except Exception:
                    continue

            # Deduplicate by tool_id
            seen = set()
            unique_succeeded: List[str] = []
            for desc in succeeded:
                tool = desc.split(" (")[0]
                if tool not in seen:
                    seen.add(tool)
                    unique_succeeded.append(desc)

            return unique_succeeded

        except Exception as e:
            logger.debug("Failed to get working techniques: %s", e)
            return []

    def get_stats(self) -> Dict[str, Any]:
        """Return shared consciousness statistics."""
        if not self._redis:
            return {"enabled": self._enabled, "agents": 0, "endpoints_tracked": 0}

        try:
            # Count agent activity keys
            agent_pattern = f"consciousness:{self._run_id}:agents:*"
            agent_count = 0
            cursor = 0
            while True:
                cursor, keys = self._redis.scan(
                    cursor=cursor, match=agent_pattern, count=100,
                )
                agent_count += len(keys)
                if cursor == 0:
                    break

            # Count endpoint attempt keys
            attempt_pattern = f"consciousness:{self._run_id}:attempts:*"
            endpoint_count = 0
            cursor = 0
            while True:
                cursor, keys = self._redis.scan(
                    cursor=cursor, match=attempt_pattern, count=100,
                )
                endpoint_count += len(keys)
                if cursor == 0:
                    break

            return {
                "enabled": self._enabled,
                "agents_tracked": agent_count,
                "endpoints_tracked": endpoint_count,
                "interval": SHARED_CONSCIOUSNESS_INTERVAL,
            }

        except Exception as e:
            logger.debug("Failed to get consciousness stats: %s", e)
            return {"enabled": self._enabled, "agents": 0, "endpoints_tracked": 0}
