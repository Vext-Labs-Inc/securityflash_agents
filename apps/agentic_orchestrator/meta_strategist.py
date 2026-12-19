"""
Meta-Strategist — Pure-heuristic swarm coordinator for 27-agent runs.

Zero LLM calls, <1s per cycle. Runs in the orchestrator process on every
poll loop.  Reads agent heartbeats and coverage data from Redis, detects
pile-ups / stuck agents / coverage gaps / chain opportunities, and writes
per-agent directives back to Redis.

Redis key layout (all keys scoped to run_id):
    directive:{run_id}:{agent_id}  — JSON AgentDirective   (TTL 300s)
    coverage:{run_id}:{endpoint}   — HASH  category → count
    heartbeat:{run_id}:{agent_id}  — HASH  state fields    (TTL 120s)
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    redis = None  # type: ignore[assignment]
    REDIS_AVAILABLE = False

# ---------------------------------------------------------------------------
# Default Redis URL (cluster-internal)
# ---------------------------------------------------------------------------
_DEFAULT_REDIS_URL = "redis://vext-redis.vext.svc.cluster.local:6379"

# ---------------------------------------------------------------------------
# Technique categories used for coverage tracking
# ---------------------------------------------------------------------------
TECHNIQUE_CATEGORIES = [
    "injection_sql",
    "injection_command",
    "xss",
    "ssrf",
    "auth_bypass",
    "idor",
    "path_traversal",
    "file_upload",
    "csrf",
    "business_logic",
    "info_disclosure",
    "deserialization",
    "api_abuse",
    "cryptographic",
    "race_condition",
]

# Tech-stack keywords → base vulnerability likelihood (0-1)
TECH_VULN_LIKELIHOOD: Dict[str, float] = {
    "php": 0.85,
    "wordpress": 0.90,
    "joomla": 0.80,
    "drupal": 0.70,
    "asp.net": 0.55,
    "java": 0.60,
    "spring": 0.55,
    "django": 0.40,
    "flask": 0.50,
    "rails": 0.50,
    "express": 0.55,
    "node": 0.55,
    "nginx": 0.30,
    "apache": 0.45,
    "graphql": 0.65,
    "rest": 0.50,
}

# Specialist roles that handle chained exploitation after auth bypass
AUTH_CHAIN_ROLES = {"SQL_INJECTION", "API_ABUSE", "IDOR", "SSRF", "BUSINESS_LOGIC"}

# Pile-up threshold — more than this many agents on one endpoint triggers redirect
PILEUP_THRESHOLD = 3

# Consecutive failure threshold before an agent is considered stuck
STUCK_FAILURE_THRESHOLD = 5

# Minimum technique categories per endpoint before it's considered "covered"
MIN_COVERAGE_CATEGORIES = 3


# ═══════════════════════════════════════════════════════════════════════════
# Data classes
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class AgentDirective:
    """An instruction issued to a specific agent by the meta-strategist."""

    agent_id: str
    directive_type: str  # REDIRECT, CHAIN_OPPORTUNITY, DEPRIORITIZE, INTENSIFY
    target_endpoint: Optional[str] = None
    reason: str = ""
    priority: float = 0.5
    ttl_seconds: int = 300

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str) -> "AgentDirective":
        return cls(**json.loads(raw))


@dataclass
class _AgentSnapshot:
    """Internal snapshot of an agent's last heartbeat."""

    agent_id: str
    current_endpoint: str = ""
    current_technique: str = ""
    findings_count: int = 0
    consecutive_failures: int = 0
    tokens_used: int = 0
    last_seen: float = 0.0
    role: str = ""


# ═══════════════════════════════════════════════════════════════════════════
# EndpointCoverage — tracks which technique categories have been tried
# ═══════════════════════════════════════════════════════════════════════════

class EndpointCoverage:
    """Tracks technique-category coverage per endpoint in Redis."""

    def __init__(self, run_id: str, redis_url: str | None = None):
        self.run_id = run_id
        self._redis: Any = None
        self._init_redis(redis_url)

    # -- Redis bootstrap ------------------------------------------------

    def _init_redis(self, redis_url: str | None) -> None:
        if not REDIS_AVAILABLE:
            logger.warning("EndpointCoverage: redis package not available — running in no-op mode")
            return
        url = redis_url or os.getenv("REDIS_URL", _DEFAULT_REDIS_URL)
        try:
            self._redis = redis.from_url(url, decode_responses=True)
            self._redis.ping()
        except Exception as exc:
            logger.warning("EndpointCoverage: could not connect to Redis (%s) — no-op mode", exc)
            self._redis = None

    # -- Key helpers ----------------------------------------------------

    def _cov_key(self, endpoint: str) -> str:
        return f"coverage:{self.run_id}:{endpoint}"

    # -- Public API -----------------------------------------------------

    def record_technique(self, endpoint: str, technique_category: str, agent_id: str) -> None:
        """Increment the counter for *technique_category* on *endpoint*."""
        if not self._redis:
            return
        try:
            self._redis.hincrby(self._cov_key(endpoint), technique_category, 1)
        except Exception as exc:
            logger.debug("EndpointCoverage.record_technique error: %s", exc)

    def get_coverage(self, endpoint: str) -> Dict[str, int]:
        """Return {category: count} for a single endpoint."""
        if not self._redis:
            return {}
        try:
            raw = self._redis.hgetall(self._cov_key(endpoint))
            return {k: int(v) for k, v in raw.items()}
        except Exception as exc:
            logger.debug("EndpointCoverage.get_coverage error: %s", exc)
            return {}

    def get_uncovered_endpoints(self, min_categories: int = MIN_COVERAGE_CATEGORIES) -> List[str]:
        """Return endpoints that have fewer than *min_categories* distinct categories tested."""
        if not self._redis:
            return []
        uncovered: List[str] = []
        try:
            prefix = f"coverage:{self.run_id}:"
            cursor = "0"
            while True:
                cursor, keys = self._redis.scan(cursor=cursor, match=f"{prefix}*", count=200)
                for key in keys:
                    categories_tested = self._redis.hlen(key)
                    if categories_tested < min_categories:
                        endpoint = key[len(prefix):]
                        uncovered.append(endpoint)
                if cursor == 0 or cursor == "0":
                    break
        except Exception as exc:
            logger.debug("EndpointCoverage.get_uncovered_endpoints error: %s", exc)
        return uncovered

    def get_total_endpoints(self) -> int:
        """Count distinct endpoints tracked for this run."""
        if not self._redis:
            return 0
        total = 0
        try:
            prefix = f"coverage:{self.run_id}:"
            cursor = "0"
            while True:
                cursor, keys = self._redis.scan(cursor=cursor, match=f"{prefix}*", count=200)
                total += len(keys)
                if cursor == 0 or cursor == "0":
                    break
        except Exception as exc:
            logger.debug("EndpointCoverage.get_total_endpoints error: %s", exc)
        return total


# ═══════════════════════════════════════════════════════════════════════════
# MetaStrategist — the main orchestration brain (pure heuristics)
# ═══════════════════════════════════════════════════════════════════════════

class MetaStrategist:
    """Pure-heuristic meta-strategist for the 27-agent swarm.

    Called once per orchestrator poll loop.  Reads heartbeats, detects
    inefficiencies, and publishes per-agent directives to Redis.
    """

    def __init__(self, run_id: str, redis_url: str | None = None):
        self.run_id = run_id
        self._redis: Any = None
        self._agents: Dict[str, _AgentSnapshot] = {}
        self._coverage = EndpointCoverage(run_id, redis_url)
        self._auth_bypass_endpoints: List[str] = []
        self._cycle_count = 0
        self._init_redis(redis_url)

    # -- Redis bootstrap ------------------------------------------------

    def _init_redis(self, redis_url: str | None) -> None:
        if not REDIS_AVAILABLE:
            logger.warning("MetaStrategist: redis package not available — disabled")
            return
        url = redis_url or os.getenv("REDIS_URL", _DEFAULT_REDIS_URL)
        try:
            self._redis = redis.from_url(url, decode_responses=True)
            self._redis.ping()
            logger.info("MetaStrategist: connected to Redis for run %s", self.run_id)
        except Exception as exc:
            logger.warning("MetaStrategist: Redis unavailable (%s) — disabled", exc)
            self._redis = None

    # -- Key helpers ----------------------------------------------------

    def _hb_key(self, agent_id: str) -> str:
        return f"heartbeat:{self.run_id}:{agent_id}"

    def _dir_key(self, agent_id: str) -> str:
        return f"directive:{self.run_id}:{agent_id}"

    # ===================================================================
    # Public API
    # ===================================================================

    def analyze_and_direct(self) -> List[AgentDirective]:
        """Main cycle — analyse agent states and issue directives.

        Returns the list of directives published this cycle (also written
        to Redis so agents can read them independently).
        """
        t0 = time.monotonic()
        self._cycle_count += 1

        # 1. Ingest latest heartbeats
        self.consume_heartbeats()

        if not self._agents:
            return []

        directives: List[AgentDirective] = []

        # 2. Detect pile-ups → REDIRECT
        for endpoint, agent_ids in self._detect_pileups():
            uncovered = self._coverage.get_uncovered_endpoints()
            # Sort agents on this endpoint by findings (ascending) — redirect the least productive
            sorted_agents = sorted(
                agent_ids,
                key=lambda aid: self._agents.get(aid, _AgentSnapshot(agent_id=aid)).findings_count,
            )
            # Keep the top PILEUP_THRESHOLD-1 agents, redirect the rest
            to_redirect = sorted_agents[: len(sorted_agents) - (PILEUP_THRESHOLD - 1)]
            for i, aid in enumerate(to_redirect):
                target = uncovered[i % len(uncovered)] if uncovered else None
                directives.append(AgentDirective(
                    agent_id=aid,
                    directive_type="REDIRECT",
                    target_endpoint=target,
                    reason=f"Pile-up on {endpoint} ({len(agent_ids)} agents) — redirecting least-productive",
                    priority=0.7,
                ))

        # 3. Detect stuck agents → REDIRECT
        already_redirected = {d.agent_id for d in directives}
        for aid in self._detect_stuck_agents():
            if aid in already_redirected:
                continue
            uncovered = self._coverage.get_uncovered_endpoints()
            snap = self._agents.get(aid, _AgentSnapshot(agent_id=aid))
            # Pick an endpoint different from the one the agent is stuck on
            target = None
            for ep in uncovered:
                if ep != snap.current_endpoint:
                    target = ep
                    break
            directives.append(AgentDirective(
                agent_id=aid,
                directive_type="REDIRECT",
                target_endpoint=target,
                reason=f"Agent stuck with {snap.consecutive_failures} consecutive failures on {snap.current_endpoint}",
                priority=0.8,
            ))

        # 4. Detect chain opportunities → CHAIN_OPPORTUNITY
        already_directed = {d.agent_id for d in directives}
        for opp in self._detect_chain_opportunities():
            candidate_id = opp.get("candidate_agent_id", "")
            if candidate_id in already_directed:
                continue
            directives.append(AgentDirective(
                agent_id=candidate_id,
                directive_type="CHAIN_OPPORTUNITY",
                target_endpoint=opp.get("endpoint", ""),
                reason=f"Auth bypass found — chain to authenticated surface ({opp.get('technique', 'unknown')})",
                priority=0.9,
            ))

        # 5. Coverage gaps → REDIRECT idle/low-priority agents
        already_directed = {d.agent_id for d in directives}
        gap_endpoints = self._detect_coverage_gaps()
        if gap_endpoints:
            # Find agents that are not currently directed and have lowest findings
            idle_candidates = [
                aid for aid in self._agents
                if aid not in already_directed
            ]
            idle_candidates.sort(
                key=lambda aid: self._agents[aid].findings_count,
            )
            for i, aid in enumerate(idle_candidates[: len(gap_endpoints)]):
                directives.append(AgentDirective(
                    agent_id=aid,
                    directive_type="REDIRECT",
                    target_endpoint=gap_endpoints[i],
                    reason=f"Coverage gap — endpoint {gap_endpoints[i]} has <{MIN_COVERAGE_CATEGORIES} technique categories",
                    priority=0.5,
                ))

        # 6. Publish directives to Redis
        self._publish_directives(directives)

        elapsed_ms = (time.monotonic() - t0) * 1000
        if directives:
            logger.info(
                "MetaStrategist cycle %d: issued %d directives in %.1fms",
                self._cycle_count, len(directives), elapsed_ms,
            )
        else:
            logger.debug("MetaStrategist cycle %d: no directives (%.1fms)", self._cycle_count, elapsed_ms)

        return directives

    def consume_heartbeats(self) -> None:
        """Read all agent heartbeats from Redis and update internal snapshot map."""
        if not self._redis:
            return
        try:
            prefix = f"heartbeat:{self.run_id}:"
            cursor = "0"
            while True:
                cursor, keys = self._redis.scan(cursor=cursor, match=f"{prefix}*", count=200)
                for key in keys:
                    agent_id = key[len(prefix):]
                    raw = self._redis.hgetall(key)
                    if not raw:
                        continue
                    self._agents[agent_id] = _AgentSnapshot(
                        agent_id=agent_id,
                        current_endpoint=raw.get("current_endpoint", ""),
                        current_technique=raw.get("current_technique", ""),
                        findings_count=int(raw.get("findings_count", 0)),
                        consecutive_failures=int(raw.get("consecutive_failures", 0)),
                        tokens_used=int(raw.get("tokens_used", 0)),
                        last_seen=float(raw.get("last_seen", 0)),
                        role=raw.get("role", ""),
                    )
                    # Track auth bypass findings for chain detection
                    technique = raw.get("current_technique", "")
                    if "auth_bypass" in technique.lower() and int(raw.get("findings_count", 0)) > 0:
                        ep = raw.get("current_endpoint", "")
                        if ep and ep not in self._auth_bypass_endpoints:
                            self._auth_bypass_endpoints.append(ep)
                if cursor == 0 or cursor == "0":
                    break
        except Exception as exc:
            logger.warning("MetaStrategist.consume_heartbeats error: %s", exc)

    def get_stats(self) -> Dict:
        """Return a summary dict for observability / logging."""
        total_endpoints = self._coverage.get_total_endpoints()
        uncovered = self._coverage.get_uncovered_endpoints()
        total_findings = sum(a.findings_count for a in self._agents.values())
        stuck = self._detect_stuck_agents()
        pileups = self._detect_pileups()
        return {
            "run_id": self.run_id,
            "cycle_count": self._cycle_count,
            "active_agents": len(self._agents),
            "total_endpoints": total_endpoints,
            "uncovered_endpoints": len(uncovered),
            "total_findings": total_findings,
            "stuck_agents": len(stuck),
            "pileup_count": len(pileups),
            "auth_bypass_endpoints": len(self._auth_bypass_endpoints),
        }

    # ===================================================================
    # Detection heuristics
    # ===================================================================

    def _detect_coverage_gaps(self) -> List[str]:
        """Return endpoints with fewer than MIN_COVERAGE_CATEGORIES technique categories tried."""
        return self._coverage.get_uncovered_endpoints(min_categories=MIN_COVERAGE_CATEGORIES)

    def _detect_pileups(self) -> List[Tuple[str, List[str]]]:
        """Return (endpoint, [agent_ids]) tuples where 3+ agents share an endpoint."""
        endpoint_agents: Dict[str, List[str]] = {}
        for snap in self._agents.values():
            if not snap.current_endpoint:
                continue
            endpoint_agents.setdefault(snap.current_endpoint, []).append(snap.agent_id)

        return [
            (ep, aids)
            for ep, aids in endpoint_agents.items()
            if len(aids) >= PILEUP_THRESHOLD
        ]

    def _detect_stuck_agents(self) -> List[str]:
        """Return agent_ids with STUCK_FAILURE_THRESHOLD+ consecutive failures."""
        return [
            snap.agent_id
            for snap in self._agents.values()
            if snap.consecutive_failures >= STUCK_FAILURE_THRESHOLD
        ]

    def _detect_chain_opportunities(self) -> List[Dict]:
        """Detect cases where an auth bypass was found and specialist agents
        should be redirected to exploit the newly-accessible authenticated surface.

        Returns a list of dicts with keys: endpoint, technique, candidate_agent_id.
        """
        if not self._auth_bypass_endpoints:
            return []

        opportunities: List[Dict] = []
        # Find agents whose role qualifies for post-auth exploitation
        for snap in self._agents.values():
            role_upper = snap.role.upper()
            if role_upper not in AUTH_CHAIN_ROLES:
                continue
            # Only suggest if the agent is NOT already on an auth-bypass endpoint
            if snap.current_endpoint in self._auth_bypass_endpoints:
                continue
            # Pick the first auth-bypass endpoint the agent hasn't visited
            for ep in self._auth_bypass_endpoints:
                if ep != snap.current_endpoint:
                    opportunities.append({
                        "endpoint": ep,
                        "technique": "auth_bypass_chain",
                        "candidate_agent_id": snap.agent_id,
                    })
                    break  # one opportunity per agent per cycle

        return opportunities

    def _score_endpoint_priority(self, endpoint: str) -> float:
        """Score an endpoint by novelty (inverse coverage) × tech-stack likelihood.

        Returns a float in [0, 1].
        """
        # Novelty: fewer categories tested → higher novelty
        coverage = self._coverage.get_coverage(endpoint)
        categories_tested = len(coverage)
        max_categories = len(TECHNIQUE_CATEGORIES)
        novelty = 1.0 - (categories_tested / max_categories) if max_categories else 0.5

        # Tech-stack likelihood: match endpoint text against known tech keywords
        tech_score = 0.5  # default neutral
        ep_lower = endpoint.lower()
        for keyword, likelihood in TECH_VULN_LIKELIHOOD.items():
            if keyword in ep_lower:
                tech_score = max(tech_score, likelihood)

        # Also check if we have a tech hint from any agent heartbeat
        for snap in self._agents.values():
            if snap.current_endpoint == endpoint and snap.current_technique:
                tech_lower = snap.current_technique.lower()
                for keyword, likelihood in TECH_VULN_LIKELIHOOD.items():
                    if keyword in tech_lower:
                        tech_score = max(tech_score, likelihood)

        return round(novelty * tech_score, 3)

    # ===================================================================
    # Directive publishing
    # ===================================================================

    def _publish_directives(self, directives: List[AgentDirective]) -> None:
        """Write directives to Redis with TTL so agents pick them up."""
        if not self._redis or not directives:
            return
        try:
            pipe = self._redis.pipeline(transaction=False)
            for d in directives:
                key = self._dir_key(d.agent_id)
                pipe.set(key, d.to_json(), ex=d.ttl_seconds)
            pipe.execute()
        except Exception as exc:
            logger.warning("MetaStrategist._publish_directives error: %s", exc)
