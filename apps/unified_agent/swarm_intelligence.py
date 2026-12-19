"""
Swarm Intelligence — Pheromone Trail System for Multi-Agent Convergence.

Inspired by ant colony optimization. When an agent observes an interesting
signal (non-trivial response, partial vulnerability, auth anomaly), it
deposits a "pheromone" on that endpoint + attack vector. Other agents
reading the pheromone map see which areas of the attack surface are
generating the most interest across the swarm.

When 3+ independent agents deposit pheromone on the same endpoint,
a convergence event fires — triggering specialist sub-agents to
concentrate force on the hotspot.

Storage: Redis sorted sets with TTL-based exponential decay.

Key schema:
    pheromone:{run_id}           — ZSET of "endpoint::vector" → score
    pheromone:{run_id}:meta:{hash} — HASH with deposited_by, timestamps, details
    pheromone:{run_id}:coverage  — HSET of "endpoint::vector" → agent_count
    pheromone:{run_id}:agents    — HSET of "endpoint::vector" → comma-sep agent IDs

Decay model:
    effective_strength = raw_strength * 2^(-(now - deposit_time) / half_life)

Half-life default: 300 seconds (5 minutes). After ~15 minutes a trail
is effectively invisible (1/8th original strength), preventing stale
convergence on already-explored areas.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class PheromoneTrail:
    """A single pheromone deposit on an endpoint + attack vector."""
    endpoint: str = ""
    attack_vector: str = ""
    signal_strength: float = 0.0
    deposited_by: str = ""           # agent_id
    timestamp: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)  # response code, headers, etc.

    @property
    def trail_key(self) -> str:
        """Canonical key for this endpoint + vector combination."""
        return f"{self.endpoint}::{self.attack_vector}"

    def effective_strength(self, now: float = 0.0, half_life: float = 300.0) -> float:
        """Strength after exponential decay."""
        if now <= 0:
            now = time.time()
        age = max(0.0, now - self.timestamp)
        return self.signal_strength * math.pow(2.0, -age / half_life)


@dataclass
class PheromoneHotspot:
    """An area where multiple agents have converged."""
    endpoint: str = ""
    attack_vector: str = ""
    combined_strength: float = 0.0
    agent_count: int = 0
    agent_ids: List[str] = field(default_factory=list)
    latest_timestamp: float = 0.0
    details: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class SwarmCoverage:
    """Coverage analysis of the attack surface."""
    total_endpoints_known: int = 0
    endpoints_with_pheromone: int = 0
    vectors_explored: int = 0
    under_explored_endpoints: List[str] = field(default_factory=list)
    under_explored_vectors: List[str] = field(default_factory=list)
    coverage_ratio: float = 0.0
    hotspot_count: int = 0
    cold_spots: List[str] = field(default_factory=list)  # endpoints with 0 pheromone


@dataclass
class ConvergenceEvent:
    """Fired when 3+ agents independently hit the same endpoint."""
    endpoint: str = ""
    attack_vector: str = ""
    combined_strength: float = 0.0
    agent_ids: List[str] = field(default_factory=list)
    recommended_specialists: List[str] = field(default_factory=list)
    timestamp: float = 0.0


# ---------------------------------------------------------------------------
# Specialist recommendation based on attack vector
# ---------------------------------------------------------------------------

_VECTOR_TO_SPECIALISTS: Dict[str, List[str]] = {
    "sqli": ["inject.sqlmap", "inject.nosqlmap", "browser.fuzz_params"],
    "xss": ["xss.dalfox", "browser.fuzz_params", "browser.extract"],
    "ssrf": ["browser.fuzz_params", "scan.nuclei", "cloud.ec2_imds"],
    "auth_bypass": ["auth.jwt_tool", "auth.jwt_attack", "browser.intercept"],
    "idor": ["browser.intercept", "browser.fuzz_params", "fuzz.mass_assign"],
    "rce": ["inject.commix", "scan.nuclei", "browser.fuzz_params"],
    "ssti": ["browser.fuzz_params", "scan.nuclei", "browser.extract"],
    "path_traversal": ["scan.nuclei", "browser.fuzz_params", "inject.commix"],
    "file_upload": ["browser.fill_form", "browser.submit", "scan.nuclei"],
    "information_disclosure": ["scan.nuclei", "recon.source_maps", "secret.trufflehog"],
    "open_redirect": ["browser.navigate", "browser.fuzz_params", "scan.nuclei"],
    "csrf": ["browser.intercept", "browser.submit", "browser.fuzz_params"],
    "xxe": ["browser.fuzz_params", "scan.nuclei", "browser.intercept"],
    "deserialization": ["scan.nuclei", "browser.fuzz_params", "inject.commix"],
    "race_condition": ["race.parallel_flood", "race.timing_probe", "browser.intercept"],
    "cache_poisoning": ["cache.poison_probe", "cache.unkeyed_headers", "browser.intercept"],
    "prototype_pollution": ["exploit.proto_pollution", "browser.fuzz_params", "browser.extract"],
    "jwt_bypass": ["auth.jwt_tool", "auth.jwt_attack", "browser.intercept"],
    "graphql": ["browser.fuzz_params", "browser.extract", "browser.intercept"],
}

# All known attack vectors for coverage analysis
ALL_ATTACK_VECTORS: List[str] = [
    "sqli", "xss", "ssrf", "auth_bypass", "idor", "rce", "ssti",
    "path_traversal", "file_upload", "information_disclosure",
    "open_redirect", "csrf", "xxe", "deserialization", "race_condition",
    "cache_poisoning", "prototype_pollution", "jwt_bypass", "graphql",
    "command_injection", "nosql_injection", "credential_exposure",
    "privilege_escalation", "cors_misconfig", "subdomain_takeover",
]


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class SwarmIntelligence:
    """
    Pheromone-based swarm intelligence for multi-agent convergence.

    Each agent deposits pheromone when it observes interesting signals.
    The swarm reads the collective pheromone map to converge on
    promising attack surfaces and avoid already-exhausted areas.

    All state is stored in Redis for real-time cross-agent visibility.
    Falls back to in-memory dict if Redis is unavailable.
    """

    def __init__(
        self,
        run_id: str,
        agent_id: str,
        redis_client: Any = None,
        half_life_s: float = 300.0,
        convergence_threshold: int = 3,
    ):
        self.run_id = run_id
        self.agent_id = agent_id
        self._redis = redis_client
        self.half_life_s = half_life_s
        self.convergence_threshold = convergence_threshold

        # Redis key prefixes
        self._pheromone_key = f"pheromone:{run_id}"
        self._meta_prefix = f"pheromone:{run_id}:meta"
        self._coverage_key = f"pheromone:{run_id}:coverage"
        self._agents_key = f"pheromone:{run_id}:agents"
        self._convergence_key = f"pheromone:{run_id}:convergence"

        # Fallback in-memory storage (single-agent mode)
        self._local_trails: Dict[str, List[PheromoneTrail]] = {}
        self._local_agent_sets: Dict[str, Set[str]] = {}

        # Known endpoints (populated by agent recon/enum results)
        self._known_endpoints: Set[str] = set()

        # Track which convergence events we already fired
        self._fired_convergences: Set[str] = set()

        logger.info(
            "SwarmIntelligence initialized: run_id=%s agent_id=%s half_life=%.0fs",
            run_id, agent_id, half_life_s,
        )

    # -----------------------------------------------------------------------
    # Public: deposit pheromone
    # -----------------------------------------------------------------------

    def deposit_pheromone(
        self,
        endpoint: str,
        vector: str,
        strength: float,
        details: Optional[Dict[str, Any]] = None,
    ) -> PheromoneTrail:
        """
        Deposit pheromone on an endpoint + attack vector.

        Called when an agent gets an interesting response (not 404/WAF block).
        Strength should be proportional to the curiosity/reward score:
            0.0-0.3: mild interest (unusual response code)
            0.3-0.6: moderate interest (error leak, partial injection)
            0.6-1.0: strong interest (confirmed vuln signal, auth anomaly)

        Parameters
        ----------
        endpoint : str
            The URL or endpoint path.
        vector : str
            Attack vector category (e.g. "sqli", "xss", "idor").
        strength : float
            Signal strength, 0.0 to 1.0.
        details : dict, optional
            Additional context (response code, headers, error text).

        Returns
        -------
        PheromoneTrail that was deposited.
        """
        strength = max(0.0, min(1.0, strength))
        now = time.time()

        trail = PheromoneTrail(
            endpoint=endpoint,
            attack_vector=vector,
            signal_strength=strength,
            deposited_by=self.agent_id,
            timestamp=now,
            details=details or {},
        )

        trail_key = trail.trail_key
        self._known_endpoints.add(endpoint)

        if self._redis:
            try:
                # Add to sorted set (cumulative score)
                self._redis.zincrby(self._pheromone_key, strength, trail_key)
                self._redis.expire(self._pheromone_key, 1800)  # 30 min TTL

                # Store metadata
                meta_hash = hashlib.md5(
                    f"{trail_key}:{self.agent_id}:{now}".encode()
                ).hexdigest()[:12]
                meta_key = f"{self._meta_prefix}:{meta_hash}"
                self._redis.hset(meta_key, mapping={
                    "endpoint": endpoint,
                    "vector": vector,
                    "strength": str(strength),
                    "agent_id": self.agent_id,
                    "timestamp": str(now),
                    "details": json.dumps(details or {}),
                })
                self._redis.expire(meta_key, 1800)

                # Track unique agents per trail_key
                existing_agents = self._redis.hget(self._agents_key, trail_key) or ""
                agent_set = set(existing_agents.split(",")) if existing_agents else set()
                agent_set.discard("")
                agent_set.add(self.agent_id)
                self._redis.hset(self._agents_key, trail_key, ",".join(agent_set))
                self._redis.hset(self._coverage_key, trail_key, str(len(agent_set)))
                self._redis.expire(self._agents_key, 1800)
                self._redis.expire(self._coverage_key, 1800)

                logger.debug(
                    "Pheromone deposited: %s strength=%.2f agents=%d",
                    trail_key, strength, len(agent_set),
                )
            except Exception as exc:
                logger.debug("Redis pheromone deposit failed: %s", exc)
                self._deposit_local(trail)
        else:
            self._deposit_local(trail)

        return trail

    def _deposit_local(self, trail: PheromoneTrail) -> None:
        """Fallback: store pheromone in local memory."""
        key = trail.trail_key
        if key not in self._local_trails:
            self._local_trails[key] = []
        self._local_trails[key].append(trail)

        if key not in self._local_agent_sets:
            self._local_agent_sets[key] = set()
        self._local_agent_sets[key].add(trail.deposited_by)

    # -----------------------------------------------------------------------
    # Public: read pheromone landscape
    # -----------------------------------------------------------------------

    def read_pheromone_map(self, top_k: int = 20) -> List[PheromoneHotspot]:
        """
        Read the current pheromone landscape with exponential decay applied.

        Returns hotspots sorted by decayed combined strength.
        """
        now = time.time()
        hotspots: List[PheromoneHotspot] = []

        if self._redis:
            try:
                # Get all trail keys and raw scores
                all_trails = self._redis.zrevrangebyscore(
                    self._pheromone_key, "+inf", "0", withscores=True, start=0, num=100
                )
                for trail_key_bytes, raw_score in all_trails:
                    trail_key = trail_key_bytes if isinstance(trail_key_bytes, str) else trail_key_bytes.decode()
                    parts = trail_key.split("::", 1)
                    if len(parts) != 2:
                        continue
                    endpoint, vector = parts

                    # Get agent info
                    agents_str = self._redis.hget(self._agents_key, trail_key) or ""
                    agent_ids = [a for a in agents_str.split(",") if a]

                    # Apply decay based on a rough estimate (raw_score decays implicitly
                    # via deposit times; for exact decay we'd need to read all meta entries.
                    # Approximate: assume average deposit was half_life/2 ago)
                    avg_age_estimate = self.half_life_s / 2.0
                    decay_factor = math.pow(2.0, -avg_age_estimate / self.half_life_s)
                    decayed_strength = raw_score * decay_factor

                    hotspots.append(PheromoneHotspot(
                        endpoint=endpoint,
                        attack_vector=vector,
                        combined_strength=decayed_strength,
                        agent_count=len(agent_ids),
                        agent_ids=agent_ids,
                        latest_timestamp=now,  # approximate
                    ))
            except Exception as exc:
                logger.debug("Redis pheromone read failed: %s", exc)
                hotspots = self._read_local_map(now)
        else:
            hotspots = self._read_local_map(now)

        hotspots.sort(key=lambda h: h.combined_strength, reverse=True)
        return hotspots[:top_k]

    def _read_local_map(self, now: float) -> List[PheromoneHotspot]:
        """Fallback: read from local memory with proper decay."""
        hotspots = []
        for key, trails in self._local_trails.items():
            parts = key.split("::", 1)
            if len(parts) != 2:
                continue
            endpoint, vector = parts

            decayed_total = sum(
                t.effective_strength(now, self.half_life_s) for t in trails
            )
            agent_ids = list(self._local_agent_sets.get(key, set()))
            latest_ts = max((t.timestamp for t in trails), default=0.0)
            details = [t.details for t in trails if t.details]

            hotspots.append(PheromoneHotspot(
                endpoint=endpoint,
                attack_vector=vector,
                combined_strength=decayed_total,
                agent_count=len(agent_ids),
                agent_ids=agent_ids,
                latest_timestamp=latest_ts,
                details=details,
            ))
        return hotspots

    # -----------------------------------------------------------------------
    # Public: convergence detection
    # -----------------------------------------------------------------------

    def suggest_convergence_target(self) -> Optional[ConvergenceEvent]:
        """
        Find hotspot where 3+ agents independently deposited pheromone
        on the same endpoint. Returns the strongest convergence target
        that hasn't been handled yet, or None.

        A convergence event means: multiple independent agents, each
        running their own perception-reasoning loop, all found something
        interesting at the same endpoint. This is a strong signal.
        """
        hotspots = self.read_pheromone_map(top_k=50)

        for hotspot in hotspots:
            if hotspot.agent_count < self.convergence_threshold:
                continue

            convergence_key = f"{hotspot.endpoint}::{hotspot.attack_vector}"
            if convergence_key in self._fired_convergences:
                continue

            # Determine specialist tools for this vector
            specialists = _VECTOR_TO_SPECIALISTS.get(
                hotspot.attack_vector, ["scan.nuclei", "browser.fuzz_params", "browser.intercept"]
            )

            event = ConvergenceEvent(
                endpoint=hotspot.endpoint,
                attack_vector=hotspot.attack_vector,
                combined_strength=hotspot.combined_strength,
                agent_ids=hotspot.agent_ids,
                recommended_specialists=specialists,
                timestamp=time.time(),
            )

            logger.info(
                "CONVERGENCE EVENT: %s [%s] strength=%.2f agents=%d specialists=%s",
                hotspot.endpoint, hotspot.attack_vector,
                hotspot.combined_strength, hotspot.agent_count,
                specialists,
            )
            return event

        return None

    def handle_convergence_event(self, event: ConvergenceEvent) -> List[Dict[str, Any]]:
        """
        Handle a convergence event by generating sub-agent spawn requests.

        Returns a list of sub-agent task descriptors that the orchestrator
        or agent spawner can use to create 3 specialist sub-agents
        focused on the convergence hotspot.

        Each sub-agent gets a different specialist tool/technique from
        the recommended set, ensuring diverse exploitation attempts.
        """
        convergence_key = f"{event.endpoint}::{event.attack_vector}"
        self._fired_convergences.add(convergence_key)

        # Store convergence event in Redis for other agents to see
        if self._redis:
            try:
                event_data = {
                    "endpoint": event.endpoint,
                    "vector": event.attack_vector,
                    "strength": str(event.combined_strength),
                    "agents": ",".join(event.agent_ids),
                    "specialists": ",".join(event.recommended_specialists),
                    "timestamp": str(event.timestamp),
                    "handled_by": self.agent_id,
                }
                self._redis.hset(self._convergence_key, convergence_key, json.dumps(event_data))
                self._redis.expire(self._convergence_key, 1800)
            except Exception as exc:
                logger.debug("Redis convergence store failed: %s", exc)

        # Generate 3 specialist sub-agent tasks
        sub_agent_tasks = []
        specialists = event.recommended_specialists[:3]
        if len(specialists) < 3:
            # Pad with generic tools
            fallbacks = ["browser.fuzz_params", "scan.nuclei", "browser.intercept"]
            for fb in fallbacks:
                if fb not in specialists and len(specialists) < 3:
                    specialists.append(fb)

        for i, tool in enumerate(specialists):
            task = {
                "type": "convergence_specialist",
                "endpoint": event.endpoint,
                "attack_vector": event.attack_vector,
                "primary_tool": tool,
                "convergence_strength": event.combined_strength,
                "agent_evidence": event.agent_ids,
                "sub_agent_index": i,
                "mission": (
                    f"CONVERGENCE TARGET: {event.agent_count} agents independently "
                    f"found signals at {event.endpoint} for {event.attack_vector}. "
                    f"Use {tool} to deeply exploit this target. "
                    f"Combined pheromone strength: {event.combined_strength:.2f}."
                ),
            }
            sub_agent_tasks.append(task)

        logger.info(
            "Convergence handled: spawning %d specialist sub-agents for %s [%s]",
            len(sub_agent_tasks), event.endpoint, event.attack_vector,
        )
        return sub_agent_tasks

    # -----------------------------------------------------------------------
    # Public: coverage analysis
    # -----------------------------------------------------------------------

    def register_endpoints(self, endpoints: List[str]) -> None:
        """Register known endpoints from recon/enumeration for coverage tracking."""
        self._known_endpoints.update(endpoints)

    def calculate_swarm_coverage(self) -> SwarmCoverage:
        """
        Analyze which endpoints and vectors are under-explored by the swarm.

        Returns a coverage report showing:
        - How many known endpoints have pheromone (agents tried them)
        - Which endpoints are "cold spots" (no agent has tried)
        - Which attack vectors are under-represented
        - Overall coverage ratio
        """
        hotspots = self.read_pheromone_map(top_k=200)

        # Endpoints with pheromone
        explored_endpoints: Set[str] = set()
        explored_vectors: Set[str] = set()
        endpoint_vector_pairs: Set[str] = set()

        for h in hotspots:
            explored_endpoints.add(h.endpoint)
            explored_vectors.add(h.attack_vector)
            endpoint_vector_pairs.add(f"{h.endpoint}::{h.attack_vector}")

        # Cold spots: known endpoints with no pheromone at all
        cold_spots = sorted(self._known_endpoints - explored_endpoints)

        # Under-explored vectors: vectors not seen in any pheromone
        under_explored_vectors = sorted(
            set(ALL_ATTACK_VECTORS) - explored_vectors
        )

        # Under-explored endpoints: endpoints with pheromone on < 3 vectors
        under_explored_eps = []
        for ep in explored_endpoints:
            ep_vectors = sum(1 for h in hotspots if h.endpoint == ep)
            if ep_vectors < 3:
                under_explored_eps.append(ep)

        # Coverage ratio
        total_possible = max(len(self._known_endpoints) * len(ALL_ATTACK_VECTORS), 1)
        coverage_ratio = len(endpoint_vector_pairs) / total_possible

        # Count hotspots (convergence-worthy)
        hotspot_count = sum(1 for h in hotspots if h.agent_count >= self.convergence_threshold)

        return SwarmCoverage(
            total_endpoints_known=len(self._known_endpoints),
            endpoints_with_pheromone=len(explored_endpoints),
            vectors_explored=len(explored_vectors),
            under_explored_endpoints=under_explored_eps[:20],
            under_explored_vectors=under_explored_vectors,
            coverage_ratio=round(coverage_ratio, 4),
            hotspot_count=hotspot_count,
            cold_spots=cold_spots[:20],
        )

    # -----------------------------------------------------------------------
    # Utility: format for Cipher prompt injection
    # -----------------------------------------------------------------------

    def format_for_prompt(self, top_k: int = 5) -> str:
        """
        Format top pheromone hotspots as a text block for injection
        into the Cipher LLM planning prompt.

        Returns a compact string describing where the swarm's attention is.
        """
        hotspots = self.read_pheromone_map(top_k=top_k)
        if not hotspots:
            return ""

        lines = ["SWARM PHEROMONE MAP (top signals from other agents):"]
        for i, h in enumerate(hotspots, 1):
            agent_label = f"{h.agent_count} agents" if h.agent_count > 1 else "1 agent"
            convergence_tag = " ** CONVERGENCE **" if h.agent_count >= self.convergence_threshold else ""
            lines.append(
                f"  {i}. [{h.attack_vector}] {h.endpoint} "
                f"— strength={h.combined_strength:.2f} ({agent_label}){convergence_tag}"
            )

        coverage = self.calculate_swarm_coverage()
        if coverage.cold_spots:
            lines.append(f"  COLD SPOTS (unexplored): {', '.join(coverage.cold_spots[:5])}")
        if coverage.under_explored_vectors:
            lines.append(f"  UNDER-EXPLORED VECTORS: {', '.join(coverage.under_explored_vectors[:5])}")

        return "\n".join(lines)
