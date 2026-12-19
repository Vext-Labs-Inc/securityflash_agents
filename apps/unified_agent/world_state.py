"""
World State — Persistent entity graph for cross-agent shared situational awareness.

VEXT runs 27 agents per run against the same target. Each agent discovers endpoints,
parameters, technologies, auth states, etc. WorldState stores these as an entity graph
in Redis so every agent can read what others have found.

Entities are stored in a Redis hash (world:{run_id}:entities).
Edges are stored in a Redis sorted set (world:{run_id}:edges), scored by creation time.
All keys expire after 4 hours (matching typical run lifetime).

Redis chosen over DB because:
- Sub-millisecond reads (agents query every iteration)
- No schema migrations needed for flexible properties
- Automatic TTL cleanup
- Already used for discovery queue and intel sharing
"""
import hashlib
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
    logger.warning("redis package not available — world state will be disabled")

# Valid entity types
ENTITY_TYPES = frozenset({
    "ENDPOINT",
    "PARAMETER",
    "AUTH_STATE",
    "SERVICE",
    "TECHNOLOGY",
    "CREDENTIAL",
})

# Valid edge types
EDGE_TYPES = frozenset({
    "HAS_PARAM",
    "USES_TECH",
    "REQUIRES_AUTH",
    "LINKS_TO",
    "RUNS_SERVICE",
})

# TTL for all world state keys (4 hours)
WORLD_STATE_TTL = 4 * 60 * 60


@dataclass
class WorldEntity:
    """A node in the world state graph."""

    entity_id: str
    entity_type: str  # One of ENTITY_TYPES
    name: str
    properties: Dict[str, Any] = field(default_factory=dict)
    discovered_by: str = ""  # agent_id
    created_at: float = 0.0  # unix timestamp
    confidence: float = 1.0  # 0-1

    def __post_init__(self):
        if self.created_at == 0.0:
            self.created_at = time.time()
        if self.entity_type not in ENTITY_TYPES:
            raise ValueError(
                f"Invalid entity_type '{self.entity_type}', "
                f"must be one of {sorted(ENTITY_TYPES)}"
            )
        self.confidence = max(0.0, min(1.0, self.confidence))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorldEntity":
        return cls(**data)


@dataclass
class WorldEdge:
    """A directed edge between two entities."""

    source_id: str
    target_id: str
    edge_type: str  # One of EDGE_TYPES
    properties: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.edge_type not in EDGE_TYPES:
            raise ValueError(
                f"Invalid edge_type '{self.edge_type}', "
                f"must be one of {sorted(EDGE_TYPES)}"
            )

    @property
    def edge_id(self) -> str:
        """Deterministic ID from source, target, and type."""
        raw = f"{self.source_id}:{self.target_id}:{self.edge_type}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["edge_id"] = self.edge_id
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorldEdge":
        data.pop("edge_id", None)
        return cls(**data)


class WorldState:
    """Redis-backed entity graph shared across all agents in a run.

    Keys:
        world:{run_id}:entities  — Hash: entity_id -> JSON
        world:{run_id}:edges     — Sorted set: JSON -> score (timestamp)
    """

    def __init__(self, run_id: str, redis_url: str = None):
        self.run_id = run_id
        self._redis: Optional[Any] = None
        self._redis_url = redis_url or os.getenv("REDIS_URL", "")
        self._entities_key = f"world:{run_id}:entities"
        self._edges_key = f"world:{run_id}:edges"

    # ------------------------------------------------------------------ #
    # Connection
    # ------------------------------------------------------------------ #

    def _get_redis(self):
        """Lazy Redis connection with error handling."""
        if self._redis is not None:
            return self._redis
        if redis_lib is None:
            logger.warning("redis package not installed — world state disabled")
            return None
        if not self._redis_url:
            logger.warning("REDIS_URL not set — world state disabled")
            return None
        try:
            self._redis = redis_lib.Redis.from_url(
                self._redis_url,
                decode_responses=True,
                socket_connect_timeout=5,
                socket_timeout=5,
            )
            self._redis.ping()
            logger.info("WorldState connected to Redis for run %s", self.run_id)
            return self._redis
        except Exception:
            logger.exception("Failed to connect to Redis for world state")
            self._redis = None
            return None

    def _touch_ttl(self):
        """Refresh TTL on both keys."""
        r = self._get_redis()
        if r is None:
            return
        try:
            r.expire(self._entities_key, WORLD_STATE_TTL)
            r.expire(self._edges_key, WORLD_STATE_TTL)
        except Exception:
            logger.debug("Failed to refresh world state TTL", exc_info=True)

    # ------------------------------------------------------------------ #
    # Entity operations
    # ------------------------------------------------------------------ #

    def add_entity(self, entity: WorldEntity) -> bool:
        """Store an entity. Returns True on success."""
        r = self._get_redis()
        if r is None:
            return False
        try:
            r.hset(self._entities_key, entity.entity_id, json.dumps(entity.to_dict()))
            self._touch_ttl()
            logger.debug("Added entity %s (%s)", entity.entity_id, entity.entity_type)
            return True
        except Exception:
            logger.exception("Failed to add entity %s", entity.entity_id)
            return False

    def get_entity(self, entity_id: str) -> Optional[WorldEntity]:
        """Retrieve a single entity by ID."""
        r = self._get_redis()
        if r is None:
            return None
        try:
            raw = r.hget(self._entities_key, entity_id)
            if raw is None:
                return None
            return WorldEntity.from_dict(json.loads(raw))
        except Exception:
            logger.exception("Failed to get entity %s", entity_id)
            return None

    def get_entities_by_type(self, entity_type: str) -> List[WorldEntity]:
        """Return all entities of a given type."""
        r = self._get_redis()
        if r is None:
            return []
        try:
            all_raw = r.hvals(self._entities_key)
            results = []
            for raw in all_raw:
                data = json.loads(raw)
                if data.get("entity_type") == entity_type:
                    results.append(WorldEntity.from_dict(data))
            return results
        except Exception:
            logger.exception("Failed to get entities by type %s", entity_type)
            return []

    # ------------------------------------------------------------------ #
    # Edge operations
    # ------------------------------------------------------------------ #

    def add_edge(self, edge: WorldEdge) -> bool:
        """Store an edge in the sorted set, scored by current time."""
        r = self._get_redis()
        if r is None:
            return False
        try:
            r.zadd(self._edges_key, {json.dumps(edge.to_dict()): time.time()})
            self._touch_ttl()
            logger.debug(
                "Added edge %s -[%s]-> %s",
                edge.source_id, edge.edge_type, edge.target_id,
            )
            return True
        except Exception:
            logger.exception("Failed to add edge %s", edge.edge_id)
            return False

    def _get_all_edges(self) -> List[WorldEdge]:
        """Return all edges."""
        r = self._get_redis()
        if r is None:
            return []
        try:
            raw_members = r.zrange(self._edges_key, 0, -1)
            edges = []
            for raw in raw_members:
                edges.append(WorldEdge.from_dict(json.loads(raw)))
            return edges
        except Exception:
            logger.exception("Failed to get all edges")
            return []

    def get_neighbors(
        self, entity_id: str
    ) -> List[Tuple[WorldEdge, WorldEntity]]:
        """Return all (edge, entity) pairs where entity_id is source or target."""
        edges = self._get_all_edges()
        results: List[Tuple[WorldEdge, WorldEntity]] = []
        for edge in edges:
            neighbor_id = None
            if edge.source_id == entity_id:
                neighbor_id = edge.target_id
            elif edge.target_id == entity_id:
                neighbor_id = edge.source_id
            if neighbor_id is not None:
                neighbor = self.get_entity(neighbor_id)
                if neighbor is not None:
                    results.append((edge, neighbor))
        return results

    # ------------------------------------------------------------------ #
    # Convenience: record_discovery
    # ------------------------------------------------------------------ #

    def record_discovery(
        self,
        endpoint: str,
        params: List[str] = None,
        tech_stack: List[str] = None,
        auth_state: str = None,
        agent_id: str = "",
    ) -> str:
        """High-level helper to record a discovery event.

        Creates an ENDPOINT entity, plus PARAMETER / TECHNOLOGY / AUTH_STATE
        entities with appropriate edges. Returns the endpoint entity_id.
        """
        ep_id = hashlib.sha256(endpoint.encode()).hexdigest()[:12]
        ep_entity = WorldEntity(
            entity_id=ep_id,
            entity_type="ENDPOINT",
            name=endpoint,
            properties={"url": endpoint},
            discovered_by=agent_id,
            confidence=1.0,
        )
        self.add_entity(ep_entity)

        for param in (params or []):
            param_id = hashlib.sha256(f"{endpoint}:{param}".encode()).hexdigest()[:12]
            param_entity = WorldEntity(
                entity_id=param_id,
                entity_type="PARAMETER",
                name=param,
                properties={"endpoint": endpoint, "param_name": param},
                discovered_by=agent_id,
                confidence=0.9,
            )
            self.add_entity(param_entity)
            self.add_edge(WorldEdge(
                source_id=ep_id,
                target_id=param_id,
                edge_type="HAS_PARAM",
            ))

        for tech in (tech_stack or []):
            tech_id = hashlib.sha256(f"tech:{tech}".encode()).hexdigest()[:12]
            tech_entity = WorldEntity(
                entity_id=tech_id,
                entity_type="TECHNOLOGY",
                name=tech,
                properties={"technology": tech},
                discovered_by=agent_id,
                confidence=0.8,
            )
            self.add_entity(tech_entity)
            self.add_edge(WorldEdge(
                source_id=ep_id,
                target_id=tech_id,
                edge_type="USES_TECH",
            ))

        if auth_state:
            auth_id = hashlib.sha256(f"auth:{auth_state}".encode()).hexdigest()[:12]
            auth_entity = WorldEntity(
                entity_id=auth_id,
                entity_type="AUTH_STATE",
                name=auth_state,
                properties={"state": auth_state},
                discovered_by=agent_id,
                confidence=0.85,
            )
            self.add_entity(auth_entity)
            self.add_edge(WorldEdge(
                source_id=ep_id,
                target_id=auth_id,
                edge_type="REQUIRES_AUTH",
            ))

        return ep_id

    # ------------------------------------------------------------------ #
    # Stats and summaries
    # ------------------------------------------------------------------ #

    def entity_count(self) -> int:
        """Number of entities in the graph."""
        r = self._get_redis()
        if r is None:
            return 0
        try:
            return r.hlen(self._entities_key)
        except Exception:
            logger.debug("Failed to get entity count", exc_info=True)
            return 0

    def edge_count(self) -> int:
        """Number of edges in the graph."""
        r = self._get_redis()
        if r is None:
            return 0
        try:
            return r.zcard(self._edges_key)
        except Exception:
            logger.debug("Failed to get edge count", exc_info=True)
            return 0

    def get_stats(self) -> Dict[str, Any]:
        """Return graph statistics."""
        r = self._get_redis()
        if r is None:
            return {"entities": 0, "edges": 0, "by_type": {}}
        try:
            all_raw = r.hvals(self._entities_key)
            by_type: Dict[str, int] = {}
            for raw in all_raw:
                data = json.loads(raw)
                etype = data.get("entity_type", "UNKNOWN")
                by_type[etype] = by_type.get(etype, 0) + 1
            return {
                "entities": len(all_raw),
                "edges": self.edge_count(),
                "by_type": by_type,
            }
        except Exception:
            logger.exception("Failed to get world state stats")
            return {"entities": 0, "edges": 0, "by_type": {}}

    def get_summary(self, max_tokens: int = 500) -> str:
        """Compact text summary for LLM context injection.

        Lists endpoints by depth, tech stack, auth states.
        Truncates to roughly max_tokens characters (1 token ~ 4 chars).
        """
        r = self._get_redis()
        if r is None:
            return "[World state unavailable]"

        try:
            all_raw = r.hvals(self._entities_key)
            if not all_raw:
                return "[No discoveries yet]"

            entities_by_type: Dict[str, List[WorldEntity]] = {}
            for raw in all_raw:
                entity = WorldEntity.from_dict(json.loads(raw))
                entities_by_type.setdefault(entity.entity_type, []).append(entity)

            max_chars = max_tokens * 4
            lines: List[str] = []
            lines.append(f"World State ({len(all_raw)} entities, {self.edge_count()} edges):")

            # Endpoints — most important, list first
            endpoints = entities_by_type.get("ENDPOINT", [])
            if endpoints:
                lines.append(f"\nEndpoints ({len(endpoints)}):")
                for ep in sorted(endpoints, key=lambda e: e.created_at)[:30]:
                    lines.append(f"  - {ep.name}")

            # Tech stack
            techs = entities_by_type.get("TECHNOLOGY", [])
            if techs:
                tech_names = sorted({t.name for t in techs})
                lines.append(f"\nTech stack: {', '.join(tech_names[:15])}")

            # Auth states
            auths = entities_by_type.get("AUTH_STATE", [])
            if auths:
                auth_names = sorted({a.name for a in auths})
                lines.append(f"\nAuth states: {', '.join(auth_names[:10])}")

            # Parameters — summarize count only to save tokens
            params = entities_by_type.get("PARAMETER", [])
            if params:
                lines.append(f"\nParameters discovered: {len(params)}")

            # Services
            services = entities_by_type.get("SERVICE", [])
            if services:
                svc_names = sorted({s.name for s in services})
                lines.append(f"\nServices: {', '.join(svc_names[:10])}")

            # Credentials — mention count only, never leak values
            creds = entities_by_type.get("CREDENTIAL", [])
            if creds:
                lines.append(f"\nCredentials found: {len(creds)}")

            summary = "\n".join(lines)
            if len(summary) > max_chars:
                summary = summary[:max_chars - 3] + "..."
            return summary

        except Exception:
            logger.exception("Failed to build world state summary")
            return "[World state summary error]"
