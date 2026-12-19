"""
Technique Graph — Directed graph tracking technique lineage within a run.

Each node is a technique attempt (original or adapted). Edges connect
parent → child adaptations. Successful techniques are indexed per-endpoint
so agents can reuse working approaches and avoid known dead paths.

Storage: Redis hashes and sets during the run (hot path).
Post-run: persisted to technique_nodes / technique_edges tables.

Key patterns:
- tech_graph:{run_id}:nodes:{technique_id}   → Hash (node data)
- tech_graph:{run_id}:edges:{from_id}        → Set of "to_id:reason"
- tech_graph:{run_id}:ep:{endpoint_hash}:ok  → Set of successful technique IDs
- tech_graph:{run_id}:ep:{endpoint_hash}:fail → Set of failed technique IDs
"""
import hashlib
import json
import logging
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)

_TTL_SECONDS = 7200  # 2 hours — same as IntelligenceStore


@dataclass
class TechniqueNode:
    """A single technique attempt in the graph."""

    technique_id: str = ""
    action_type: str = ""           # browser, cli_tool, analyze, research
    command_id: Optional[str] = None
    target_endpoint: str = ""
    params_hash: str = ""           # SHA-256 of serialized params (dedup key)
    success: bool = False
    failure_class: Optional[str] = None
    agent_id: str = ""
    run_id: str = ""
    parent_id: Optional[str] = None  # parent technique (if adaptation)
    adaptation_round: int = 0
    validation_outcome: Optional[str] = None  # VALIDATED, FALSE_POSITIVE, None
    confidence: float = 0.0
    created_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


def _endpoint_hash(endpoint: str) -> str:
    """Short hash for endpoint key segments."""
    return hashlib.sha256(endpoint.encode()).hexdigest()[:16]


def _params_hash(params: Dict[str, Any]) -> str:
    """Hash action parameters for dedup."""
    raw = json.dumps(params, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


class TechniqueGraph:
    """Directed graph of technique attempts stored in Redis.

    Used by:
    - Agents: query successful techniques for an endpoint, avoid dead paths
    - Orchestrator: update validation outcomes, extract analytics
    - BypassPropagator: identify successful adaptations for broadcast
    """

    def __init__(self, redis_client=None, run_id: str = ""):
        self._redis = redis_client
        self._run_id = run_id
        # Local fallback cache when Redis unavailable
        self._local_nodes: Dict[str, TechniqueNode] = {}
        self._local_edges: Dict[str, Set[str]] = {}  # from_id → set of "to_id:reason"
        self._local_ep_ok: Dict[str, Set[str]] = {}
        self._local_ep_fail: Dict[str, Set[str]] = {}

    # ── Node operations ──

    def add_node(self, node: TechniqueNode) -> None:
        """Add or update a technique node."""
        self._local_nodes[node.technique_id] = node

        if not self._redis:
            return

        key = f"tech_graph:{self._run_id}:nodes:{node.technique_id}"
        try:
            self._redis.hset(key, mapping={
                k: json.dumps(v, default=str) if isinstance(v, (dict, list)) else str(v)
                for k, v in node.to_dict().items()
            })
            self._redis.expire(key, _TTL_SECONDS)
        except Exception as e:
            logger.debug("TechniqueGraph.add_node Redis error: %s", e)

        # Index by endpoint success/failure
        ep_hash = _endpoint_hash(node.target_endpoint)
        if node.success:
            self._add_to_set(
                f"tech_graph:{self._run_id}:ep:{ep_hash}:ok",
                node.technique_id,
            )
        else:
            self._add_to_set(
                f"tech_graph:{self._run_id}:ep:{ep_hash}:fail",
                node.technique_id,
            )

    def add_edge(self, from_id: str, to_id: str, reason: str = "adaptation") -> None:
        """Add a directed edge from parent → child technique."""
        edge_val = f"{to_id}:{reason}"

        if from_id not in self._local_edges:
            self._local_edges[from_id] = set()
        self._local_edges[from_id].add(edge_val)

        if not self._redis:
            return

        key = f"tech_graph:{self._run_id}:edges:{from_id}"
        try:
            self._redis.sadd(key, edge_val)
            self._redis.expire(key, _TTL_SECONDS)
        except Exception as e:
            logger.debug("TechniqueGraph.add_edge Redis error: %s", e)

    def get_node(self, technique_id: str) -> Optional[TechniqueNode]:
        """Get a technique node by ID."""
        # Local cache first
        if technique_id in self._local_nodes:
            return self._local_nodes[technique_id]

        if not self._redis:
            return None

        key = f"tech_graph:{self._run_id}:nodes:{technique_id}"
        try:
            data = self._redis.hgetall(key)
            if data:
                node = TechniqueNode(
                    technique_id=data.get("technique_id", technique_id),
                    action_type=data.get("action_type", ""),
                    command_id=data.get("command_id"),
                    target_endpoint=data.get("target_endpoint", ""),
                    params_hash=data.get("params_hash", ""),
                    success=data.get("success", "False").lower() == "true",
                    failure_class=data.get("failure_class"),
                    agent_id=data.get("agent_id", ""),
                    run_id=data.get("run_id", self._run_id),
                    parent_id=data.get("parent_id"),
                    adaptation_round=int(data.get("adaptation_round", 0)),
                    validation_outcome=data.get("validation_outcome"),
                    confidence=float(data.get("confidence", 0)),
                    created_at=data.get("created_at", ""),
                )
                self._local_nodes[technique_id] = node
                return node
        except Exception as e:
            logger.debug("TechniqueGraph.get_node Redis error: %s", e)
        return None

    # ── Endpoint queries ──

    def get_successful_for_endpoint(self, endpoint: str) -> List[TechniqueNode]:
        """Get all successful technique nodes for an endpoint."""
        ep_hash = _endpoint_hash(endpoint)
        ids = self._get_set(f"tech_graph:{self._run_id}:ep:{ep_hash}:ok")
        nodes = []
        for tid in ids:
            node = self.get_node(tid)
            if node:
                nodes.append(node)
        return nodes

    def get_failed_for_endpoint(self, endpoint: str) -> List[TechniqueNode]:
        """Get all failed technique nodes for an endpoint."""
        ep_hash = _endpoint_hash(endpoint)
        ids = self._get_set(f"tech_graph:{self._run_id}:ep:{ep_hash}:fail")
        nodes = []
        for tid in ids:
            node = self.get_node(tid)
            if node:
                nodes.append(node)
        return nodes

    def get_adaptation_chain(self, technique_id: str) -> List[TechniqueNode]:
        """Walk the graph from a technique back to its root."""
        chain = []
        seen = set()
        current_id = technique_id

        while current_id and current_id not in seen:
            seen.add(current_id)
            node = self.get_node(current_id)
            if not node:
                break
            chain.append(node)
            current_id = node.parent_id

        chain.reverse()  # root → leaf order
        return chain

    def get_dead_paths(self, endpoint: str, min_depth: int = 2) -> List[List[str]]:
        """Find failed adaptation chains (dead ends to avoid).

        Returns lists of technique_ids that represent failed adaptation sequences.
        """
        failed = self.get_failed_for_endpoint(endpoint)
        dead_paths = []

        for node in failed:
            chain = self.get_adaptation_chain(node.technique_id)
            if len(chain) >= min_depth and not chain[-1].success:
                dead_paths.append([n.technique_id for n in chain])

        return dead_paths

    # ── Validation feedback ──

    def update_validation_outcome(
        self, technique_id: str, outcome: str
    ) -> None:
        """Update a node with validator feedback (VALIDATED or FALSE_POSITIVE)."""
        node = self.get_node(technique_id)
        if node:
            node.validation_outcome = outcome
            self.add_node(node)  # re-persist

    # ── Analytics ──

    def get_stats(self) -> Dict[str, Any]:
        """Get graph statistics for analytics."""
        total = len(self._local_nodes)
        successful = sum(1 for n in self._local_nodes.values() if n.success)
        adapted = sum(1 for n in self._local_nodes.values() if n.adaptation_round > 0)
        validated = sum(
            1 for n in self._local_nodes.values()
            if n.validation_outcome == "VALIDATED"
        )
        false_positive = sum(
            1 for n in self._local_nodes.values()
            if n.validation_outcome == "FALSE_POSITIVE"
        )

        return {
            "total_nodes": total,
            "successful": successful,
            "failed": total - successful,
            "adapted": adapted,
            "validated": validated,
            "false_positive": false_positive,
            "adaptation_success_rate": (
                successful / adapted if adapted > 0 else 0.0
            ),
        }

    def get_all_nodes(self) -> List[TechniqueNode]:
        """Get all nodes (for persistence on run completion)."""
        return list(self._local_nodes.values())

    def get_all_edges(self) -> List[Dict[str, str]]:
        """Get all edges (for persistence on run completion)."""
        edges = []
        for from_id, targets in self._local_edges.items():
            for edge_val in targets:
                parts = edge_val.split(":", 1)
                to_id = parts[0]
                reason = parts[1] if len(parts) > 1 else "adaptation"
                edges.append({
                    "from_technique": from_id,
                    "to_technique": to_id,
                    "reason": reason,
                })
        return edges

    def load_from_redis(self) -> int:
        """Load all nodes and edges from Redis into local cache.

        Call this before get_all_nodes()/get_all_edges() when the orchestrator
        needs to persist graphs that agents wrote directly to Redis.
        Returns the number of nodes loaded.
        """
        if not self._redis:
            return 0

        loaded = 0
        try:
            cursor = 0
            node_prefix = f"tech_graph:{self._run_id}:nodes:"
            while True:
                cursor, keys = self._redis.scan(cursor, match=node_prefix + "*", count=500)
                for key in keys:
                    try:
                        data = self._redis.hgetall(key)
                        if not data:
                            continue
                        decoded = {}
                        for k, v in data.items():
                            k_str = k.decode() if isinstance(k, bytes) else k
                            v_str = v.decode() if isinstance(v, bytes) else v
                            if v_str.lower() == "true":
                                decoded[k_str] = True
                            elif v_str.lower() == "false":
                                decoded[k_str] = False
                            elif v_str.replace(".", "", 1).replace("-", "", 1).isdigit():
                                try:
                                    decoded[k_str] = int(v_str) if "." not in v_str else float(v_str)
                                except ValueError:
                                    decoded[k_str] = v_str
                            else:
                                decoded[k_str] = v_str
                        node = TechniqueNode(**{
                            k: v for k, v in decoded.items()
                            if k in TechniqueNode.__dataclass_fields__
                        })
                        self._local_nodes[node.technique_id] = node
                        loaded += 1
                    except Exception as e:
                        logger.debug("Failed to parse node %s: %s", key, e)
                if cursor == 0:
                    break

            edge_prefix = f"tech_graph:{self._run_id}:edges:"
            cursor = 0
            while True:
                cursor, keys = self._redis.scan(cursor, match=edge_prefix + "*", count=500)
                for key in keys:
                    try:
                        from_id = (key.decode() if isinstance(key, bytes) else key).split(":")[-1]
                        members = self._redis.smembers(key)
                        edge_set = set()
                        for m in members:
                            edge_set.add(m.decode() if isinstance(m, bytes) else m)
                        if edge_set:
                            self._local_edges[from_id] = edge_set
                    except Exception as e:
                        logger.debug("Failed to parse edges %s: %s", key, e)
                if cursor == 0:
                    break

        except Exception as e:
            logger.warning("load_from_redis failed: %s", e)

        return loaded

    # ── Helpers ──

    def _add_to_set(self, key: str, value: str) -> None:
        """Add value to a Redis set with TTL."""
        if not self._redis:
            return
        try:
            self._redis.sadd(key, value)
            self._redis.expire(key, _TTL_SECONDS)
        except Exception as e:
            logger.debug("TechniqueGraph._add_to_set error: %s", e)

    def _get_set(self, key: str) -> Set[str]:
        """Get members of a Redis set."""
        if not self._redis:
            # Fall back to local index
            return set()
        try:
            return self._redis.smembers(key) or set()
        except Exception as e:
            logger.debug("TechniqueGraph._get_set error: %s", e)
            return set()

    @classmethod
    def from_etr(cls, etr_data: Dict[str, Any]) -> TechniqueNode:
        """Create a TechniqueNode from an ETR dict."""
        return TechniqueNode(
            technique_id=etr_data.get("technique_id", etr_data.get("etr_id", "")),
            action_type=etr_data.get("action_type", ""),
            command_id=etr_data.get("command_id"),
            target_endpoint=etr_data.get("target_endpoint", ""),
            params_hash=_params_hash(etr_data.get("parameters", {})),
            success=etr_data.get("success", False),
            failure_class=etr_data.get("failure_class"),
            agent_id=etr_data.get("agent_id", ""),
            run_id=etr_data.get("run_id", ""),
            parent_id=etr_data.get("parent_etr_id"),
            adaptation_round=int(etr_data.get("adaptation_round", 0)),
            created_at=etr_data.get("timestamp", ""),
        )
