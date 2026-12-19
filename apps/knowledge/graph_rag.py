"""
VEXT Brain - GraphRAG

Bridges the technique graph (Redis-backed) with RAG retrieval to enable
graph-augmented knowledge retrieval. Instead of only returning vector-similar
documents, GraphRAG traverses successful attack paths from the technique
graph and combines them with CVE/exploit knowledge and operational memory.

Knowledge sources:
  1. Technique graph   - successful techniques for similar endpoints (Redis)
  2. Vulnerability KB  - CVE / exploit-db semantic search (pgvector)
  3. Operational memory - past successful runs (FAISS via RAP)

Feature flags:
  VEXT_GRAPH_RAG_ENABLED  - master on/off (default "false")
  VEXT_RAG_ENABLED        - required for vuln KB queries
  VEXT_RAG_KNOWLEDGE_ENABLED - required for vuln KB store

Usage::

    from apps.knowledge.graph_rag import GraphRAG

    grag = GraphRAG(run_id="abc123", redis_url="redis://...")
    result = grag.query({
        "endpoint": "/api/v1/login",
        "tech_stack": ["express/4.18", "node/20"],
        "phase": "EXPLOITATION",
        "waf_vendor": "cloudflare",
        "recent_failures": ["WAF_BLOCK", "SANITIZATION"],
    })
    llm_context = result["combined_context"]  # inject into prompt
"""

import hashlib
import json
import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# -- Feature flag -----------------------------------------------------------------

GRAPH_RAG_ENABLED = os.environ.get("VEXT_GRAPH_RAG_ENABLED", "false").lower() in (
    "1",
    "true",
    "yes",
)

# -- Constants --------------------------------------------------------------------

MAX_COMBINED_CONTEXT_BYTES = 2048  # ~2 KB injected into LLM prompt
MAX_GRAPH_RESULTS = 10
MAX_CVE_RESULTS = 5
MAX_OPERATIONAL_RESULTS = 5

# -- Optional dependency imports --------------------------------------------------

try:
    from apps.unified_agent.technique_graph import (
        TechniqueGraph,
        TechniqueNode,
        _endpoint_hash,
    )
except ImportError:
    TechniqueGraph = None  # type: ignore[assignment,misc]
    TechniqueNode = None  # type: ignore[assignment,misc]
    _endpoint_hash = None  # type: ignore[assignment]
    logger.debug("apps.unified_agent.technique_graph not available")

try:
    from apps.knowledge.vuln_knowledge_store import (
        VulnKnowledgeStore,
        get_knowledge_store,
    )
except ImportError:
    VulnKnowledgeStore = None  # type: ignore[assignment,misc]
    get_knowledge_store = None  # type: ignore[assignment]
    logger.debug("apps.knowledge.vuln_knowledge_store not available")

try:
    from ml.rl.retrieval_policy import (
        RetrievalAugmentedPolicy,
        encode_rap_context,
    )
except ImportError:
    RetrievalAugmentedPolicy = None  # type: ignore[assignment,misc]
    encode_rap_context = None  # type: ignore[assignment]
    logger.debug("ml.rl.retrieval_policy not available — operational memory disabled")


# -- Helpers ----------------------------------------------------------------------


def _truncate(text: str, max_bytes: int = MAX_COMBINED_CONTEXT_BYTES) -> str:
    """Truncate text to at most *max_bytes* UTF-8 bytes."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore").rstrip()


def _endpoint_similarity(a: str, b: str) -> float:
    """Cheap heuristic similarity between two endpoint strings.

    Returns a float in [0.0, 1.0]. Compares path segments so
    ``/api/v1/users`` is similar to ``/api/v1/accounts`` but not to
    ``/health``.
    """
    if not a or not b:
        return 0.0
    parts_a = [p for p in a.strip("/").split("/") if p]
    parts_b = [p for p in b.strip("/").split("/") if p]
    if not parts_a or not parts_b:
        return 0.0
    set_a = set(parts_a)
    set_b = set(parts_b)
    intersection = set_a & set_b
    union = set_a | set_b
    return len(intersection) / len(union) if union else 0.0


# -- GraphRAG --------------------------------------------------------------------


class GraphRAG:
    """Retrieves relevant attack knowledge by combining:

    1. Technique graph traversal (what worked on similar endpoints)
    2. Vector search (CVE/exploit knowledge from vuln_knowledge_store)
    3. Operational memory (past successful runs from FAISS)

    All three sources degrade gracefully when their backing store is
    unavailable. The combined output is a compact string (max ~2 KB)
    suitable for direct injection into an LLM prompt.
    """

    def __init__(
        self,
        run_id: str,
        redis_url: Optional[str] = None,
        redis_client: Any = None,
        vuln_store: Any = None,
        operational_rap: Any = None,
    ) -> None:
        self._run_id = run_id
        self._redis = redis_client
        self._vuln_store = vuln_store
        self._operational_rap = operational_rap

        # Connect to Redis if a URL was given and no client was injected
        if self._redis is None and redis_url:
            self._redis = self._connect_redis(redis_url)

        # Build technique graph wrapper (reuses our Redis client)
        self._tech_graph: Any = None
        if TechniqueGraph is not None and self._redis is not None:
            try:
                self._tech_graph = TechniqueGraph(
                    redis_client=self._redis, run_id=run_id
                )
            except Exception as exc:
                logger.warning("GraphRAG: failed to init TechniqueGraph: %s", exc)

        # Fallback: try module-level vuln store singleton
        if self._vuln_store is None and get_knowledge_store is not None:
            try:
                self._vuln_store = get_knowledge_store()
            except Exception as exc:
                logger.debug("GraphRAG: vuln store unavailable: %s", exc)

    # -- public API ---------------------------------------------------------------

    def query(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Query for relevant knowledge given current agent context.

        Args:
            context: dict with keys:
                endpoint          - current target endpoint (str)
                tech_stack        - detected technologies (list[str])
                phase             - current pentesting phase (str)
                waf_vendor        - detected WAF (str, default "none")
                recent_failures   - recent failure classes (list[str])
                vulnerability_type - suspected vuln type (str, optional)

        Returns:
            dict with keys:
                technique_graph_results  - successful techniques from similar endpoints
                cve_results              - relevant CVEs for tech stack
                operational_results      - past successful approaches
                combined_context         - formatted context string (~2 KB max)
        """
        if not GRAPH_RAG_ENABLED:
            logger.debug("GraphRAG disabled (VEXT_GRAPH_RAG_ENABLED != true)")
            return self._empty_result()

        endpoint = context.get("endpoint", "")
        tech_stack = context.get("tech_stack", [])
        phase = context.get("phase", "").upper()
        waf_vendor = context.get("waf_vendor", "none")
        recent_failures = context.get("recent_failures", [])
        vulnerability_type = context.get("vulnerability_type", "")

        # 1. Technique graph traversal
        graph_results = self._query_technique_graph(endpoint, self._run_id)

        # 2. CVE / exploit semantic search
        cve_results = self._query_vuln_kb(tech_stack, endpoint, vulnerability_type)

        # 3. Operational memory (FAISS)
        operational_results = self._query_operational_memory(
            phase=phase,
            tech_stack=tech_stack,
            endpoint=endpoint,
            waf_vendor=waf_vendor,
            recent_failures=recent_failures,
        )

        # 4. Combine into formatted context
        combined_context = self._format_combined_context(
            graph_results, cve_results, operational_results
        )

        logger.info(
            "GraphRAG query: endpoint=%s graph=%d cve=%d ops=%d context_len=%d",
            endpoint[:60] if endpoint else "",
            len(graph_results),
            len(cve_results),
            len(operational_results),
            len(combined_context),
        )

        return {
            "technique_graph_results": graph_results,
            "cve_results": cve_results,
            "operational_results": operational_results,
            "combined_context": combined_context,
        }

    # -- Technique graph queries --------------------------------------------------

    def _query_technique_graph(self, endpoint: str, run_id: str) -> List[Dict[str, Any]]:
        """Find successful techniques used on similar endpoints in this run."""
        if self._tech_graph is None:
            return []

        results: List[Dict[str, Any]] = []

        # Direct match: exact endpoint
        try:
            successful = self._tech_graph.get_successful_for_endpoint(endpoint)
            for node in successful[:MAX_GRAPH_RESULTS]:
                results.append(self._node_to_result(node, source="current_run"))
        except Exception as exc:
            logger.debug("GraphRAG: technique graph query failed: %s", exc)

        # Cross-run: query similar endpoints from client_memory
        try:
            cross_run = self._query_cross_run_graph(endpoint)
            results.extend(cross_run)
        except Exception as exc:
            logger.debug("GraphRAG: cross-run graph query failed: %s", exc)

        # Deduplicate by technique description
        seen_hashes: set = set()
        deduped: List[Dict[str, Any]] = []
        for r in results:
            desc_hash = hashlib.md5(
                r.get("description", "").encode()
            ).hexdigest()[:12]
            if desc_hash not in seen_hashes:
                seen_hashes.add(desc_hash)
                deduped.append(r)

        return deduped[:MAX_GRAPH_RESULTS]

    def _query_cross_run_graph(self, endpoint_pattern: str) -> List[Dict[str, Any]]:
        """Query Redis for successful techniques on similar endpoint patterns
        across other runs (if the keys are still alive).

        This scans ``tech_graph:*:ep:*:ok`` sets. In practice, only runs within
        the TTL window (2 h) will be reachable.
        """
        if self._redis is None or not endpoint_pattern:
            return []

        results: List[Dict[str, Any]] = []

        try:
            # Scan for endpoint success sets across all runs
            ep_hash = _endpoint_hash(endpoint_pattern) if _endpoint_hash else ""
            if not ep_hash:
                return []

            # Look for matching endpoint hash across runs
            pattern = f"tech_graph:*:ep:{ep_hash}:ok"
            cursor = 0
            matched_keys: List[str] = []

            # SCAN with a small count to avoid blocking Redis
            while True:
                cursor, keys = self._redis.scan(
                    cursor=cursor, match=pattern, count=50
                )
                matched_keys.extend(keys)
                if cursor == 0 or len(matched_keys) >= 20:
                    break

            for key in matched_keys:
                # Skip current run (already queried above)
                key_str = key if isinstance(key, str) else key.decode("utf-8")
                parts = key_str.split(":")
                if len(parts) >= 3 and parts[1] == self._run_id:
                    continue

                other_run_id = parts[1] if len(parts) >= 3 else "unknown"

                try:
                    technique_ids = self._redis.smembers(key_str)
                    for tid in list(technique_ids)[:3]:  # limit per run
                        tid_str = tid if isinstance(tid, str) else tid.decode("utf-8")
                        node_key = f"tech_graph:{other_run_id}:nodes:{tid_str}"
                        node_data = self._redis.hgetall(node_key)
                        if node_data:
                            results.append({
                                "source": "cross_run",
                                "run_id": other_run_id,
                                "action_type": self._decode(node_data.get("action_type", "")),
                                "command_id": self._decode(node_data.get("command_id", "")),
                                "description": (
                                    f"{self._decode(node_data.get('action_type', ''))} "
                                    f"{self._decode(node_data.get('command_id', ''))} "
                                    f"on {self._decode(node_data.get('target_endpoint', ''))}"
                                ),
                                "success": True,
                                "confidence": float(
                                    self._decode(node_data.get("confidence", "0"))
                                    or 0
                                ),
                            })
                except Exception as exc:
                    logger.debug(
                        "GraphRAG: cross-run node read failed for %s: %s", key_str, exc
                    )

        except Exception as exc:
            logger.debug("GraphRAG: cross-run scan failed: %s", exc)

        return results[:MAX_GRAPH_RESULTS]

    # -- Vulnerability KB queries -------------------------------------------------

    def _query_vuln_kb(
        self,
        tech_stack: List[str],
        endpoint: str,
        vulnerability_type: str,
    ) -> List[Dict[str, Any]]:
        """Query the pgvector vuln knowledge store for relevant CVEs."""
        if self._vuln_store is None:
            return []

        results: List[Dict[str, Any]] = []

        try:
            # Tech-stack based search
            if tech_stack:
                kb_results = self._vuln_store.search_by_tech_stack(
                    tech_stack=tech_stack, top_k=MAX_CVE_RESULTS
                )
                for r in kb_results:
                    results.append({
                        "source": "vuln_kb",
                        "cve_id": getattr(r, "source_id", "N/A"),
                        "content": getattr(r, "content", "")[:300],
                        "similarity": getattr(r, "similarity", 0.0),
                        "metadata": getattr(r, "metadata", {}),
                    })

            # If a specific vuln type is given, also do a targeted query
            if vulnerability_type and not results:
                query = f"{vulnerability_type} vulnerability exploit"
                if endpoint:
                    query += f" endpoint {endpoint}"
                kb_results = self._vuln_store.search(
                    query=query, top_k=MAX_CVE_RESULTS
                )
                for r in kb_results:
                    results.append({
                        "source": "vuln_kb",
                        "cve_id": getattr(r, "source_id", "N/A"),
                        "content": getattr(r, "content", "")[:300],
                        "similarity": getattr(r, "similarity", 0.0),
                        "metadata": getattr(r, "metadata", {}),
                    })

        except Exception as exc:
            logger.warning("GraphRAG: vuln KB query failed: %s", exc)

        return results[:MAX_CVE_RESULTS]

    # -- Operational memory queries -----------------------------------------------

    def _query_operational_memory(
        self,
        phase: str,
        tech_stack: List[str],
        endpoint: str,
        waf_vendor: str,
        recent_failures: List[str],
    ) -> List[Dict[str, Any]]:
        """Query the FAISS operational memory via RetrievalAugmentedPolicy."""
        if self._operational_rap is None or encode_rap_context is None:
            return []

        results: List[Dict[str, Any]] = []

        try:
            context_vec = encode_rap_context(
                tech_stack=tech_stack,
                waf_vendor=waf_vendor,
                waf_detected=waf_vendor.lower() not in ("none", ""),
                current_phase=phase,
                current_endpoint=endpoint,
                recent_failures=recent_failures,
            )

            retrieved = self._operational_rap.retrieve(context_vec)
            if not retrieved:
                return []

            for seq in retrieved[:MAX_OPERATIONAL_RESULTS]:
                results.append({
                    "source": "operational_memory",
                    "similarity": getattr(seq, "similarity", 0.0),
                    "tech_stack": getattr(seq, "tech_stack", []),
                    "waf_vendor": getattr(seq, "waf_vendor", "none"),
                    "actions": getattr(seq, "actions", [])[:6],
                    "vuln_class": getattr(seq, "vuln_class", "unknown"),
                    "severity": getattr(seq, "severity", "unknown"),
                })

        except Exception as exc:
            logger.warning("GraphRAG: operational memory query failed: %s", exc)

        return results

    # -- Context formatting -------------------------------------------------------

    def _format_combined_context(
        self,
        graph_results: List[Dict[str, Any]],
        cve_results: List[Dict[str, Any]],
        operational_results: List[Dict[str, Any]],
    ) -> str:
        """Format all knowledge sources into a concise context string.

        Output is capped at MAX_COMBINED_CONTEXT_BYTES (~2 KB) to avoid
        blowing up the LLM prompt budget.
        """
        sections: List[str] = []

        # -- Technique graph section
        if graph_results:
            lines = ["[GRAPH] Successful techniques on similar endpoints:"]
            for r in graph_results[:5]:
                src_tag = "cross-run" if r.get("source") == "cross_run" else "this-run"
                desc = r.get("description", r.get("command_id", "unknown"))
                lines.append(f"  - ({src_tag}) {desc}")
            sections.append("\n".join(lines))

        # -- CVE section
        if cve_results:
            lines = ["[CVE] Relevant vulnerabilities:"]
            for r in cve_results[:3]:
                cve_id = r.get("cve_id", "N/A")
                content = r.get("content", "")[:120]
                sim = r.get("similarity", 0.0)
                lines.append(f"  - {cve_id} (sim:{sim:.2f}): {content}")
            sections.append("\n".join(lines))

        # -- Operational memory section
        if operational_results:
            lines = ["[OPS] Past successful attack approaches:"]
            for r in operational_results[:3]:
                actions = " -> ".join(r.get("actions", [])[:4])
                vuln_class = r.get("vuln_class", "?")
                sim = r.get("similarity", 0.0)
                lines.append(
                    f"  - {vuln_class} (sim:{sim:.2f}): {actions}"
                )
            sections.append("\n".join(lines))

        if not sections:
            return ""

        combined = "\n\n".join(sections)
        return _truncate(combined, MAX_COMBINED_CONTEXT_BYTES)

    # -- Helpers ------------------------------------------------------------------

    @staticmethod
    def _connect_redis(redis_url: str) -> Any:
        """Connect to Redis. Returns None on failure."""
        try:
            import redis as redis_lib

            client = redis_lib.Redis.from_url(
                redis_url, decode_responses=True, socket_timeout=3
            )
            client.ping()
            logger.info("GraphRAG: connected to Redis at %s", redis_url[:30])
            return client
        except Exception as exc:
            logger.warning("GraphRAG: Redis connection failed: %s", exc)
            return None

    @staticmethod
    def _node_to_result(node: Any, source: str = "current_run") -> Dict[str, Any]:
        """Convert a TechniqueNode to a result dict."""
        return {
            "source": source,
            "technique_id": getattr(node, "technique_id", ""),
            "action_type": getattr(node, "action_type", ""),
            "command_id": getattr(node, "command_id", ""),
            "target_endpoint": getattr(node, "target_endpoint", ""),
            "description": (
                f"{getattr(node, 'action_type', '')} "
                f"{getattr(node, 'command_id', '')} "
                f"on {getattr(node, 'target_endpoint', '')}"
            ),
            "success": getattr(node, "success", False),
            "confidence": getattr(node, "confidence", 0.0),
            "adaptation_round": getattr(node, "adaptation_round", 0),
            "validation_outcome": getattr(node, "validation_outcome", None),
        }

    @staticmethod
    def _decode(val: Any) -> str:
        """Decode bytes to str if needed (Redis may return bytes)."""
        if isinstance(val, bytes):
            return val.decode("utf-8", errors="replace")
        return str(val) if val is not None else ""

    @staticmethod
    def _empty_result() -> Dict[str, Any]:
        """Return a valid but empty result dict."""
        return {
            "technique_graph_results": [],
            "cve_results": [],
            "operational_results": [],
            "combined_context": "",
        }
