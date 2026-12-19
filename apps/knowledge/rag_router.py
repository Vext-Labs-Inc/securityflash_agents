"""
VEXT Brain - RAG Router

Routes agent context queries to the appropriate knowledge source(s):
  1. Operational Memory  — FAISS index of 297K+ past attack traces
     (ml.rl.retrieval_policy.RetrievalAugmentedPolicy)
  2. Vulnerability Knowledge — pgvector CVE / exploit-db store
     (apps.knowledge.vuln_knowledge_store.VulnKnowledgeStore)

Routing logic:
  - Recon / enumeration phases  → CVE database for target tech stack
  - Exploitation phase          → exploit-db for matching vuln class
  - WAF bypass phase            → operational memory for past bypass wins
  - Default / unknown           → query both sources

Corrective RAG: if the best similarity from the primary source falls
below 0.5, the router automatically queries the alternative source.

Budget: max 3 RAG queries per route_and_query call, max 2 KB injected
context per individual query result.

Feature flags (env vars):
  VEXT_RAG_ENABLED           — master on/off  (default "false")
  VEXT_RAG_CONTEXT_BUDGET_PCT — % of prompt budget for RAG context (default 10)
"""

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ── Feature flags ────────────────────────────────────────────────────────────

RAG_ENABLED = os.environ.get("VEXT_RAG_ENABLED", "false").lower() in ("1", "true", "yes")
RAG_CONTEXT_BUDGET_PCT = int(os.environ.get("VEXT_RAG_CONTEXT_BUDGET_PCT", "10"))

# ── Constants ────────────────────────────────────────────────────────────────

MAX_QUERIES_PER_CALL = 3
MAX_CONTEXT_BYTES = 2048  # 2 KB per query result
CORRECTIVE_THRESHOLD = 0.5  # min similarity before fallback query fires

_SOURCE_OPERATIONAL = "operational_memory"
_SOURCE_VULN_KB = "vuln_knowledge_base"

# Phase → primary source mapping
_PHASE_ROUTING: Dict[str, str] = {
    "PASSIVE_RECON": _SOURCE_VULN_KB,
    "ACTIVE_RECON": _SOURCE_VULN_KB,
    "ENUMERATION": _SOURCE_VULN_KB,
    "EXPLOITATION": _SOURCE_VULN_KB,
    "WAF_BYPASS": _SOURCE_OPERATIONAL,
    "POST_EXPLOITATION": _SOURCE_OPERATIONAL,
    "PRIVILEGE_ESCALATION": _SOURCE_OPERATIONAL,
}

# ── Optional dependency imports ──────────────────────────────────────────────

try:
    from ml.rl.retrieval_policy import (
        RetrievalAugmentedPolicy,
        encode_rap_context,
    )
except ImportError:
    RetrievalAugmentedPolicy = None  # type: ignore[assignment,misc]
    encode_rap_context = None  # type: ignore[assignment]
    logger.debug("ml.rl.retrieval_policy not available — operational memory disabled")

try:
    from apps.knowledge.vuln_knowledge_store import VulnKnowledgeStore
except ImportError:
    VulnKnowledgeStore = None  # type: ignore[assignment,misc]
    logger.debug("apps.knowledge.vuln_knowledge_store not available — vuln KB disabled")


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class RAGContext:
    """Combined RAG context ready for prompt injection."""

    knowledge_items: List[str] = field(default_factory=list)
    sources_queried: List[str] = field(default_factory=list)
    total_tokens_est: int = 0
    top_similarity: float = 0.0

    @property
    def has_context(self) -> bool:
        return len(self.knowledge_items) > 0


# ── Helpers ──────────────────────────────────────────────────────────────────

def _truncate(text: str, max_bytes: int = MAX_CONTEXT_BYTES) -> str:
    """Truncate text to at most *max_bytes* UTF-8 bytes."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore").rstrip()


def _estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars per token)."""
    return max(1, len(text) // 4)


def _alternative_source(source: str) -> str:
    if source == _SOURCE_OPERATIONAL:
        return _SOURCE_VULN_KB
    return _SOURCE_OPERATIONAL


# ── Router ───────────────────────────────────────────────────────────────────

class RAGRouter:
    """
    Decides which knowledge source to query and returns combined context.

    Accepts optional references to the two backing stores so callers can
    inject test doubles or pre-initialised instances.
    """

    def __init__(
        self,
        vuln_store: Any = None,
        operational_rap: Any = None,
    ) -> None:
        self._vuln_store = vuln_store
        self._operational_rap = operational_rap

    # ── public API ───────────────────────────────────────────────────────

    def route_and_query(
        self,
        phase: str,
        tech_stack: List[str],
        current_endpoint: str = "",
        waf_vendor: str = "none",
        recent_failures: Optional[List[str]] = None,
    ) -> RAGContext:
        """
        Route the query to the right knowledge source(s) and return
        combined context for prompt injection.

        Returns an empty RAGContext when RAG is disabled or no sources
        are available.
        """
        ctx = RAGContext()

        if not RAG_ENABLED:
            logger.debug("RAG disabled (VEXT_RAG_ENABLED != true)")
            return ctx

        queries_remaining = MAX_QUERIES_PER_CALL
        phase_upper = phase.upper()

        # Determine primary source
        primary = _PHASE_ROUTING.get(phase_upper)
        if primary is None:
            primary = _SOURCE_VULN_KB  # default first, then operational

        # --- Query primary source ---
        items, sim, queries_used = self._query_source(
            source=primary,
            phase=phase_upper,
            tech_stack=tech_stack,
            current_endpoint=current_endpoint,
            waf_vendor=waf_vendor,
            recent_failures=recent_failures or [],
        )
        queries_remaining -= queries_used

        if items:
            ctx.knowledge_items.extend(items)
            ctx.sources_queried.append(primary)
            ctx.top_similarity = max(ctx.top_similarity, sim)

        # --- Corrective RAG: fallback if similarity too low ---
        if sim < CORRECTIVE_THRESHOLD and queries_remaining > 0:
            alt = _alternative_source(primary)
            alt_items, alt_sim, alt_used = self._query_source(
                source=alt,
                phase=phase_upper,
                tech_stack=tech_stack,
                current_endpoint=current_endpoint,
                waf_vendor=waf_vendor,
                recent_failures=recent_failures or [],
            )
            queries_remaining -= alt_used

            if alt_items:
                ctx.knowledge_items.extend(alt_items)
                ctx.sources_queried.append(alt)
                ctx.top_similarity = max(ctx.top_similarity, alt_sim)

        # --- Default: query both if phase not in routing table ---
        if phase_upper not in _PHASE_ROUTING and queries_remaining > 0:
            other = _alternative_source(primary)
            if other not in ctx.sources_queried:
                other_items, other_sim, other_used = self._query_source(
                    source=other,
                    phase=phase_upper,
                    tech_stack=tech_stack,
                    current_endpoint=current_endpoint,
                    waf_vendor=waf_vendor,
                    recent_failures=recent_failures or [],
                )
                if other_items:
                    ctx.knowledge_items.extend(other_items)
                    ctx.sources_queried.append(other)
                    ctx.top_similarity = max(ctx.top_similarity, other_sim)

        ctx.total_tokens_est = sum(_estimate_tokens(i) for i in ctx.knowledge_items)

        logger.info(
            "RAG routing complete: phase=%s sources=%s items=%d tokens_est=%d top_sim=%.3f",
            phase_upper,
            ctx.sources_queried,
            len(ctx.knowledge_items),
            ctx.total_tokens_est,
            ctx.top_similarity,
        )
        return ctx

    # ── internal dispatchers ─────────────────────────────────────────────

    def _query_source(
        self,
        source: str,
        phase: str,
        tech_stack: List[str],
        current_endpoint: str,
        waf_vendor: str,
        recent_failures: List[str],
    ) -> tuple:  # -> (List[str], float, int queries_used)
        """Dispatch to the correct backing store. Returns (items, top_sim, queries_used)."""
        try:
            if source == _SOURCE_OPERATIONAL:
                return self._query_operational(
                    phase=phase,
                    tech_stack=tech_stack,
                    current_endpoint=current_endpoint,
                    waf_vendor=waf_vendor,
                    recent_failures=recent_failures,
                )
            elif source == _SOURCE_VULN_KB:
                return self._query_vuln_kb(
                    phase=phase,
                    tech_stack=tech_stack,
                    current_endpoint=current_endpoint,
                )
            else:
                logger.warning("Unknown RAG source: %s", source)
                return [], 0.0, 0
        except Exception:
            logger.exception("RAG query failed for source=%s", source)
            return [], 0.0, 1  # count the failed attempt

    def _query_operational(
        self,
        phase: str,
        tech_stack: List[str],
        current_endpoint: str,
        waf_vendor: str,
        recent_failures: List[str],
    ) -> tuple:
        """Query the FAISS operational memory via RetrievalAugmentedPolicy."""
        rap = self._operational_rap
        if rap is None or encode_rap_context is None:
            logger.debug("Operational RAP not available, skipping")
            return [], 0.0, 0

        context_vec = encode_rap_context(
            tech_stack=tech_stack,
            waf_vendor=waf_vendor,
            waf_detected=waf_vendor.lower() not in ("none", ""),
            current_phase=phase,
            current_endpoint=current_endpoint,
            recent_failures=recent_failures,
        )

        retrieved = rap.retrieve(context_vec)
        if not retrieved:
            return [], 0.0, 1

        top_sim = retrieved[0].similarity
        items: List[str] = []
        for seq in retrieved:
            snippet = (
                f"[OP] Past attack on {','.join(seq.tech_stack)} "
                f"(WAF: {seq.waf_vendor}, sim: {seq.similarity:.2f}): "
                f"actions={' -> '.join(seq.actions[:6])}, "
                f"vuln_class={seq.vuln_class}, severity={seq.severity}"
            )
            items.append(_truncate(snippet))

        return items, top_sim, 1

    def _query_vuln_kb(
        self,
        phase: str,
        tech_stack: List[str],
        current_endpoint: str,
    ) -> tuple:
        """Query the pgvector vulnerability knowledge store."""
        store = self._vuln_store
        if store is None:
            logger.debug("VulnKnowledgeStore not available, skipping")
            return [], 0.0, 0

        # Build a natural-language query from context
        query_parts = []
        if tech_stack:
            query_parts.append(f"vulnerabilities in {', '.join(tech_stack)}")
        if current_endpoint:
            query_parts.append(f"endpoint {current_endpoint}")
        if phase in ("EXPLOITATION", "AUTOMATED_SCANNING"):
            query_parts.append("known exploits proof of concept")
        query_text = " ".join(query_parts) if query_parts else "web application vulnerabilities"

        results = store.search(query=query_text, top_k=5)
        if not results:
            return [], 0.0, 1

        top_sim = results[0].get("similarity", 0.0) if isinstance(results[0], dict) else 0.0
        items: List[str] = []
        for r in results:
            if isinstance(r, dict):
                snippet = (
                    f"[CVE] {r.get('cve_id', 'N/A')} — {r.get('title', 'N/A')} "
                    f"(score: {r.get('cvss_score', '?')}, sim: {r.get('similarity', 0):.2f}): "
                    f"{r.get('description', '')}"
                )
                items.append(_truncate(snippet))
                sim = r.get("similarity", 0.0)
                if sim > top_sim:
                    top_sim = sim
            else:
                items.append(_truncate(str(r)))

        return items, top_sim, 1
