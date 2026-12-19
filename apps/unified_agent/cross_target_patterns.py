"""
Cross-Target Semantic Pattern Library — Transfer vulnerability knowledge across targets.

When a vulnerability is VALIDATED on Target A, the abstract attack pattern is
extracted (vuln type + tech context + endpoint pattern + payload class + defense
context), scrubbed of target-specific details, embedded as a 384-dim vector, and
stored in pgvector.  Before testing Target B, a semantic search retrieves the
most applicable patterns given Target B's tech stack and discovered endpoints.

Storage: pgvector table `cross_target_patterns` (embedding column type vector(384)).

Feature flag: VEXT_CROSS_TARGET_PATTERNS_ENABLED (default false).

Embedding strategy:
  Primary:  Amazon Bedrock Titan Embed V2 (384-dim)
  Fallback: TF-IDF over the pattern corpus (sklearn, 384-dim SVD projection)

Deduplication: patterns with cosine similarity > 0.9 to an existing row are
merged (increment times_seen, update last_seen) instead of inserted.
"""
import hashlib
import json
import logging
import os
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature flag
# ---------------------------------------------------------------------------

CROSS_TARGET_PATTERNS_ENABLED = os.getenv(
    "VEXT_CROSS_TARGET_PATTERNS_ENABLED", "false"
).lower() in ("true", "1", "yes")

_EMBEDDING_DIM = 384
_DEDUP_SIMILARITY_THRESHOLD = 0.9
_DEFAULT_TOP_K = 20

# Regex patterns for stripping target-specific details
_IP_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
_HOSTNAME_RE = re.compile(
    r"\b(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,}\b"
)
_SESSION_TOKEN_RE = re.compile(
    r"(?:session|token|jwt|bearer|cookie|csrf|auth)[=: ]+\S+", re.IGNORECASE
)
_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
_HEX_TOKEN_RE = re.compile(r"\b[0-9a-f]{32,}\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class VulnPattern:
    """An abstract, target-agnostic vulnerability pattern."""

    pattern_id: str = ""
    vuln_type: str = ""                   # e.g. "xss_reflected", "idor", "sqli_union"
    tech_context: List[str] = field(default_factory=list)  # e.g. ["express", "react", "mongodb"]
    endpoint_pattern: str = ""            # regex-like, e.g. "/api/v*/users/{id}/profile"
    payload_class: str = ""               # e.g. "polyglot_xss", "union_select", "jwt_none_alg"
    defense_context: str = ""             # e.g. "cloudflare_waf", "mod_security_crs3", "none"
    success_rate: float = 1.0
    times_seen: int = 1
    first_seen: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    last_seen: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    abstract_description: str = ""        # human-readable summary for agent prompts

    def __post_init__(self):
        if not self.pattern_id:
            self.pattern_id = str(uuid.uuid4())

    def to_embedding_text(self) -> str:
        """Serialize the pattern into a single text string for embedding."""
        parts = [
            f"vuln_type:{self.vuln_type}",
            f"tech:{','.join(sorted(self.tech_context))}",
            f"endpoint:{self.endpoint_pattern}",
            f"payload:{self.payload_class}",
            f"defense:{self.defense_context}",
            self.abstract_description,
        ]
        return " | ".join(p for p in parts if p and p.split(":", 1)[-1])

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["first_seen"] = self.first_seen.isoformat()
        d["last_seen"] = self.last_seen.isoformat()
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "VulnPattern":
        first = d.get("first_seen")
        last = d.get("last_seen")
        if isinstance(first, str):
            first = datetime.fromisoformat(first)
        if isinstance(last, str):
            last = datetime.fromisoformat(last)
        return cls(
            pattern_id=d.get("pattern_id", ""),
            vuln_type=d.get("vuln_type", ""),
            tech_context=d.get("tech_context", []),
            endpoint_pattern=d.get("endpoint_pattern", ""),
            payload_class=d.get("payload_class", ""),
            defense_context=d.get("defense_context", ""),
            success_rate=float(d.get("success_rate", 1.0)),
            times_seen=int(d.get("times_seen", 1)),
            first_seen=first or datetime.now(timezone.utc),
            last_seen=last or datetime.now(timezone.utc),
            abstract_description=d.get("abstract_description", ""),
        )


# ---------------------------------------------------------------------------
# Sanitization — strip target-specific details
# ---------------------------------------------------------------------------


def _sanitize_text(text: str) -> str:
    """Remove hostnames, IPs, session tokens, UUIDs, and long hex strings."""
    if not text:
        return text
    text = _IP_RE.sub("<IP>", text)
    text = _UUID_RE.sub("<UUID>", text)
    text = _HEX_TOKEN_RE.sub("<TOKEN>", text)
    text = _SESSION_TOKEN_RE.sub("<REDACTED_CRED>", text)
    text = _HOSTNAME_RE.sub("<HOST>", text)
    return text


def _generalize_endpoint(path: str) -> str:
    """Convert a concrete endpoint path to a regex-like pattern.

    /api/v2/users/42/profile  ->  /api/v*/users/{id}/profile
    /items/abc-def-123/detail ->  /items/{id}/detail
    """
    if not path:
        return ""
    # Replace version numbers
    path = re.sub(r"/v\d+", "/v*", path)
    # Replace numeric path segments
    path = re.sub(r"/\d+(?=/|$)", "/{id}", path)
    # Replace UUID-like segments
    path = re.sub(
        r"/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
        "/{id}",
        path,
        flags=re.IGNORECASE,
    )
    # Replace long hex segments
    path = re.sub(r"/[0-9a-f]{16,}", "/{id}", path, flags=re.IGNORECASE)
    return path


# ---------------------------------------------------------------------------
# Pattern extraction
# ---------------------------------------------------------------------------


def extract_pattern(
    finding: Dict[str, Any],
    tech_stack: Dict[str, str],
) -> VulnPattern:
    """Extract an abstract VulnPattern from a validated finding.

    Args:
        finding: A finding dict (from the findings table / internal API).
                 Expected keys: vuln_type/type, endpoint/url, payload,
                 description, severity, defense/waf.
        tech_stack: Detected tech stack for the target, e.g.
                    {"framework": "express", "frontend": "react", "db": "postgres"}.

    Returns:
        A VulnPattern with target-specific details scrubbed.
    """
    vuln_type = finding.get("vuln_type") or finding.get("type") or "unknown"

    raw_endpoint = finding.get("endpoint") or finding.get("url") or ""
    endpoint_pattern = _generalize_endpoint(raw_endpoint)

    payload_class = _sanitize_text(
        finding.get("payload_class") or finding.get("payload") or ""
    )
    # If we got a raw payload, classify it coarsely
    if payload_class and not finding.get("payload_class"):
        payload_class = _classify_payload(payload_class)

    defense_context = _sanitize_text(
        finding.get("defense") or finding.get("waf") or "none"
    )

    description = _sanitize_text(finding.get("description") or "")

    tech_context = sorted(set(
        v.lower().strip() for v in tech_stack.values() if v
    ))

    return VulnPattern(
        vuln_type=vuln_type.lower().strip(),
        tech_context=tech_context,
        endpoint_pattern=endpoint_pattern,
        payload_class=payload_class,
        defense_context=defense_context,
        abstract_description=description,
    )


def _classify_payload(raw_payload: str) -> str:
    """Coarse classification of a raw payload string into a payload class."""
    lower = raw_payload.lower()
    if any(kw in lower for kw in ("<script", "onerror", "onload", "javascript:")):
        return "xss_injection"
    if any(kw in lower for kw in ("union select", "' or ", "1=1", "sleep(", "benchmark(")):
        return "sql_injection"
    if any(kw in lower for kw in ("../", "..\\", "/etc/passwd", "file://")):
        return "path_traversal"
    if any(kw in lower for kw in ("{{", "${", "#{", "<%")):
        return "template_injection"
    if any(kw in lower for kw in ("%0d%0a", "\r\n", "crlf")):
        return "crlf_injection"
    if any(kw in lower for kw in ("ping ", "; ls", "| cat", "`id`", "$(", "&&")):
        return "command_injection"
    if any(kw in lower for kw in ("alg", "none", "hs256", "jwk")):
        return "jwt_attack"
    return "custom"


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------


def embed_pattern(pattern: VulnPattern) -> np.ndarray:
    """Produce a 384-dimensional embedding for a VulnPattern.

    Tries Bedrock Titan Embed V2 first.  Falls back to a deterministic
    TF-IDF-style hash embedding (no external model needed).

    Returns:
        numpy array of shape (384,), dtype float32, L2-normalized.
    """
    text = pattern.to_embedding_text()

    # Try Bedrock Titan Embed
    embedding = _embed_via_bedrock(text)
    if embedding is not None:
        return embedding

    # Fallback: deterministic hash-based embedding
    logger.debug("Bedrock embedding unavailable, using hash fallback")
    return _embed_hash_fallback(text)


def _embed_via_bedrock(text: str) -> Optional[np.ndarray]:
    """Call Amazon Bedrock Titan Embed V2 for a 384-dim embedding."""
    try:
        import boto3

        client = boto3.client("bedrock-runtime", region_name="us-east-1")
        body = json.dumps({
            "inputText": text,
            "dimensions": _EMBEDDING_DIM,
            "normalize": True,
        })
        response = client.invoke_model(
            modelId="amazon.titan-embed-text-v2:0",
            contentType="application/json",
            accept="application/json",
            body=body,
        )
        result = json.loads(response["body"].read())
        vec = np.array(result["embedding"], dtype=np.float32)
        if vec.shape[0] != _EMBEDDING_DIM:
            logger.warning(
                "Bedrock returned %d dims, expected %d", vec.shape[0], _EMBEDDING_DIM
            )
            return None
        return vec
    except Exception as exc:
        logger.debug("Bedrock Titan Embed unavailable: %s", exc)
        return None


def _embed_hash_fallback(text: str) -> np.ndarray:
    """Deterministic hash-based embedding fallback.

    Produces a pseudo-embedding by hashing overlapping character trigrams
    into a 384-dim vector, then L2-normalizing.  Not as semantically rich
    as a real model but preserves lexical similarity for dedup.
    """
    vec = np.zeros(_EMBEDDING_DIM, dtype=np.float32)
    tokens = text.lower().split()
    for token in tokens:
        for i in range(max(1, len(token) - 2)):
            trigram = token[i : i + 3]
            h = int(hashlib.md5(trigram.encode()).hexdigest(), 16)
            idx = h % _EMBEDDING_DIM
            sign = 1.0 if (h >> 128) % 2 == 0 else -1.0
            vec[idx] += sign
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two L2-normalized vectors."""
    return float(np.dot(a, b))


# ---------------------------------------------------------------------------
# Storage (pgvector)
# ---------------------------------------------------------------------------


async def store_pattern(
    pattern: VulnPattern,
    embedding: np.ndarray,
    db_session: Any,
) -> None:
    """Store a VulnPattern + embedding into pgvector, with deduplication.

    If a near-duplicate exists (cosine similarity > 0.9), the existing row
    is updated (times_seen incremented, last_seen refreshed) instead of
    inserting a new row.

    Args:
        pattern: The abstract vulnerability pattern.
        embedding: 384-dim L2-normalized numpy array.
        db_session: An async SQLAlchemy session or compatible object.
    """
    if not CROSS_TARGET_PATTERNS_ENABLED:
        logger.debug("Cross-target patterns disabled, skipping store")
        return

    embedding_list = embedding.tolist()

    # Check for near-duplicates via pgvector cosine distance
    # cosine_distance = 1 - cosine_similarity, so < 0.1 means similarity > 0.9
    dedup_query = """
        SELECT pattern_id, times_seen
        FROM cross_target_patterns
        WHERE 1 - (embedding <=> $1::vector) > $2
        ORDER BY embedding <=> $1::vector
        LIMIT 1
    """
    try:
        from sqlalchemy import text as sa_text

        result = await db_session.execute(
            sa_text(dedup_query),
            {"1": str(embedding_list), "2": _DEDUP_SIMILARITY_THRESHOLD},
        )
        row = result.fetchone()

        if row:
            # Near-duplicate found — merge
            existing_id = row[0]
            existing_count = row[1]
            logger.info(
                "Merging pattern %s into existing %s (similarity > %.2f)",
                pattern.pattern_id,
                existing_id,
                _DEDUP_SIMILARITY_THRESHOLD,
            )
            merge_query = """
                UPDATE cross_target_patterns
                SET times_seen = :times_seen,
                    last_seen = :last_seen,
                    success_rate = :success_rate
                WHERE pattern_id = :pattern_id
            """
            new_count = existing_count + 1
            blended_rate = (
                (row[1] * pattern.success_rate + existing_count * pattern.success_rate)
                / (existing_count + 1)
            )
            await db_session.execute(
                sa_text(merge_query),
                {
                    "times_seen": new_count,
                    "last_seen": datetime.now(timezone.utc).isoformat(),
                    "success_rate": min(blended_rate, 1.0),
                    "pattern_id": existing_id,
                },
            )
            await db_session.commit()
            return

        # No duplicate — insert new
        insert_query = """
            INSERT INTO cross_target_patterns (
                pattern_id, vuln_type, tech_context, endpoint_pattern,
                payload_class, defense_context, success_rate, times_seen,
                first_seen, last_seen, abstract_description, embedding
            ) VALUES (
                :pattern_id, :vuln_type, :tech_context, :endpoint_pattern,
                :payload_class, :defense_context, :success_rate, :times_seen,
                :first_seen, :last_seen, :abstract_description, :embedding
            )
        """
        await db_session.execute(
            sa_text(insert_query),
            {
                "pattern_id": pattern.pattern_id,
                "vuln_type": pattern.vuln_type,
                "tech_context": json.dumps(pattern.tech_context),
                "endpoint_pattern": pattern.endpoint_pattern,
                "payload_class": pattern.payload_class,
                "defense_context": pattern.defense_context,
                "success_rate": pattern.success_rate,
                "times_seen": pattern.times_seen,
                "first_seen": pattern.first_seen.isoformat(),
                "last_seen": pattern.last_seen.isoformat(),
                "abstract_description": pattern.abstract_description,
                "embedding": str(embedding_list),
            },
        )
        await db_session.commit()
        logger.info("Stored new cross-target pattern %s (%s)", pattern.pattern_id, pattern.vuln_type)

    except Exception:
        logger.exception("Failed to store cross-target pattern %s", pattern.pattern_id)
        await db_session.rollback()


# ---------------------------------------------------------------------------
# Semantic search
# ---------------------------------------------------------------------------


async def search_patterns(
    tech_stack: Dict[str, str],
    endpoints: List[str],
    db_session: Any,
    top_k: int = _DEFAULT_TOP_K,
) -> List[VulnPattern]:
    """Retrieve the most relevant cross-target patterns for a new target.

    Builds a query embedding from the target's tech stack and discovered
    endpoints, then performs an approximate nearest-neighbor search in
    pgvector.

    Args:
        tech_stack: Detected technologies, e.g. {"framework": "django", "db": "postgres"}.
        endpoints: List of discovered endpoint paths.
        db_session: An async SQLAlchemy session.
        top_k: Maximum number of patterns to return.

    Returns:
        List of VulnPattern objects, ordered by relevance (most similar first).
    """
    if not CROSS_TARGET_PATTERNS_ENABLED:
        logger.debug("Cross-target patterns disabled, skipping search")
        return []

    # Build a synthetic query pattern to embed
    techs = sorted(set(v.lower().strip() for v in tech_stack.values() if v))
    generalized_eps = [_generalize_endpoint(ep) for ep in endpoints[:50]]

    query_text = (
        f"tech:{','.join(techs)} | "
        f"endpoints:{' '.join(generalized_eps)}"
    )
    query_embedding = _embed_query(query_text)
    query_list = query_embedding.tolist()

    try:
        from sqlalchemy import text as sa_text

        search_query = """
            SELECT pattern_id, vuln_type, tech_context, endpoint_pattern,
                   payload_class, defense_context, success_rate, times_seen,
                   first_seen, last_seen, abstract_description,
                   1 - (embedding <=> :query_vec::vector) AS similarity
            FROM cross_target_patterns
            ORDER BY embedding <=> :query_vec::vector
            LIMIT :top_k
        """
        result = await db_session.execute(
            sa_text(search_query),
            {"query_vec": str(query_list), "top_k": top_k},
        )
        rows = result.fetchall()

        patterns = []
        for row in rows:
            tech_ctx = row[2]
            if isinstance(tech_ctx, str):
                tech_ctx = json.loads(tech_ctx)

            first_seen = row[8]
            last_seen = row[9]
            if isinstance(first_seen, str):
                first_seen = datetime.fromisoformat(first_seen)
            if isinstance(last_seen, str):
                last_seen = datetime.fromisoformat(last_seen)

            p = VulnPattern(
                pattern_id=row[0],
                vuln_type=row[1],
                tech_context=tech_ctx,
                endpoint_pattern=row[3],
                payload_class=row[4],
                defense_context=row[5],
                success_rate=float(row[6]),
                times_seen=int(row[7]),
                first_seen=first_seen,
                last_seen=last_seen,
                abstract_description=row[10],
            )
            patterns.append(p)

        logger.info(
            "Cross-target search returned %d patterns for tech=%s",
            len(patterns),
            techs,
        )
        return patterns

    except Exception:
        logger.exception("Cross-target pattern search failed")
        return []


def _embed_query(text: str) -> np.ndarray:
    """Embed a search query using the same strategy as pattern embedding."""
    embedding = _embed_via_bedrock(text)
    if embedding is not None:
        return embedding
    return _embed_hash_fallback(text)


# ---------------------------------------------------------------------------
# Agent prompt formatting
# ---------------------------------------------------------------------------


def format_patterns_for_agents(
    patterns: List[VulnPattern],
    max_chars: int = 4000,
) -> str:
    """Format retrieved patterns into a compact text block for agent prompts.

    Prioritizes high-success-rate, frequently-seen patterns.  Truncates to
    max_chars to avoid blowing up context windows.

    Args:
        patterns: List of VulnPattern from search_patterns().
        max_chars: Maximum character budget for the output string.

    Returns:
        A formatted string ready for injection into system/user prompts.
        Returns empty string if no patterns provided.
    """
    if not patterns:
        return ""

    # Sort by (success_rate * times_seen) descending — battle-tested patterns first
    ranked = sorted(
        patterns,
        key=lambda p: p.success_rate * p.times_seen,
        reverse=True,
    )

    lines: List[str] = [
        "=== CROSS-TARGET VULNERABILITY PATTERNS ===",
        "These patterns were validated on other targets with similar technology.",
        "Use them as hypotheses — adapt to the current target before testing.",
        "",
    ]
    current_len = sum(len(line) + 1 for line in lines)

    for i, p in enumerate(ranked, 1):
        block = _format_single_pattern(i, p)
        block_len = len(block) + 1
        if current_len + block_len > max_chars:
            lines.append(f"... ({len(ranked) - i + 1} more patterns truncated)")
            break
        lines.append(block)
        current_len += block_len

    return "\n".join(lines)


def _format_single_pattern(index: int, pattern: VulnPattern) -> str:
    """Format one pattern into a compact multi-line block."""
    tech_str = ", ".join(pattern.tech_context) if pattern.tech_context else "any"
    parts = [
        f"[{index}] {pattern.vuln_type.upper()} (seen {pattern.times_seen}x, "
        f"{pattern.success_rate:.0%} success)",
        f"    Tech: {tech_str}",
        f"    Endpoint: {pattern.endpoint_pattern}" if pattern.endpoint_pattern else None,
        f"    Payload class: {pattern.payload_class}" if pattern.payload_class else None,
        f"    Defense: {pattern.defense_context}" if pattern.defense_context and pattern.defense_context != "none" else None,
        f"    Insight: {pattern.abstract_description[:200]}" if pattern.abstract_description else None,
    ]
    return "\n".join(p for p in parts if p is not None)
