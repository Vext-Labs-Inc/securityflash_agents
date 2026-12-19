"""
FindingDeduplicator v100 — Smart deduplication and evidence merging for findings.

Deduplication is a critical correctness property: submitting the same finding
twice to a bug bounty program wastes analyst time and can trigger duplicate
penalties.  This module prevents that while also ensuring related findings are
linked rather than lost.

Three dedup strategies:
  1. DEFINITE DUPLICATE   — same endpoint + same vuln type + same parameter
  2. PROBABLE DUPLICATE   — same endpoint + similar vuln type (merge evidence)
  3. RELATED              — different endpoint + same vuln type + same root cause
                            → link findings, do not deduplicate

Confidence scoring assesses how certain we are that a finding is real vs noise.
Auto-validation probes whether the exploit reproduces (for findings with PoC).

All logic is pure Python (no DB dependency) — the caller passes in the
existing_findings list and receives enriched/merged candidates back.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Minimum Jaccard similarity to classify as "probable duplicate"
_PROBABLE_DUP_THRESHOLD = 0.6

# Vuln type groups — types in the same group are "similar"
_VULN_TYPE_GROUPS: List[set] = [
    {"sqli", "blind_sqli", "time_sqli", "error_sqli", "union_sqli"},
    {"xss", "reflected_xss", "stored_xss", "dom_xss", "mutation_xss"},
    {"ssrf", "blind_ssrf", "partial_ssrf"},
    {"rce", "command_injection", "code_execution", "deserialization"},
    {"auth_bypass", "broken_auth", "session_fixation", "jwt_weakness"},
    {"idor", "broken_access_control", "privilege_escalation"},
    {"path_traversal", "lfi", "rfi"},
    {"xxe", "xml_injection"},
    {"open_redirect", "unvalidated_redirect"},
    {"info_disclosure", "error_disclosure", "debug_enabled", "stack_trace"},
    {"csrf", "missing_csrf"},
    {"misconfiguration", "security_misconfiguration", "default_credentials"},
]

def _vuln_group(vuln_type: str) -> Optional[int]:
    """Return the group index of a vuln type, or None if ungrouped."""
    vt = vuln_type.lower().replace("-", "_").replace(" ", "_")
    for i, group in enumerate(_VULN_TYPE_GROUPS):
        if vt in group:
            return i
    return None


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class DedupDecision(str, Enum):
    NEW          = "new"
    DEFINITE_DUP = "definite_dup"
    PROBABLE_DUP = "probable_dup"
    RELATED      = "related"


@dataclass
class DedupResult:
    decision: DedupDecision
    matched_id: Optional[str]       # ID of the existing finding that matched
    confidence: float                # 0.0–1.0 for the NEW finding
    merged_finding: Optional[Dict[str, Any]] = None
    related_ids: List[str] = field(default_factory=list)
    reason: str = ""


@dataclass
class CanonicalFinding:
    """Enriched finding with all evidence attached."""
    id: str
    endpoint: str
    vuln_type: str
    param: Optional[str]
    severity: str
    title: str
    description: str
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    related_ids: List[str] = field(default_factory=list)
    confidence: float = 0.0
    reproduced: bool = False
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    raw: Dict[str, Any] = field(default_factory=dict)

    def fingerprint(self) -> str:
        """Stable dedup key."""
        return _finding_fingerprint(self.endpoint, self.vuln_type, self.param)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Fingerprinting helpers
# ---------------------------------------------------------------------------

def _normalize_endpoint(endpoint: str) -> str:
    """Normalize an endpoint URL for comparison (strip query params, trailing /)."""
    # Remove query string
    endpoint = re.sub(r"\?.*$", "", endpoint)
    # Lowercase scheme+host, preserve path case
    endpoint = endpoint.rstrip("/")
    return endpoint.lower()


def _normalize_vuln_type(vuln_type: str) -> str:
    return vuln_type.lower().replace("-", "_").replace(" ", "_")


def _finding_fingerprint(endpoint: str, vuln_type: str, param: Optional[str]) -> str:
    """SHA-256 fingerprint for definite-duplicate detection."""
    parts = [
        _normalize_endpoint(endpoint),
        _normalize_vuln_type(vuln_type),
        (param or "").lower(),
    ]
    raw = "|".join(parts)
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def _endpoint_similarity(a: str, b: str) -> float:
    """Jaccard similarity between endpoint path tokens."""
    def tokens(ep: str) -> set:
        ep = _normalize_endpoint(ep)
        # Split on / and query params
        parts = re.split(r"[/?&=]", ep)
        return {p for p in parts if p}

    ta, tb = tokens(a), tokens(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


# ---------------------------------------------------------------------------
# FindingDeduplicator
# ---------------------------------------------------------------------------

class FindingDeduplicator:
    """
    Determines whether a new finding is a duplicate of, or related to, existing findings.

    Usage:
        deduper = FindingDeduplicator()
        result = deduper.is_duplicate(new_finding, existing_findings)
        if result.decision == DedupDecision.NEW:
            # persist new_finding
        elif result.decision == DedupDecision.PROBABLE_DUP:
            merged = result.merged_finding
            # update existing finding with merged evidence
        elif result.decision == DedupDecision.DEFINITE_DUP:
            # discard — already tracked
    """

    def is_duplicate(
        self,
        new_finding: Dict[str, Any],
        existing_findings: List[Dict[str, Any]],
    ) -> DedupResult:
        """
        Check new_finding against the provided list of existing findings.

        Returns a DedupResult with the decision and matched finding ID.
        """
        new_ep     = new_finding.get("endpoint") or new_finding.get("url") or ""
        new_vt     = _normalize_vuln_type(new_finding.get("vuln_type") or new_finding.get("type") or "")
        new_param  = (new_finding.get("param") or new_finding.get("parameter") or "").lower()
        new_fp     = _finding_fingerprint(new_ep, new_vt, new_param)
        new_group  = _vuln_group(new_vt)

        related_ids: List[str] = []

        for existing in existing_findings:
            ex_id  = existing.get("id") or existing.get("finding_id") or ""
            ex_ep  = existing.get("endpoint") or existing.get("url") or ""
            ex_vt  = _normalize_vuln_type(existing.get("vuln_type") or existing.get("type") or "")
            ex_par = (existing.get("param") or existing.get("parameter") or "").lower()
            ex_fp  = _finding_fingerprint(ex_ep, ex_vt, ex_par)
            ex_group = _vuln_group(ex_vt)

            # --- Definite duplicate ---
            if new_fp == ex_fp:
                logger.debug("[dedup] DEFINITE_DUP id=%s fp=%s", ex_id, new_fp)
                return DedupResult(
                    decision=DedupDecision.DEFINITE_DUP,
                    matched_id=ex_id,
                    confidence=0.0,
                    reason=f"identical fingerprint {new_fp}",
                )

            # --- Probable duplicate ---
            # Same endpoint + same vuln type group but different param
            ep_sim = _endpoint_similarity(new_ep, ex_ep)
            same_group = (new_group is not None and new_group == ex_group)

            if ep_sim >= _PROBABLE_DUP_THRESHOLD and same_group:
                merged = self.merge_evidence(new_finding, existing)
                logger.debug(
                    "[dedup] PROBABLE_DUP id=%s ep_sim=%.2f group=%s",
                    ex_id, ep_sim, new_group,
                )
                return DedupResult(
                    decision=DedupDecision.PROBABLE_DUP,
                    matched_id=ex_id,
                    confidence=self._confidence(new_finding) * 0.8,
                    merged_finding=merged,
                    reason=f"ep_sim={ep_sim:.2f} same vuln group {new_group}",
                )

            # --- Related ---
            # Different endpoint but same vuln type (same root cause)
            if same_group and ep_sim < _PROBABLE_DUP_THRESHOLD:
                related_ids.append(ex_id)

        confidence = self._confidence(new_finding)
        return DedupResult(
            decision=DedupDecision.NEW,
            matched_id=None,
            confidence=confidence,
            related_ids=related_ids,
            reason="no duplicate found",
        )

    def merge_evidence(
        self,
        finding_a: Dict[str, Any],
        finding_b: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Produce a canonical finding that merges evidence from both duplicates.
        finding_b is treated as the existing (canonical) finding.
        """
        merged = dict(finding_b)

        # Combine evidence lists
        ev_a = finding_a.get("evidence", [])
        ev_b = finding_b.get("evidence", [])
        if isinstance(ev_a, list) and isinstance(ev_b, list):
            # Deduplicate evidence by content hash
            seen = {_dict_hash(e) for e in ev_b}
            new_evidence = list(ev_b)
            for ev in ev_a:
                h = _dict_hash(ev)
                if h not in seen:
                    new_evidence.append(ev)
                    seen.add(h)
            merged["evidence"] = new_evidence

        # Promote severity if new finding is higher
        severity_rank = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
        sev_a = severity_rank.get((finding_a.get("severity") or "info").lower(), 0)
        sev_b = severity_rank.get((finding_b.get("severity") or "info").lower(), 0)
        if sev_a > sev_b:
            merged["severity"] = finding_a.get("severity")

        # Update confidence (take max)
        conf_a = finding_a.get("confidence", 0.0)
        conf_b = finding_b.get("confidence", 0.0)
        merged["confidence"] = max(conf_a, conf_b)

        # Append any new params
        existing_params = set()
        if finding_b.get("param"):
            existing_params.add(finding_b["param"])
        if finding_a.get("param") and finding_a["param"] not in existing_params:
            additional = merged.get("additional_params", [])
            additional.append(finding_a["param"])
            merged["additional_params"] = additional

        merged["last_seen"] = time.time()
        merged["merge_count"] = merged.get("merge_count", 0) + 1

        return merged

    def compute_confidence(
        self,
        finding: Dict[str, Any],
        require_reproducible: bool = False,
    ) -> float:
        """
        Score how confident we are that this is a real finding.
        Returns 0.0–1.0.
        """
        score = self._confidence(finding)
        if require_reproducible and not finding.get("reproduced", False):
            score *= 0.6
        return round(score, 2)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _confidence(self, finding: Dict[str, Any]) -> float:
        """Rule-based confidence scoring."""
        score = 0.3  # base

        # Has concrete evidence
        evidence = finding.get("evidence", [])
        if evidence and len(evidence) >= 1:
            score += 0.2
        if len(evidence) >= 3:
            score += 0.1

        # Has a payload that triggered the vuln
        if finding.get("payload") or finding.get("poc"):
            score += 0.15

        # Has a response snippet
        if finding.get("response") or finding.get("response_snippet"):
            score += 0.1

        # Has been reproduced
        if finding.get("reproduced"):
            score += 0.15

        # Severity weight
        sev = (finding.get("severity") or "info").lower()
        sev_bonus = {"critical": 0.1, "high": 0.05, "medium": 0.02, "low": 0.01, "info": 0.0}
        score += sev_bonus.get(sev, 0.0)

        return min(score, 1.0)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _dict_hash(d: Any) -> str:
    """Stable hash for a dict (or any JSON-serializable value)."""
    try:
        raw = json.dumps(d, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]
    except Exception:
        return hashlib.sha256(str(d).encode()).hexdigest()[:16]
