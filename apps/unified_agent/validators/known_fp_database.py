"""
Known False-Positive Pattern Database — Reject findings that match well-known FP signatures.

Two categories of patterns:
1. STATIC: Hard-coded patterns from known platform behaviors (WordPress redirect_to, etc.)
2. DYNAMIC: Learned patterns loaded from client_memory (cross-run FP accumulation)

Usage:
    fp_db = KnownFPDatabase()
    fp_db.load_dynamic_patterns(client_memory_data)  # Load cross-run FPs
    match = fp_db.check(finding)
    if match and match.confidence >= 0.9:
        # Reject the finding — it matches a known false positive
"""
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


@dataclass
class FalsePositiveSignature:
    """A known false-positive pattern."""
    fp_id: str
    vuln_class: str                        # Canonical validator category (xss, sqli, redirect, etc.)
    reason: str                            # Human-readable explanation
    confidence: float = 0.95               # How sure we are (0.0-1.0)
    source: str = "static"                 # "static" or "cross_run"
    # Matching criteria — a finding must match ALL non-None criteria
    param_names: Optional[List[str]] = None           # Parameter names that indicate FP
    title_patterns: Optional[List[str]] = None        # Regex patterns for title
    url_patterns: Optional[List[str]] = None          # Regex patterns for URL path
    platform_indicators: Optional[List[str]] = None   # Strings in URL/evidence suggesting platform
    requires_missing_proof: Optional[str] = None      # Proof key that MUST be absent for FP
    evidence_patterns: Optional[List[str]] = None     # Patterns in evidence that indicate FP
    max_severity: Optional[str] = None                # FP only if severity <= this level


def _extract_param(finding: Dict[str, Any]) -> str:
    """Extract the injectable parameter name from a finding."""
    for key in ("parameter", "param", "injectable_param"):
        val = finding.get(key)
        if val:
            return str(val).strip().lower()
    # Try to extract from URL query string
    url = finding.get("url") or finding.get("affected_target") or ""
    try:
        parsed = urlparse(url)
        if parsed.query:
            # Return first param name
            return parsed.query.split("=")[0].split("&")[0].lower()
    except Exception:
        pass
    # Try exploit_evidence
    ev = finding.get("exploit_evidence") or {}
    if isinstance(ev, dict):
        for key in ("parameter", "param", "injectable_param"):
            val = ev.get(key)
            if val:
                return str(val).strip().lower()
    return ""


def _get_url(finding: Dict[str, Any]) -> str:
    """Extract URL from finding."""
    return str(
        finding.get("url")
        or finding.get("affected_target")
        or finding.get("affected_url")
        or finding.get("location")
        or ""
    ).strip()


def _get_evidence_text(finding: Dict[str, Any]) -> str:
    """Combine all evidence fields into searchable text."""
    parts = []
    for key in ("evidence", "evidence_text", "http_response_proof", "description_md",
                 "http_response", "summary"):
        val = finding.get(key)
        if val:
            parts.append(str(val))
    ev = finding.get("exploit_evidence")
    if isinstance(ev, dict):
        for key in ("confirmation_type", "response_excerpt", "body_excerpt"):
            val = ev.get(key)
            if val:
                parts.append(str(val))
    return "\n".join(parts).lower()


# ---- Static FP Signatures ----
# These are platform-specific behaviors that look like vulns but are by design.

_STATIC_SIGNATURES: List[FalsePositiveSignature] = [
    # === OPEN REDIRECT FPs ===
    FalsePositiveSignature(
        fp_id="FP-REDIRECT-001",
        vuln_class="redirect",
        reason="Login/auth redirect parameter — by design, protected by domain allowlist",
        confidence=0.95,
        param_names=[
            "redirect_to", "return_to", "returnto", "next", "continue",
            "continueto", "callback_url", "redirect_url", "redirect_uri",
            "return_url", "return", "goto", "dest", "destination",
            "redir", "redirect", "forward", "forward_url", "target",
            "returnurl", "go",
        ],
        requires_missing_proof="redirect_confirmed",  # Only FP if redirect wasn't actually confirmed
    ),
    FalsePositiveSignature(
        fp_id="FP-REDIRECT-002",
        vuln_class="redirect",
        reason="WordPress wp_safe_redirect() validates against domain allowlist",
        confidence=0.97,
        platform_indicators=["wp-login", "wp-admin", "wordpress"],
        param_names=["redirect_to"],
    ),
    FalsePositiveSignature(
        fp_id="FP-REDIRECT-003",
        vuln_class="redirect",
        reason="OAuth/OIDC redirect_uri — validated against registered URIs by spec",
        confidence=0.90,
        param_names=["redirect_uri"],
        url_patterns=[r"/oauth", r"/authorize", r"/auth/", r"/oidc/"],
    ),
    FalsePositiveSignature(
        fp_id="FP-REDIRECT-004",
        vuln_class="redirect",
        reason="CMS redirect parameter (Coda, Notion, etc.) — application-level validation",
        confidence=0.92,
        param_names=["continueto", "continue_to"],
        platform_indicators=["coda.io", "notion.so"],
    ),

    # === CORS FPs ===
    FalsePositiveSignature(
        fp_id="FP-CORS-001",
        vuln_class="cors",
        reason="Wildcard CORS (Access-Control-Allow-Origin: *) without credentials is safe per spec",
        confidence=0.98,
        title_patterns=[r"cors.*wildcard", r"cors.*\*", r"access.control.*\*"],
        requires_missing_proof="credentials_allowed",
    ),
    FalsePositiveSignature(
        fp_id="FP-CORS-002",
        vuln_class="cors",
        reason="CORS on public CDN/static asset endpoint — no sensitive data",
        confidence=0.93,
        url_patterns=[r"/static/", r"/assets/", r"/public/", r"/cdn/", r"\.js$", r"\.css$", r"\.png$"],
        title_patterns=[r"cors"],
    ),

    # === SSRF FPs ===
    FalsePositiveSignature(
        fp_id="FP-SSRF-001",
        vuln_class="ssrf",
        reason="URL reflected in HTML (anchor, image, form) — not server-side fetch",
        confidence=0.92,
        evidence_patterns=[r"<a\s+href=", r"<img\s+src=", r"<form\s+action="],
        requires_missing_proof="oob_interaction",
    ),
    FalsePositiveSignature(
        fp_id="FP-SSRF-002",
        vuln_class="ssrf",
        reason="URL in JSON response field — application echoes input, no server-side fetch",
        confidence=0.88,
        evidence_patterns=[r'"url"\s*:\s*"http', r'"link"\s*:\s*"http', r'"redirect"\s*:\s*"http'],
        requires_missing_proof="oob_interaction",
    ),

    # === XSS FPs ===
    FalsePositiveSignature(
        fp_id="FP-XSS-001",
        vuln_class="xss",
        reason="Payload HTML-encoded in response — sanitizer is working, XSS blocked",
        confidence=0.95,
        evidence_patterns=[r"&lt;script", r"&lt;img", r"&#60;", r"&#x3c;"],
        requires_missing_proof="xss_executed",
    ),
    FalsePositiveSignature(
        fp_id="FP-XSS-002",
        vuln_class="xss",
        reason="WAF/firewall blocked the request — payload never reached application",
        confidence=0.95,
        evidence_patterns=[
            r"(403|406|418)\s", r"blocked by", r"web application firewall",
            r"request blocked", r"access denied",
        ],
        requires_missing_proof="xss_executed",
    ),
    FalsePositiveSignature(
        fp_id="FP-XSS-003",
        vuln_class="xss",
        reason="Payload in JSON response (Content-Type: application/json) — not rendered as HTML",
        confidence=0.90,
        evidence_patterns=[r"content-type.*application/json"],
        requires_missing_proof="xss_executed",
    ),

    # === IDOR/Auth FPs ===
    FalsePositiveSignature(
        fp_id="FP-IDOR-001",
        vuln_class="auth",
        reason="Only public data returned (username, avatar, display_name) — not sensitive",
        confidence=0.90,
        evidence_patterns=[
            r'"username"', r'"display_name"', r'"avatar"', r'"avatar_url"',
            r'"profile_image"', r'"public_name"',
        ],
        requires_missing_proof="sensitive_data_leaked",
    ),
    FalsePositiveSignature(
        fp_id="FP-IDOR-002",
        vuln_class="auth",
        reason="GraphQL introspection is a feature, not a vulnerability",
        confidence=0.95,
        url_patterns=[r"/graphql"],
        title_patterns=[r"introspection", r"schema.*expos"],
    ),

    # === SQLi FPs ===
    FalsePositiveSignature(
        fp_id="FP-SQLI-001",
        vuln_class="sqli",
        reason="Generic 500 error without SQL error signature or data extraction",
        confidence=0.85,
        evidence_patterns=[r"internal server error", r"500\s"],
        requires_missing_proof="sql_error_detected",
    ),

    # === Info Disclosure FPs ===
    FalsePositiveSignature(
        fp_id="FP-INFO-001",
        vuln_class="info_disclosure",
        reason="Server version header is low/informational — not exploitable",
        confidence=0.95,
        title_patterns=[r"server.*version", r"version.*disclos", r"x-powered-by"],
        max_severity="LOW",
    ),
    FalsePositiveSignature(
        fp_id="FP-INFO-002",
        vuln_class="info_disclosure",
        reason="Missing security header (X-Frame-Options, HSTS, etc.) — informational only",
        confidence=0.95,
        title_patterns=[
            r"missing.*header", r"x-frame-options", r"strict-transport",
            r"content-security-policy", r"x-content-type",
        ],
        max_severity="LOW",
    ),

    # === RCE FPs ===
    FalsePositiveSignature(
        fp_id="FP-RCE-001",
        vuln_class="rce",
        reason="Server error without command output or timing proof — not exploitation",
        confidence=0.88,
        evidence_patterns=[r"internal server error", r"500\s"],
        requires_missing_proof="command_output",
    ),
]

# Severity ranking for max_severity comparison
_SEVERITY_RANK = {"INFO": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}


class KnownFPDatabase:
    """Database of known false-positive patterns for fast pre-validator filtering.

    Usage:
        db = KnownFPDatabase()
        db.load_dynamic_patterns(patterns_from_client_memory)
        match = db.check(finding)
        if match:
            # Reject the finding
    """

    def __init__(self):
        self._enabled = os.getenv("KNOWN_FP_DATABASE_ENABLED", "true").lower() in (
            "true", "1", "yes",
        )
        self._static: List[FalsePositiveSignature] = list(_STATIC_SIGNATURES)
        self._dynamic: List[FalsePositiveSignature] = []
        self._match_count: Dict[str, int] = {}  # fp_id → times matched

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def pattern_count(self) -> int:
        return len(self._static) + len(self._dynamic)

    def load_dynamic_patterns(self, patterns: List[Dict[str, Any]]) -> int:
        """Load cross-run FP patterns from client_memory.

        Expected format (from learning curator):
        [
            {
                "fp_id": "FP-DYN-...",
                "vuln_class": "redirect",
                "reason": "...",
                "param_names": [...],
                "url_patterns": [...],
                ...
            }
        ]

        Returns number of patterns loaded.
        """
        loaded = 0
        self._dynamic.clear()
        if not patterns or not isinstance(patterns, list):
            return 0

        for p in patterns:
            if not isinstance(p, dict):
                continue
            try:
                sig = FalsePositiveSignature(
                    fp_id=p.get("fp_id", f"FP-DYN-{loaded:03d}"),
                    vuln_class=p.get("vuln_class", ""),
                    reason=p.get("reason", "Cross-run learned false positive"),
                    confidence=float(p.get("confidence", 0.85)),
                    source="cross_run",
                    param_names=p.get("param_names"),
                    title_patterns=p.get("title_patterns"),
                    url_patterns=p.get("url_patterns"),
                    platform_indicators=p.get("platform_indicators"),
                    requires_missing_proof=p.get("requires_missing_proof"),
                    evidence_patterns=p.get("evidence_patterns"),
                    max_severity=p.get("max_severity"),
                )
                self._dynamic.append(sig)
                loaded += 1
            except Exception:
                continue

        if loaded:
            logger.info("Loaded %d dynamic FP patterns from cross-run learning", loaded)
        return loaded

    def check(self, finding: Dict[str, Any]) -> Optional[FalsePositiveSignature]:
        """Check if a finding matches a known false-positive pattern.

        Returns the matching signature (highest confidence) or None.
        """
        if not self._enabled:
            return None

        # Normalize finding fields once
        from apps.unified_agent.validators import _normalize_category
        vuln_class = _normalize_category(finding) or ""
        finding_type = str(finding.get("finding_type") or finding.get("type") or "").strip().lower()
        title = str(finding.get("title", "")).lower()
        url = _get_url(finding).lower()
        param = _extract_param(finding)
        severity = str(finding.get("severity", "MEDIUM")).strip().upper()
        evidence_text = _get_evidence_text(finding)
        # Build proof dict from actual finding fields — "validator_proof" doesn't exist.
        # These keys match the requires_missing_proof values used in _STATIC_SIGNATURES.
        _ev = finding.get("exploit_evidence") or {}
        if isinstance(_ev, str):
            _ev = {}
        proof = {
            "xss_executed": bool(
                finding.get("xss_executed")
                or _ev.get("xss_executed")
                or "xss_executed" in str(_ev.get("confirmation_type", ""))
            ),
            "oob_interaction": bool(
                finding.get("oob_dns_callback")
                or finding.get("oob_http_callback")
                or _ev.get("oob_callback")
            ),
            "redirect_confirmed": bool(
                finding.get("redirect_destination")
                or _ev.get("redirect_destination")
                or "redirect" in str(_ev.get("confirmation_type", ""))
            ),
            "credentials_allowed": bool(
                finding.get("cors_credentials")
                or _ev.get("cors_credentials_allowed")
            ),
            "sql_error_confirmed": bool(
                finding.get("sql_error")
                or finding.get("db_error")
                or "sql" in str(_ev.get("confirmation_type", "")).lower()
            ),
            "rce_confirmed": bool(
                finding.get("rce_proof")
                or finding.get("command_output")
                or "rce" in str(_ev.get("confirmation_type", "")).lower()
            ),
        }

        best_match: Optional[FalsePositiveSignature] = None
        best_confidence = 0.0

        for sig in self._static + self._dynamic:
            # vuln_class must match (or sig covers all)
            if sig.vuln_class and sig.vuln_class != vuln_class and sig.vuln_class != finding_type:
                # Also check if finding_type contains the vuln_class
                if sig.vuln_class not in finding_type:
                    continue

            if not self._matches(sig, title, url, param, severity, evidence_text, proof):
                continue

            if sig.confidence > best_confidence:
                best_match = sig
                best_confidence = sig.confidence

        if best_match:
            self._match_count[best_match.fp_id] = self._match_count.get(best_match.fp_id, 0) + 1
            logger.info(
                "KNOWN-FP MATCH: %s (%.0f%%) — %s",
                best_match.fp_id, best_match.confidence * 100, best_match.reason,
            )

        return best_match

    def _matches(
        self, sig: FalsePositiveSignature,
        title: str, url: str, param: str, severity: str,
        evidence_text: str, proof: Dict[str, Any],
    ) -> bool:
        """Check if a finding matches ALL criteria of a signature."""

        matched_any_criterion = False

        # param_names: finding param must be in the list
        if sig.param_names is not None:
            if not param or param not in sig.param_names:
                return False
            matched_any_criterion = True

        # title_patterns: at least one regex must match
        if sig.title_patterns is not None:
            if not any(re.search(p, title) for p in sig.title_patterns):
                return False
            matched_any_criterion = True

        # url_patterns: at least one regex must match
        if sig.url_patterns is not None:
            if not any(re.search(p, url) for p in sig.url_patterns):
                return False
            matched_any_criterion = True

        # platform_indicators: at least one must appear in URL or evidence
        if sig.platform_indicators is not None:
            combined = url + " " + evidence_text
            if not any(ind.lower() in combined for ind in sig.platform_indicators):
                return False
            matched_any_criterion = True

        # evidence_patterns: at least one regex must match in evidence text
        if sig.evidence_patterns is not None:
            if not any(re.search(p, evidence_text) for p in sig.evidence_patterns):
                return False
            matched_any_criterion = True

        # requires_missing_proof: proof key must be ABSENT (or falsy) for FP
        if sig.requires_missing_proof is not None:
            if proof.get(sig.requires_missing_proof):
                return False  # Proof exists → NOT a false positive
            matched_any_criterion = True

        # max_severity: finding severity must be <= this level
        if sig.max_severity is not None:
            sig_rank = _SEVERITY_RANK.get(sig.max_severity.upper(), 99)
            finding_rank = _SEVERITY_RANK.get(severity, 99)
            if finding_rank > sig_rank:
                return False
            matched_any_criterion = True

        # Must have matched at least one criterion (empty sig matches nothing)
        return matched_any_criterion

    def get_stats(self) -> Dict[str, Any]:
        """Return match statistics for monitoring."""
        return {
            "static_patterns": len(self._static),
            "dynamic_patterns": len(self._dynamic),
            "match_counts": dict(self._match_count),
            "total_matches": sum(self._match_count.values()),
        }
