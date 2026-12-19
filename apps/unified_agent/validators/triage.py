"""
Pre-Validator Triage — Classify findings and check evidence completeness before validation.

Sits between the quality gate and the deterministic validator to:
1. Normalize the vulnerability class
2. Check the known-FP database
3. Verify minimum evidence requirements per vuln class
4. Select the appropriate validation strategy

Findings missing required evidence are rejected with a specific reason,
saving validator resources and reducing noise.

Usage:
    triager = FindingTriager(fp_database=fp_db)
    decision = triager.triage(finding)
    if not decision.proceed:
        # Finding needs more evidence or is a known FP
        log(decision.reason)
        return
"""
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class TriageDecision:
    """Result of triage evaluation."""
    proceed: bool                                # Should we attempt validation?
    vuln_class: str = ""                         # Normalized vulnerability class
    validation_strategy: str = "deterministic"   # deterministic, browser, oob, manual
    reason: str = ""                             # Why we decided this way
    known_fp_match: Optional[str] = None         # FP-ID if matched
    missing_evidence: List[str] = field(default_factory=list)  # Fields that need to be gathered
    priority: int = 3                            # 1=urgent, 5=low


# Minimum evidence fields required per vulnerability class.
# If ANY required field is missing/empty, triage rejects the finding.
EVIDENCE_REQUIREMENTS: Dict[str, Dict[str, str]] = {
    "sqli": {
        "affected_url": "URL of the vulnerable endpoint",
        "payload_used": "SQL injection payload that was sent",
    },
    "xss": {
        "affected_url": "URL of the vulnerable endpoint",
        "payload_used": "XSS payload that was sent",
    },
    "ssrf": {
        "affected_url": "URL of the vulnerable endpoint",
        "payload_used": "SSRF payload (internal URL or OOB callback)",
    },
    "ssti": {
        "affected_url": "URL of the vulnerable endpoint",
        "payload_used": "Template injection expression",
    },
    "redirect": {
        "affected_url": "URL with redirect parameter",
    },
    "rce": {
        "affected_url": "URL of the vulnerable endpoint",
        "payload_used": "Command injection payload",
    },
    "lfi": {
        "affected_url": "URL of the vulnerable endpoint",
        "payload_used": "Path traversal payload (e.g., ../../etc/passwd)",
    },
    "xxe": {
        "affected_url": "URL of the vulnerable endpoint",
        "payload_used": "XXE payload with external entity",
    },
    "auth": {
        "affected_url": "URL of the endpoint with broken access control",
    },
}

# Map vuln class to preferred validation strategy
VALIDATION_STRATEGIES: Dict[str, str] = {
    "xss": "browser",           # Needs headless browser for JS execution
    "sqli": "deterministic",    # Boolean/error/time-based via HTTP
    "ssrf": "oob",              # Needs OOB callback verification
    "ssti": "deterministic",    # Expression evaluation via HTTP
    "redirect": "deterministic",  # HTTP redirect following
    "rce": "deterministic",     # Command output or timing via HTTP
    "lfi": "deterministic",     # File content in response
    "xxe": "oob",               # OOB callback for blind XXE
    "auth": "deterministic",    # Response comparison
}

# Priority mapping — higher impact = lower number
PRIORITY_MAP: Dict[str, int] = {
    "rce": 1, "sqli": 1, "auth": 2, "ssrf": 2, "xxe": 2,
    "xss": 3, "ssti": 3, "lfi": 3, "redirect": 4,
}


def _get_field(finding: Dict[str, Any], field_name: str) -> str:
    """Extract a field from finding, checking multiple possible locations."""
    # Direct fields
    val = finding.get(field_name, "")
    if val:
        return str(val).strip()

    # Common aliases
    aliases = {
        "affected_url": ["url", "affected_target", "affected_url", "location", "target_url"],
        "payload_used": ["payload", "payload_used", "exploit_payload"],
        "parameter": ["param", "parameter", "injectable_param"],
    }
    for alias in aliases.get(field_name, []):
        val = finding.get(alias, "")
        if val:
            return str(val).strip()

    # Check exploit_evidence
    ev = finding.get("exploit_evidence")
    if isinstance(ev, dict):
        val = ev.get(field_name, "")
        if val:
            return str(val).strip()
        for alias in aliases.get(field_name, []):
            val = ev.get(alias, "")
            if val:
                return str(val).strip()

    return ""


class FindingTriager:
    """Pre-validator triage: classify, screen, and check evidence before validation.

    Args:
        fp_database: Optional KnownFPDatabase instance for FP screening
    """

    def __init__(self, fp_database=None):
        self._enabled = os.getenv("TRIAGE_ENABLED", "true").lower() in (
            "true", "1", "yes",
        )
        self._fp_db = fp_database
        self._rejection_count = 0
        self._pass_count = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    def triage(self, finding: Dict[str, Any]) -> TriageDecision:
        """Triage a finding candidate before sending to validator.

        Steps:
        1. Normalize vulnerability class
        2. Check known-FP database
        3. Check evidence completeness
        4. Select validation strategy + priority

        Returns:
            TriageDecision with proceed=True/False and details
        """
        if not self._enabled:
            return TriageDecision(proceed=True, reason="triage disabled")

        # 1. Normalize vulnerability class
        from apps.unified_agent.validators import _normalize_category
        vuln_class = _normalize_category(finding) or ""

        if not vuln_class:
            # Unknown type — let validator handle it
            self._pass_count += 1
            return TriageDecision(
                proceed=True,
                vuln_class="unknown",
                validation_strategy="manual",
                reason="unknown vulnerability class — passing to validator",
                priority=5,
            )

        # 2. Check known-FP database (if available)
        if self._fp_db:
            fp_match = self._fp_db.check(finding)
            if fp_match and fp_match.confidence >= 0.9:
                self._rejection_count += 1
                return TriageDecision(
                    proceed=False,
                    vuln_class=vuln_class,
                    reason=f"Known false positive: {fp_match.reason}",
                    known_fp_match=fp_match.fp_id,
                )

        # 3. Check evidence completeness
        requirements = EVIDENCE_REQUIREMENTS.get(vuln_class, {})
        missing = []
        for field_name, description in requirements.items():
            if not _get_field(finding, field_name):
                missing.append(f"{field_name} ({description})")

        if missing:
            self._rejection_count += 1
            logger.info(
                "TRIAGE: Missing evidence for '%s' [%s]: %s",
                str(finding.get("title", "?"))[:60], vuln_class, ", ".join(missing),
            )
            return TriageDecision(
                proceed=False,
                vuln_class=vuln_class,
                reason=f"Missing required evidence: {', '.join(missing)}",
                missing_evidence=missing,
            )

        # 4. Select validation strategy + priority
        strategy = VALIDATION_STRATEGIES.get(vuln_class, "deterministic")
        priority = PRIORITY_MAP.get(vuln_class, 3)

        self._pass_count += 1
        return TriageDecision(
            proceed=True,
            vuln_class=vuln_class,
            validation_strategy=strategy,
            reason="triage passed — evidence complete",
            priority=priority,
        )

    def get_stats(self) -> Dict[str, Any]:
        """Return triage statistics."""
        total = self._rejection_count + self._pass_count
        return {
            "enabled": self._enabled,
            "total_triaged": total,
            "rejected": self._rejection_count,
            "passed": self._pass_count,
            "rejection_rate": round(self._rejection_count / max(total, 1), 2),
        }
