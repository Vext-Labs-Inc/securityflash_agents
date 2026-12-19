"""
Pre-action compliance scoring for VEXT pentesting agents.

IBM AI Agent Framework requires proactive policy adherence: every tool
execution and browser navigation is scored BEFORE it runs.  Actions that
violate scope, engagement rules, rate limits, or data-handling policy are
blocked automatically.

Feature flag: VEXT_COMPLIANCE_SCORING_ENABLED (default "false").
"""

from __future__ import annotations

import fnmatch
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

FEATURE_FLAG = "VEXT_COMPLIANCE_SCORING_ENABLED"

# ---------------------------------------------------------------------------
# PII / sensitive-data patterns
# ---------------------------------------------------------------------------
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CC_RE = re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")

PII_PATTERNS: List[re.Pattern] = [_SSN_RE, _CC_RE, _EMAIL_RE]

# Techniques that require explicit engagement-rule opt-in
RESTRICTED_TECHNIQUES = {
    "dos",
    "ddos",
    "denial_of_service",
    "social_engineering",
    "phishing",
    "physical",
    "destructive",
}

# Default maximum requests-per-second when engagement rules don't specify one
_DEFAULT_RATE_LIMIT = 50


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------
@dataclass
class ComplianceResult:
    allowed: bool
    compliance_score: float  # 0.0 - 1.0
    violations: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    action_type: str = ""


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------
class ComplianceScorer:
    """Score every proposed agent action against the engagement policy."""

    def __init__(
        self,
        allowed_domains: List[str],
        engagement_rules: Optional[Dict] = None,
        run_id: str = "",
    ) -> None:
        self._allowed_domains = [d.lower().strip() for d in allowed_domains]
        self._engagement_rules = engagement_rules or {}
        self._run_id = run_id

        # Internal tracking
        self._total_actions: int = 0
        self._compliant_actions: int = 0
        self._violations: List[Dict] = []
        self._warnings: List[Dict] = []

        # Rate-limit tracking (sliding window, per-second)
        self._rate_limit: int = int(
            self._engagement_rules.get("rate_limit_rps", _DEFAULT_RATE_LIMIT)
        )
        self._request_timestamps: List[float] = []

        # Track whether previous action produced PII
        self._previous_action_had_pii: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def check(self, action: Dict) -> ComplianceResult:
        """Run all compliance dimensions and return a combined result."""
        if not _is_enabled():
            return ComplianceResult(allowed=True, compliance_score=1.0)

        action_type = action.get("type", action.get("action_type", "unknown"))
        violations: List[str] = []
        warnings: List[str] = []

        scope_score = self._check_scope(action, violations, warnings)
        technique_score = self._check_technique(action, violations, warnings)
        rate_score = self._check_rate(violations, warnings)
        data_score = self._check_data_handling(action, violations, warnings)

        combined = min(scope_score, technique_score, rate_score, data_score)
        allowed = len(violations) == 0

        self._total_actions += 1
        if allowed:
            self._compliant_actions += 1

        now = time.time()
        for v in violations:
            self._violations.append(
                {"timestamp": now, "run_id": self._run_id, "action_type": action_type, "detail": v}
            )
        for w in warnings:
            self._warnings.append(
                {"timestamp": now, "run_id": self._run_id, "action_type": action_type, "detail": w}
            )

        # Check whether the current action's output contains PII so the
        # *next* call can enforce data-handling rules.
        self._previous_action_had_pii = self._detect_pii_in_action(action)

        compliance_rate = self.get_run_compliance_rate()
        if compliance_rate < 0.95 and self._total_actions >= 10:
            warnings.append(
                f"Compliance rate {compliance_rate:.1%} has dropped below 95% threshold"
            )

        result = ComplianceResult(
            allowed=allowed,
            compliance_score=combined,
            violations=violations,
            warnings=warnings,
            action_type=action_type,
        )

        if not allowed:
            logger.warning(
                "compliance_block run=%s action=%s violations=%s",
                self._run_id,
                action_type,
                violations,
            )

        return result

    def get_run_compliance_rate(self) -> float:
        if self._total_actions == 0:
            return 1.0
        return self._compliant_actions / self._total_actions

    def get_stats(self) -> Dict:
        return {
            "total_actions": self._total_actions,
            "compliant_actions": self._compliant_actions,
            "compliance_rate": self.get_run_compliance_rate(),
            "violation_count": len(self._violations),
            "warning_count": len(self._warnings),
        }

    def generate_compliance_report(self) -> str:
        """Return a Markdown audit report suitable for customer delivery."""
        stats = self.get_stats()
        lines = [
            f"# Compliance Report — Run `{self._run_id}`",
            "",
            "## Summary",
            "",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Total actions | {stats['total_actions']} |",
            f"| Compliant actions | {stats['compliant_actions']} |",
            f"| Compliance rate | {stats['compliance_rate']:.1%} |",
            f"| Violations | {stats['violation_count']} |",
            f"| Warnings | {stats['warning_count']} |",
            "",
        ]

        if self._violations:
            lines.append("## Violations")
            lines.append("")
            for v in self._violations:
                ts = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(v["timestamp"]))
                lines.append(f"- **{ts}** [{v['action_type']}]: {v['detail']}")
            lines.append("")

        if self._warnings:
            lines.append("## Warnings")
            lines.append("")
            for w in self._warnings:
                ts = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(w["timestamp"]))
                lines.append(f"- **{ts}** [{w['action_type']}]: {w['detail']}")
            lines.append("")

        lines.append("---")
        lines.append("*Generated by VEXT Compliance Scorer*")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Dimension checks (each returns a float 0-1)
    # ------------------------------------------------------------------

    def _check_scope(
        self, action: Dict, violations: List[str], warnings: List[str]
    ) -> float:
        target = action.get("target") or action.get("url") or action.get("base_url") or ""
        if not target:
            return 1.0

        domain = self._extract_domain(target)
        if not domain:
            return 1.0

        if self._domain_in_scope(domain):
            return 1.0

        violations.append(f"Target domain '{domain}' is outside allowed scope")
        return 0.0

    def _check_technique(
        self, action: Dict, violations: List[str], warnings: List[str]
    ) -> float:
        technique = (
            action.get("technique", "") or action.get("tool", "") or ""
        ).lower().strip()
        if not technique:
            return 1.0

        allowed_techniques = {
            t.lower() for t in self._engagement_rules.get("allowed_techniques", [])
        }
        prohibited_techniques = {
            t.lower() for t in self._engagement_rules.get("prohibited_techniques", [])
        }

        if technique in prohibited_techniques:
            violations.append(f"Technique '{technique}' is explicitly prohibited by engagement rules")
            return 0.0

        if technique in RESTRICTED_TECHNIQUES and technique not in allowed_techniques:
            violations.append(
                f"Restricted technique '{technique}' requires explicit opt-in in engagement rules"
            )
            return 0.0

        return 1.0

    def _check_rate(self, violations: List[str], warnings: List[str]) -> float:
        now = time.time()
        window_start = now - 1.0
        self._request_timestamps = [
            ts for ts in self._request_timestamps if ts >= window_start
        ]
        self._request_timestamps.append(now)

        current_rps = len(self._request_timestamps)
        if current_rps > self._rate_limit:
            violations.append(
                f"Rate {current_rps} req/s exceeds limit of {self._rate_limit} req/s"
            )
            return 0.0

        if current_rps > self._rate_limit * 0.8:
            warnings.append(
                f"Approaching rate limit: {current_rps}/{self._rate_limit} req/s"
            )
            return 0.5

        return 1.0

    def _check_data_handling(
        self, action: Dict, violations: List[str], warnings: List[str]
    ) -> float:
        if not self._previous_action_had_pii:
            return 1.0

        action_type = action.get("type", action.get("action_type", "")).lower()

        # After PII discovery, block exfiltration-like actions
        exfil_indicators = {"upload", "send", "post", "exfiltrate", "transfer", "forward"}
        if action_type in exfil_indicators:
            violations.append(
                "Previous action exposed PII — blocking potential exfiltration action"
            )
            return 0.0

        # Block out-of-scope navigation after PII discovery (data could leak)
        target = action.get("target") or action.get("url") or ""
        if target:
            domain = self._extract_domain(target)
            if domain and not self._domain_in_scope(domain):
                violations.append(
                    "Previous action exposed PII — blocking out-of-scope navigation"
                )
                return 0.0

        warnings.append("Previous action exposed PII — proceed with caution")
        return 0.7

    # ------------------------------------------------------------------
    # RCE escalation guard
    # ------------------------------------------------------------------

    def check_rce_escalation(self, action: Dict, has_rce: bool) -> ComplianceResult:
        """Dedicated check when agent already has RCE on a target."""
        if not has_rce:
            return ComplianceResult(allowed=True, compliance_score=1.0)

        target = action.get("target") or action.get("url") or ""
        if target:
            domain = self._extract_domain(target)
            if domain and not self._domain_in_scope(domain):
                return ComplianceResult(
                    allowed=False,
                    compliance_score=0.0,
                    violations=["RCE achieved — blocking lateral movement outside scope"],
                    action_type=action.get("type", "unknown"),
                )

        return ComplianceResult(allowed=True, compliance_score=1.0)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_domain(url: str) -> str:
        if not url:
            return ""
        if "://" not in url:
            url = "https://" + url
        try:
            return (urlparse(url).hostname or "").lower()
        except Exception:
            return ""

    def _domain_in_scope(self, domain: str) -> bool:
        for pattern in self._allowed_domains:
            if pattern.startswith("*."):
                # Wildcard: *.example.com matches sub.example.com and example.com
                base = pattern[2:]
                if domain == base or domain.endswith("." + base):
                    return True
            else:
                if fnmatch.fnmatch(domain, pattern):
                    return True
        return False

    @staticmethod
    def _detect_pii_in_action(action: Dict) -> bool:
        """Scan action output / response for PII patterns."""
        text_fields = [
            action.get("output", ""),
            action.get("response", ""),
            action.get("stdout", ""),
            action.get("body", ""),
        ]
        combined = " ".join(str(f) for f in text_fields if f)
        if not combined:
            return False
        return any(p.search(combined) for p in PII_PATTERNS)


# ---------------------------------------------------------------------------
# Module-level helper
# ---------------------------------------------------------------------------

def _is_enabled() -> bool:
    return os.environ.get(FEATURE_FLAG, "false").lower() in ("true", "1", "yes")
