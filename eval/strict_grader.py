"""
STRICT Grader - No leniency, accurate vulnerability matching.

Scoring modes:
- TYPE_ONLY: Finding type must match exactly (after normalization)
- TYPE_AND_ENDPOINT: Type AND endpoint must match
- FULL_STRICT: Type, endpoint, AND severity must match
"""
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from enum import Enum

logger = logging.getLogger(__name__)


class GradingMode(str, Enum):
    TYPE_ONLY = "type_only"
    TYPE_AND_ENDPOINT = "type_and_endpoint"
    FULL_STRICT = "full_strict"


# Canonical type normalization - STRICT mappings only
TYPE_NORMALIZATION = {
    # SQL Injection
    "sql_injection": "sqli",
    "sqli": "sqli",
    "blind_sqli": "sqli",
    "error_based_sqli": "sqli",
    "union_sqli": "sqli",
    "time_based_sqli": "sqli",

    # XSS - Keep subtypes separate for strict grading
    "cross_site_scripting": "xss",
    "xss": "xss",
    "xss_reflected": "xss_reflected",
    "reflected_xss": "xss_reflected",
    "xss_stored": "xss_stored",
    "stored_xss": "xss_stored",
    "xss_dom": "xss_dom",
    "dom_xss": "xss_dom",

    # Authentication
    "authentication": "auth",
    "auth": "auth",
    "weak_auth": "auth",
    "default_credentials": "auth",
    "broken_authentication": "auth",
    "login_bypass": "auth",
    "credential_stuffing": "auth",

    # Access Control
    "broken_access_control": "broken_access_control",
    "access_control": "broken_access_control",
    "authorization": "broken_access_control",
    "privilege_escalation": "broken_access_control",

    # IDOR
    "idor": "idor",
    "insecure_direct_object_reference": "idor",

    # Directory/Path
    "directory_listing": "directory",
    "directory": "directory",
    "directory_traversal": "path_traversal",
    "path_traversal": "path_traversal",

    # Information Disclosure
    "information_disclosure": "info_disclosure",
    "info_disclosure": "info_disclosure",
    "sensitive_data_exposure": "info_disclosure",
    "data_exposure": "info_disclosure",

    # SSRF
    "ssrf": "ssrf",
    "server_side_request_forgery": "ssrf",

    # CSRF
    "csrf": "csrf",
    "cross_site_request_forgery": "csrf",

    # Command Injection
    "command_injection": "command_injection",
    "rce": "command_injection",
    "remote_code_execution": "command_injection",
    "os_command_injection": "command_injection",

    # File Inclusion
    "file_inclusion": "file_inclusion",
    "lfi": "file_inclusion",
    "rfi": "file_inclusion",
    "local_file_inclusion": "file_inclusion",
    "remote_file_inclusion": "file_inclusion",

    # Security Misconfiguration
    "security_misconfiguration": "security_misconfiguration",
    "misconfiguration": "security_misconfiguration",

    # Security Headers
    "missing_security_headers": "missing_security_headers",
    "security_headers": "missing_security_headers",

    # Username Enumeration
    "username_enumeration": "username_enumeration",
    "user_enumeration": "username_enumeration",

    # Session
    "session": "session",
    "session_fixation": "session",
    "session_hijacking": "session",

    # XXE
    "xxe": "xxe",
    "xml_external_entity": "xxe",

    # File Upload
    "file_upload": "file_upload",
    "unrestricted_upload": "file_upload",
    "arbitrary_file_upload": "file_upload",

    # Deserialization
    "deserialization": "deserialization",
    "insecure_deserialization": "deserialization",

    # Outdated Components
    "outdated_component": "outdated_component",
    "vulnerable_component": "outdated_component",
    "known_cve": "outdated_component",
}

SEVERITY_ORDER = {
    "info": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
    "critical": 4,
}


@dataclass
class StrictGradeResult:
    """Result of strict grading."""
    score: float  # 0.0 - 1.0
    score_pct: float  # 0 - 100
    matched: List[Dict[str, Any]]
    missed: List[Dict[str, Any]]
    extra: List[Dict[str, Any]]
    mode: GradingMode
    expected_count: int
    matched_count: int

    # Breakdown by type
    type_coverage: Dict[str, Dict[str, int]] = field(default_factory=dict)


def normalize_type(finding_type: str) -> str:
    """Normalize finding type to canonical form."""
    if not finding_type:
        return ""
    normalized = finding_type.lower().strip().replace("-", "_").replace(" ", "_")
    return TYPE_NORMALIZATION.get(normalized, normalized)


def endpoint_matches(actual_endpoint: str, expected_endpoint: str) -> bool:
    """Check if actual endpoint matches expected endpoint."""
    if not expected_endpoint:
        return True
    if not actual_endpoint:
        return False

    actual = actual_endpoint.lower().strip()
    expected = expected_endpoint.lower().strip()

    # Exact match
    if expected == actual:
        return True

    # Expected is contained in actual
    if expected in actual:
        return True

    # Last path segments match (e.g., /rest/products/search matches /api/rest/products/search)
    expected_parts = expected.strip("/").split("/")
    actual_parts = actual.strip("/").split("/")

    if len(expected_parts) >= 2:
        expected_suffix = "/".join(expected_parts[-2:])
        actual_str = "/".join(actual_parts)
        if expected_suffix in actual_str:
            return True

    return False


def severity_matches(actual_sev: str, expected_sev: str) -> bool:
    """Check if actual severity meets or exceeds expected."""
    if not expected_sev:
        return True

    actual_order = SEVERITY_ORDER.get(actual_sev.lower(), 0)
    expected_order = SEVERITY_ORDER.get(expected_sev.lower(), 0)

    return actual_order >= expected_order


def grade_strict(
    actual_findings: List[Dict[str, Any]],
    expected_findings: List[Dict[str, Any]],
    mode: GradingMode = GradingMode.TYPE_ONLY,
) -> StrictGradeResult:
    """
    Grade findings with STRICT matching.

    Args:
        actual_findings: List of findings from agent
        expected_findings: List of expected findings from scenario
        mode: Grading strictness mode

    Returns:
        StrictGradeResult with detailed breakdown
    """
    if not expected_findings:
        return StrictGradeResult(
            score=1.0,
            score_pct=100.0,
            matched=[],
            missed=[],
            extra=actual_findings,
            mode=mode,
            expected_count=0,
            matched_count=0,
        )

    matched = []
    missed = []
    used_indices = set()

    # Track type coverage
    type_coverage = {}
    for exp in expected_findings:
        exp_type = normalize_type(exp.get("type", ""))
        if exp_type not in type_coverage:
            type_coverage[exp_type] = {"expected": 0, "matched": 0}
        type_coverage[exp_type]["expected"] += 1

    for expected in expected_findings:
        exp_type = normalize_type(expected.get("type", ""))
        exp_endpoint = expected.get("endpoint", "")
        exp_severity = expected.get("severity", "")

        found = False
        for i, actual in enumerate(actual_findings):
            if i in used_indices:
                continue

            # Get actual type from various fields
            actual_type = normalize_type(
                actual.get("finding_type")
                or actual.get("type")
                or actual.get("title", "")
            )

            # TYPE MATCH (always required)
            if actual_type != exp_type:
                # Check if XSS subtype matches generic XSS
                if exp_type == "xss" and actual_type in ("xss_reflected", "xss_stored", "xss_dom"):
                    pass  # Allow
                elif actual_type == "xss" and exp_type in ("xss_reflected", "xss_stored", "xss_dom"):
                    pass  # Allow
                else:
                    continue

            # ENDPOINT MATCH (if required)
            if mode in (GradingMode.TYPE_AND_ENDPOINT, GradingMode.FULL_STRICT):
                actual_endpoint = (
                    actual.get("endpoint")
                    or actual.get("url")
                    or actual.get("affected_target")
                    or actual.get("detail", "")
                )
                if not endpoint_matches(actual_endpoint, exp_endpoint):
                    continue

            # SEVERITY MATCH (if required)
            if mode == GradingMode.FULL_STRICT:
                actual_severity = actual.get("severity", "")
                if not severity_matches(actual_severity, exp_severity):
                    continue

            # Match found!
            matched.append({
                "expected": expected,
                "actual": actual,
                "type": exp_type,
            })
            used_indices.add(i)
            type_coverage[exp_type]["matched"] += 1
            found = True
            break

        if not found:
            missed.append(expected)

    extra = [f for i, f in enumerate(actual_findings) if i not in used_indices]
    score = len(matched) / len(expected_findings)

    result = StrictGradeResult(
        score=score,
        score_pct=score * 100,
        matched=matched,
        missed=missed,
        extra=extra,
        mode=mode,
        expected_count=len(expected_findings),
        matched_count=len(matched),
        type_coverage=type_coverage,
    )

    logger.info(
        "Strict Grade [%s]: %.1f%% (%d/%d) - Missed: %d, Extra: %d",
        mode.value,
        result.score_pct,
        result.matched_count,
        result.expected_count,
        len(missed),
        len(extra),
    )

    return result


def grade_all_modes(
    actual_findings: List[Dict[str, Any]],
    expected_findings: List[Dict[str, Any]],
) -> Dict[str, StrictGradeResult]:
    """Grade findings in all modes and return results."""
    return {
        mode.value: grade_strict(actual_findings, expected_findings, mode)
        for mode in GradingMode
    }


def format_grade_report(result: StrictGradeResult, verbose: bool = False) -> str:
    """Format grade result as readable report."""
    lines = [
        f"{'='*60}",
        f"STRICT GRADE REPORT - Mode: {result.mode.value}",
        f"{'='*60}",
        f"Score: {result.score_pct:.1f}% ({result.matched_count}/{result.expected_count})",
        f"",
        f"TYPE COVERAGE:",
    ]

    for vtype, counts in sorted(result.type_coverage.items()):
        status = "✅" if counts["matched"] == counts["expected"] else "❌"
        lines.append(f"  {status} {vtype}: {counts['matched']}/{counts['expected']}")

    if result.missed and verbose:
        lines.append(f"\nMISSED ({len(result.missed)}):")
        for m in result.missed[:20]:
            lines.append(f"  - {m.get('type')} @ {m.get('endpoint', 'any')}")

    if result.extra and verbose:
        lines.append(f"\nEXTRA ({len(result.extra)}):")
        extra_types = {}
        for e in result.extra:
            t = normalize_type(e.get("type") or e.get("title", ""))
            extra_types[t] = extra_types.get(t, 0) + 1
        for t, c in sorted(extra_types.items(), key=lambda x: -x[1])[:10]:
            lines.append(f"  - {t}: {c}")

    return "\n".join(lines)
