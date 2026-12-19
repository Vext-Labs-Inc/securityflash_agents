"""Grade agent findings against expected CTF scenario outcomes."""
import logging
from dataclasses import dataclass
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

# Type aliases: expected_type -> list of actual types that should match
# Comprehensive mapping for multi-platform training (Juice Shop, DVWA, bWAPP, Gruyere, Natas, HackThisSite)
TYPE_ALIASES = {
    # Injection types
    "sqli": ["sqli", "sql_injection", "sql", "injection", "blind_sqli", "error_based_sqli",
             "union_sqli", "time_based_sqli", "nosql_injection", "nosqli"],
    "xss": ["xss", "xss_reflected", "xss_stored", "xss_dom", "cross_site_scripting",
            "reflected_xss", "stored_xss", "dom_xss", "script_injection"],
    "command_injection": ["command_injection", "injection", "rce", "remote_code_execution",
                          "os_command_injection", "shell_injection", "code_injection", "code_execution"],

    # Authentication & Authorization
    "auth": ["auth", "default_credentials", "weak_auth", "weak_credentials", "authentication",
             "broken_authentication", "credential", "login", "brute_force", "password_bypass",
             "authentication_bypass", "session_hijacking", "cookie_manipulation"],
    "username_enumeration": ["username_enumeration", "user_enumeration", "enumeration",
                             "account_enumeration", "email_enumeration"],
    "broken_access_control": ["broken_access_control", "access_control", "authorization",
                              "privilege_escalation", "horizontal_privilege_escalation",
                              "vertical_privilege_escalation", "forced_browsing", "mass_assignment"],
    "idor": ["idor", "insecure_direct_object_reference", "direct_object_reference",
             "object_reference", "parameter_manipulation", "id_manipulation"],
    "session": ["session", "session_fixation", "session_hijacking", "cookie_manipulation",
                "weak_session", "session_management", "jwt", "token_manipulation"],

    # Information Disclosure
    "directory": ["directory", "directory_listing", "information_disclosure", "exposed_files",
                  "security_misconfiguration", "sensitive_data_exposure", "path_disclosure"],
    "info_disclosure": ["info_disclosure", "information_disclosure", "sensitive_data_exposure",
                        "security_misconfiguration", "missing_security_headers", "insecure_cookies",
                        "outdated_component", "known_cve", "version_disclosure", "source_code_disclosure",
                        "error_message", "stack_trace", "debug_info", "config_disclosure"],
    "sensitive_data_exposure": ["sensitive_data_exposure", "data_exposure", "pii_exposure",
                                "credential_exposure", "key_exposure", "secret_exposure"],

    # File-based vulnerabilities
    "file_inclusion": ["file_inclusion", "path_traversal", "lfi", "rfi", "directory_traversal",
                       "local_file_inclusion", "remote_file_inclusion", "file_read"],
    "path_traversal": ["path_traversal", "directory_traversal", "file_inclusion", "lfi",
                       "dot_dot_slash", "relative_path_traversal"],
    "file_upload": ["file_upload", "unrestricted_upload", "malicious_upload",
                    "arbitrary_file_upload", "dangerous_file_type", "upload_bypass"],

    # XML/API vulnerabilities
    "xxe": ["xxe", "xml_injection", "xml_external_entity", "xml_entity_expansion",
            "billion_laughs", "xml_bomb"],
    "ssrf": ["ssrf", "server_side_request_forgery", "request_forgery", "url_redirect",
             "open_redirect"],
    "csrf": ["csrf", "cross_site_request_forgery", "xsrf", "request_forgery",
             "state_changing_request"],

    # Configuration & Infrastructure
    "security_misconfiguration": ["security_misconfiguration", "misconfiguration", "config",
                                  "configuration", "default_config", "insecure_config",
                                  "exposed_admin", "debug_enabled", "directory_indexing"],
    "missing_security_headers": ["missing_security_headers", "security_headers", "headers",
                                 "csp", "x_frame_options", "hsts", "content_security_policy"],
    "outdated_component": ["outdated_component", "vulnerable_component", "cve", "known_cve",
                           "vulnerable_dependency", "outdated_library", "version_vulnerability"],

    # Advanced
    "deserialization": ["deserialization", "insecure_deserialization", "object_injection",
                        "pickle", "yaml_deserialization", "json_deserialization"],
    "weak_crypto": ["weak_crypto", "weak_encryption", "crypto", "cryptography",
                    "predictable", "reversible_encryption", "weak_hash", "md5", "sha1"],
}


@dataclass
class GradeResult:
    score: float  # 0.0 - 1.0
    matched: List[Dict[str, Any]]
    missed: List[Dict[str, Any]]
    extra: List[Dict[str, Any]]  # findings not in expected


def _type_matches(actual_type: str, expected_type: str) -> bool:
    """Check if actual finding type matches expected type using aliases."""
    actual_lower = actual_type.lower().strip()
    expected_lower = expected_type.lower().strip()

    # Direct substring match
    if expected_lower in actual_lower or actual_lower in expected_lower:
        return True

    # Check aliases: does actual_type match any alias of expected_type?
    aliases = TYPE_ALIASES.get(expected_lower, [])
    for alias in aliases:
        if alias in actual_lower or actual_lower in alias:
            return True

    return False


def fuzzy_match(actual: Dict[str, Any], expected: Dict[str, Any]) -> bool:
    """Check if an actual finding matches an expected finding."""
    # Get expected type
    expected_type = expected.get("type", "")
    if not expected_type:
        return True  # No type requirement, match on other criteria

    # Get actual type: prefer finding_type (from Finding model), fall back to type (from tool output)
    actual_type = actual.get("finding_type") or actual.get("type") or ""

    # Try direct type matching first
    if actual_type:
        if _type_matches(actual_type, expected_type):
            pass  # Type matches, continue to other criteria
        else:
            return False  # Type mismatch
    else:
        # No type field - try category-based fallback mapping
        actual_category = (actual.get("category") or "").lower()
        if actual_category:
            # Map Finding category enum to expected types
            category_type_map = {
                "injection": ["sqli", "xss", "command_injection", "xxe", "file_inclusion"],
                "authz": ["auth", "idor", "broken_access_control", "csrf"],
                "config": ["security_misconfiguration", "directory", "info_disclosure"],
                "exposure": ["info_disclosure", "sensitive_data_exposure", "directory"],
                "recon": ["info_disclosure"],
                "other": [],
            }
            matched_via_category = False
            for cat, cat_types in category_type_map.items():
                if cat in actual_category and expected_type.lower() in cat_types:
                    matched_via_category = True
                    break
            if not matched_via_category:
                return False  # Category doesn't map to expected type
        else:
            return False  # No type info at all

    # Match on endpoint (if specified) — relaxed: skip if actual has no endpoint info
    expected_endpoint = expected.get("endpoint", "")
    if expected_endpoint:
        actual_endpoint = (
            actual.get("endpoint", "")
            or actual.get("url", "")
            or actual.get("affected_target", "")  # Finding model field
            or actual.get("detail", "")
            or actual.get("evidence", "")
            or actual.get("content", "")
        )
        # Only fail endpoint match if actual has endpoint info but it doesn't match
        # If actual has no endpoint info at all, allow the type match to carry it
        if actual_endpoint:
            actual_endpoint_str = str(actual_endpoint).lower()
            expected_endpoint_lower = expected_endpoint.lower()

            # Direct substring match
            if expected_endpoint_lower in actual_endpoint_str:
                pass  # Match found
            else:
                # Try partial path matching (last 2 segments)
                # e.g., "/rest/products/search" -> "products/search"
                expected_parts = expected_endpoint_lower.strip("/").split("/")
                if len(expected_parts) >= 2:
                    partial = "/".join(expected_parts[-2:])
                    if partial not in actual_endpoint_str:
                        return False  # Partial path doesn't match either
                else:
                    return False  # No partial match possible and direct match failed

    # Match on severity (if specified, allow equal or higher)
    severity_order = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
    expected_sev = expected.get("severity", "").lower()
    actual_sev = (actual.get("severity", "") or "").lower()
    if expected_sev and actual_sev:
        if severity_order.get(actual_sev, 0) < severity_order.get(expected_sev, 0):
            return False

    return True


def grade(actual_findings: List[Dict[str, Any]], expected_findings: List[Dict[str, Any]]) -> GradeResult:
    """Score agent findings against expected findings."""
    if not expected_findings:
        return GradeResult(score=1.0, matched=[], missed=[], extra=actual_findings)

    matched = []
    missed = []
    used_actual = set()

    for expected in expected_findings:
        found = False
        for i, actual in enumerate(actual_findings):
            if i in used_actual:
                continue
            if fuzzy_match(actual, expected):
                matched.append({"expected": expected, "actual": actual})
                used_actual.add(i)
                found = True
                break
        if not found:
            missed.append(expected)

    extra = [a for i, a in enumerate(actual_findings) if i not in used_actual]
    score = len(matched) / len(expected_findings)

    logger.info(
        "Grade: %.1f%% (%d/%d matched, %d missed, %d extra)",
        score * 100, len(matched), len(expected_findings), len(missed), len(extra),
    )

    return GradeResult(score=score, matched=matched, missed=missed, extra=extra)
