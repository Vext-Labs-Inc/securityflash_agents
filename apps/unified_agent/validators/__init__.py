"""
Deterministic exploit validators — programmatic proof that a vulnerability is real.

Each validator class provides a `validate()` method that returns a ValidationVerdict.
Validators use programmatic checks (browser execution, data extraction, OOB callbacks),
NOT LLM-based reasoning. A finding only gets submitted if a validator confirms it.

Usage:
    verdict = await validate_finding(finding, oob_manager=oob, browser_factory=bf)
    if verdict.confirmed:
        # Proceed to escalation + PoC generation + submission
    else:
        # Drop the finding — it's not provably exploitable
"""
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class Verdict(str, Enum):
    CONFIRMED = "CONFIRMED"          # Deterministic proof exists
    FALSE_POSITIVE = "FALSE_POSITIVE"  # Proven not exploitable
    INCONCLUSIVE = "INCONCLUSIVE"    # Could not determine (e.g., timeout, error)


@dataclass
class ValidationVerdict:
    verdict: Verdict
    validator_name: str
    proof: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    @property
    def confirmed(self) -> bool:
        return self.verdict == Verdict.CONFIRMED

    @property
    def false_positive(self) -> bool:
        return self.verdict == Verdict.FALSE_POSITIVE


# ---- Validator registry ----

_CATEGORY_MAP: Dict[str, str] = {
    # XSS variants
    "xss": "xss",
    "cross_site_scripting": "xss",
    "reflected_xss": "xss",
    "stored_xss": "xss",
    "dom_xss": "xss",
    "cross-site scripting": "xss",
    # SQLi variants
    "sqli": "sqli",
    "sql_injection": "sqli",
    "sql injection": "sqli",
    "blind_sqli": "sqli",
    # SSRF
    "ssrf": "ssrf",
    "server_side_request_forgery": "ssrf",
    "server-side request forgery": "ssrf",
    # SSTI
    "ssti": "ssti",
    "server_side_template_injection": "ssti",
    "template_injection": "ssti",
    # Open Redirect
    "open_redirect": "redirect",
    "redirect": "redirect",
    "url_redirect": "redirect",
    # RCE
    "rce": "rce",
    "remote_code_execution": "rce",
    "command_injection": "rce",
    "os_command_injection": "rce",
    "cmdi": "rce",
    # LFI / Path Traversal
    "lfi": "lfi",
    "local_file_inclusion": "lfi",
    "path_traversal": "lfi",
    "directory_traversal": "lfi",
    "file_read": "lfi",
    # XXE
    "xxe": "xxe",
    "xml_external_entity": "xxe",
    # Auth bypass / IDOR
    "idor": "auth",
    "insecure_direct_object_reference": "auth",
    "auth_bypass": "auth",
    "authentication_bypass": "auth",
    "authorization_bypass": "auth",
    "broken_access_control": "auth",
}


def _normalize_category(finding: Dict[str, Any]) -> Optional[str]:
    """Map finding category/type to a validator key."""
    for key in ("category", "finding_type", "type", "vulnerability_type"):
        raw = str(finding.get(key, "")).strip().lower().replace("-", "_")
        if raw in _CATEGORY_MAP:
            return _CATEGORY_MAP[raw]
    # Title-based fallback
    title = str(finding.get("title", "")).lower()
    for keyword, vtype in [
        ("xss", "xss"), ("cross-site scripting", "xss"),
        ("sql injection", "sqli"), ("sqli", "sqli"),
        ("ssrf", "ssrf"), ("server-side request", "ssrf"),
        ("ssti", "ssti"), ("template injection", "ssti"),
        ("open redirect", "redirect"), ("redirect", "redirect"),
        ("rce", "rce"), ("remote code execution", "rce"), ("command injection", "rce"),
        ("lfi", "lfi"), ("path traversal", "lfi"), ("local file", "lfi"),
        ("xxe", "xxe"), ("xml external", "xxe"),
        ("idor", "auth"), ("broken access", "auth"), ("auth bypass", "auth"),
    ]:
        if keyword in title:
            return vtype
    return None


async def validate_finding(
    finding: Dict[str, Any],
    oob_manager=None,
    browser_factory=None,
    http_client=None,
) -> ValidationVerdict:
    """Dispatch finding to the appropriate deterministic validator.

    Returns ValidationVerdict with confirmed/false_positive/inconclusive.
    If no validator exists for this finding type, returns INCONCLUSIVE.
    """
    category = _normalize_category(finding)
    if not category:
        logger.info("VALIDATOR: No validator for finding type — skipping validation")
        return ValidationVerdict(
            verdict=Verdict.INCONCLUSIVE,
            validator_name="none",
            error="No validator available for this finding type",
        )

    try:
        if category == "xss":
            from apps.unified_agent.validators.xss_validator import validate_xss
            return await validate_xss(finding, browser_factory=browser_factory)

        elif category == "sqli":
            from apps.unified_agent.validators.sqli_validator import validate_sqli
            return await validate_sqli(finding, http_client=http_client)

        elif category == "ssrf":
            from apps.unified_agent.validators.ssrf_validator import validate_ssrf
            return await validate_ssrf(finding, oob_manager=oob_manager, http_client=http_client)

        elif category == "ssti":
            from apps.unified_agent.validators.ssti_validator import validate_ssti
            return await validate_ssti(finding, http_client=http_client)

        elif category == "redirect":
            from apps.unified_agent.validators.redirect_validator import validate_redirect
            return await validate_redirect(finding, http_client=http_client)

        elif category == "rce":
            from apps.unified_agent.validators.rce_validator import validate_rce
            return await validate_rce(finding, http_client=http_client)

        elif category == "lfi":
            from apps.unified_agent.validators.lfi_validator import validate_lfi
            return await validate_lfi(finding, http_client=http_client)

        elif category == "xxe":
            from apps.unified_agent.validators.ssrf_validator import validate_ssrf
            return await validate_ssrf(finding, oob_manager=oob_manager, http_client=http_client)

        elif category == "auth":
            from apps.unified_agent.validators.auth_validator import validate_auth
            return await validate_auth(finding, http_client=http_client)

        else:
            return ValidationVerdict(
                verdict=Verdict.INCONCLUSIVE,
                validator_name="none",
                error=f"No validator implemented for category: {category}",
            )

    except Exception as e:
        logger.warning("VALIDATOR: %s validator failed: %s", category, e)
        return ValidationVerdict(
            verdict=Verdict.INCONCLUSIVE,
            validator_name=category,
            error=str(e),
        )
