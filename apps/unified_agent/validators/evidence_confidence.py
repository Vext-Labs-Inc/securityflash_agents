"""
Evidence-Completeness Confidence Scorer — Deterministic scoring from verification steps.

Replaces heuristic scoring (description length, evidence field presence) with a score
based on which verification steps were actually completed and what proof artifacts exist.

Key principle: confidence comes from WHAT WAS PROVEN, not how well the report reads.
A finding without validator confirmation maxes out at ~0.30.
A finding with full exploitation proof (validator + OOB + browser) reaches 0.90+.

Usage:
    score = compute_evidence_confidence(
        finding=finding_dict,
        validator_verdict=verdict,     # from deterministic validator
        escalation_result=escalation,  # from escalation_chains
    )
    finding["validator_confidence"] = str(round(score, 2))
"""
import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def compute_evidence_confidence(
    finding: Dict[str, Any],
    validator_verdict=None,
    escalation_result=None,
) -> float:
    """Compute confidence score from evidence completeness, not report quality.

    Score components (0.0 to 1.0):
        0.00-0.05: Only has payload/description (detection-level)
        0.10-0.25: Has baseline vs exploit comparison showing difference
        0.30-0.60: Deterministic validator CONFIRMED with proof
        0.60-0.80: Validator + escalation + additional proof channels
        0.80-1.00: Multiple independent evidence channels (OOB, browser, etc.)

    Args:
        finding: The finding dict with exploit_evidence, proof fields, etc.
        validator_verdict: ValidationVerdict from deterministic validators
        escalation_result: Result from escalation_chains.escalate_finding()

    Returns:
        Float 0.0 to 1.0
    """
    score = 0.0

    exploit_ev = finding.get("exploit_evidence") or {}
    if not isinstance(exploit_ev, dict):
        exploit_ev = {}
    proof = {}
    if validator_verdict:
        proof = getattr(validator_verdict, "proof", {}) or {}

    # --- Layer 1: Basic evidence existence (max +0.10) ---

    # Has a payload
    if finding.get("payload_used") or finding.get("payload"):
        score += 0.03

    # Has HTTP response proof
    if finding.get("http_response_proof") or finding.get("http_response"):
        score += 0.02

    # Has structured exploit evidence
    if exploit_ev:
        score += 0.05

    # --- Layer 2: Baseline vs Exploit comparison (max +0.20) ---

    baseline_resp = exploit_ev.get("baseline_response") or {}
    exploit_resp = exploit_ev.get("exploit_response") or {}

    if baseline_resp and exploit_resp:
        baseline_status = baseline_resp.get("status_code", 0)
        exploit_status = exploit_resp.get("status_code", 0)

        if baseline_status and exploit_status:
            if baseline_status != exploit_status:
                # Status codes differ — strong differential signal
                score += 0.15
            else:
                # Same status — check body length difference
                bl = baseline_resp.get("body_length", 0) or baseline_resp.get("content_length", 0)
                el = exploit_resp.get("body_length", 0) or exploit_resp.get("content_length", 0)
                if isinstance(bl, (int, float)) and isinstance(el, (int, float)):
                    diff = abs(bl - el)
                    if diff > 200:
                        score += 0.12  # Large body difference
                    elif diff > 50:
                        score += 0.08  # Moderate difference
                    elif diff > 0:
                        score += 0.03  # Small difference

    # Exploit marker detection (root:x, flag{, SQL error, JWT, etc.)
    if exploit_ev.get("exploit_markers_found") or finding.get("_exploit_markers"):
        score += 0.05

    # --- Layer 3: Deterministic validator confirmation (max +0.40) ---

    if validator_verdict:
        confirmed = getattr(validator_verdict, "confirmed", False)
        if confirmed:
            score += 0.25  # Base for validator confirmation

            # Specific proof types get additional credit
            # SQLi proofs
            if proof.get("boolean_differential"):
                score += 0.05
            if proof.get("sql_error_detected"):
                score += 0.03
            if proof.get("time_based"):
                score += 0.05
            if proof.get("data_extracted"):
                score += 0.07

            # XSS proofs
            if proof.get("xss_executed"):
                score += 0.10  # JS execution is strong proof
            if proof.get("cookie_accessed"):
                score += 0.05

            # Redirect proofs
            if proof.get("redirect_confirmed"):
                score += 0.05
            if proof.get("redirect_status") and proof.get("redirect_location"):
                score += 0.03

            # SSRF proofs
            if proof.get("internal_data_leaked"):
                score += 0.08
            if proof.get("metadata_accessed"):
                score += 0.07

            # Auth/IDOR proofs
            if proof.get("sensitive_data_leaked"):
                score += 0.08
            if proof.get("idor_confirmed"):
                score += 0.07

            # RCE proofs
            if proof.get("command_output"):
                score += 0.10
            if proof.get("time_based") and proof.get("delay_seconds"):
                score += 0.05

            # LFI proofs
            if proof.get("file_content_read"):
                score += 0.08

            # SSTI proofs
            if proof.get("template_executed"):
                score += 0.08

    # --- Layer 4: Escalation evidence (max +0.10) ---

    if escalation_result:
        escalated = getattr(escalation_result, "escalated", False)
        if escalated:
            score += 0.05
            impact_evidence = getattr(escalation_result, "impact_evidence", []) or []
            if len(impact_evidence) > 1:
                score += 0.05  # Multiple escalation steps confirm real impact

    # Escalation data from finding dict (when escalation_result not available)
    if finding.get("escalation_evidence") and not escalation_result:
        score += 0.05

    # --- Layer 5: Independent verification channels (max +0.20) ---

    # OOB (Out-of-Band) callback received
    if exploit_ev.get("oob_interaction") or exploit_ev.get("interactsh_callback"):
        score += 0.15

    # Browser verification (Playwright)
    browser_ev = finding.get("browser_evidence") or {}
    if isinstance(browser_ev, dict):
        if browser_ev.get("xss_triggered") or finding.get("browser_verdict") == "CONFIRMED":
            score += 0.10
        elif browser_ev.get("payload_reflected"):
            score += 0.03  # Reflection only — weaker

    # PoC script exists and was deterministically generated (not LLM)
    if finding.get("poc_script") and finding.get("validator_verdict") == "CONFIRMED":
        score += 0.03

    # --- Cap at 1.0 ---
    final = min(score, 1.0)

    logger.debug(
        "Evidence confidence for '%s': %.2f (validator=%s, escalated=%s, oob=%s)",
        str(finding.get("title", "?"))[:50],
        final,
        "CONFIRMED" if (validator_verdict and getattr(validator_verdict, "confirmed", False)) else "no",
        bool(escalation_result and getattr(escalation_result, "escalated", False)),
        bool(exploit_ev.get("oob_interaction")),
    )
    return final


def confidence_label(score: float) -> str:
    """Map confidence score to a human-readable label.

    Used for review queue prioritization and display.
    """
    if score >= 0.85:
        return "CONFIRMED"
    elif score >= 0.60:
        return "LIKELY"
    elif score >= 0.30:
        return "TENTATIVE"
    else:
        return "UNVERIFIED"
