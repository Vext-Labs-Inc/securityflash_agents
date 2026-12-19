"""
Validator Agent - Active verification + LLM-enhanced validation for findings.

This agent:
1. Picks up findings pending validation
2. First tries deterministic evidence checks
3. Active HTTP verification — replays requests to check for vuln evidence
4. Web search corroboration — searches for writeups confirming the vuln
5. Falls back to LLM assessment enriched with HTTP + search results
6. Assesses impact, calculates CVSS
"""
import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse
from uuid import uuid4

# New validation pipeline imports
try:
    from apps.validator_agent.validation_checklists import (
        evaluate_checklist, ChecklistResult, ValidatorVerdict,
    )
    from apps.validator_agent.replay_validator import ReplayValidator, FindingStub
    _CHECKLIST_AVAILABLE = True
except ImportError:
    _CHECKLIST_AVAILABLE = False

# Chain group resolution for checklist evaluation
try:
    from apps.unified_agent.exploit_chain import resolve_chain_group
    _CHAIN_GROUP_AVAILABLE = True
except ImportError:
    _CHAIN_GROUP_AVAILABLE = False

logger = logging.getLogger(__name__)

# Configuration
VALIDATION_TIMEOUT_SECONDS = int(os.getenv("VALIDATION_TIMEOUT", "300"))
MAX_REPRODUCTION_ATTEMPTS = int(os.getenv("MAX_REPRODUCTION_ATTEMPTS", "3"))
POLL_INTERVAL_SECONDS = int(os.getenv("VALIDATOR_POLL_INTERVAL", "5"))

# Feature flags for new validation pipeline
CHECKLIST_VALIDATOR_ENABLED = os.getenv("CHECKLIST_VALIDATOR_ENABLED", "true").lower() in ("true", "1", "yes")
REPLAY_VALIDATOR_ENABLED = os.getenv("REPLAY_VALIDATOR_ENABLED", "true").lower() in ("true", "1", "yes")
REQUIRE_INDEPENDENT_EVIDENCE = os.getenv("REQUIRE_INDEPENDENT_EVIDENCE", "true").lower() in ("true", "1", "yes")
CHECKLIST_MIN_SCORE = float(os.getenv("CHECKLIST_MIN_SCORE", "0.7"))
SEVERITY_SUPPRESS_PRE_IMPACT = os.getenv("SEVERITY_SUPPRESS_PRE_IMPACT", "true").lower() in ("true", "1", "yes")

# Deterministic CWE mapping — vuln type string → CWE IDs
# Mirrors the base_scores dict in _calculate_cvss() for consistency
CWE_DETERMINISTIC_MAP = {
    "rce": ["CWE-94"],
    "remote code execution": ["CWE-94"],
    "command injection": ["CWE-78"],
    "command_injection": ["CWE-78"],
    "cmd_injection": ["CWE-78"],
    "os command injection": ["CWE-78"],
    "insecure deserialization": ["CWE-502"],
    "deserialization": ["CWE-502"],
    "ssti": ["CWE-1336"],
    "template injection": ["CWE-1336"],
    "server-side template injection": ["CWE-1336"],
    "auth bypass": ["CWE-287"],
    "auth_bypass": ["CWE-287"],
    "authentication bypass": ["CWE-287"],
    "sqli": ["CWE-89"],
    "sql injection": ["CWE-89"],
    "sql_injection": ["CWE-89"],
    "blind sql injection": ["CWE-89"],
    "stored xss": ["CWE-79"],
    "xss_stored": ["CWE-79"],
    "xss": ["CWE-79"],
    "cross-site scripting": ["CWE-79"],
    "reflected xss": ["CWE-79"],
    "xss_reflected": ["CWE-79"],
    "dom xss": ["CWE-79"],
    "xxe": ["CWE-611"],
    "xml external entity": ["CWE-611"],
    "ssrf": ["CWE-918"],
    "server-side request forgery": ["CWE-918"],
    "idor": ["CWE-639"],
    "insecure direct object": ["CWE-639"],
    "broken access control": ["CWE-284"],
    "path traversal": ["CWE-22"],
    "path_traversal": ["CWE-22"],
    "directory traversal": ["CWE-22"],
    "lfi": ["CWE-22"],
    "local file inclusion": ["CWE-22"],
    "rfi": ["CWE-98"],
    "remote file inclusion": ["CWE-98"],
    "file upload": ["CWE-434"],
    "unrestricted upload": ["CWE-434"],
    "jwt bypass": ["CWE-347"],
    "jwt_bypass": ["CWE-347"],
    "csrf": ["CWE-352"],
    "cross-site request forgery": ["CWE-352"],
    "open redirect": ["CWE-601"],
    "open_redirect": ["CWE-601"],
    "crlf injection": ["CWE-93"],
    "crlf": ["CWE-93"],
    "header injection": ["CWE-113"],
    "information disclosure": ["CWE-200"],
    "info_disclosure": ["CWE-200"],
    "sensitive data exposure": ["CWE-200"],
    "security misconfiguration": ["CWE-16"],
    "clickjacking": ["CWE-1021"],
    "cors misconfiguration": ["CWE-942"],
    "prototype pollution": ["CWE-1321"],
    "race condition": ["CWE-362"],
    "subdomain takeover": ["CWE-284"],
    "privilege escalation": ["CWE-269"],
    "business logic": ["CWE-840"],
    "missing security headers": ["CWE-693"],
    "missing headers": ["CWE-693"],
    "directory listing": ["CWE-548"],
    "version disclosure": ["CWE-200"],
    "ssl": ["CWE-295"],
    "tls": ["CWE-295"],
    "certificate": ["CWE-295"],
    "weak password": ["CWE-521"],
    "hardcoded credentials": ["CWE-798"],
    "nosql injection": ["CWE-943"],
    "nosql": ["CWE-943"],
}

# LLM assessment JSON schema
LLM_VALIDATION_SCHEMA = {
    "type": "object",
    "properties": {
        "is_real_vulnerability": {
            "type": "boolean",
            "description": "True if this is an actual exploitable vulnerability, false if informational/noise"
        },
        "confidence": {
            "type": "number",
            "description": "Confidence score from 0.0 to 1.0"
        },
        "reasoning": {
            "type": "string",
            "description": "Brief explanation of the assessment"
        },
        "needs_active_confirmation": {
            "type": "boolean",
            "description": "True if the finding needs active re-testing by an agent to confirm"
        },
        "suggested_severity": {
            "type": "string",
            "enum": ["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"],
            "description": "Suggested severity based on the finding details"
        },
        "cwe_ids": {
            "type": "array",
            "items": {"type": "string"},
            "description": "CWE IDs that apply (e.g. ['CWE-79'] for XSS, ['CWE-89'] for SQLi)"
        }
    },
    "required": ["is_real_vulnerability", "confidence", "reasoning", "needs_active_confirmation"]
}


class ValidationStatus(str, Enum):
    """Status of a validation attempt."""
    PENDING = "pending"
    VALIDATING = "validating"
    CONFIRMED = "confirmed"
    FALSE_POSITIVE = "false_positive"
    NEEDS_MANUAL_REVIEW = "needs_manual_review"
    FAILED = "failed"


class Severity(str, Enum):
    """Vulnerability severity levels."""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


@dataclass
class ValidationResult:
    """Result of validating a finding."""
    finding_id: str
    status: ValidationStatus
    reproduced: bool
    reproduction_evidence: Dict[str, Any]
    is_false_positive: bool
    false_positive_reason: Optional[str]
    impact_assessment: str
    poc_code: Optional[str]
    poc_steps: List[str]
    cvss_score: float
    cvss_vector: str
    severity: Severity
    confidence: float
    validation_notes: str
    validated_at: datetime
    cwe_ids: List[str] = None
    cve_ids: List[str] = None


class ValidatorAgent:
    """
    Validates findings from attack agents.

    Uses a two-stage approach:
    1. Deterministic evidence checks (fast, no LLM)
    2. LLM-based assessment when evidence checks are inconclusive
    """

    def __init__(self, llm_provider, db_session=None, validator_id: str = None):
        self.llm = llm_provider
        self.db = db_session
        self.validator_id = validator_id or f"validator-{uuid4().hex[:8]}"
        self._running = False
        self._browser = None

    async def run_forever(self):
        """Main loop - continuously validate findings."""
        self._running = True
        logger.info(f"Validator {self.validator_id} starting (LLM-enhanced mode)...")

        while self._running:
            try:
                # 1. Get next finding to validate
                finding = await self._get_next_finding()

                if finding:
                    logger.info(f"Validating finding {finding['id']}: {finding.get('title', 'Unknown')}")

                    # 2. Mark as validating
                    await self._mark_validating(finding['id'])

                    # 3. Validate the finding
                    result = await self.validate_finding(finding)

                    # 4. Save validation result
                    await self._save_validation_result(finding['id'], result)

                    # 5. Notify Slack
                    await self._notify_slack(finding, result)

                    # 6. Publish feedback to Redis for intra-run agent learning
                    await self._publish_validation_feedback(finding, result)

                    logger.info(
                        f"Validated {finding['id']}: {result.status.value} "
                        f"(reproduced={result.reproduced}, cvss={result.cvss_score}, "
                        f"confidence={result.confidence})"
                    )
                else:
                    # No findings to validate, wait
                    await asyncio.sleep(POLL_INTERVAL_SECONDS)

            except Exception as e:
                logger.error(f"Validator error: {e}", exc_info=True)
                await asyncio.sleep(POLL_INTERVAL_SECONDS)

        logger.info(f"Validator {self.validator_id} stopped")

    # Known security tools whose findings should be assessed by LLM, not auto-rejected
    KNOWN_TOOLS = {
        "nuclei", "sqlmap", "dalfox", "crlfuzz", "nikto", "commix",
        "semgrep", "bandit", "trivy", "sslyze", "testssl", "naabu",
        "gobuster", "arjun", "katana", "httpx", "kiterunner",
        "opus_code_review",
    }

    @staticmethod
    def _check_impossibility(finding: Dict) -> Optional[str]:
        """Deterministic impossibility check — auto-reject obviously false findings.

        Returns reason string if impossible, None if plausible.
        Think like a HackerOne triager: would this survive triage?
        """
        vuln_type = (finding.get('vulnerability_type') or finding.get('type') or '').lower()
        affected_url = finding.get('affected_url') or finding.get('location') or ''
        title = (finding.get('title') or '').lower()
        description = (finding.get('description') or finding.get('description_md') or '').lower()
        evidence = finding.get('evidence') or {}
        if isinstance(evidence, dict):
            evidence_str = str(evidence)
        else:
            evidence_str = str(evidence)
        evidence_lower = evidence_str.lower()
        combined_text = f"{title} {description} {evidence_lower}"

        # Check if finding was created by a known security tool (not LLM hallucination)
        created_by = (finding.get('created_by') or finding.get('discovered_by') or '').lower()
        is_tool_backed = any(tool in created_by for tool in ValidatorAgent.KNOWN_TOOLS)

        # Also check exploit_evidence — if present, tool provided structured proof
        exploit_ev = finding.get('exploit_evidence') or {}
        has_exploit_evidence = bool(exploit_ev) and str(exploit_ev) not in ('{}', '[]', 'None', '')

        # Check for SAST/source code findings — these have source_file instead of HTTP evidence
        has_source_file = bool(
            exploit_ev.get("source_file")
            or finding.get("source_file")
            or exploit_ev.get("review_method") in ("opus_code_review", "static_analysis")
            or exploit_ev.get("confirmation_type") == "static_analysis"
        )

        # Rule 1: Static asset URLs cannot have injection vulns
        # Skip for SAST findings — source_file paths ending in .js/.py are code, not static assets
        if not has_source_file:
            static_extensions = ('.css', '.png', '.jpg', '.jpeg', '.gif',
                                 '.svg', '.woff', '.woff2', '.ico', '.ttf', '.eot', '.map')
            parsed_path = urlparse(affected_url).path.lower()
            if any(parsed_path.endswith(ext) for ext in static_extensions):
                return f"Static asset URL ({parsed_path.split('.')[-1]}) cannot have vulnerabilities"

        # Rule 2: Missing or trivial evidence
        # If finding has structured exploit_evidence, was created by a known tool,
        # has a substantive description, or has source_file (SAST), let later stages assess it
        has_description = len(description) > 50
        if not is_tool_backed and not has_exploit_evidence and not has_description and not has_source_file:
            if not evidence_str or len(evidence_str.strip()) < 10 or evidence_str.strip() in ('{}', '[]', 'None', ''):
                return "No meaningful evidence provided"

        # Rule 3: "Attempt blocked" / "blocked by WAF" = defense worked, not a vuln
        blocked_patterns = [
            "attempt blocked", "blocked by waf", "blocked by firewall",
            "request was blocked", "connection refused", "access denied",
            "403 forbidden", "blocked by cloudflare", "blocked by akamai",
            "attempt failed", "exploitation failed", "not exploitable",
            "detected but not exploitable", "attempted but blocked",
        ]
        if any(pat in combined_text for pat in blocked_patterns):
            return "Attack was blocked/failed — defense worked, not a vulnerability"

        # Rule 4: Negative findings mistakenly submitted as vulns
        negative_patterns = [
            "no vulnerabilit", "no exploitable", "non-interactive",
            "no xss", "no reflected", "no stored", "no injection",
            "no ssrf", "no idor", "not vulnerable", "no flaws",
            "no exposed", "no clickjacking", "unreachable",
            "could not be confirmed", "unable to confirm", "unable to exploit",
            "no evidence of", "does not appear vulnerable",
            # v91: broader negative patterns
            "no sensitive", "no cors", "no dom", "no csrf",
            "no open redirect", "no sql", "no command injection",
            "no rce", "no lfi", "no path traversal", "no xxe",
            "no ssti", "no deserialization", "no file upload",
            "not detected", "no vulnerabilities found",
            "no exploitable vectors", "no security issues",
            "no weaknesses", "vulnerability not found",
            "no findings", "finding not confirmed",
        ]
        if any(pat in combined_text for pat in negative_patterns):
            return "Finding title/description indicates no vulnerability exists"

        # Rule 4b: Title starts with "No " + contains vuln keyword = negative finding
        if title.startswith("no "):
            vuln_keywords = [
                "vulnerability", "vulnerabilities", "exploit", "flaw",
                "xss", "sqli", "sql", "ssrf", "idor", "cors", "csrf",
                "redirect", "injection", "disclosure", "misconfiguration",
                "misconfig", "rce", "lfi", "traversal", "xxe", "ssti",
                "clickjacking", "deserialization", "upload", "bypass",
                "sensitive", "security", "weakness",
            ]
            if any(kw in title for kw in vuln_keywords):
                return f"Negative finding: title '{title[:60]}' indicates no vulnerability exists"

        # Rule 5: CSP informational findings — not exploitable vulns
        csp_patterns = [
            "content.security.policy", "csp misconfiguration", "csp allows",
            "unsafe-inline", "unsafe-eval", "missing csp",
            "content-security-policy",
        ]
        if any(pat in combined_text for pat in csp_patterns):
            # CSP is informational unless there's actual XSS exploitation proof
            xss_proof = ["<script>", "alert(", "onerror=", "document.cookie",
                         "javascript:", "xss payload executed"]
            if not any(proof in combined_text for proof in xss_proof):
                return "CSP misconfiguration is informational without demonstrated XSS exploitation"

        # Rule 6: Clickjacking on login/marketing pages — almost always N/A
        if "clickjacking" in combined_text:
            return "Clickjacking on standard pages is informational — requires sensitive state-changing action"

        # Rule 7: Missing headers without impact — informational only
        header_info_patterns = [
            "missing x-frame-options", "missing x-content-type",
            "missing strict-transport", "missing hsts",
            "server banner", "version disclosure", "server version",
        ]
        if any(pat in combined_text for pat in header_info_patterns):
            return "Missing security headers are informational without demonstrated impact"

        # Rule 8: "Potential" / "Possible" without exploitation proof
        # Skip this rule for tool-backed findings — tools like nuclei use "Potential"
        # in template names but the template match itself is evidence
        speculative_patterns = ["potential ", "possible ", "suspected ", "may be vulnerable"]
        if not is_tool_backed and any(pat in title for pat in speculative_patterns):
            exploit_proof = ["error message", "response contain", "payload", "injected",
                             "executed", "returned", "extracted", "leaked", "disclosed"]
            if not any(proof in combined_text for proof in exploit_proof):
                return "Speculative finding without exploitation evidence"

        # Rule 9: CORS misconfiguration without demonstrated data exfiltration
        if "cors" in combined_text and "misconfigur" in combined_text:
            exfil_proof = ["origin: ", "access-control-allow-origin: ", "credentials: true",
                           "withcredentials", "cross-origin data"]
            if not any(proof in combined_text for proof in exfil_proof):
                return "CORS misconfiguration without demonstrated cross-origin data access"

        # Rule 10: Evidence just restates the vuln type
        # Skip for tool-backed findings with exploit_evidence — the structured
        # evidence dict will be assessed by the LLM stage
        if not has_exploit_evidence:
            filler = {"found", "detected", "vulnerability", "possible", "potential",
                      "the", "a", "an", "in", "on", "at", "is", "was", "may", "could"}
            vuln_words = set(vuln_type.replace("_", " ").replace("-", " ").split())
            ev_words = set(evidence_lower.replace("_", " ").replace("-", " ").split()) - filler
            if ev_words and ev_words.issubset(vuln_words):
                return f"Evidence merely restates vulnerability type: '{evidence_str[:60]}'"

        return None

    def _strip_finding_to_stub(self, finding: Dict) -> Dict:
        """Strip agent narrative from finding — validators should not read agent's assessment.

        Returns a minimal stub with only: vuln_type, target_url, payload, affected_param,
        method, exploit_chain data. NOT: description_md, agent reasoning, agent assessment.
        """
        exploit_ev = finding.get("exploit_evidence") or {}
        payload_info = exploit_ev.get("payload") or {}

        return {
            "vuln_type": finding.get("vulnerability_type") or finding.get("type") or finding.get("category") or "",
            "target_url": finding.get("affected_url") or finding.get("location") or finding.get("affected_target") or "",
            "payload": payload_info.get("raw", ""),
            "affected_param": (
                (exploit_ev.get("vulnerable_params") or [""])[0]
                if isinstance(exploit_ev.get("vulnerable_params"), list)
                else ""
            ),
            "method": (exploit_ev.get("http_request") or {}).get("method", "GET"),
            "exploit_chain": finding.get("exploit_chain") or [],
            "chain_group": finding.get("chain_group") or "",
            "chain_depth": finding.get("chain_depth") or 0,
            "exploit_evidence": exploit_ev,
            # Keep structured evidence for checklist evaluation — but NOT agent narrative
            "http_request": exploit_ev.get("http_request"),
            "http_response": exploit_ev.get("http_response"),
            "timing": exploit_ev.get("timing"),
            "oob_callbacks": exploit_ev.get("oob_callbacks") or [],
        }

    async def _evaluate_checklist(self, finding: Dict) -> Optional[ChecklistResult]:
        """Stage 1.5: Checklist-based evaluation per vuln class.

        Returns ChecklistResult or None if checklist module not available.
        """
        if not _CHECKLIST_AVAILABLE or not CHECKLIST_VALIDATOR_ENABLED:
            return None

        vuln_type = finding.get("vulnerability_type") or finding.get("type") or ""
        chain_group = finding.get("chain_group") or ""

        # Resolve chain group if not provided
        if not chain_group and _CHAIN_GROUP_AVAILABLE:
            chain_group = resolve_chain_group(vuln_type)
        elif not chain_group:
            chain_group = vuln_type.lower().replace(" ", "_").replace("-", "_")

        # Build evidence dict from finding for checklist evaluation
        exploit_ev = finding.get("exploit_evidence") or {}
        chain_steps = finding.get("exploit_chain") or []

        result = evaluate_checklist(chain_group, exploit_ev, chain_steps)

        logger.info(
            "CHECKLIST for %s (group=%s): score=%.2f, missing=%s, disqualified=%s",
            finding.get("id", "?")[:8], chain_group, result.score,
            result.missing_requirements[:3], result.disqualified,
        )

        return result

    async def validate_finding(self, finding: Dict) -> ValidationResult:
        """
        Validate a single finding using enhanced pipeline:
        0. Deterministic impossibility check (auto-reject obvious false positives)
        1. Deterministic evidence check
        1.5. Checklist evaluation — per vuln-class required artifacts/proof/disqualifiers
        2. Active HTTP verification / replay validator (PRIMARY decision maker)
        3. Web search corroboration (search for writeups confirming the vuln)
        4. LLM assessment — TIEBREAKER ONLY when replay is inconclusive
        """
        finding_id = finding.get('id', 'unknown')
        vuln_type = finding.get('vulnerability_type', finding.get('type', 'unknown'))
        location = finding.get('location', '')
        evidence = finding.get('evidence', {}) or {}

        # Stage 0: Deterministic impossibility check
        impossibility = self._check_impossibility(finding)
        if impossibility:
            logger.info("Finding %s auto-rejected: %s", finding_id, impossibility)
            return ValidationResult(
                finding_id=finding_id,
                status=ValidationStatus.FALSE_POSITIVE,
                reproduced=False,
                reproduction_evidence={"method": "impossibility_check", "reason": impossibility},
                is_false_positive=True,
                false_positive_reason=impossibility,
                impact_assessment="Auto-rejected by impossibility check",
                poc_code=None,
                poc_steps=[],
                cvss_score=0,
                cvss_vector="",
                severity=None,  # Don't override agent's severity on rejection
                confidence=0.95,
                validation_notes=f"AUTO_REJECT by {self.validator_id}: {impossibility}",
                validated_at=datetime.now(timezone.utc),
            )

        # Stage 1.5: Checklist evaluation (before any replay/LLM)
        checklist_result = await self._evaluate_checklist(finding)
        if checklist_result and checklist_result.disqualified:
            logger.info(
                "Finding %s DISQUALIFIED by checklist: %s",
                finding_id, checklist_result.disqualifier_reason,
            )
            return ValidationResult(
                finding_id=finding_id,
                status=ValidationStatus.FALSE_POSITIVE,
                reproduced=False,
                reproduction_evidence={
                    "method": "checklist_disqualification",
                    "disqualifier": checklist_result.disqualifier_reason,
                    "checklist_score": checklist_result.score,
                },
                is_false_positive=True,
                false_positive_reason=f"Checklist disqualified: {checklist_result.disqualifier_reason}",
                impact_assessment="Disqualified by per-class checklist",
                poc_code=None, poc_steps=[],
                cvss_score=0, cvss_vector="",
                severity=None,
                confidence=0.95,
                validation_notes=(
                    f"CHECKLIST_DISQUALIFIED by {self.validator_id}: "
                    f"{checklist_result.disqualifier_reason}"
                ),
                validated_at=datetime.now(timezone.utc),
            )

        if checklist_result and not checklist_result.passed and checklist_result.missing_requirements:
            logger.info(
                "Finding %s missing checklist requirements: %s (score=%.2f)",
                finding_id, checklist_result.missing_requirements[:5], checklist_result.score,
            )
            # Don't auto-reject — let replay/LLM stages evaluate, but carry the checklist
            # score forward for consensus evaluation

        # Stage 0b: Hard evidence gate — findings with NO HTTP evidence are not findings.
        # v111: Prevents hypothesis-only submissions from reaching LLM assessment.
        exploit_ev = evidence.get("exploit_evidence") or finding.get("exploit_evidence") or {}
        http_exchanges = (exploit_ev.get("http_exchanges") or []) if isinstance(exploit_ev, dict) else []
        real_exchanges = [ex for ex in http_exchanges if ex.get("type") != "proof_text" and ex.get("status_code")]
        has_url = bool((finding.get("affected_url") or finding.get("location") or "").startswith("http"))
        has_oob = bool((exploit_ev.get("oob_callbacks") or []) if isinstance(exploit_ev, dict) else [])
        is_triage_escalated = bool(exploit_ev.get("triage_escalated")) if isinstance(exploit_ev, dict) else False

        if not real_exchanges and not has_url and not has_oob and not is_triage_escalated:
            title = finding.get("title", "")
            logger.info(
                "Finding %s auto-rejected: no HTTP evidence, no URL, no OOB — hypothesis only (%s)",
                finding_id, title[:60],
            )
            return ValidationResult(
                finding_id=finding_id,
                status=ValidationStatus.FALSE_POSITIVE,
                reproduced=False,
                reproduction_evidence={"method": "hard_evidence_gate", "reason": "No HTTP exchanges, no affected URL, no OOB callbacks"},
                is_false_positive=True,
                false_positive_reason="No real evidence — hypothesis-only finding rejected by hard evidence gate",
                impact_assessment="Auto-rejected: finding has no HTTP proof",
                poc_code=None, poc_steps=[],
                cvss_score=0, cvss_vector="",
                severity=None,
                confidence=0.99,
                validation_notes=f"HARD_GATE_REJECT by {self.validator_id}: zero HTTP exchanges, no URL, no OOB proof",
                validated_at=datetime.now(timezone.utc),
            )

        # Stage 1: Deterministic evidence check
        eval_result = self._evaluate_evidence_only(evidence)

        # Stage 1b: OOB callback fast-path — if interactsh interactions confirm blind exploitation,
        # the finding is VALIDATED without needing HTTP replay or LLM assessment
        oob_callbacks = exploit_ev.get("oob_callbacks") or []
        if oob_callbacks and len(oob_callbacks) > 0:
            logger.info(
                "Finding %s confirmed by %d OOB callback(s) — fast-path VALIDATED",
                finding_id, len(oob_callbacks),
            )
            return ValidationResult(
                finding_id=finding_id,
                status=ValidationStatus.CONFIRMED,
                reproduced=True,
                reproduction_evidence={
                    "method": "oob_callback_proof",
                    "callback_count": len(oob_callbacks),
                    "callbacks": oob_callbacks[:5],
                    "oob_callback_url": exploit_ev.get("oob_callback_url", ""),
                },
                is_false_positive=False,
                false_positive_reason=None,
                impact_assessment=f"Blind exploitation confirmed via {len(oob_callbacks)} OOB callback(s)",
                poc_code=None,
                poc_steps=[],
                cvss_score=0,
                cvss_vector="",
                severity=Severity.HIGH,
                confidence=0.95,
                validation_notes=(
                    f"OOB_CONFIRMED by {self.validator_id}: {len(oob_callbacks)} interactsh "
                    f"interaction(s) received — blind exploitation proven"
                ),
                validated_at=datetime.now(timezone.utc),
            )

        # Stage 1c: SAST/source code fast-path — skip HTTP stages for code review findings
        is_sast = (
            exploit_ev.get("review_method") in ("opus_code_review", "static_analysis")
            or exploit_ev.get("confirmation_type") == "static_analysis"
            or finding.get("source") in ("sast", "opus_code_review")
            or bool(exploit_ev.get("source_file"))
        )
        if is_sast:
            logger.info("Finding %s is SAST/source code — routing to code review assessment", finding_id)
            llm_result = await self._evaluate_sast_with_llm(finding)

            if llm_result.get("retry"):
                logger.info("SAST LLM failed for %s, returning to PENDING", finding_id)
                return ValidationResult(
                    finding_id=finding_id,
                    status=ValidationStatus.FAILED,
                    reproduced=False,
                    reproduction_evidence={"method": "sast_llm_retry", "error": llm_result.get("reasoning", "")},
                    is_false_positive=False,
                    false_positive_reason=None,
                    impact_assessment="Pending SAST LLM retry",
                    poc_code=None, poc_steps=[],
                    cvss_score=0, cvss_vector="",
                    severity=None, confidence=0,
                    validation_notes=f"SAST LLM failed, returning to PENDING: {llm_result.get('reasoning', '')}",
                    validated_at=datetime.now(timezone.utc),
                )

            reproduced = llm_result["reproduced"]
            is_false_positive = llm_result["is_false_positive"]
            fp_reason = None if not is_false_positive else llm_result.get("reasoning", "")
            confidence = llm_result["confidence"]
            llm_severity = llm_result.get("llm_severity")
            llm_cwe_ids = llm_result.get("llm_cwe_ids")

            reproduction_evidence = {
                "method": "sast_code_review_assessment",
                "reasoning": llm_result.get("reasoning", ""),
                "source_file": exploit_ev.get("source_file", finding.get("source_file", "")),
                "source_line": exploit_ev.get("source_line", finding.get("source_line", "")),
            }
            validation_notes = f"SAST assessment by {self.validator_id}: {llm_result.get('reasoning', 'No reasoning')}"

            if is_false_positive:
                status = ValidationStatus.FALSE_POSITIVE
            elif reproduced:
                status = ValidationStatus.CONFIRMED
            else:
                status = ValidationStatus.NEEDS_MANUAL_REVIEW
                validation_notes += " | Inconclusive SAST assessment — needs manual review"

            # Calculate CVSS + severity for SAST findings
            impact = await self._assess_impact(vuln_type=vuln_type, location=location, reproduced=reproduced)
            cvss_score, cvss_vector = await self._calculate_cvss(vuln_type=vuln_type, impact=impact, reproduced=reproduced)
            cvss_severity = self._cvss_to_severity(cvss_score)
            severity = cvss_severity
            if llm_severity:
                SEVERITY_RANK = {"INFO": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
                try:
                    llm_sev_enum = Severity(llm_severity.lower())
                    if SEVERITY_RANK.get(llm_severity, 0) > SEVERITY_RANK.get(cvss_severity.value.upper(), 0):
                        severity = llm_sev_enum
                except (ValueError, KeyError):
                    pass
            type_severity_floor = self._get_type_severity_floor(vuln_type)
            if type_severity_floor:
                SEVERITY_RANK = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
                if SEVERITY_RANK.get(type_severity_floor.value, 0) > SEVERITY_RANK.get(severity.value, 0):
                    severity = type_severity_floor

            title = finding.get("title", "")
            cwe_ids = self._map_cwe_ids(vuln_type, title, llm_cwe_ids)

            return ValidationResult(
                finding_id=finding_id,
                status=status,
                reproduced=reproduced,
                reproduction_evidence=reproduction_evidence,
                is_false_positive=is_false_positive,
                false_positive_reason=fp_reason,
                impact_assessment=impact,
                poc_code=None,
                poc_steps=[],
                cvss_score=cvss_score,
                cvss_vector=cvss_vector,
                severity=severity,
                confidence=confidence,
                validation_notes=validation_notes,
                validated_at=datetime.now(timezone.utc),
                cwe_ids=cwe_ids,
            )

        if eval_result["reproduced"] or eval_result["is_false_positive"]:
            # Evidence check was conclusive — skip active verification
            reproduced = eval_result["reproduced"]
            is_false_positive = eval_result["is_false_positive"]
            needs_confirmation = False
            fp_reason = eval_result["false_positive_reason"]
            reproduction_evidence = eval_result["reproduction_evidence"]
            confidence = 0.85 if reproduced else 0.9
            llm_severity = None
            llm_cwe_ids = None
            validation_notes = f"Evidence-only validation by {self.validator_id}"
        else:
            # Stage 2: Active HTTP verification
            http_result = await self._verify_with_http(finding)
            logger.info(
                "HTTP verification for %s: status=%s, reproduced=%s",
                finding_id, http_result.get("status"), http_result.get("reproduced")
            )

            # Stage 3: Web search corroboration
            search_result = await self._web_search_verify(finding)
            logger.info(
                "Web search for %s: corroborated=%s, snippets=%d",
                finding_id, search_result.get("corroborated"),
                len(search_result.get("snippets", []))
            )

            # Decision logic — can we skip LLM?
            http_confirmed = http_result.get("reproduced", False)
            search_corroborated = search_result.get("corroborated", False)
            sub_agent_result = None  # set by Stage 2b if applicable

            if http_confirmed and search_corroborated:
                # Strong confirmation — skip LLM
                reproduced = True
                is_false_positive = False
                needs_confirmation = False
                confidence = 0.95
                llm_severity = None
                llm_cwe_ids = None
                reproduction_evidence = {
                    "method": "active_http_verification + web_search_corroboration",
                    "http_evidence": http_result.get("evidence", ""),
                    "search_snippets": search_result.get("snippets", [])[:3],
                }
                validation_notes = (
                    f"CONFIRMED by active HTTP verification + web search by {self.validator_id}: "
                    f"{http_result.get('evidence', '')[:200]}"
                )
            elif http_confirmed:
                # HTTP confirms but no web search match
                reproduced = True
                is_false_positive = False
                needs_confirmation = False
                confidence = 0.90
                llm_severity = None
                llm_cwe_ids = None
                reproduction_evidence = {
                    "method": "active_http_verification",
                    "http_evidence": http_result.get("evidence", ""),
                }
                validation_notes = (
                    f"CONFIRMED by active HTTP verification by {self.validator_id}: "
                    f"{http_result.get('evidence', '')[:200]}"
                )
            elif not http_confirmed:
                # Stage 2b: Sub-agent deep verification — spawn a focused verifier
                # if the finding type has a matching validation subspecialty
                sub_agent_result = await self._try_sub_agent_verification(finding, vuln_type)
                if sub_agent_result:
                    sa_verdict = sub_agent_result.get("verdict", "").upper()
                    if sa_verdict == "CONFIRMED":
                        reproduced = True
                        is_false_positive = False
                        needs_confirmation = False
                        confidence = 0.95
                        llm_severity = None
                        llm_cwe_ids = None
                        reproduction_evidence = {
                            "method": "sub_agent_differential_verification",
                            "sub_agent_type": sub_agent_result.get("sub_agent_type", ""),
                            "probes": sub_agent_result.get("probes", []),
                            "reasoning": sub_agent_result.get("reasoning", ""),
                        }
                        validation_notes = (
                            f"CONFIRMED by sub-agent {sub_agent_result.get('sub_agent_type', '')} "
                            f"by {self.validator_id}: {sub_agent_result.get('reasoning', '')[:200]}"
                        )
                        # Skip to impact assessment
                        fp_reason = None
                    elif sa_verdict == "FALSE_POSITIVE":
                        reproduced = False
                        is_false_positive = True
                        needs_confirmation = False
                        confidence = 0.93
                        llm_severity = None
                        llm_cwe_ids = None
                        fp_reason = sub_agent_result.get("reasoning", "Sub-agent differential verification")
                        reproduction_evidence = {
                            "method": "sub_agent_differential_verification",
                            "sub_agent_type": sub_agent_result.get("sub_agent_type", ""),
                            "probes": sub_agent_result.get("probes", []),
                            "reasoning": fp_reason,
                            "root_cause": sub_agent_result.get("root_cause", ""),
                        }
                        validation_notes = (
                            f"FALSE_POSITIVE by sub-agent {sub_agent_result.get('sub_agent_type', '')} "
                            f"by {self.validator_id}: {fp_reason[:200]}"
                        )
                    else:
                        # Sub-agent inconclusive — fall through to LLM
                        sub_agent_result = None

            if not http_confirmed and sub_agent_result is None:
                # Stage 4: LLM assessment — enriched with HTTP + search context
                logger.info(f"Active verification inconclusive for {finding_id}, using enriched LLM assessment")
                llm_result = await self._evaluate_with_llm(
                    finding,
                    http_context=http_result,
                    search_context=search_result,
                )

                if llm_result.get("retry"):
                    logger.info(f"LLM failed for {finding_id}, returning to PENDING for retry")
                    return ValidationResult(
                        finding_id=finding_id,
                        status=ValidationStatus.FAILED,
                        reproduced=False,
                        reproduction_evidence={"method": "llm_retry", "error": llm_result.get("reasoning", "")},
                        is_false_positive=False,
                        false_positive_reason=None,
                        impact_assessment="Pending LLM retry",
                        poc_code=None,
                        poc_steps=[],
                        cvss_score=0,
                        cvss_vector="",
                        severity=None,  # Don't override agent's severity on retry
                        confidence=0,
                        validation_notes=f"LLM failed, returning to PENDING: {llm_result.get('reasoning', '')}",
                        validated_at=datetime.now(timezone.utc)
                    )

                reproduced = llm_result["reproduced"]
                is_false_positive = llm_result["is_false_positive"]
                needs_confirmation = llm_result.get("needs_confirmation", False)
                confidence = llm_result["confidence"]
                fp_reason = None if not is_false_positive else llm_result.get("reasoning", "")
                llm_severity = llm_result.get("llm_severity")
                llm_cwe_ids = llm_result.get("llm_cwe_ids")

                # Boost confidence if web search corroborates + LLM agrees
                if search_corroborated and reproduced:
                    confidence = min(1.0, confidence + 0.15)

                reproduction_evidence = {
                    "method": "llm_assessment" + (" + web_search" if search_corroborated else ""),
                    "reasoning": llm_result.get("reasoning", ""),
                    "confidence": confidence,
                    "llm_suggested_severity": llm_severity,
                    "http_status": http_result.get("status", ""),
                    "search_corroborated": search_corroborated,
                }
                validation_notes = f"LLM assessment by {self.validator_id}: {llm_result.get('reasoning', 'No reasoning')}"

            # Variables not set in the http_confirmed branches
            if http_confirmed:
                fp_reason = None

        # Assess impact
        impact = await self._assess_impact(
            vuln_type=vuln_type,
            location=location,
            reproduced=reproduced
        )

        # Calculate CVSS
        cvss_score, cvss_vector = await self._calculate_cvss(
            vuln_type=vuln_type,
            impact=impact,
            reproduced=reproduced
        )

        # Determine severity: use HIGHER of CVSS-derived vs LLM-suggested
        cvss_severity = self._cvss_to_severity(cvss_score)
        severity = cvss_severity

        # LLM severity is authoritative for classification — use it when higher
        if llm_severity:
            SEVERITY_RANK = {
                "INFO": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4
            }
            try:
                llm_sev_enum = Severity(llm_severity.lower())
                if SEVERITY_RANK.get(llm_severity, 0) > SEVERITY_RANK.get(cvss_severity.value.upper(), 0):
                    severity = llm_sev_enum
                    logger.info(
                        f"Severity escalated by LLM for {finding_id}: "
                        f"CVSS={cvss_severity.value} -> LLM={llm_sev_enum.value}"
                    )
            except (ValueError, KeyError):
                pass  # Invalid LLM severity, stick with CVSS

        # Also apply type-based floor — certain vuln types have NIST-defined minimums
        type_severity_floor = self._get_type_severity_floor(vuln_type)
        if type_severity_floor:
            SEVERITY_RANK = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
            if SEVERITY_RANK.get(type_severity_floor.value, 0) > SEVERITY_RANK.get(severity.value, 0):
                severity = type_severity_floor
                logger.info(f"Severity floor applied for {finding_id}: {vuln_type} -> {severity.value}")

        # CWE mapping: deterministic first, LLM fallback
        title = finding.get("title", "")
        cwe_ids = self._map_cwe_ids(vuln_type, title, llm_cwe_ids)

        # CVE lookup via NVD (only if we have CWE IDs and technology info)
        cve_ids = []
        if cwe_ids and reproduced:
            technologies = []
            # Extract tech from finding evidence or description
            exploit_ev = finding.get("exploit_evidence") or {}
            desc = finding.get("description_md", "") or ""
            # Simple tech extraction from description
            import re as _re
            tech_patterns = _re.findall(r'(?:jQuery|React|Angular|Vue|Apache|Nginx|PHP|WordPress|Joomla|Drupal|Node\.js|Express|Django|Flask|Spring|Tomcat|IIS)\s*[\d.]+', desc, _re.IGNORECASE)
            technologies.extend(tech_patterns[:3])
            if technologies:
                try:
                    cve_ids = await self._lookup_cves(cwe_ids, technologies)
                except Exception as cve_err:
                    logger.debug("CVE lookup failed for %s: %s", finding_id, cve_err)

        # Determine final status
        if is_false_positive:
            status = ValidationStatus.FALSE_POSITIVE
        elif needs_confirmation:
            # Finding needs active re-testing by an agent
            status = ValidationStatus.NEEDS_MANUAL_REVIEW  # Maps to NEEDS_RETEST in pipeline
            validation_notes += " | Needs active agent retest to confirm"
        elif reproduced:
            status = ValidationStatus.CONFIRMED
        else:
            # Fallback: inconclusive should be manually reviewed/retested.
            status = ValidationStatus.NEEDS_MANUAL_REVIEW
            validation_notes += " | Inconclusive evidence — escalated to needs_manual_review"

        return ValidationResult(
            finding_id=finding_id,
            status=status,
            reproduced=reproduced,
            reproduction_evidence=reproduction_evidence,
            is_false_positive=is_false_positive,
            false_positive_reason=fp_reason,
            impact_assessment=impact,
            poc_code=None,
            poc_steps=[],
            cvss_score=cvss_score,
            cvss_vector=cvss_vector,
            severity=severity,
            confidence=confidence,
            validation_notes=validation_notes,
            validated_at=datetime.now(timezone.utc),
            cwe_ids=cwe_ids or None,
            cve_ids=cve_ids or None,
        )

    async def _verify_with_http(self, finding: Dict) -> Dict[str, Any]:
        """Stage 2: Active HTTP verification — replay attacks and check for vuln evidence.

        Three strategies in priority order:
        1. Replay original request from exploit_evidence (highest fidelity)
        2. Type-specific verification probes (SQLi timing, XSS reflection, etc.)
        3. Passive marker detection on GET request (legacy fallback)
        """
        affected_url = finding.get("affected_url", "") or finding.get("location", "")
        vuln_type = (finding.get("vulnerability_type", "") or finding.get("type", "")).lower()
        exploit_ev = finding.get("exploit_evidence") or {}

        if not affected_url or not affected_url.startswith("http"):
            return {"status": "skipped", "reproduced": False, "evidence": "No valid URL"}

        try:
            import httpx

            async with httpx.AsyncClient(
                timeout=15.0, verify=False, follow_redirects=True,
                headers={"User-Agent": "VextValidator/1.0"}
            ) as client:

                # ── Strategy 1: Replay original request from exploit_evidence ──
                orig_req = exploit_ev.get("http_request")
                if orig_req and orig_req.get("url"):
                    replay_result = await self._replay_original_request(
                        client, orig_req, exploit_ev, vuln_type
                    )
                    if replay_result.get("reproduced"):
                        return replay_result

                # ── Strategy 2: Type-specific verification probes ──
                probe_result = await self._type_specific_probe(
                    client, affected_url, vuln_type, exploit_ev
                )
                if probe_result.get("reproduced"):
                    return probe_result

                # ── Strategy 3: Passive marker detection (legacy fallback) ──
                resp = await client.get(affected_url)
                body = resp.text[:8000]
                status = resp.status_code

                # Server error with SQL error messages
                if status >= 500:
                    sql_error_markers = ["SQL syntax", "mysql_", "ORA-", "SQLSTATE",
                                         "syntax error", "unclosed quotation",
                                         "Microsoft OLE DB", "pg_query", "psycopg2"]
                    if any(m.lower() in body.lower() for m in sql_error_markers):
                        return {
                            "status": "verified",
                            "reproduced": True,
                            "evidence": f"Server error {status} with SQL error in response at {affected_url}",
                            "response_excerpt": body[:2000],
                        }

                # Vuln-type evidence markers
                evidence_markers = {
                    "sqli": ["SQL syntax", "mysql_", "ORA-", "SQLSTATE", "syntax error",
                             "unclosed quotation", "Microsoft OLE DB", "pg_query",
                             "You have an error in your SQL", "psycopg2.errors"],
                    "sql_injection": ["SQL syntax", "mysql_", "ORA-", "SQLSTATE",
                                      "syntax error", "You have an error in your SQL"],
                    "xss": ["<script>alert(", "onerror=alert(", "<img src=x onerror="],
                    "path_traversal": ["root:x:0:0", "[boot loader]", "\\windows\\system32"],
                    "lfi": ["root:x:0:0", "<?php", "[boot loader]"],
                    "ssti": ["7777777", "${7*7}", "49#"],
                    "open_redirect": [],
                }

                for vtype, markers in evidence_markers.items():
                    if vtype in vuln_type:
                        for marker in markers:
                            if marker.lower() in body.lower():
                                return {
                                    "status": "verified",
                                    "reproduced": True,
                                    "evidence": f"Found evidence marker '{marker}' in response at {affected_url}",
                                    "response_excerpt": body[:2000],
                                }

                # Sensitive data exposure — with value-level checking to avoid
                # false positives like "password":"" (empty post password in WordPress)
                if status == 200:
                    # Markers that don't need value checks (connection strings, keys)
                    always_sensitive = [
                        "BEGIN RSA", "BEGIN PRIVATE", "jdbc:", "mongodb://",
                        "postgres://", "mysql://",
                    ]
                    for marker in always_sensitive:
                        if marker.lower() in body.lower():
                            return {
                                "status": "verified",
                                "reproduced": True,
                                "evidence": f"Sensitive data exposed ('{marker}') at {affected_url}",
                                "response_excerpt": body[:2000],
                            }

                    # JSON key markers — need value-level validation
                    json_key_markers = ["password", "secret", "api_key", "private_key"]
                    for key_name in json_key_markers:
                        if f'"{key_name}"' not in body.lower():
                            continue
                        # Check if the value is actually meaningful (not empty/null/false)
                        if self._has_real_sensitive_value(body, key_name):
                            return {
                                "status": "verified",
                                "reproduced": True,
                                "evidence": f"Sensitive data exposed ('{key_name}' with non-empty value) at {affected_url}",
                                "response_excerpt": body[:2000],
                            }

                    # Data exposure — only auto-verify for clearly sensitive credentials
                    credential_markers = [
                        "BEGIN RSA", "BEGIN PRIVATE", "BEGIN EC PRIVATE",
                        "ghp_", "gho_", "glpat-", "sk-",  # GitHub/GitLab/OpenAI tokens
                        "AKIA",  # AWS access key
                        "Authorization: Bearer",
                    ]
                    for marker in credential_markers:
                        if marker in body:
                            return {
                                "status": "verified",
                                "reproduced": True,
                                "evidence": f"Credential/token exposed ('{marker}') at {affected_url}",
                                "response_excerpt": body[:2000],
                            }

                    # Internal IP markers — check they're actual IPs, not version strings
                    ip_markers = ["10.0.", "172.16.", "192.168."]
                    for marker in ip_markers:
                        if marker in body:
                            # Basic heuristic: marker followed by digits (likely IP)
                            idx = body.find(marker)
                            after = body[idx + len(marker):idx + len(marker) + 10]
                            if after and after[0].isdigit():
                                return {
                                    "status": "verified",
                                    "reproduced": True,
                                    "evidence": f"Internal IP exposed ('{marker}...') at {affected_url}",
                                    "response_excerpt": body[:2000],
                                }

                # Open redirect via domain mismatch
                if "redirect" in vuln_type:
                    orig_domain = urlparse(affected_url).netloc
                    final_domain = urlparse(str(resp.url)).netloc
                    if orig_domain and final_domain and orig_domain != final_domain:
                        return {
                            "status": "verified",
                            "reproduced": True,
                            "evidence": f"Open redirect confirmed: {orig_domain} -> {final_domain}",
                        }

                # Distinguish "blocked" from "no evidence"
                if status in (403, 429, 503):
                    return {
                        "status": "replay_blocked",
                        "reproduced": False,
                        "evidence": f"Validator blocked (HTTP {status}) at {affected_url} — cannot independently verify",
                        "replay_status": status,
                    }

                # Always include response excerpt so LLM can evaluate the actual data
                return {
                    "status": "inconclusive",
                    "reproduced": False,
                    "evidence": f"HTTP {status} at {affected_url} — {len(body)} bytes returned, no auto-detect markers matched",
                    "response_excerpt": body[:3000],
                }

        except Exception as e:
            logger.debug("HTTP verification failed for %s: %s", finding.get("id"), e)
            return {"status": "error", "reproduced": False, "evidence": str(e)[:200]}

    async def _replay_original_request(
        self, client, orig_req: Dict, exploit_ev: Dict, vuln_type: str
    ) -> Dict[str, Any]:
        """Replay the exact HTTP request from exploit_evidence and compare responses."""
        try:
            method = (orig_req.get("method") or "GET").upper()
            url = orig_req.get("url", "")
            headers = orig_req.get("headers") or {}
            body = orig_req.get("body") or orig_req.get("raw_excerpt", "")

            # Strip internal headers that might interfere
            replay_headers = {k: v for k, v in headers.items()
                              if k.lower() not in ("host", "content-length", "transfer-encoding")}
            replay_headers["User-Agent"] = "VextValidator/1.0"

            start_time = time.time()
            if method == "POST":
                resp = await client.post(url, content=body, headers=replay_headers)
            elif method == "PUT":
                resp = await client.put(url, content=body, headers=replay_headers)
            else:
                resp = await client.get(url, headers=replay_headers)
            elapsed_ms = (time.time() - start_time) * 1000

            resp_body = resp.text[:8000]
            resp_status = resp.status_code

            # Compare against original response
            orig_resp = exploit_ev.get("http_response") or {}
            orig_status = orig_resp.get("status_code")

            # Check if response matches the original evidence
            confirmed = False
            evidence_parts = []

            # Status code match
            if orig_status and resp_status == orig_status:
                evidence_parts.append(f"Status {resp_status} matches original")

            # Check for the original evidence markers in replay response
            orig_body = orig_resp.get("body_excerpt", "")
            if orig_body and len(orig_body) > 20:
                # Check if key phrases from original response appear in replay
                # Split into sentences and check for matches
                for phrase in orig_body.split(".")[:5]:
                    phrase = phrase.strip()
                    if len(phrase) > 15 and phrase.lower() in resp_body.lower():
                        confirmed = True
                        evidence_parts.append(f"Original response phrase found in replay: '{phrase[:80]}'")
                        break

            # Check for payload reflection (XSS, SSTI)
            payload_info = exploit_ev.get("payload") or {}
            payload_raw = payload_info.get("raw", "")
            if payload_raw and payload_raw in resp_body:
                confirmed = True
                evidence_parts.append(f"Payload '{payload_raw[:60]}' reflected unescaped in response")

            # Time-based check for SQLi
            timing = exploit_ev.get("timing")
            if timing and timing.get("exploit_ms", 0) > 2000:
                if elapsed_ms > 2000:
                    confirmed = True
                    evidence_parts.append(
                        f"Time-based replay: {elapsed_ms:.0f}ms (original: {timing['exploit_ms']}ms)"
                    )

            if confirmed:
                return {
                    "status": "verified",
                    "reproduced": True,
                    "evidence": f"REPLAY CONFIRMED: {'; '.join(evidence_parts)}",
                    "response_excerpt": resp_body[:2000],
                    "replay_status": resp_status,
                    "replay_time_ms": elapsed_ms,
                }

            # Distinguish "blocked by defenses" from "no evidence found"
            if resp_status in (403, 429, 503):
                return {
                    "status": "replay_blocked",
                    "reproduced": False,
                    "evidence": f"Validator replay blocked (HTTP {resp_status}) — WAF/rate-limit prevented independent verification",
                    "replay_status": resp_status,
                }

            return {
                "status": "inconclusive",
                "reproduced": False,
                "evidence": f"Replay got HTTP {resp_status} but could not confirm original evidence",
            }

        except Exception as e:
            logger.debug("Replay verification failed: %s", e)
            return {"status": "error", "reproduced": False, "evidence": f"Replay failed: {e}"}

    async def _type_specific_probe(
        self, client, affected_url: str, vuln_type: str, exploit_ev: Dict
    ) -> Dict[str, Any]:
        """Run type-specific verification probes when no original request is available."""
        try:
            # SQLi: Time-based probe — inject SLEEP and measure response time
            if "sqli" in vuln_type or "sql_injection" in vuln_type:
                return await self._probe_sqli(client, affected_url, exploit_ev)

            # XSS: Send payload and check for unescaped reflection
            if "xss" in vuln_type:
                return await self._probe_xss(client, affected_url, exploit_ev)

            # SSTI: Send {{7*7}} and check for 49 in response
            if "ssti" in vuln_type or "template" in vuln_type:
                return await self._probe_ssti(client, affected_url)

            # Path traversal: Send ../../etc/passwd and check for root:
            if "path_traversal" in vuln_type or "lfi" in vuln_type:
                return await self._probe_path_traversal(client, affected_url)

            # CRLF: Send CRLF payload and check injected header
            if "crlf" in vuln_type:
                return await self._probe_crlf(client, affected_url)

        except Exception as e:
            logger.debug("Type-specific probe failed for %s: %s", vuln_type, e)

        return {"status": "inconclusive", "reproduced": False, "evidence": "No type-specific probe matched"}

    async def _probe_sqli(self, client, url: str, exploit_ev: Dict) -> Dict[str, Any]:
        """SQLi verification: time-based delay probe."""
        parsed = urlparse(url)
        params = dict(p.split("=", 1) for p in (parsed.query or "").split("&") if "=" in p)

        # Get vulnerable param from exploit_evidence if available
        vuln_params = (exploit_ev.get("vulnerable_params") or
                       [p.get("raw", "").split("'")[0] for p in [exploit_ev.get("payload") or {}] if p.get("raw")])

        # Try each URL parameter
        test_params = list(vuln_params) + list(params.keys())
        for param in test_params[:3]:  # Test up to 3 params
            if not param or param not in params:
                continue

            # Baseline request
            baseline_start = time.time()
            try:
                await client.get(url)
            except Exception:
                pass
            baseline_ms = (time.time() - baseline_start) * 1000

            # Inject SLEEP(3) payload
            sqli_payloads = [
                f"{params[param]}' AND SLEEP(3)--",
                f"{params[param]}; WAITFOR DELAY '00:00:03'--",
                f"{params[param]}' OR SLEEP(3)#",
            ]
            for payload in sqli_payloads:
                test_params_dict = {**params, param: payload}
                test_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
                try:
                    start = time.time()
                    await client.get(test_url, params=test_params_dict)
                    elapsed_ms = (time.time() - start) * 1000

                    delta = elapsed_ms - baseline_ms
                    if delta > 2500:  # >2.5s delay = likely time-based SQLi
                        return {
                            "status": "verified",
                            "reproduced": True,
                            "evidence": (
                                f"TIME-BASED SQLi CONFIRMED on param '{param}': "
                                f"baseline={baseline_ms:.0f}ms, exploit={elapsed_ms:.0f}ms, "
                                f"delta={delta:.0f}ms (payload: {payload[:60]})"
                            ),
                            "timing": {
                                "baseline_ms": baseline_ms,
                                "exploit_ms": elapsed_ms,
                                "delta_ms": delta,
                            },
                        }
                except Exception:
                    continue

        return {"status": "inconclusive", "reproduced": False, "evidence": "SQLi timing probe: no delay observed"}

    async def _probe_xss(self, client, url: str, exploit_ev: Dict) -> Dict[str, Any]:
        """XSS verification: send payload and check for unescaped reflection."""
        payload_info = exploit_ev.get("payload") or {}
        payload_raw = payload_info.get("raw", "")

        # Use original payload if available, else use a test payload
        test_payloads = []
        if payload_raw:
            test_payloads.append(payload_raw)
        test_payloads.append('<script>alert("vext-xss-probe")</script>')
        test_payloads.append('<img src=x onerror=alert("vext-xss-probe")>')

        parsed = urlparse(url)
        params = dict(p.split("=", 1) for p in (parsed.query or "").split("&") if "=" in p)

        for param in list(params.keys())[:3]:
            for payload in test_payloads:
                test_params = {**params, param: payload}
                test_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
                try:
                    resp = await client.get(test_url, params=test_params)
                    body = resp.text
                    if payload in body:
                        return {
                            "status": "verified",
                            "reproduced": True,
                            "evidence": (
                                f"XSS CONFIRMED: payload '{payload[:60]}' reflected unescaped "
                                f"in response (param '{param}', status {resp.status_code})"
                            ),
                            "response_excerpt": body[:2000],
                        }
                except Exception:
                    continue

        return {"status": "inconclusive", "reproduced": False, "evidence": "XSS reflection probe: payload was escaped or blocked"}

    async def _probe_ssti(self, client, url: str) -> Dict[str, Any]:
        """SSTI verification: inject template expression and check evaluation."""
        parsed = urlparse(url)
        params = dict(p.split("=", 1) for p in (parsed.query or "").split("&") if "=" in p)

        ssti_payloads = [("{{7*7}}", "49"), ("${7*7}", "49"), ("<%=7*7%>", "49")]

        for param in list(params.keys())[:3]:
            for payload, expected in ssti_payloads:
                test_params = {**params, param: payload}
                test_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
                try:
                    resp = await client.get(test_url, params=test_params)
                    if expected in resp.text and payload not in resp.text:
                        return {
                            "status": "verified",
                            "reproduced": True,
                            "evidence": f"SSTI CONFIRMED: '{payload}' evaluated to '{expected}' in response (param '{param}')",
                            "response_excerpt": resp.text[:2000],
                        }
                except Exception:
                    continue

        return {"status": "inconclusive", "reproduced": False, "evidence": "SSTI probe: no template evaluation detected"}

    async def _probe_path_traversal(self, client, url: str) -> Dict[str, Any]:
        """Path traversal verification: attempt to read /etc/passwd."""
        parsed = urlparse(url)
        params = dict(p.split("=", 1) for p in (parsed.query or "").split("&") if "=" in p)

        traversal_payloads = ["../../etc/passwd", "....//....//etc/passwd", "..%2F..%2Fetc%2Fpasswd"]

        for param in list(params.keys())[:3]:
            for payload in traversal_payloads:
                test_params = {**params, param: payload}
                test_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
                try:
                    resp = await client.get(test_url, params=test_params)
                    if "root:x:0:0" in resp.text or "root:" in resp.text[:500]:
                        return {
                            "status": "verified",
                            "reproduced": True,
                            "evidence": f"PATH TRAVERSAL CONFIRMED: /etc/passwd content in response (param '{param}')",
                            "response_excerpt": resp.text[:2000],
                        }
                except Exception:
                    continue

        return {"status": "inconclusive", "reproduced": False, "evidence": "Path traversal probe: no file content in response"}

    async def _probe_crlf(self, client, url: str) -> Dict[str, Any]:
        """CRLF injection verification: inject header and check response headers."""
        parsed = urlparse(url)
        params = dict(p.split("=", 1) for p in (parsed.query or "").split("&") if "=" in p)

        crlf_payload = "%0d%0aX-Vext-Injected:%20true"
        for param in list(params.keys())[:3]:
            test_params = {**params, param: f"{params[param]}{crlf_payload}"}
            test_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
            try:
                resp = await client.get(test_url, params=test_params)
                if "x-vext-injected" in dict(resp.headers):
                    return {
                        "status": "verified",
                        "reproduced": True,
                        "evidence": f"CRLF CONFIRMED: injected header 'X-Vext-Injected' found in response (param '{param}')",
                    }
            except Exception:
                continue

        return {"status": "inconclusive", "reproduced": False, "evidence": "CRLF probe: injected header not found in response"}

    async def _try_sub_agent_verification(
        self, finding: Dict, vuln_type: str
    ) -> Optional[Dict[str, Any]]:
        """Stage 2b: Spawn a focused validation sub-agent for differential verification.

        Returns the sub-agent result dict if a verifier was spawned and completed,
        or None if no matching verifier exists or spawning is not available.
        """
        try:
            from apps.unified_agent.subspecialties import VULN_TYPE_TO_VERIFIER, SUBSPECIALTY_REGISTRY
        except ImportError:
            return None

        # Find matching verifier subspecialty
        verifier_name = None
        vtype_lower = vuln_type.lower()
        for vtype_key, vname in VULN_TYPE_TO_VERIFIER.items():
            if vtype_key in vtype_lower:
                verifier_name = vname
                break

        if not verifier_name:
            return None

        subspecialty = SUBSPECIALTY_REGISTRY.get(verifier_name)
        if not subspecialty:
            return None

        # Check if we can spawn sub-agents (need Redis + K8s)
        redis_url = os.getenv("REDIS_URL", os.getenv("REDIS_RATE_LIMIT_URL", ""))
        run_id = finding.get("run_id", "")
        if not redis_url or not run_id:
            return None

        logger.info(
            "Stage 2b: Spawning %s sub-agent for finding %s (vuln_type=%s)",
            verifier_name, finding.get("id", "")[:8], vuln_type,
        )

        try:
            import redis as redis_lib
            r = redis_lib.Redis.from_url(redis_url, decode_responses=True)

            # Check budget
            budget_key = f"sub_budget:{run_id}:total_spawned"
            max_key = f"sub_budget:{run_id}:max_per_run"
            total = int(r.get(budget_key) or 0)
            max_per_run = int(r.get(max_key) or 30)
            if total >= max_per_run:
                logger.info("Sub-agent budget exhausted (%d/%d), skipping Stage 2b", total, max_per_run)
                return None

            # Build context for the verifier
            sub_agent_id = f"val-{finding.get('id', uuid4().hex)[:8]}-{uuid4().hex[:6]}"
            context = {
                "finding": {
                    "id": finding.get("id", ""),
                    "vulnerability_type": vuln_type,
                    "affected_url": finding.get("affected_url", "") or finding.get("location", ""),
                    "title": finding.get("title", ""),
                    "description": (finding.get("description_md", "") or "")[:2000],
                    "exploit_evidence": finding.get("exploit_evidence") or {},
                },
                "run_id": run_id,
                "parent_agent_id": self.validator_id,
            }

            # Store context in Redis
            context_ref = f"sub_context:{run_id}:{sub_agent_id}"
            import json as _json
            r.set(context_ref, _json.dumps(context), ex=900)  # 15 min TTL

            # Launch the sub-agent pod
            from apps.agentic_orchestrator.k8s_jobs import launch_subspecialist_pod
            namespace = os.getenv("AGENT_NAMESPACE", "vext-runs")
            agent_image = os.getenv("AGENT_IMAGE", "")

            if not agent_image:
                logger.warning("No AGENT_IMAGE set, cannot spawn sub-agent")
                return None

            launch_subspecialist_pod(
                run_id=run_id,
                sub_agent_id=sub_agent_id,
                subspecialty=subspecialty,
                namespace=namespace,
                image=agent_image,
                parent_env=dict(os.environ),
                context=context,
            )

            # Increment budget counters
            r.incr(budget_key)
            r.incr(f"sub_budget:{run_id}:active_count")

            # Await result (blocking, up to subspecialty timeout)
            timeout_sec = subspecialty.timeout_minutes * 60
            stream_key = f"sub:{run_id}:{sub_agent_id}"
            deadline = time.time() + timeout_sec

            while time.time() < deadline:
                entries = r.xread({stream_key: "0-0"}, count=1, block=5000)
                if entries:
                    for _stream, messages in entries:
                        for _msg_id, data in messages:
                            msg_type = data.get("type", "")
                            if msg_type == "RESULT":
                                payload = _json.loads(data.get("payload", "{}"))
                                payload["sub_agent_type"] = verifier_name
                                logger.info(
                                    "Stage 2b result for %s: verdict=%s",
                                    finding.get("id", "")[:8], payload.get("verdict"),
                                )
                                return payload
                            elif msg_type == "ERROR":
                                logger.warning(
                                    "Sub-agent %s errored: %s",
                                    sub_agent_id, data.get("error", ""),
                                )
                                return None

            logger.warning("Sub-agent %s timed out after %ds", sub_agent_id, timeout_sec)
            return None

        except Exception as e:
            logger.warning("Stage 2b sub-agent verification failed: %s", e)
            return None

    async def _web_search_verify(self, finding: Dict) -> Dict[str, Any]:
        """Stage 3: Web search corroboration — search for writeups confirming the vuln."""
        affected_url = finding.get("affected_url", "") or finding.get("location", "")
        vuln_type = finding.get("vulnerability_type", "") or finding.get("type", "")
        title = finding.get("title", "")

        if not affected_url:
            return {"corroborated": False, "snippets": []}

        try:
            # Extract target hostname for search
            parsed = urlparse(affected_url)
            hostname = parsed.netloc or parsed.path
            # Strip port
            if ":" in hostname:
                hostname = hostname.split(":")[0]
            # Get path component for specificity
            path = parsed.path.rstrip("/") if parsed.path else ""

            # Build search queries
            queries = []
            if hostname and vuln_type:
                queries.append(f"{hostname} {vuln_type} vulnerability")
            if hostname and path and len(path) > 1:
                queries.append(f"{hostname} {path} exploit")
            if title:
                # Clean title for search
                clean_title = re.sub(r'[^\w\s-]', '', title)[:50]
                queries.append(f"{hostname} {clean_title}")

            if not queries:
                return {"corroborated": False, "snippets": []}

            # Use the web researcher module for DuckDuckGo searches
            from apps.unified_agent.web_researcher import search_target_vulns
            all_snippets = []
            corroborated = False

            for query in queries[:2]:  # Max 2 searches per finding
                try:
                    results = await search_target_vulns(query)
                    if results and hasattr(results, 'snippets'):
                        all_snippets.extend(results.snippets[:3])
                    elif isinstance(results, list):
                        for r in results:
                            if hasattr(r, 'snippets'):
                                all_snippets.extend(r.snippets[:3])
                            elif isinstance(r, dict):
                                all_snippets.extend(r.get("snippets", [])[:3])
                except Exception as e:
                    logger.debug("Web search query failed: %s — %s", query, e)

            # Check if search results corroborate the finding
            vuln_lower = vuln_type.lower()
            corroboration_terms = [vuln_lower, "vulnerability", "exploit", "cve", "writeup", "bug bounty"]
            for snippet in all_snippets:
                snippet_lower = snippet.lower()
                matches = sum(1 for t in corroboration_terms if t in snippet_lower)
                if matches >= 2:
                    corroborated = True
                    break

            return {
                "corroborated": corroborated,
                "snippets": all_snippets[:5],
                "queries": queries,
            }

        except Exception as e:
            logger.debug("Web search verification failed for %s: %s", finding.get("id"), e)
            return {"corroborated": False, "snippets": []}

    def _evaluate_evidence_only(self, evidence: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate validation status using existing evidence only."""
        validation = evidence.get("validation") or {}
        artifacts = (
            evidence.get("artifacts")
            or evidence.get("artifact_refs")
            or evidence.get("artifact_references")
            or []
        )
        if isinstance(artifacts, dict):
            artifacts = list(artifacts.values())
        has_artifacts = bool(artifacts)
        rule_passed = validation.get("rule_passed")
        failure_reason = validation.get("failure_reason") or validation.get("reason")

        reproduced = bool(rule_passed is True and has_artifacts)
        is_false_positive = bool(rule_passed is False and failure_reason in {"false_positive", "not_vulnerable"})

        return {
            "reproduced": reproduced,
            "reproduction_evidence": {
                "validation": validation,
                "artifact_count": len(artifacts) if isinstance(artifacts, list) else 0,
            },
            "is_false_positive": is_false_positive,
            "false_positive_reason": failure_reason if is_false_positive else None,
        }

    async def _evaluate_with_llm(
        self,
        finding: Dict,
        http_context: Optional[Dict[str, Any]] = None,
        search_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Use LLM to assess whether a finding is a real vulnerability or scan noise.

        Enriched with active HTTP verification results and web search corroboration when available.
        """
        title = finding.get("title", "")
        description = finding.get("description_md", "") or finding.get("description", "")
        finding_type = finding.get("finding_type", "")
        affected_url = finding.get("affected_url", "")
        severity = finding.get("severity", "")
        reproducibility = finding.get("reproducibility_md", "")

        # Check if target is a known CTF/training application
        tenant_id = finding.get("tenant_id", "") or ""
        is_ctf = tenant_id.startswith("ctf-") or "training" in tenant_id.lower()

        severity_rules = (
            "You MUST classify severity using NIST NVD CVSS v3.1 ranges:\n"
            "- CRITICAL (9.0-10.0): SQL Injection, Command Injection, RCE, SSTI, Auth Bypass, Insecure Deserialization, "
            "Dependency Confusion, Build Pipeline Injection, Eval Injection\n"
            "- HIGH (7.0-8.9): Stored XSS, XXE, SSRF, IDOR, Path Traversal, File Upload, JWT Bypass, "
            "Transitive CVE (with reachability), Typosquatting\n"
            "- MEDIUM (4.0-6.9): Reflected XSS, CSRF, Open Redirect, CRLF Injection, Manifest Exposure\n"
            "- LOW (0.1-3.9): Info Disclosure, Missing Headers, Version Disclosure\n"
            "- INFO (0.0): Server Banners, Non-exploitable informational\n\n"
            "IMPORTANT: Never classify SQL Injection, Command Injection, or SSTI below CRITICAL. "
            "Never classify SSRF, IDOR, or Path Traversal below HIGH. "
            "All confirmed RCE findings MUST be CRITICAL."
        )

        if is_ctf:
            system_prompt = (
                "You are a senior security researcher validating vulnerability findings from automated scanners "
                "against a DELIBERATELY VULNERABLE training/CTF application. These applications are intentionally "
                "designed to contain real vulnerabilities. Apply a LOWER threshold for validation — "
                "findings from known-vulnerable targets are more likely to be real.\n\n"
                f"{severity_rules}"
            )
        else:
            system_prompt = (
                "You are a HackerOne triager evaluating bug bounty reports. You MUST be STRICT. "
                "Your job is to decide: would this report survive HackerOne triage?\n\n"
                "A VALIDATED finding REQUIRES:\n"
                "1. CONCRETE EXPLOITATION PROOF — not just 'I sent a payload', but the server's RESPONSE proving it worked\n"
                "2. REPRODUCIBLE STEPS — specific URLs, parameters, payloads, and observed responses\n"
                "3. SECURITY IMPACT — demonstrated harm, not theoretical risk\n\n"
                "AUTOMATIC FALSE_POSITIVE (these NEVER pass triage):\n"
                "- 'Potential XSS/SQLi/SSRF' without showing the vulnerable response\n"
                "- CSP/CORS/header misconfigurations without demonstrated exploitation\n"
                "- 'eval() detected in source' without actual injection through it\n"
                "- 'Payload sent' but response shows it was sanitized/blocked/reflected safely\n"
                "- Scanner output copied verbatim with no manual verification\n"
                "- Findings on marketing sites (*.com homepage) that have no user input handling\n"
                "- IDOR claims on PUBLIC endpoints (news articles, blog posts, public profiles)\n"
                "- SSRF claims where the response doesn't show internal data was accessed\n"
                "- 'Blind SQLi' without time-based delay proof or OOB callback proof (interactsh interactions)\n"
                "- Any finding where the attack was BLOCKED by WAF/firewall\n\n"
                "VALIDATED findings must have PROOF:\n"
                "- SQLi: Show the SQL error message or extracted data in the response\n"
                "- XSS: Show the payload rendered unescaped in the response HTML\n"
                "- SSRF: Show internal data (metadata, internal IPs) in the response\n"
                "- IDOR: Show accessing another user's PRIVATE data by changing an ID\n"
                "- RCE/SSTI: Show command output or template evaluation result\n\n"
                "SUPPLY CHAIN FINDINGS:\n"
                "- dependency_confusion: VALIDATED if registry query shows package unclaimed/404/not_found on public registry\n"
                "- typosquatting: VALIDATED if edit distance <=2 from legitimate package AND suspicious metadata\n"
                "- transitive_cve: VALIDATED if CVE-YYYY-NNNNN matches AND reachability path shown\n"
                "- manifest_exposure: VALIDATED if /package.json or /requirements.txt exposes actionable deps on web server\n"
                "- build_pipeline: VALIDATED if ${{ }} injection or pull_request_target misuse demonstrated\n\n"
                "RCE FINDINGS (confirmed RCE = CRITICAL):\n"
                "- deserialization: VALIDATED if error confirms deserialization (pickle, yaml.load, ObjectInputStream). "
                "Error message IS proof for deserialization.\n"
                "- ssti: VALIDATED if math result returned (49, 7777777). Sending {{7*7}} without seeing 49 = FP\n"
                "- command_injection: VALIDATED if OS command output visible (hostname, whoami, id). "
                "Timing-only needs 3+ consistent measurements >2s delta\n"
                "- file_upload_rce: VALIDATED if uploaded file EXECUTED (shows output, not just upload success)\n"
                "- eval_injection: VALIDATED if arbitrary expression evaluated in response\n\n"
                "SOURCE CODE / SAST FINDINGS:\n"
                "- If exploit_evidence contains source_file + source_line, this is a CODE REVIEW finding\n"
                "- Evaluate as a code auditor — runtime proof is NOT required for source code findings\n"
                "- Reachable vulnerable code patterns with no sanitization = VALIDATED\n"
                "- Deprecated code still counts — users may be running old versions\n\n"
                f"{severity_rules}"
            )

        # Build exploit evidence section for structured evidence
        exploit_ev = finding.get("exploit_evidence") or {}

        user_prompt = (
            f"Analyze this security finding and classify its severity:\n\n"
            f"Title: {title}\n"
            f"Type: {finding_type}\n"
            f"Severity (from scanner): {severity}\n"
            f"Affected URL: {affected_url}\n"
            f"Description:\n{description}\n"
            f"Reproduction Steps: {reproducibility or 'None provided'}\n"
        )

        # Include structured exploit evidence if available (highest-value signal)
        if exploit_ev:
            user_prompt += "\n--- STRUCTURED EXPLOIT EVIDENCE (from agent) ---\n"
            ev_tool = exploit_ev.get("tool_used", "unknown")
            user_prompt += f"Tool: {ev_tool}\n"
            user_prompt += f"Confirmation Type: {exploit_ev.get('confirmation_type', 'none')}\n"

            # HTTP request that triggered the vuln
            ev_req = exploit_ev.get("http_request")
            if ev_req:
                user_prompt += f"\nHTTP Request:\n  Method: {ev_req.get('method', '?')}\n  URL: {ev_req.get('url', '?')}\n"
                if ev_req.get("body"):
                    user_prompt += f"  Body: {ev_req['body'][:500]}\n"

            # HTTP response proving exploitation
            ev_resp = exploit_ev.get("http_response")
            if ev_resp:
                user_prompt += f"\nHTTP Response:\n  Status: {ev_resp.get('status_code', '?')}\n"
                if ev_resp.get("body_excerpt"):
                    user_prompt += f"  Body Excerpt: {ev_resp['body_excerpt'][:2000]}\n"
                if ev_resp.get("headers"):
                    # Only show security-relevant headers
                    relevant = {k: v for k, v in ev_resp["headers"].items()
                                if any(h in k.lower() for h in ("content-type", "server", "x-", "set-cookie", "location"))}
                    if relevant:
                        user_prompt += f"  Relevant Headers: {json.dumps(relevant)[:500]}\n"

            # Timing measurements (for blind injection)
            ev_timing = exploit_ev.get("timing")
            if ev_timing:
                user_prompt += (
                    f"\nTiming Measurements:\n"
                    f"  Baseline: {ev_timing.get('baseline_ms', '?')}ms\n"
                    f"  Exploit: {ev_timing.get('exploit_ms', '?')}ms\n"
                    f"  Delta: {ev_timing.get('delta_ms', '?')}ms\n"
                )

            # Payload used
            ev_payload = exploit_ev.get("payload")
            if ev_payload:
                user_prompt += f"\nPayload: {ev_payload.get('raw', '?')[:300]}\n"
                if ev_payload.get("delivery_method"):
                    user_prompt += f"Delivery: {ev_payload['delivery_method']}\n"

            # Page HTML excerpt (browser findings)
            if exploit_ev.get("page_html_excerpt"):
                user_prompt += f"\nPage HTML (excerpt): {exploit_ev['page_html_excerpt'][:1500]}\n"

            # Raw tool output
            if exploit_ev.get("tool_raw_output"):
                user_prompt += f"\nRaw Tool Output (excerpt): {exploit_ev['tool_raw_output'][:1500]}\n"

            # Nuclei-specific: curl command for reproduction
            if exploit_ev.get("curl_command"):
                user_prompt += f"\nReproduction Command: {exploit_ev['curl_command'][:1500]}\n"

            # Nuclei-specific: extracted data (proof of exploitation)
            if exploit_ev.get("extracted_data"):
                user_prompt += f"\nExtracted Data: {str(exploit_ev['extracted_data'])[:1000]}\n"

            # PoC URL (dalfox, crlfuzz)
            if exploit_ev.get("poc_url"):
                user_prompt += f"\nPoC URL: {exploit_ev['poc_url'][:1000]}\n"

            # Nuclei template ID
            if exploit_ev.get("template_id"):
                user_prompt += f"\nNuclei Template: {exploit_ev['template_id']}\n"

            # Browser http_response_proof (copy-pasted by LLM from page)
            if exploit_ev.get("http_response_body_proof"):
                user_prompt += f"\nServer Response Proof (agent copy-pasted): {exploit_ev['http_response_body_proof'][:1500]}\n"

            # OOB (Out-of-Band) callback proof — interactsh interactions confirming blind vulns
            oob_callbacks = exploit_ev.get("oob_callbacks") or []
            if oob_callbacks:
                user_prompt += "\n--- OOB CALLBACK PROOF (interactsh) ---\n"
                user_prompt += f"IMPORTANT: {len(oob_callbacks)} out-of-band interaction(s) received, confirming blind exploitation.\n"
                for i, cb in enumerate(oob_callbacks[:5]):
                    user_prompt += (
                        f"  Callback #{i+1}: protocol={cb.get('protocol', '?')}, "
                        f"from={cb.get('remote_address', '?')}, "
                        f"subdomain={cb.get('full_id', '?')[:80]}, "
                        f"time={cb.get('timestamp', '?')}\n"
                    )
                    if cb.get("raw_request"):
                        user_prompt += f"    Request: {cb['raw_request'][:300]}\n"
                user_prompt += "This OOB evidence PROVES the target processed the injected payload (blind exploitation confirmed).\n"
            elif exploit_ev.get("oob_callback_url"):
                # OOB URL was injected but no callbacks received yet
                user_prompt += f"\nOOB Callback URL injected: {exploit_ev['oob_callback_url'][:200]} (no interactions received yet)\n"
        else:
            created_by = finding.get("created_by", "")
            is_tool_backed = any(tool in (created_by or "").lower() for tool in self.KNOWN_TOOLS)
            if is_tool_backed:
                user_prompt += "\n--- TOOL-BACKED FINDING (no structured exploit_evidence) ---\n"
                user_prompt += f"This finding was produced by the '{created_by}' security tool.\n"
                user_prompt += "Assess based on the description and any tool output in the description.\n"
            else:
                user_prompt += "\n--- NO STRUCTURED EXPLOIT EVIDENCE ---\n"
                user_prompt += "WARNING: This finding has no structured evidence. It was reported based on LLM interpretation only.\n"

        # Enrich with active verification context
        if http_context and http_context.get("status") != "skipped":
            replay_blocked = http_context.get("status") == "replay_blocked"
            user_prompt += (
                f"\n--- ACTIVE HTTP VERIFICATION (validator replay) ---\n"
                f"Status: {http_context.get('status', 'unknown')}\n"
                f"Evidence: {http_context.get('evidence', 'None')}\n"
            )
            if replay_blocked:
                user_prompt += (
                    f"\n⚠️ IMPORTANT: The validator's replay attempt was BLOCKED by WAF/rate-limiting "
                    f"(HTTP {http_context.get('replay_status', '?')}). This does NOT mean the original "
                    f"finding is false — it means the validator could not independently verify. "
                    f"You MUST evaluate the ORIGINAL agent evidence on its own merit. "
                    f"A blocked replay is INCONCLUSIVE, not a refutation.\n"
                )
            if http_context.get("response_excerpt"):
                user_prompt += f"Response Excerpt: {http_context['response_excerpt'][:1000]}\n"
            if http_context.get("timing"):
                t = http_context["timing"]
                user_prompt += f"Timing: baseline={t.get('baseline_ms', '?')}ms, exploit={t.get('exploit_ms', '?')}ms, delta={t.get('delta_ms', '?')}ms\n"

        if search_context and search_context.get("snippets"):
            user_prompt += (
                f"\n--- WEB SEARCH CORROBORATION ---\n"
                f"Corroborated: {search_context.get('corroborated', False)}\n"
                f"Relevant search results:\n"
            )
            for snippet in search_context.get("snippets", [])[:3]:
                user_prompt += f"  - {snippet[:200]}\n"

        user_prompt += (
            f"\nAs a HackerOne triager, evaluate the HTTP EVIDENCE above (not the description text):\n"
            f"1. Does the HTTP response PROVE exploitation? (actual SQL error, reflected payload, extracted data)\n"
            f"2. How confident are you? (0.0-1.0) — below 0.8 means FALSE_POSITIVE\n"
            f"3. Does it need active re-testing to confirm?\n"
            f"4. What severity per NIST NVD CVSS v3.1?\n\n"
            f"EVALUATION RULES:\n"
            f"1. If the evidence only says a payload was SENT but doesn't show the server RESPONSE proving exploitation → FALSE_POSITIVE\n"
            f"2. If the finding is about CSP, CORS headers, clickjacking, missing headers, or server versions → FALSE_POSITIVE (informational)\n"
            f"3. If the AGENT's original attack was blocked/filtered/sanitized (evidence shows WAF block in the AGENT's response) → FALSE_POSITIVE (defense worked). "
            f"But if only the VALIDATOR REPLAY was blocked (see 'ACTIVE HTTP VERIFICATION' section showing 'replay_blocked'), "
            f"this is INCONCLUSIVE — evaluate the agent's original evidence independently.\n"
            f"4. If 'blind SQLi' is claimed without time-delay measurement (>2s delta) or OOB callback proof → FALSE_POSITIVE. "
            f"BUT if OOB CALLBACK PROOF section shows interactsh interactions received, this IS valid proof — VALIDATED.\n"
            f"5. If IDOR is claimed on a PUBLIC resource (news, blog, docs, marketing pages) → FALSE_POSITIVE\n"
            f"6. If SSRF is claimed but response doesn't contain internal metadata/data AND no OOB callback proof → FALSE_POSITIVE\n"
            f"7. If evidence is vague/generic or merely restates the vulnerability name → FALSE_POSITIVE\n"
            f"8. If the finding is a DUPLICATE of another finding (same vuln type + same URL) → FALSE_POSITIVE\n"
            f"9. If validator replay was BLOCKED (HTTP 403/429/503) but agent's original evidence shows concrete "
            f"server response (e.g., 500 error, SQL error, reflected payload) → evaluate original evidence. "
            f"A blocked replay does NOT disprove the finding. Use needs_active_confirmation=true if unsure.\n\n"
            f"DATA EXPOSURE — AUTOMATIC FALSE POSITIVES:\n"
            f"- If the target is a DEMO instance (demo.*, sandbox.*, test.*) → FALSE_POSITIVE (data is synthetic/intentional)\n"
            f"- If 'unauthenticated access' is claimed but the data is clearly MEANT to be public "
            f"(blog posts, docs, plugin listings, pricing, public profiles, open-source project info) → FALSE_POSITIVE\n"
            f"- If sensitive fields exist but values are null/None/empty/redacted (e.g. visitIp: None, userId: null) → FALSE_POSITIVE\n"
            f"- If token_auth=anonymous is used — this is Matomo's built-in public access feature, NOT a vulnerability\n\n"
            f"DATA EXPOSURE — EVALUATE DATA SENSITIVITY (CRITICAL):\n"
            f"- An endpoint being 'public' or 'unauthenticated' does NOT automatically make it a FALSE_POSITIVE.\n"
            f"- You MUST evaluate WHAT DATA is exposed, not just WHETHER the endpoint is public.\n"
            f"- Even intentionally public endpoints (e.g. /api/public/, marketplace APIs) are vulnerabilities if they expose:\n"
            f"  * User PII: wallet addresses, email addresses, phone numbers, real names, IP addresses\n"
            f"  * Internal data: SQL queries, database schemas, internal IPs, infrastructure details\n"
            f"  * Financial data: transaction amounts, balances, payment info\n"
            f"  * Credentials: API keys, tokens, passwords, secrets\n"
            f"- A Metabase /api/public/ dashboard leaking wallet addresses + SQL queries IS a vulnerability\n"
            f"- A plugin store listing public plugin names is NOT a vulnerability\n"
            f"- Ask: 'Would this data cause harm if an attacker collected it?' If yes → evaluate as potential finding\n\n"
            f"needs_active_confirmation = true ONLY if the finding COULD be real but needs one more verification step\n"
            f"suggested_severity MUST follow NIST CVSS v3.1 ranges (see system prompt)\n\n"
            f"You MUST respond with EXACTLY this JSON format (no other keys):\n"
            f'{{"is_real_vulnerability": true, "confidence": 0.85, "reasoning": "SQL injection confirmed — server returned MySQL error: You have an error in your SQL syntax near...", "needs_active_confirmation": false, "suggested_severity": "CRITICAL"}}'
        )

        try:
            # Run synchronous LLM call in a thread to avoid blocking the event loop
            # (keeps health checks responsive during long inference)
            loop = asyncio.get_event_loop()
            # Single temperature — real diversity comes from independent REPLAY attempts,
            # not from temperature variation on identical text (which creates fake consensus)
            _temp = 0.3
            result = await loop.run_in_executor(
                None,
                lambda: self.llm.chat_json(
                    system_prompt=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                    json_schema=LLM_VALIDATION_SCHEMA,
                    temperature=_temp
                )
            )

            # Fallback key mapping — our fine-tuned model may use alternate field names
            is_real = (
                result.get("is_real_vulnerability")
                or result.get("vulnerability")
                or result.get("is_vulnerability")
                or result.get("is_real")
                or result.get("real")
                or False
            )
            if isinstance(is_real, str):
                is_real = is_real.lower() in ("true", "yes", "1")

            confidence_raw = (
                result.get("confidence")
                or result.get("confidence_score")
                or result.get("score")
                or 0.5
            )
            confidence = min(1.0, max(0.0, float(confidence_raw)))

            reasoning = (
                result.get("reasoning")
                or result.get("reason")
                or result.get("explanation")
                or result.get("rationale")
                or result.get("analysis")
                or ""
            )

            needs_confirmation = (
                result.get("needs_active_confirmation")
                or result.get("needs_confirmation")
                or result.get("needs_retest")
                or False
            )
            if isinstance(needs_confirmation, str):
                needs_confirmation = needs_confirmation.lower() in ("true", "yes", "1")

            logger.info(
                f"LLM assessment for {finding.get('id', '?')}: "
                f"real={is_real}, confidence={confidence:.2f}, "
                f"needs_confirm={needs_confirmation}, reason={reasoning[:100]}"
            )

            # Capture LLM-suggested severity for authoritative classification
            llm_severity = (
                result.get("suggested_severity")
                or result.get("severity")
                or result.get("classification")
                or ""
            ).upper()

            # Capture LLM-suggested CWE IDs
            llm_cwe_ids = result.get("cwe_ids") or []

            # If finding is borderline (could be real but lacks evidence), allow retest
            if needs_confirmation and is_real and confidence < 0.7:
                return {
                    "reproduced": False,
                    "is_false_positive": False,
                    "needs_confirmation": True,
                    "confidence": confidence,
                    "reasoning": f"NEEDS_RETEST: {reasoning}",
                    "llm_severity": llm_severity,
                    "llm_cwe_ids": llm_cwe_ids,
                }

            # Validators make a definitive call for clear-cut cases
            return {
                "reproduced": is_real,
                "is_false_positive": not is_real,
                "needs_confirmation": False,
                "confidence": confidence,
                "reasoning": reasoning,
                "llm_severity": llm_severity,
                "llm_cwe_ids": llm_cwe_ids,
            }
        except Exception as e:
            logger.warning(f"LLM evaluation failed for {finding.get('id', '?')}: {e}")
            # On LLM failure, retry by returning to PENDING (will be re-validated)
            return {
                "reproduced": False,
                "is_false_positive": False,
                "needs_confirmation": False,
                "confidence": 0.0,
                "reasoning": f"LLM evaluation failed: {e}",
                "retry": True,  # Signal to retry
            }

    async def _evaluate_sast_with_llm(self, finding: Dict) -> Dict[str, Any]:
        """Evaluate a SAST/source code finding using a code-auditor LLM prompt.

        Unlike HTTP findings, source code findings do NOT require runtime exploitation proof.
        The LLM acts as a senior code auditor, not an HTTP triager.
        """
        title = finding.get("title", "")
        description = finding.get("description_md", "") or finding.get("description", "")
        finding_type = finding.get("finding_type", "")
        vuln_type = finding.get("vulnerability_type", finding.get("type", ""))
        exploit_ev = finding.get("exploit_evidence") or {}
        source_file = exploit_ev.get("source_file") or finding.get("source_file", "")
        source_line = exploit_ev.get("source_line") or finding.get("source_line", "")
        code_snippet = exploit_ev.get("code_snippet", "")
        exploit_scenario = exploit_ev.get("exploit_scenario", "")
        review_method = exploit_ev.get("review_method", exploit_ev.get("tool_used", ""))
        rule_id = exploit_ev.get("rule_id") or finding.get("sast_rule_id", "")
        cwe_ids = exploit_ev.get("cwe_ids", [])
        line_range = exploit_ev.get("line_range", [])
        fix_suggestion = exploit_ev.get("fix_suggestion", "")

        system_prompt = (
            "You are a senior code auditor reviewing static analysis findings from automated tools.\n"
            "Unlike HTTP/DAST findings, source code findings DO NOT require runtime exploitation proof.\n\n"
            "A source code finding is VALIDATED if:\n"
            "1. The vulnerable code pattern EXISTS in the source (source_file + source_line provided)\n"
            "2. The pattern is REACHABLE from user input (not dead code, not test-only)\n"
            "3. There is NO obvious sanitization/validation between input and sink\n"
            "4. The vulnerability has real SECURITY IMPACT if exploited\n\n"
            "VALIDATED source code findings (code review standard):\n"
            "- pickle.loads(user_input) with no type checking → deserialization RCE → CRITICAL\n"
            "- yaml.load(data) without SafeLoader → deserialization → CRITICAL\n"
            "- eval()/exec() on user-controllable input → RCE → CRITICAL\n"
            "- f-string or format SQL queries with user input → SQL injection → CRITICAL\n"
            "- subprocess.call(user_input, shell=True) → command injection → CRITICAL\n"
            "- Template rendering with user input and no sandbox → SSTI → HIGH\n"
            "- API chain with limit_to_domains=None → SSRF → HIGH\n"
            "- Hardcoded credentials/API keys in source → secret exposure → HIGH\n"
            "- Known CVE in pinned dependency version → transitive CVE → HIGH (if reachable)\n"
            "- Dependency confusion (unclaimed package name) → supply chain → CRITICAL\n\n"
            "FALSE_POSITIVE source code findings:\n"
            "- Pattern exists ONLY in test files, examples, or documentation\n"
            "- Input is sanitized/validated before reaching the sink\n"
            "- Code is behind strong auth + authz that limits exposure to admins only\n"
            "- Dead code / unreachable from any entry point\n"
            "- The finding is about a safe variant (e.g., yaml.safe_load, not yaml.load)\n\n"
            "IMPORTANT:\n"
            "- Deprecated code still counts — users may run old versions\n"
            "- Code in deprecated modules IS reachable if the module is still importable\n"
            "- 'Not recommended' in docs does NOT equal 'not exploitable'\n"
            "- If the vulnerable API is public and documented, someone IS using it\n\n"
            "You MUST classify severity using NIST NVD CVSS v3.1 ranges:\n"
            "- CRITICAL (9.0-10.0): RCE, Command Injection, Deserialization, SQL Injection, Dependency Confusion\n"
            "- HIGH (7.0-8.9): SSRF, SSTI, Path Traversal, Hardcoded Secrets, Transitive CVE\n"
            "- MEDIUM (4.0-6.9): XSS, Open Redirect, Logic Bugs\n"
            "- LOW (0.1-3.9): Info Disclosure, Missing Validation\n"
        )

        user_prompt = (
            f"Analyze this source code finding:\n\n"
            f"Title: {title}\n"
            f"Type: {finding_type or vuln_type}\n"
            f"Review Method: {review_method}\n"
            f"Source File: {source_file}\n"
            f"Source Line: {source_line}\n"
        )
        if line_range:
            user_prompt += f"Line Range: {line_range}\n"
        if rule_id:
            user_prompt += f"Rule ID: {rule_id}\n"
        if cwe_ids:
            user_prompt += f"CWE IDs: {cwe_ids}\n"
        if code_snippet:
            user_prompt += f"\nCode Snippet:\n```\n{code_snippet[:2000]}\n```\n"
        if exploit_scenario:
            user_prompt += f"\nExploit Scenario:\n{exploit_scenario[:1500]}\n"
        if description:
            user_prompt += f"\nDescription:\n{description[:1500]}\n"
        if fix_suggestion:
            user_prompt += f"\nSuggested Fix: {fix_suggestion[:500]}\n"

        user_prompt += (
            f"\nAs a code auditor, evaluate:\n"
            f"1. Is this a real exploitable vulnerability in the source code?\n"
            f"2. Is the vulnerable pattern reachable from user input?\n"
            f"3. Are there sanitizers/validators that prevent exploitation?\n"
            f"4. What is the security impact if exploited?\n"
            f"5. Classify severity per NIST CVSS v3.1.\n\n"
            f"Return JSON with: is_real_vulnerability, confidence, reasoning, "
            f"needs_active_confirmation, suggested_severity, cwe_ids\n"
        )

        try:
            raw = self.llm.chat_json(
                system_prompt=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
                json_schema=LLM_VALIDATION_SCHEMA,
                temperature=0.1,
            )
            result = json.loads(raw) if isinstance(raw, str) else raw

            is_real = (
                result.get("is_real_vulnerability")
                or result.get("is_real")
                or result.get("vulnerability")
                or False
            )
            if isinstance(is_real, str):
                is_real = is_real.lower() in ("true", "yes", "1")

            confidence = min(1.0, max(0.0, float(result.get("confidence", 0.5))))
            reasoning = result.get("reasoning", result.get("explanation", ""))
            llm_severity = (result.get("suggested_severity") or result.get("severity") or "").upper()
            llm_cwe_ids = result.get("cwe_ids") or []

            logger.info(
                "SAST LLM assessment for %s: real=%s, confidence=%.2f, severity=%s, reason=%s",
                finding.get("id", "?"), is_real, confidence, llm_severity, reasoning[:100]
            )

            return {
                "reproduced": is_real,
                "is_false_positive": not is_real,
                "confidence": confidence,
                "reasoning": reasoning,
                "llm_severity": llm_severity,
                "llm_cwe_ids": llm_cwe_ids,
            }
        except Exception as e:
            logger.warning("SAST LLM evaluation failed for %s: %s", finding.get("id", "?"), e)
            return {
                "reproduced": False,
                "is_false_positive": False,
                "confidence": 0.0,
                "reasoning": f"SAST LLM evaluation failed: {e}",
                "retry": True,
            }

    async def _request_confirmation(self, finding: Dict):
        """Request agent re-confirmation by creating a VALIDATE swarm task."""
        import httpx
        api_url = os.getenv("API_URL", "http://vext-api:8000")
        finding_id = finding.get("id")
        run_id = finding.get("run_id")

        if not run_id:
            logger.warning(f"Cannot request confirmation for {finding_id}: no run_id")
            return

        task_payload = {
            "task_type": "VALIDATE",
            "target_key": finding.get("affected_url", finding.get("location", "")),
            "objective": f"Confirm finding: {finding.get('title', 'unknown')}",
            "priority": 10,
            "input_json": {
                "finding_id": finding_id,
                "finding_type": finding.get("finding_type"),
                "affected_url": finding.get("affected_url"),
                "description": (finding.get("description_md") or "")[:500],
            }
        }

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    f"{api_url}/api/v1/runs/{run_id}/swarm/tasks",
                    json=task_payload,
                    headers={"X-Internal-Token": os.getenv("INTERNAL_SERVICE_TOKEN", "")}
                )
                if resp.status_code in (200, 201):
                    logger.info(f"Created confirmation task for finding {finding_id} (run {run_id})")
                else:
                    logger.warning(
                        f"Failed to create confirmation task for {finding_id}: "
                        f"{resp.status_code} - {resp.text[:200]}"
                    )
        except Exception as e:
            logger.warning(f"Failed to request confirmation for {finding_id}: {e}")

    def _map_cwe_ids(self, finding_type: str, title: str, llm_cwe_ids: list = None) -> List[str]:
        """Map finding to CWE IDs using deterministic mapping first, LLM fallback second."""
        cwe_ids = set()

        # Deterministic: match against finding_type and title
        search_text = f"{finding_type} {title}".lower()
        for key, cwes in CWE_DETERMINISTIC_MAP.items():
            if key in search_text:
                cwe_ids.update(cwes)
                break  # First match wins (most specific)

        # LLM fallback: use LLM-suggested CWE IDs if no deterministic match
        if not cwe_ids and llm_cwe_ids:
            for cwe in llm_cwe_ids:
                if isinstance(cwe, str) and cwe.startswith("CWE-"):
                    cwe_ids.add(cwe)

        result = sorted(cwe_ids)
        if result:
            logger.info("Mapped %s for finding type='%s' title='%s'", result, finding_type, title[:60])
        return result

    async def _lookup_cves(self, cwe_ids: List[str], technologies: List[str]) -> List[str]:
        """Look up relevant CVEs from NVD based on CWE IDs and technology stack.

        Uses the public NVD API (no auth needed, 5 req/30s rate limit).
        Returns top 5 CVE IDs sorted by CVSS score.
        """
        import httpx

        if not cwe_ids or not technologies:
            return []

        cve_ids = []
        # Only query for the first CWE and first 2 technologies to stay under rate limit
        cwe_id = cwe_ids[0]
        tech_query = " ".join(technologies[:2])

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                params = {
                    "cweId": cwe_id,
                    "keywordSearch": tech_query,
                    "resultsPerPage": 5,
                }
                resp = await client.get(
                    "https://services.nvd.nist.gov/rest/json/cves/2.0",
                    params=params,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    vulns = data.get("vulnerabilities", [])
                    for v in vulns[:5]:
                        cve = v.get("cve", {})
                        cve_id = cve.get("id", "")
                        if cve_id.startswith("CVE-"):
                            cve_ids.append(cve_id)
                    if cve_ids:
                        logger.info("NVD lookup: found %d CVEs for %s + %s", len(cve_ids), cwe_id, tech_query)
                else:
                    logger.debug("NVD API returned %d for %s", resp.status_code, cwe_id)
        except Exception as e:
            logger.debug("NVD CVE lookup failed: %s", e)

        return cve_ids

    @staticmethod
    def _has_real_sensitive_value(body: str, key_name: str) -> bool:
        """Check if a JSON key has a non-trivial value (not empty/null/false/0).

        Handles patterns like:
          "password": ""          → False (empty string)
          "password": null        → False
          "password": false       → False
          "password": "hunter2"   → True
          "password": "s3cr3t"    → True
        """
        body_lower = body.lower()
        key_pattern = f'"{key_name.lower()}"'
        idx = body_lower.find(key_pattern)
        if idx == -1:
            return False

        # Find the colon after the key
        colon_idx = body_lower.find(":", idx + len(key_pattern))
        if colon_idx == -1:
            return False

        # Get the value portion (skip whitespace)
        value_start = colon_idx + 1
        value_snippet = body_lower[value_start:value_start + 100].lstrip()

        # Empty/trivial value patterns
        trivial_patterns = [
            '""', "''",           # empty string
            "null",               # null
            "false",              # boolean false
            "0,", "0}",          # zero
            '"",', '""}',        # empty string followed by comma/brace
        ]
        for pattern in trivial_patterns:
            if value_snippet.startswith(pattern):
                return False

        # If it's a quoted string, check it has meaningful content
        if value_snippet.startswith('"'):
            end_quote = value_snippet.find('"', 1)
            if end_quote <= 1:  # empty or single char
                return False
            value_content = value_snippet[1:end_quote]
            # Skip placeholder values
            if value_content in ("", "*", "***", "****", "********", "redacted", "n/a", "none"):
                return False

        return True

    async def _assess_impact(
        self,
        vuln_type: str,
        location: str,
        reproduced: bool
    ) -> str:
        """Assess impact deterministically (no LLM, no payloads)."""
        base = vuln_type.lower().strip()
        impact_by_type = {
            "idor": "Potential unauthorized data access if access controls are insufficient.",
            "auth": "Potential account access issues if controls are misconfigured.",
            "xss": "Potential client-side impact if unsafe rendering occurs.",
            "sqli": "Potential data exposure or integrity risk if unsafe query handling exists.",
            "ssrf": "Potential internal service exposure if outbound requests are not constrained.",
        }
        summary = impact_by_type.get(base, "Evidence-only assessment pending.")
        repro_note = "Evidence indicates rule pass." if reproduced else "LLM-assessed; manual review recommended."
        return f"{summary} {repro_note}"

    async def _calculate_cvss(
        self,
        vuln_type: str,
        impact: str,
        reproduced: bool
    ) -> tuple[float, str]:
        """Calculate CVSS score and vector."""
        # NIST NVD-aligned CVSS base scores by vulnerability type
        base_scores = {
            # CRITICAL (9.0+)
            'rce': 9.8,
            'remote code execution': 9.8,
            'command injection': 9.8,
            'command_injection': 9.8,
            'cmd_injection': 9.8,
            'os command injection': 9.8,
            'insecure deserialization': 9.8,
            'deserialization': 9.8,
            'ssti': 9.4,
            'template injection': 9.4,
            'server-side template injection': 9.4,
            'auth bypass': 9.1,
            'auth_bypass': 9.1,
            'authentication bypass': 9.1,
            # HIGH (7.0-8.9)
            'sqli': 8.6,
            'sql injection': 8.6,
            'sql_injection': 8.6,
            'blind sql injection': 8.6,
            'stored xss': 7.2,
            'xss_stored': 7.2,
            'xxe': 7.5,
            'xml external entity': 7.5,
            'ssrf': 7.5,
            'server-side request forgery': 7.5,
            'idor': 7.1,
            'insecure direct object': 7.1,
            'broken access control': 7.1,
            'path traversal': 7.5,
            'path_traversal': 7.5,
            'directory traversal': 7.5,
            'lfi': 7.5,
            'local file inclusion': 7.5,
            'rfi': 8.1,
            'remote file inclusion': 8.1,
            'file upload': 7.2,
            'unrestricted upload': 7.2,
            'jwt bypass': 7.5,
            'jwt_bypass': 7.5,
            # MEDIUM (4.0-6.9)
            'xss': 6.1,
            'cross-site scripting': 6.1,
            'reflected xss': 6.1,
            'xss_reflected': 6.1,
            'csrf': 5.5,
            'cross-site request forgery': 5.5,
            'open redirect': 4.7,
            'open_redirect': 4.7,
            'crlf injection': 5.3,
            'crlf': 5.3,
            'information disclosure': 5.3,
            'info_disclosure': 5.3,
            'security misconfiguration': 5.0,
            # LOW (0.1-3.9)
            'directory listing': 3.5,
            'missing security headers': 3.0,
            'missing headers': 3.0,
            'version disclosure': 2.0,
            'server banner': 1.5,
            'cookie': 2.5,
        }

        vuln_lower = vuln_type.lower()
        base_score = 5.0  # Default medium

        for key, score in base_scores.items():
            if key in vuln_lower:
                base_score = score
                break

        # Adjust based on reproduction
        if not reproduced:
            base_score = max(0, base_score - 1.5)

        # Generate simplified vector
        if base_score >= 9.0:
            vector = "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H"
        elif base_score >= 7.0:
            vector = "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:N"
        elif base_score >= 4.0:
            vector = "CVSS:3.1/AV:N/AC:L/PR:N/UI:R/S:U/C:L/I:L/A:N"
        else:
            vector = "CVSS:3.1/AV:N/AC:H/PR:N/UI:R/S:U/C:L/I:N/A:N"

        return round(base_score, 1), vector

    def _cvss_to_severity(self, cvss: float) -> Severity:
        """Convert CVSS score to severity level (NIST NVD v3.1 ranges)."""
        if cvss >= 9.0:
            return Severity.CRITICAL
        elif cvss >= 7.0:
            return Severity.HIGH
        elif cvss >= 4.0:
            return Severity.MEDIUM
        elif cvss >= 0.1:
            return Severity.LOW
        else:
            return Severity.INFO

    def _get_type_severity_floor(self, vuln_type: str) -> Optional[Severity]:
        """Get minimum severity for a vulnerability type based on NIST/CWE standards.

        Certain vulnerability classes should NEVER be reported below a given severity,
        regardless of CVSS calculation or LLM judgment. These floors are based on
        CWE Top 25 and OWASP classification standards.
        """
        vuln_lower = vuln_type.lower().strip()

        # CRITICAL floor — these are always critical impact
        critical_types = [
            "sqli", "sql injection", "sql_injection", "blind sql",
            "command injection", "command_injection", "cmd_injection",
            "os command injection", "rce", "remote code execution",
            "ssti", "template injection", "server-side template injection",
            "auth bypass", "auth_bypass", "authentication bypass",
            "insecure deserialization", "deserialization",
        ]
        for t in critical_types:
            if t in vuln_lower:
                return Severity.CRITICAL

        # HIGH floor — significant impact
        high_types = [
            "stored xss", "xss_stored",
            "xxe", "xml external entity",
            "ssrf", "server-side request forgery",
            "idor", "insecure direct object",
            "path traversal", "path_traversal", "directory traversal",
            "lfi", "local file inclusion", "rfi", "remote file inclusion",
            "file upload", "unrestricted upload",
            "jwt bypass", "jwt_bypass",
            "broken access control",
        ]
        for t in high_types:
            if t in vuln_lower:
                return Severity.HIGH

        # MEDIUM floor — moderate impact
        medium_types = [
            "xss", "cross-site scripting", "reflected xss",
            "csrf", "cross-site request forgery",
            "open redirect",
            "crlf",
        ]
        for t in medium_types:
            if t in vuln_lower:
                return Severity.MEDIUM

        return None

    async def _get_next_finding(self) -> Optional[Dict]:
        """Get the next finding pending validation via internal API."""
        import httpx
        api_url = os.getenv("API_URL", "http://vext-api:8000")

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.get(
                    f"{api_url}/api/v1/internal/findings/pending",
                    params={"limit": 1},
                    headers={"X-Internal-Token": os.getenv("INTERNAL_SERVICE_TOKEN", "")}
                )

                if response.status_code == 200:
                    findings = response.json()
                    if findings and len(findings) > 0:
                        finding = findings[0]
                        return {
                            "id": str(finding.get("id")),
                            "run_id": str(finding.get("run_id")) if finding.get("run_id") else None,
                            "title": finding.get("title"),
                            "vulnerability_type": finding.get("vulnerability_type") or finding.get("category"),
                            "finding_type": finding.get("finding_type"),
                            "location": finding.get("location") or finding.get("url") or finding.get("affected_target"),
                            "affected_url": finding.get("affected_target"),
                            "affected_target": finding.get("affected_target"),
                            "evidence": finding.get("evidence") or {},
                            "exploit_evidence": finding.get("exploit_evidence") or {},
                            "severity": finding.get("severity"),
                            "description_md": finding.get("description_md"),
                            "reproducibility_md": finding.get("reproducibility_md"),
                            "category": finding.get("category"),
                            "tenant_id": finding.get("tenant_id"),
                            "exploit_chain": finding.get("exploit_chain") or [],
                            "chain_group": finding.get("chain_group") or "",
                            "chain_depth": finding.get("chain_depth") or 0,
                        }
                else:
                    logger.warning("Internal findings/pending returned %d — check API deployment", response.status_code)
        except Exception as e:
            logger.warning(f"Could not fetch finding via API: {e}")

        return None

    async def _mark_validating(self, finding_id: str):
        """Mark finding as being validated via internal API."""
        import httpx
        api_url = os.getenv("API_URL", "http://vext-api:8000")

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.patch(
                    f"{api_url}/api/v1/internal/findings/{finding_id}/validate",
                    params={
                        "validation_status": "VALIDATING",
                        "validator_id": self.validator_id
                    },
                    headers={"X-Internal-Token": os.getenv("INTERNAL_SERVICE_TOKEN", "")}
                )
                if response.status_code not in (200, 204):
                    logger.warning(f"Could not mark validating: API returned {response.status_code}")
        except Exception as e:
            logger.warning(f"Could not mark validating via API: {e}")

    async def _save_validation_result(self, finding_id: str, result: ValidationResult):
        """Save validation result via API.

        In consensus mode (VALIDATOR_CONSENSUS_VOTES > 1), submits a vote instead
        of directly setting the finding status. The consensus engine in the
        orchestrator determines the final status after collecting enough votes.
        """
        import httpx
        api_url = os.getenv("API_URL", "http://vext-api:8000")

        # Map validator status to API validation status
        status_map = {
            ValidationStatus.CONFIRMED: "VALIDATED",
            ValidationStatus.FALSE_POSITIVE: "FALSE_POSITIVE",
            ValidationStatus.NEEDS_MANUAL_REVIEW: "NEEDS_MANUAL",
            ValidationStatus.FAILED: "PENDING",  # Will be re-validated
        }
        validation_status = status_map.get(result.status, "PENDING")

        # Determine if this validator has independent evidence (replay-based, not just LLM)
        repro_ev = result.reproduction_evidence or {}
        repro_method = repro_ev.get("method", "")
        has_independent_evidence = any(
            kw in repro_method for kw in (
                "active_http", "verified", "replay", "oob_callback", "sub_agent",
                "time-based", "probe",
            )
        )
        # Checklist score — extract from reproduction_evidence if present
        checklist_score = repro_ev.get("checklist_score", 0.0)

        # Build params dict, only including non-None values
        params = {
            "validation_status": validation_status,
            "validator_id": self.validator_id,
        }
        if result.cvss_score:
            params["cvss_v3_1_score"] = str(result.cvss_score)
        if result.cvss_vector:
            params["cvss_v3_1_vector"] = result.cvss_vector
        # Only send severity when validator has positively assessed it (CONFIRMED).
        # FALSE_POSITIVE / PENDING should NOT override the agent's severity.
        if result.severity and result.status == ValidationStatus.CONFIRMED:
            params["severity"] = result.severity.upper() if isinstance(result.severity, str) else result.severity.value.upper()
        if result.confidence:
            params["validator_confidence"] = str(result.confidence)
        if result.validation_notes:
            params["validator_notes"] = result.validation_notes
        if result.validated_at:
            params["validated_at"] = result.validated_at.isoformat()
        if result.cwe_ids:
            params["cwe_ids"] = json.dumps(result.cwe_ids)
        if result.cve_ids:
            params["cve_ids"] = json.dumps(result.cve_ids)
        # New quality signals for consensus engine
        params["has_independent_evidence"] = str(has_independent_evidence).lower()
        params["checklist_score"] = str(checklist_score)

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.patch(
                    f"{api_url}/api/v1/internal/findings/{finding_id}/validate",
                    params=params,
                    headers={"X-Internal-Token": os.getenv("INTERNAL_SERVICE_TOKEN", "")}
                )
                if response.status_code in (200, 204):
                    logger.info(f"Saved validation result for finding {finding_id}: status={validation_status}, severity={result.severity}, validator={self.validator_id}")
                else:
                    logger.warning(f"Could not save validation result: API returned {response.status_code} - {response.text[:200]}")
        except Exception as e:
            logger.warning(f"Could not save validation result via API: {e}")

    async def _notify_slack(self, finding: Dict, result: "ValidationResult"):
        """Send Slack webhook notification for validated/false-positive findings."""
        webhook_url = os.getenv("SLACK_WEBHOOK_URL")
        if not webhook_url:
            return
        if result.status not in (ValidationStatus.CONFIRMED, ValidationStatus.FALSE_POSITIVE):
            return

        try:
            import httpx
            from urllib.parse import urlparse
            is_validated = result.status == ValidationStatus.CONFIRMED
            emoji = "\u2705" if is_validated else "\u274c"
            status_text = "VALIDATED" if is_validated else "FALSE POSITIVE"
            severity = (result.severity or finding.get("severity", "UNKNOWN"))
            if hasattr(severity, "value"):
                severity = severity.value
            confidence = result.confidence or "N/A"
            color = "#36a64f" if is_validated else "#dc3545"
            title = finding.get("title", "Unknown Finding")
            target = finding.get("affected_target", finding.get("url", "N/A"))

            # Extract program/domain for header
            run_title = finding.get("run_title", "")
            if not run_title:
                try:
                    domain = urlparse(str(target)).hostname or str(target)
                    # Strip subdomains to get base program name
                    parts = domain.split(".")
                    run_title = ".".join(parts[-2:]) if len(parts) >= 2 else domain
                except Exception:
                    run_title = "Unknown"

            blocks = [
                {
                    "type": "header",
                    "text": {"type": "plain_text", "text": f"{emoji} [{run_title.upper()}] {status_text}", "emoji": True}
                },
                {
                    "type": "section",
                    "fields": [
                        {"type": "mrkdwn", "text": f"*Title:*\n{title}"},
                        {"type": "mrkdwn", "text": f"*Severity:*\n{severity}"},
                        {"type": "mrkdwn", "text": f"*Target:*\n{str(target)[:200]}"},
                        {"type": "mrkdwn", "text": f"*Confidence:*\n{confidence}"},
                    ]
                },
            ]
            if result.validation_notes:
                notes = result.validation_notes[:500]
                blocks.append({
                    "type": "section",
                    "text": {"type": "mrkdwn", "text": f"*Validator Notes:*\n{notes}"}
                })

            payload = {"blocks": blocks, "attachments": [{"color": color, "text": ""}]}
            async with httpx.AsyncClient(timeout=10) as client:
                await client.post(webhook_url, json=payload)
            logger.info(f"Slack notification sent for finding {finding.get('id')}: {status_text}")
        except Exception as e:
            logger.debug(f"Slack notification failed (non-critical): {e}")

    async def _publish_validation_feedback(self, finding: Dict, result: "ValidationResult"):
        """Publish validation feedback to Redis Stream for intra-run agent consumption.

        Fire-and-forget: agents that are still running can pick up FP/CONFIRMED
        feedback and adjust their strategy within the same run.
        """
        if result.status not in (ValidationStatus.CONFIRMED, ValidationStatus.FALSE_POSITIVE):
            return

        redis_url = os.getenv("REDIS_URL", "")
        run_id = finding.get("run_id", "")
        if not redis_url or not run_id:
            return

        try:
            from redis import Redis as SyncRedis
            r = SyncRedis.from_url(redis_url, decode_responses=True, socket_connect_timeout=3, socket_timeout=3)
            stream_key = f"disc:{run_id}:validation_feedback"
            payload = {
                "finding_id": str(finding.get("id", "")),
                "title": str(finding.get("title", ""))[:200],
                "status": "VALIDATED" if result.status == ValidationStatus.CONFIRMED else "FALSE_POSITIVE",
                "reasoning": str(result.validation_notes or "")[:500],
                "affected_url": str(finding.get("affected_target", finding.get("url", "")))[:300],
                "vulnerability_type": str(finding.get("finding_type", finding.get("type", "")))[:100],
                "discovered_by": str(finding.get("discovered_by", ""))[:100],
            }
            r.xadd(stream_key, payload, maxlen=200)
            r.close()
            logger.info(
                "Published validation feedback for '%s' (%s) to %s",
                payload["title"][:50], payload["status"], stream_key,
            )
        except Exception as e:
            logger.debug("Validation feedback publish failed (non-critical): %s", e)

    def stop(self):
        """Stop the validator."""
        self._running = False
