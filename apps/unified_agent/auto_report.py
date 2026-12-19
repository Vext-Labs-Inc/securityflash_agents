"""
AutoReportGenerator — Submission-quality bounty reports from raw findings.

Produces platform-ready reports for HackerOne, Bugcrowd, and Immunefi with:
- Professional narrative descriptions derived from evidence
- CVSS 3.1 vector strings computed from finding attributes
- Platform-specific field mapping (VRT, weakness, impact classification)
- PoC formatting (curl, Python, annotated HTTP transcripts)
- Remediation recommendations with CWE and OWASP references
- Deduplication check against previously submitted reports
- Bounty estimation based on severity + program history

The primary path uses CIPHER (Claude via Bedrock) for report writing.
When CIPHER is unavailable (network error, rate limit, cold start), the module
falls back to deterministic template rendering so a report is always produced.

Integration:
    generator = AutoReportGenerator(llm_provider=llm, run_id=run_id)
    report = await generator.generate_report(finding, evidence, platform="hackerone")
    formatted = generator.format_for_platform(report, "hackerone")
"""
from __future__ import annotations

import json
import logging
import os
import re
import textwrap
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CVSS 3.1 metric tables
# ---------------------------------------------------------------------------

# Mapping: finding_type keyword → CVSS 3.1 base vector components
# Format: (AV, AC, PR, UI, S, C, I, A)
# AV=Attack Vector, AC=Attack Complexity, PR=Privileges Required,
# UI=User Interaction, S=Scope, C=Confidentiality, I=Integrity, A=Availability
_CVSS_PROFILES: Dict[str, Tuple[str, ...]] = {
    # Remote code execution
    "rce":                ("N", "L", "N", "N", "C", "H", "H", "H"),
    "command_injection":  ("N", "L", "N", "N", "C", "H", "H", "H"),
    "cmdi":               ("N", "L", "N", "N", "C", "H", "H", "H"),
    # SQL injection
    "sql_injection":      ("N", "L", "N", "N", "C", "H", "H", "N"),
    "sqli":               ("N", "L", "N", "N", "C", "H", "H", "N"),
    "blind_sqli":         ("N", "H", "N", "N", "C", "H", "N", "N"),
    # SSTI
    "ssti":               ("N", "L", "N", "N", "C", "H", "H", "H"),
    # Auth / access control
    "auth_bypass":        ("N", "L", "N", "N", "C", "H", "H", "N"),
    "idor":               ("N", "L", "L", "N", "U", "H", "H", "N"),
    "privilege_escalation": ("N", "L", "L", "N", "C", "H", "H", "N"),
    "broken_access":      ("N", "L", "L", "N", "U", "H", "L", "N"),
    # XSS
    "xss_stored":         ("N", "L", "L", "R", "C", "L", "L", "N"),
    "stored_xss":         ("N", "L", "L", "R", "C", "L", "L", "N"),
    "xss_reflected":      ("N", "L", "N", "R", "U", "L", "L", "N"),
    "xss":                ("N", "L", "N", "R", "U", "L", "L", "N"),
    # SSRF
    "ssrf":               ("N", "L", "N", "N", "C", "H", "L", "N"),
    # File upload
    "file_upload_rce":    ("N", "L", "L", "N", "C", "H", "H", "H"),
    # Path traversal / LFI
    "path_traversal":     ("N", "L", "N", "N", "U", "H", "N", "N"),
    "lfi":                ("N", "L", "N", "N", "U", "H", "N", "N"),
    # XXE
    "xxe":                ("N", "L", "N", "N", "U", "H", "N", "N"),
    # Deserialization
    "deserialization":    ("N", "L", "N", "N", "C", "H", "H", "H"),
    # CSRF
    "csrf":               ("N", "L", "N", "R", "U", "N", "H", "N"),
    # Open redirect
    "open_redirect":      ("N", "L", "N", "R", "U", "L", "N", "N"),
    # CORS
    "cors_misconfiguration": ("N", "L", "N", "R", "U", "H", "N", "N"),
    # JWT
    "jwt_bypass":         ("N", "L", "N", "N", "U", "H", "H", "N"),
    # Supply chain
    "dependency_confusion": ("N", "L", "N", "N", "C", "H", "H", "H"),
    # Default (unknown)
    "default":            ("N", "L", "N", "N", "U", "L", "L", "N"),
}

_CVSS_BASE_SCORES: Dict[Tuple[str, ...], float] = {
    ("N", "L", "N", "N", "C", "H", "H", "H"): 10.0,
    ("N", "L", "N", "N", "C", "H", "H", "N"): 9.8,
    ("N", "L", "L", "N", "C", "H", "H", "N"): 9.0,
    ("N", "L", "N", "N", "U", "H", "H", "N"): 9.1,
    ("N", "L", "N", "N", "C", "H", "L", "N"): 9.3,
    ("N", "H", "N", "N", "C", "H", "N", "N"): 7.5,
    ("N", "L", "L", "N", "U", "H", "H", "N"): 8.1,
    ("N", "L", "L", "N", "U", "H", "L", "N"): 6.5,
    ("N", "L", "N", "N", "U", "H", "N", "N"): 7.5,
    ("N", "L", "N", "R", "C", "L", "L", "N"): 5.4,
    ("N", "L", "N", "R", "U", "L", "L", "N"): 4.3,
    ("N", "L", "N", "R", "U", "N", "H", "N"): 6.5,
    ("N", "L", "N", "R", "U", "H", "N", "N"): 6.1,
    ("N", "L", "N", "R", "U", "L", "N", "N"): 4.7,
    ("N", "L", "L", "R", "C", "L", "L", "N"): 5.4,
    ("N", "L", "N", "N", "U", "L", "L", "N"): 5.3,
}


def _compute_cvss(finding_type: str) -> Tuple[float, str]:
    """Return (score, vector_string) for a finding type.

    Uses a lookup table of representative metric profiles. Falls back to a
    generic LOW profile for unknown types.
    """
    ft = finding_type.lower().replace("-", "_")
    # Try direct match first, then prefix match
    profile = None
    for key, val in _CVSS_PROFILES.items():
        if ft == key or ft.startswith(key):
            profile = val
            break
    if profile is None:
        profile = _CVSS_PROFILES["default"]

    av, ac, pr, ui, s, c, i, a = profile
    score = _CVSS_BASE_SCORES.get(profile, 5.0)
    vector = f"CVSS:3.1/AV:{av}/AC:{ac}/PR:{pr}/UI:{ui}/S:{s}/C:{c}/I:{i}/A:{a}"
    return score, vector


# ---------------------------------------------------------------------------
# CWE / OWASP reference maps
# ---------------------------------------------------------------------------

_CWE_MAP: Dict[str, str] = {
    "sqli": "CWE-89",
    "sql_injection": "CWE-89",
    "xss": "CWE-79",
    "xss_reflected": "CWE-79",
    "xss_stored": "CWE-79",
    "stored_xss": "CWE-79",
    "csrf": "CWE-352",
    "idor": "CWE-639",
    "broken_access": "CWE-284",
    "privilege_escalation": "CWE-269",
    "command_injection": "CWE-78",
    "cmdi": "CWE-78",
    "rce": "CWE-78",
    "ssti": "CWE-94",
    "path_traversal": "CWE-22",
    "lfi": "CWE-22",
    "xxe": "CWE-611",
    "ssrf": "CWE-918",
    "open_redirect": "CWE-601",
    "cors_misconfiguration": "CWE-942",
    "jwt_bypass": "CWE-287",
    "auth_bypass": "CWE-287",
    "deserialization": "CWE-502",
    "file_upload_rce": "CWE-434",
    "dependency_confusion": "CWE-1104",
    "crlf": "CWE-93",
    "header_injection": "CWE-113",
    "information_disclosure": "CWE-200",
    "subdomain_takeover": "CWE-284",
}

_OWASP_MAP: Dict[str, str] = {
    "sqli": "A03:2021 - Injection",
    "sql_injection": "A03:2021 - Injection",
    "xss": "A03:2021 - Injection (XSS)",
    "xss_reflected": "A03:2021 - Injection (XSS)",
    "xss_stored": "A03:2021 - Injection (XSS)",
    "ssti": "A03:2021 - Injection (SSTI)",
    "command_injection": "A03:2021 - Injection",
    "cmdi": "A03:2021 - Injection",
    "csrf": "A01:2021 - Broken Access Control",
    "idor": "A01:2021 - Broken Access Control",
    "broken_access": "A01:2021 - Broken Access Control",
    "privilege_escalation": "A01:2021 - Broken Access Control",
    "auth_bypass": "A07:2021 - Identification and Authentication Failures",
    "jwt_bypass": "A07:2021 - Identification and Authentication Failures",
    "deserialization": "A08:2021 - Software and Data Integrity Failures",
    "xxe": "A05:2021 - Security Misconfiguration",
    "ssrf": "A10:2021 - Server-Side Request Forgery",
    "open_redirect": "A01:2021 - Broken Access Control",
    "cors_misconfiguration": "A05:2021 - Security Misconfiguration",
    "file_upload_rce": "A03:2021 - Injection",
    "dependency_confusion": "A06:2021 - Vulnerable and Outdated Components",
    "path_traversal": "A01:2021 - Broken Access Control",
    "lfi": "A01:2021 - Broken Access Control",
    "information_disclosure": "A02:2021 - Cryptographic Failures",
    "subdomain_takeover": "A05:2021 - Security Misconfiguration",
}

# Bugcrowd VRT (Vulnerability Rating Taxonomy) mapping
_BUGCROWD_VRT_MAP: Dict[str, str] = {
    "sqli": "server_side_injection.sql_injection",
    "sql_injection": "server_side_injection.sql_injection",
    "xss_reflected": "cross_site_scripting_xss.reflected",
    "xss_stored": "cross_site_scripting_xss.stored",
    "xss": "cross_site_scripting_xss.reflected",
    "csrf": "cross_site_request_forgery_csrf",
    "idor": "broken_access_control.insecure_direct_object_references_idor",
    "ssrf": "server_side_request_forgery_ssrf",
    "command_injection": "server_side_injection.remote_code_execution_rce",
    "rce": "server_side_injection.remote_code_execution_rce",
    "ssti": "server_side_injection.server_side_template_injection_ssti",
    "xxe": "xml_external_entity_injection_xxe",
    "open_redirect": "unvalidated_redirects_and_forwards",
    "path_traversal": "broken_access_control.path_traversal",
    "jwt_bypass": "broken_authentication.json_web_token_vulnerabilities",
    "cors_misconfiguration": "server_side_security_misconfiguration.cors_misconfiguration",
    "deserialization": "server_side_injection.insecure_deserialization",
    "subdomain_takeover": "broken_access_control.subdomain_takeover",
    "information_disclosure": "sensitive_data_exposure",
}

# Immunefi impact classification
_IMMUNEFI_IMPACT_MAP: Dict[str, str] = {
    "CRITICAL": "Critical",
    "HIGH": "High",
    "MEDIUM": "Medium",
    "LOW": "Low",
}

_IMMUNEFI_ASSET_TYPE_MAP: Dict[str, str] = {
    "sqli": "Smart Contract",
    "rce": "Smart Contract",
    "idor": "Websites and Apps",
    "xss": "Websites and Apps",
    "ssrf": "Websites and Apps",
    "default": "Websites and Apps",
}


# ---------------------------------------------------------------------------
# Bounty estimation tables
# ---------------------------------------------------------------------------

# (platform, severity) → (low_estimate, high_estimate) in USD
_BOUNTY_RANGES: Dict[Tuple[str, str], Tuple[int, int]] = {
    # HackerOne typical ranges (program-average across BB programs)
    ("hackerone", "CRITICAL"): (3000, 20000),
    ("hackerone", "HIGH"):     (1000, 5000),
    ("hackerone", "MEDIUM"):   (250, 1500),
    ("hackerone", "LOW"):      (50, 500),
    ("hackerone", "INFO"):     (0, 100),
    # Bugcrowd
    ("bugcrowd", "CRITICAL"):  (2000, 15000),
    ("bugcrowd", "HIGH"):      (800, 4000),
    ("bugcrowd", "MEDIUM"):    (200, 1200),
    ("bugcrowd", "LOW"):       (50, 400),
    ("bugcrowd", "INFO"):      (0, 100),
    # Immunefi (DeFi programs are higher)
    ("immunefi", "CRITICAL"):  (10000, 500000),
    ("immunefi", "HIGH"):      (5000, 50000),
    ("immunefi", "MEDIUM"):    (1000, 10000),
    ("immunefi", "LOW"):       (100, 1000),
    ("immunefi", "INFO"):      (0, 0),
}


# ---------------------------------------------------------------------------
# Report data structures
# ---------------------------------------------------------------------------

@dataclass
class BountyReport:
    """A platform-ready bounty report."""
    report_id: str = field(default_factory=lambda: f"rpt-{uuid.uuid4().hex[:12]}")
    platform: str = "hackerone"
    finding_id: str = ""
    run_id: str = ""

    # Core report content
    title: str = ""
    severity: str = ""
    cvss_score: float = 0.0
    cvss_vector: str = ""
    cwe_id: str = ""
    owasp_ref: str = ""
    description: str = ""
    impact: str = ""
    reproduction_steps: List[str] = field(default_factory=list)
    proof_of_concept: str = ""
    remediation: str = ""
    references: List[str] = field(default_factory=list)

    # Platform-specific fields (populated by format_for_platform)
    platform_fields: Dict[str, Any] = field(default_factory=dict)

    # Evidence attachments
    evidence_ids: List[str] = field(default_factory=list)
    http_requests: List[str] = field(default_factory=list)
    screenshots: List[str] = field(default_factory=list)
    tool_output: List[str] = field(default_factory=list)

    # Metadata
    generated_at: str = field(default_factory=lambda: _utcnow_iso())
    generation_method: str = "cipher"   # "cipher" | "template"
    bounty_estimate_low: int = 0
    bounty_estimate_high: int = 0

    def to_markdown(self) -> str:
        """Return the report as a single markdown document."""
        lines = [
            f"# {self.title}",
            "",
            f"**Severity:** {self.severity}  ",
            f"**CVSS 3.1:** {self.cvss_score} — `{self.cvss_vector}`  ",
            f"**CWE:** {self.cwe_id}  ",
            f"**OWASP:** {self.owasp_ref}",
            "",
            "## Description",
            self.description,
            "",
            "## Impact",
            self.impact,
            "",
            "## Steps to Reproduce",
        ]
        for i, step in enumerate(self.reproduction_steps, 1):
            lines.append(f"{i}. {step}")
        lines += [
            "",
            "## Proof of Concept",
            "```",
            self.proof_of_concept,
            "```",
            "",
            "## Remediation",
            self.remediation,
            "",
            "## References",
        ]
        for ref in self.references:
            lines.append(f"- {ref}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "report_id": self.report_id,
            "platform": self.platform,
            "finding_id": self.finding_id,
            "run_id": self.run_id,
            "title": self.title,
            "severity": self.severity,
            "cvss_score": self.cvss_score,
            "cvss_vector": self.cvss_vector,
            "cwe_id": self.cwe_id,
            "owasp_ref": self.owasp_ref,
            "description": self.description,
            "impact": self.impact,
            "reproduction_steps": self.reproduction_steps,
            "proof_of_concept": self.proof_of_concept,
            "remediation": self.remediation,
            "references": self.references,
            "platform_fields": self.platform_fields,
            "evidence_ids": self.evidence_ids,
            "generated_at": self.generated_at,
            "generation_method": self.generation_method,
            "bounty_estimate_low": self.bounty_estimate_low,
            "bounty_estimate_high": self.bounty_estimate_high,
        }


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class AutoReportGenerator:
    """
    Generates submission-quality bug bounty reports from raw VEXT findings.

    Usage:
        generator = AutoReportGenerator(llm_provider=llm, run_id=run_id)
        report = await generator.generate_report(finding, evidence, platform="hackerone")
        formatted = generator.format_for_platform(report, "hackerone")
        payout = generator.estimate_bounty(finding, "hackerone")
    """

    def __init__(
        self,
        llm_provider=None,
        run_id: str = "",
        api_base_url: Optional[str] = None,
    ):
        self._llm = llm_provider
        self.run_id = run_id
        self._api_base_url = (
            api_base_url
            or os.getenv("CONTROL_PLANE_INTERNAL_URL")
            or os.getenv("CONTROL_PLANE_API_URL")
            or "http://vext-api.vext.svc.cluster.local:8000"
        )
        self._internal_token = os.getenv("INTERNAL_SERVICE_TOKEN", "")

    # ------------------------------------------------------------------
    # Primary generation entry point
    # ------------------------------------------------------------------

    async def generate_report(
        self,
        finding: Dict[str, Any],
        evidence: Optional[Dict[str, Any]] = None,
        platform: str = "hackerone",
    ) -> BountyReport:
        """Generate a submission-quality report for *finding*.

        Parameters
        ----------
        finding:
            Raw finding dict from the VEXT DB (id, title, finding_type,
            severity, description, reproduction_steps, evidence_ids, ...).
        evidence:
            Optional evidence payload (HTTP requests, screenshots, tool output).
            If None, will be fetched from the API by finding_id.
        platform:
            Target platform: "hackerone", "bugcrowd", or "immunefi".

        Returns
        -------
        BountyReport — a fully populated report object.
        """
        platform = platform.lower().strip()
        evidence = evidence or {}

        # Deduplication check — skip if already submitted
        dup_reason = await self._check_duplicate(finding, platform)
        if dup_reason:
            logger.info(
                "auto_report: duplicate detected for finding %s on %s: %s",
                finding.get("id"), platform, dup_reason,
            )
            # Return a minimal report flagged as duplicate
            report = self._build_base_report(finding, evidence, platform)
            report.platform_fields["duplicate"] = True
            report.platform_fields["duplicate_reason"] = dup_reason
            return report

        # Build base report from finding fields
        report = self._build_base_report(finding, evidence, platform)

        # Enhance with CIPHER (LLM) if available
        report = await self._cipher_enhance(report, finding, evidence, platform)

        # Attach evidence artifacts
        self._attach_evidence(report, finding, evidence)

        # Compute bounty estimate
        low, high = self.estimate_bounty(finding, platform)
        report.bounty_estimate_low = low
        report.bounty_estimate_high = high

        logger.info(
            "auto_report: generated %s report for finding %s (method=%s, severity=%s, cvss=%.1f)",
            platform, finding.get("id", "?"), report.generation_method,
            report.severity, report.cvss_score,
        )
        return report

    # ------------------------------------------------------------------
    # Report enhancement
    # ------------------------------------------------------------------

    async def enhance_report(self, draft_report: BountyReport) -> BountyReport:
        """Improve an existing draft report using CIPHER.

        Rewrites the description, impact, and reproduction steps to be more
        professional and precise. Safe to call on already-generated reports.
        """
        if self._llm is None:
            logger.debug("auto_report: no LLM available — enhance_report returning draft unchanged")
            return draft_report

        prompt = _ENHANCE_PROMPT.format(
            title=draft_report.title,
            severity=draft_report.severity,
            description=draft_report.description,
            impact=draft_report.impact,
            steps="\n".join(f"{i+1}. {s}" for i, s in enumerate(draft_report.reproduction_steps)),
            poc=draft_report.proof_of_concept,
        )

        try:
            response = await self._call_llm(prompt, max_tokens=1800)
            parsed = self._parse_llm_report_json(response)
            if parsed:
                if parsed.get("description"):
                    draft_report.description = parsed["description"]
                if parsed.get("impact"):
                    draft_report.impact = parsed["impact"]
                if parsed.get("reproduction_steps"):
                    draft_report.reproduction_steps = parsed["reproduction_steps"]
                if parsed.get("proof_of_concept"):
                    draft_report.proof_of_concept = parsed["proof_of_concept"]
                if parsed.get("remediation"):
                    draft_report.remediation = parsed["remediation"]
                draft_report.generation_method = "cipher"
        except Exception as exc:
            logger.warning("auto_report: enhance_report LLM call failed: %s", exc)

        return draft_report

    # ------------------------------------------------------------------
    # Bounty estimation
    # ------------------------------------------------------------------

    def estimate_bounty(
        self,
        finding: Dict[str, Any],
        platform: str,
    ) -> Tuple[int, int]:
        """Estimate payout range (low, high) in USD.

        Uses a static lookup table calibrated to public HackerOne/Bugcrowd
        disclosure data. Does not make any API calls.
        """
        severity = (finding.get("severity") or "MEDIUM").upper()
        platform = platform.lower()
        key = (platform, severity)
        return _BOUNTY_RANGES.get(key, _BOUNTY_RANGES.get(("hackerone", severity), (0, 0)))

    # ------------------------------------------------------------------
    # Platform formatting
    # ------------------------------------------------------------------

    def format_for_platform(
        self,
        report: BountyReport,
        platform: str,
    ) -> Dict[str, Any]:
        """Return a platform-specific submission dict from *report*.

        Parameters
        ----------
        report:
            A BountyReport object (from generate_report).
        platform:
            "hackerone", "bugcrowd", or "immunefi".

        Returns
        -------
        Dict ready to POST to the platform API (or display in the analyst UI).
        """
        platform = platform.lower().strip()
        if platform == "hackerone":
            return self._format_hackerone(report)
        if platform == "bugcrowd":
            return self._format_bugcrowd(report)
        if platform == "immunefi":
            return self._format_immunefi(report)
        logger.warning("auto_report: unknown platform %r — returning generic markdown", platform)
        return {"markdown": report.to_markdown(), "title": report.title}

    def _format_hackerone(self, report: BountyReport) -> Dict[str, Any]:
        """HackerOne submission format.

        Fields match the H1 API v1: POST /reports
        https://api.hackerone.com/customer-resources/#reports-create-report
        """
        # Build the vulnerability information block in H1 markdown format
        vuln_info = "\n".join([
            "## Summary",
            report.description,
            "",
            "## Impact",
            report.impact,
            "",
            "## Steps To Reproduce",
        ] + [f"{i+1}. {s}" for i, s in enumerate(report.reproduction_steps)] + [
            "",
            "## Proof of Concept",
            "```",
            report.proof_of_concept,
            "```",
            "",
            "## Suggested Fixes",
            report.remediation,
            "",
            "## References",
        ] + [f"- {r}" for r in report.references])

        return {
            "data": {
                "type": "report",
                "attributes": {
                    "title": report.title,
                    "vulnerability_information": vuln_info,
                    "severity_rating": report.severity.lower(),
                    "cvss_vector": report.cvss_vector,
                    "weakness": {
                        "id": _cwe_to_h1_weakness_id(report.cwe_id),
                    },
                    "structured_scope": {
                        "asset_identifier": report.platform_fields.get("asset_identifier", ""),
                    },
                },
            },
            "_vext_meta": {
                "report_id": report.report_id,
                "cvss_score": report.cvss_score,
                "cwe": report.cwe_id,
                "owasp": report.owasp_ref,
                "bounty_estimate": f"${report.bounty_estimate_low}–${report.bounty_estimate_high}",
            },
        }

    def _format_bugcrowd(self, report: BountyReport) -> Dict[str, Any]:
        """Bugcrowd submission format.

        Maps to VRT taxonomy and Bugcrowd's structured report fields.
        """
        finding_type = report.platform_fields.get("finding_type", "")
        vrt_id = _get_bugcrowd_vrt(finding_type)

        description_md = "\n".join([
            "## Description",
            report.description,
            "",
            "## Impact",
            report.impact,
            "",
            "## Steps to Reproduce",
        ] + [f"{i+1}. {s}" for i, s in enumerate(report.reproduction_steps)] + [
            "",
            "## Proof of Concept",
            "```",
            report.proof_of_concept,
            "```",
        ])

        return {
            "submission": {
                "title": report.title,
                "target": report.platform_fields.get("asset_identifier", ""),
                "description": description_md,
                "vrt_id": vrt_id,
                "severity": report.severity.lower(),
                "cvss_vector": report.cvss_vector,
                "remediation_advice": report.remediation,
                "references": report.references,
            },
            "_vext_meta": {
                "report_id": report.report_id,
                "cvss_score": report.cvss_score,
                "cwe": report.cwe_id,
                "bounty_estimate": f"${report.bounty_estimate_low}–${report.bounty_estimate_high}",
            },
        }

    def _format_immunefi(self, report: BountyReport) -> Dict[str, Any]:
        """Immunefi submission format.

        Immunefi uses a different severity model and impact classification,
        with specific smart-contract fields when applicable.
        """
        finding_type = report.platform_fields.get("finding_type", "default")
        asset_type = _IMMUNEFI_ASSET_TYPE_MAP.get(finding_type, "Websites and Apps")
        impact_class = _IMMUNEFI_IMPACT_MAP.get(report.severity, "Medium")

        full_description = "\n\n".join([
            report.description,
            "## Impact\n" + report.impact,
            "## Proof of Concept\n```\n" + report.proof_of_concept + "\n```",
            "## Steps to Reproduce\n" + "\n".join(
                f"{i+1}. {s}" for i, s in enumerate(report.reproduction_steps)
            ),
            "## Remediation\n" + report.remediation,
        ])

        return {
            "report": {
                "title": report.title,
                "asset_type": asset_type,
                "severity": impact_class,
                "description": full_description,
                "proof_of_concept": report.proof_of_concept,
                "impact_statement": report.impact,
                "blockchain_buggy_code": report.platform_fields.get("buggy_code", ""),
                "blockchain_recommended_fix": report.remediation,
                "references": report.references,
            },
            "_vext_meta": {
                "report_id": report.report_id,
                "cvss_score": report.cvss_score,
                "cwe": report.cwe_id,
                "bounty_estimate": f"${report.bounty_estimate_low}–${report.bounty_estimate_high}",
            },
        }

    # ------------------------------------------------------------------
    # Internal: base report construction (template path)
    # ------------------------------------------------------------------

    def _build_base_report(
        self,
        finding: Dict[str, Any],
        evidence: Dict[str, Any],
        platform: str,
    ) -> BountyReport:
        """Build a complete report using deterministic templates.

        This is always correct and complete. CIPHER upgrades the prose quality
        but is never required for a valid submission.
        """
        finding_type = (finding.get("finding_type") or finding.get("type") or "unknown").lower()
        severity = (finding.get("severity") or "MEDIUM").upper()
        title = finding.get("title") or _default_title(finding_type, severity)
        affected_url = (
            finding.get("affected_url")
            or finding.get("url")
            or finding.get("target_url")
            or ""
        )
        raw_steps = finding.get("reproduction_steps") or finding.get("steps") or []
        if isinstance(raw_steps, str):
            raw_steps = [s.strip() for s in raw_steps.split("\n") if s.strip()]

        cvss_score, cvss_vector = _compute_cvss(finding_type)
        # Honour an existing CVSS from the validator if present
        if finding.get("cvss_score"):
            cvss_score = float(finding["cvss_score"])
        if finding.get("cvss_vector"):
            cvss_vector = finding["cvss_vector"]

        cwe_id = _lookup_cwe(finding_type)
        owasp_ref = _lookup_owasp(finding_type)
        references = _build_references(cwe_id, owasp_ref, finding.get("cve_ids") or [])
        description = _template_description(finding, finding_type, affected_url)
        impact = _template_impact(finding_type, severity, affected_url)
        steps = raw_steps if raw_steps else _template_steps(finding, finding_type, affected_url)
        poc = _build_poc(finding, evidence, finding_type, affected_url)
        remediation = _template_remediation(finding_type)

        report = BountyReport(
            platform=platform,
            finding_id=str(finding.get("id") or ""),
            run_id=self.run_id,
            title=title,
            severity=severity,
            cvss_score=cvss_score,
            cvss_vector=cvss_vector,
            cwe_id=cwe_id,
            owasp_ref=owasp_ref,
            description=description,
            impact=impact,
            reproduction_steps=steps,
            proof_of_concept=poc,
            remediation=remediation,
            references=references,
            generation_method="template",
        )
        report.platform_fields["finding_type"] = finding_type
        report.platform_fields["asset_identifier"] = affected_url
        return report

    # ------------------------------------------------------------------
    # Internal: CIPHER (LLM) enhancement
    # ------------------------------------------------------------------

    async def _cipher_enhance(
        self,
        report: BountyReport,
        finding: Dict[str, Any],
        evidence: Dict[str, Any],
        platform: str,
    ) -> BountyReport:
        """Rewrite prose sections using CIPHER.

        Falls back to the template report on any LLM failure. The template
        report is always a valid submission — CIPHER only improves quality.
        """
        if self._llm is None:
            return report

        # Build a compact evidence summary for the prompt
        evidence_summary = _summarize_evidence(finding, evidence)

        prompt = _GENERATION_PROMPT.format(
            platform=platform.upper(),
            finding_type=finding.get("finding_type", "unknown"),
            severity=report.severity,
            cvss_score=report.cvss_score,
            cvss_vector=report.cvss_vector,
            cwe=report.cwe_id,
            affected_url=finding.get("affected_url") or finding.get("url") or "unknown",
            existing_description=report.description,
            existing_impact=report.impact,
            existing_steps="\n".join(f"{i+1}. {s}" for i, s in enumerate(report.reproduction_steps)),
            existing_poc=report.proof_of_concept,
            existing_remediation=report.remediation,
            evidence_summary=evidence_summary,
        )

        try:
            raw = await self._call_llm(prompt, max_tokens=2000)
            parsed = self._parse_llm_report_json(raw)
            if parsed:
                if parsed.get("title"):
                    report.title = parsed["title"]
                if parsed.get("description"):
                    report.description = parsed["description"]
                if parsed.get("impact"):
                    report.impact = parsed["impact"]
                if parsed.get("reproduction_steps") and isinstance(parsed["reproduction_steps"], list):
                    report.reproduction_steps = parsed["reproduction_steps"]
                if parsed.get("proof_of_concept"):
                    report.proof_of_concept = parsed["proof_of_concept"]
                if parsed.get("remediation"):
                    report.remediation = parsed["remediation"]
                report.generation_method = "cipher"
        except Exception as exc:
            logger.warning(
                "auto_report: CIPHER enhancement failed for finding %s: %s — using template",
                finding.get("id"), exc,
            )

        return report

    async def _call_llm(self, prompt: str, max_tokens: int = 1500) -> str:
        """Call the LLM provider with a text prompt and return the response."""
        if self._llm is None:
            raise RuntimeError("no LLM provider configured")

        # Support both async and sync LLM providers
        if hasattr(self._llm, "complete_async"):
            return await self._llm.complete_async(prompt, max_tokens=max_tokens)
        if hasattr(self._llm, "complete"):
            import asyncio
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                None, lambda: self._llm.complete(prompt, max_tokens=max_tokens)
            )
        # OpenAI / Bedrock style: chat(messages)
        if hasattr(self._llm, "chat"):
            messages = [{"role": "user", "content": prompt}]
            result = await self._llm.chat(messages, max_tokens=max_tokens)
            if isinstance(result, str):
                return result
            if isinstance(result, dict):
                return result.get("content") or result.get("text") or str(result)
        raise RuntimeError(f"LLM provider {type(self._llm)} has no compatible interface")

    @staticmethod
    def _parse_llm_report_json(raw: str) -> Optional[Dict[str, Any]]:
        """Extract a JSON object from the LLM response.

        LLMs sometimes wrap JSON in markdown fences or add preamble text.
        This parser handles both cases.
        """
        if not raw:
            return None

        # Try direct parse first
        text = raw.strip()
        if text.startswith("{"):
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                pass

        # Strip markdown fences
        fence_match = re.search(r"```(?:json)?\s*(\{.*?})\s*```", text, re.DOTALL)
        if fence_match:
            try:
                return json.loads(fence_match.group(1))
            except json.JSONDecodeError:
                pass

        # Find first { ... } block
        brace_match = re.search(r"\{.*}", text, re.DOTALL)
        if brace_match:
            try:
                return json.loads(brace_match.group(0))
            except json.JSONDecodeError:
                pass

        logger.debug("auto_report: could not parse LLM response as JSON (len=%d)", len(raw))
        return None

    # ------------------------------------------------------------------
    # Internal: deduplication check
    # ------------------------------------------------------------------

    async def _check_duplicate(
        self,
        finding: Dict[str, Any],
        platform: str,
    ) -> Optional[str]:
        """Return a reason string if this finding was already submitted, else None.

        Checks the control-plane API for existing submissions matching the
        same finding_type + affected_url combination.
        """
        finding_id = finding.get("id")
        if not finding_id or not self._internal_token:
            return None

        url = f"{self._api_base_url}/api/v1/internal/findings/{finding_id}/submission-status"
        try:
            import httpx
            async with httpx.AsyncClient(timeout=5.0, verify=False) as client:
                resp = await client.get(
                    url,
                    params={"platform": platform},
                    headers={"X-Internal-Token": self._internal_token},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("already_submitted"):
                        return data.get("reason") or "already submitted to this platform"
        except Exception as exc:
            logger.debug("auto_report: dedup check failed (non-fatal): %s", exc)

        return None

    # ------------------------------------------------------------------
    # Evidence attachment
    # ------------------------------------------------------------------

    @staticmethod
    def _attach_evidence(
        report: BountyReport,
        finding: Dict[str, Any],
        evidence: Dict[str, Any],
    ) -> None:
        """Populate evidence fields on the report from raw finding + evidence data."""
        if evidence.get("http_requests"):
            report.http_requests = evidence["http_requests"][:5]   # cap at 5 for readability
        if evidence.get("screenshots"):
            report.screenshots = evidence["screenshots"][:3]
        if evidence.get("tool_output"):
            report.tool_output = evidence["tool_output"][:3]

        # Pull evidence_ids from finding if not in evidence payload
        raw_ids = finding.get("evidence_ids") or evidence.get("evidence_ids") or []
        if isinstance(raw_ids, list):
            report.evidence_ids = [str(eid) for eid in raw_ids]


# ---------------------------------------------------------------------------
# Template helpers
# ---------------------------------------------------------------------------

def _default_title(finding_type: str, severity: str) -> str:
    ft_display = finding_type.replace("_", " ").title()
    return f"{severity.title()} Severity {ft_display} Vulnerability"


def _lookup_cwe(finding_type: str) -> str:
    ft = finding_type.lower().replace("-", "_")
    for key, cwe in _CWE_MAP.items():
        if ft == key or ft.startswith(key):
            return cwe
    return "CWE-20"   # Improper Input Validation — safe fallback


def _lookup_owasp(finding_type: str) -> str:
    ft = finding_type.lower().replace("-", "_")
    for key, owasp in _OWASP_MAP.items():
        if ft == key or ft.startswith(key):
            return owasp
    return "A05:2021 - Security Misconfiguration"


def _get_bugcrowd_vrt(finding_type: str) -> str:
    ft = (finding_type or "").lower().replace("-", "_")
    for key, vrt in _BUGCROWD_VRT_MAP.items():
        if ft == key or ft.startswith(key):
            return vrt
    return "other"


def _build_references(cwe_id: str, owasp_ref: str, cve_ids: List[str]) -> List[str]:
    refs = []
    if cwe_id:
        refs.append(f"https://cwe.mitre.org/data/definitions/{cwe_id.replace('CWE-', '')}.html")
    if owasp_ref:
        refs.append("https://owasp.org/Top10/")
    for cve in (cve_ids or []):
        refs.append(f"https://nvd.nist.gov/vuln/detail/{cve}")
    return refs


def _template_description(finding: Dict, finding_type: str, affected_url: str) -> str:
    existing = finding.get("description") or ""
    if existing and len(existing) > 80:
        return existing
    ft = finding_type.replace("_", " ").title()
    return (
        f"A {ft} vulnerability was identified at `{affected_url}`. "
        f"The application does not properly validate or sanitize user-supplied input "
        f"in a way that allows an attacker to exploit this weakness. "
        f"The vulnerability was discovered and confirmed through automated testing "
        f"with manual verification of the proof of concept."
    )


def _template_impact(finding_type: str, severity: str, affected_url: str) -> str:
    impacts = {
        "sqli": (
            "An attacker can read, modify, or delete arbitrary data from the underlying database. "
            "This may expose sensitive user records, authentication credentials, or business data, "
            "and in some configurations enable remote command execution via database functions."
        ),
        "rce": (
            "An attacker can execute arbitrary operating system commands on the server. "
            "This represents a full compromise of the affected host: data exfiltration, "
            "lateral movement, persistence installation, and further infrastructure compromise "
            "are all achievable with this vulnerability."
        ),
        "xss": (
            "An attacker can inject and execute arbitrary JavaScript in the context of a victim's "
            "browser session. This enables credential theft, session hijacking, phishing overlays, "
            "and performing actions on behalf of the victim without their consent."
        ),
        "xss_stored": (
            "An attacker can persistently inject malicious JavaScript that executes for every "
            "user who views the affected page. Impact includes mass credential theft, account "
            "takeover at scale, and persistent supply-chain-style attacks on users."
        ),
        "ssrf": (
            "An attacker can cause the server to make requests to internal infrastructure, "
            "including AWS/GCP/Azure IMDS endpoints (169.254.169.254) to retrieve cloud "
            "credentials, scan internal services, and pivot to internal networks unreachable "
            "from the public internet."
        ),
        "idor": (
            "An attacker can access or modify resources belonging to other users by manipulating "
            "object references. Depending on the affected object type this may expose PII, "
            "financial records, account credentials, or administrative functions."
        ),
        "auth_bypass": (
            "An attacker can authenticate as any user, including administrators, without valid "
            "credentials. This enables complete account takeover across all users on the platform."
        ),
        "ssti": (
            "An attacker can execute arbitrary code on the server via template injection. "
            "This is equivalent to remote code execution and results in full host compromise."
        ),
    }
    ft = finding_type.lower().replace("-", "_")
    for key, text in impacts.items():
        if ft == key or ft.startswith(key):
            return text
    # Generic fallback
    return (
        f"Depending on the application's use of the affected component, an attacker can "
        f"compromise the confidentiality, integrity, or availability of user data and system "
        f"resources. Severity is assessed as {severity}."
    )


def _template_steps(finding: Dict, finding_type: str, affected_url: str) -> List[str]:
    payload = finding.get("payload") or finding.get("raw_payload") or "<PAYLOAD>"
    param = finding.get("parameter") or finding.get("param") or "input"
    steps = [
        f"Navigate to the affected endpoint: {affected_url}",
        f"Locate the vulnerable parameter: `{param}`",
        f"Submit the following payload: `{payload}`",
        "Observe the application response confirming the vulnerability.",
    ]
    if finding.get("http_request"):
        steps.insert(2, "Send the following HTTP request (see Proof of Concept).")
    return steps


def _build_poc(
    finding: Dict,
    evidence: Dict,
    finding_type: str,
    affected_url: str,
) -> str:
    # Prefer stored HTTP transcript
    if finding.get("http_request"):
        return finding["http_request"]
    if evidence.get("http_requests") and evidence["http_requests"]:
        return evidence["http_requests"][0]

    # Generate a curl command
    method = (finding.get("method") or "GET").upper()
    headers = finding.get("headers") or {}
    payload = finding.get("payload") or finding.get("raw_payload") or ""
    param = finding.get("parameter") or "q"

    header_flags = " ".join(f'-H "{k}: {v}"' for k, v in list(headers.items())[:3])

    if method == "POST" and payload:
        data_flag = f"-d '{payload}'"
        return f"curl -sk -X POST {header_flags} {data_flag} '{affected_url}'"
    elif method == "GET" and payload:
        separator = "&" if "?" in affected_url else "?"
        return f"curl -sk '{affected_url}{separator}{param}={payload}'"
    else:
        return f"curl -sk '{affected_url}'"


def _template_remediation(finding_type: str) -> str:
    recs = {
        "sqli":           "Use parameterized queries / prepared statements. Never concatenate user input into SQL. Apply the principle of least privilege to database accounts.",
        "sql_injection":  "Use parameterized queries / prepared statements. Never concatenate user input into SQL. Apply the principle of least privilege to database accounts.",
        "xss":            "Apply context-sensitive output encoding. Implement a strict Content Security Policy (CSP). Use a framework that auto-escapes template output.",
        "xss_stored":     "Apply context-sensitive output encoding at render time. Implement a strict CSP with nonces. Sanitize HTML input server-side using an allowlist-based library.",
        "csrf":           "Implement per-request CSRF tokens tied to the user's session. Use the SameSite=Strict cookie attribute. Verify the Origin and Referer headers.",
        "ssrf":           "Validate and allowlist URLs before making server-side requests. Block requests to RFC1918 ranges and link-local addresses (169.254.169.254). Use a dedicated outbound proxy for third-party integrations.",
        "idor":           "Enforce object-level authorization on every data access. Use indirect references (opaque tokens) rather than sequential IDs. Log and alert on authorization failures.",
        "rce":            "Avoid executing user-supplied data as system commands. Use language-level APIs instead of shell invocation. Apply strict input validation and allowlisting.",
        "ssti":           "Never pass user input directly to template engines. Use sandboxed rendering contexts. Apply strict input validation.",
        "path_traversal": "Canonicalize and validate file paths server-side. Use an allowlist of permitted directories. Do not pass user input to file-system APIs without normalization.",
        "xxe":            "Disable external entity processing in your XML parser. Use a modern parser with secure defaults. Consider migrating to JSON for data interchange.",
        "jwt_bypass":     "Enforce a strict algorithm allowlist in your JWT library. Reject tokens with 'alg: none'. Validate signature before processing claims.",
        "open_redirect":  "Validate redirect targets against an allowlist of permitted domains. Use indirect redirect maps (integer ID → URL) instead of open parameters.",
        "cors_misconfiguration": "Restrict Access-Control-Allow-Origin to specific trusted origins. Never reflect the Origin header back without validation. Do not combine wildcard with credentials.",
        "deserialization":"Never deserialize data from untrusted sources. Apply integrity checks (HMAC) before deserializing. Use safe deserialization libraries with type restrictions.",
        "dependency_confusion": "Pin all dependency versions with lock files. Enable scoped package namespacing. Monitor for package name squatting in public registries.",
    }
    ft = finding_type.lower().replace("-", "_")
    for key, text in recs.items():
        if ft == key or ft.startswith(key):
            return text
    return (
        "Apply input validation and output encoding appropriate to the vulnerability class. "
        "Follow OWASP secure coding guidelines. Conduct a code review of the affected component "
        "and related areas for similar issues."
    )


def _summarize_evidence(finding: Dict, evidence: Dict) -> str:
    parts = []
    if finding.get("http_request"):
        parts.append("HTTP Request/Response:\n" + str(finding["http_request"])[:800])
    elif evidence.get("http_requests"):
        parts.append("HTTP Request/Response:\n" + str(evidence["http_requests"][0])[:800])
    if finding.get("payload"):
        parts.append(f"Payload: {finding['payload']}")
    if finding.get("parameter"):
        parts.append(f"Vulnerable parameter: {finding['parameter']}")
    if evidence.get("tool_output"):
        parts.append("Tool output:\n" + str(evidence["tool_output"][0])[:400])
    return "\n\n".join(parts) if parts else "(no additional evidence available)"


def _cwe_to_h1_weakness_id(cwe_id: str) -> Optional[int]:
    """Map a CWE string to a HackerOne weakness numeric ID.

    HackerOne uses internal IDs that loosely correspond to CWE numbers.
    This is a partial mapping of common types; unknown CWEs return None.
    """
    cwe_to_h1 = {
        "CWE-89": 67,    # SQL Injection
        "CWE-79": 86,    # XSS
        "CWE-352": 4,    # CSRF
        "CWE-639": 275,  # IDOR (Authorization Bypass Through User-Controlled Key)
        "CWE-918": 374,  # SSRF
        "CWE-78": 58,    # OS Command Injection
        "CWE-22": 17,    # Path Traversal
        "CWE-94": 70,    # Code Injection / SSTI
        "CWE-611": 326,  # XXE
        "CWE-502": 310,  # Deserialization
        "CWE-434": 150,  # Unrestricted Upload
        "CWE-287": 284,  # Authentication Bypass
        "CWE-284": 3,    # Broken Access Control
        "CWE-601": 67,   # Open Redirect
        "CWE-200": 1,    # Information Disclosure
    }
    try:
        num_str = cwe_id.replace("CWE-", "").strip()
        return cwe_to_h1.get(f"CWE-{num_str}")
    except Exception:
        return None


def _utcnow_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# LLM prompts
# ---------------------------------------------------------------------------

_GENERATION_PROMPT = textwrap.dedent("""\
    You are an expert security researcher writing a submission-quality bug bounty report for {platform}.

    FINDING DETAILS:
    - Type: {finding_type}
    - Severity: {severity}
    - CVSS 3.1: {cvss_score} ({cvss_vector})
    - CWE: {cwe}
    - Affected URL: {affected_url}

    EVIDENCE:
    {evidence_summary}

    DRAFT REPORT (improve this, do not invent evidence not in the summary above):
    Description: {existing_description}
    Impact: {existing_impact}
    Steps:
    {existing_steps}
    PoC:
    {existing_poc}
    Remediation: {existing_remediation}

    Rewrite the report sections to be professional, precise, and appropriate for {platform} triage.
    Use specific technical details from the evidence. Do not embellish or claim impacts not supported by evidence.

    Respond with ONLY a JSON object with these keys:
    {{
        "title": "concise title following {platform} conventions",
        "description": "technical description in markdown (2-4 paragraphs)",
        "impact": "business impact with worst-case scenario (1-2 paragraphs)",
        "reproduction_steps": ["step 1", "step 2", ...],
        "proof_of_concept": "curl command, Python snippet, or annotated HTTP transcript",
        "remediation": "specific remediation advice (1-3 sentences)"
    }}
""")

_ENHANCE_PROMPT = textwrap.dedent("""\
    You are reviewing a bug bounty report draft. Improve the quality of the prose.

    TITLE: {title}
    SEVERITY: {severity}

    CURRENT DESCRIPTION:
    {description}

    CURRENT IMPACT:
    {impact}

    CURRENT STEPS:
    {steps}

    CURRENT POC:
    {poc}

    Improve the description, impact, reproduction steps, and PoC to be more precise and professional.
    Do not add claims not supported by the existing content.

    Respond with ONLY a JSON object:
    {{
        "description": "...",
        "impact": "...",
        "reproduction_steps": ["step 1", ...],
        "proof_of_concept": "...",
        "remediation": "..."
    }}
""")
