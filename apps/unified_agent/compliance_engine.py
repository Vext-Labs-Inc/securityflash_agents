"""
Compliance-as-Code Generator — Machine-verifiable security evidence.

Automatically maps VEXT findings and kill chains to compliance frameworks:
PCI-DSS 4.0, SOC 2, HIPAA, NIS2, ISO 27001, NIST 800-53.

Generates:
1. Compliance violation reports (which requirements are failing)
2. Evidence packages (findings + proof mapped to specific controls)
3. Remediation roadmaps (prioritized by compliance impact)
4. Audit-ready documentation (machine-verifiable, not just PDF)
5. Continuous compliance monitoring (re-assess after each run)

This turns pentesting from "here are some bugs" into "here's your compliance
posture with machine-verifiable evidence that auditors can validate."
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Compliance framework definitions
# ---------------------------------------------------------------------------

@dataclass
class ComplianceControl:
    """A single control from a compliance framework."""
    control_id: str = ""
    framework: str = ""
    requirement: str = ""
    description: str = ""
    category: str = ""                      # e.g., "access_control", "encryption"
    related_cwes: List[str] = field(default_factory=list)
    related_vuln_types: List[str] = field(default_factory=list)
    severity_if_failed: str = "HIGH"


# PCI-DSS 4.0 relevant controls
PCI_DSS_CONTROLS: List[ComplianceControl] = [
    ComplianceControl(
        control_id="PCI-6.2.4",
        framework="PCI-DSS-4.0",
        requirement="Software engineering techniques prevent common software attacks",
        description="Injection flaws (SQL, OS command, LDAP, XPath), buffer overflows, XSS, CSRF",
        category="secure_development",
        related_cwes=["CWE-89", "CWE-78", "CWE-79", "CWE-352"],
        related_vuln_types=["sqli", "command_injection", "xss_reflected", "xss_stored", "csrf"],
        severity_if_failed="CRITICAL",
    ),
    ComplianceControl(
        control_id="PCI-6.4.1",
        framework="PCI-DSS-4.0",
        requirement="Public-facing web applications protected against attacks",
        description="WAF or automated vulnerability scanning with remediation",
        category="web_security",
        related_cwes=["CWE-89", "CWE-79", "CWE-918"],
        related_vuln_types=["sqli", "xss_reflected", "xss_stored", "ssrf"],
        severity_if_failed="HIGH",
    ),
    ComplianceControl(
        control_id="PCI-6.4.2",
        framework="PCI-DSS-4.0",
        requirement="Automated technical solution for public-facing web apps that detects and prevents web-based attacks",
        category="web_security",
        related_vuln_types=["sqli", "xss_reflected", "xss_stored", "command_injection", "ssrf"],
        severity_if_failed="HIGH",
    ),
    ComplianceControl(
        control_id="PCI-7.2.1",
        framework="PCI-DSS-4.0",
        requirement="Access control system restricts access based on need to know",
        category="access_control",
        related_cwes=["CWE-639", "CWE-269", "CWE-287"],
        related_vuln_types=["idor", "privilege_escalation", "auth_bypass"],
        severity_if_failed="CRITICAL",
    ),
    ComplianceControl(
        control_id="PCI-8.3.1",
        framework="PCI-DSS-4.0",
        requirement="Strong authentication for all user access",
        category="authentication",
        related_cwes=["CWE-287", "CWE-798", "CWE-345"],
        related_vuln_types=["auth_bypass", "credential_exposure", "jwt_bypass"],
        severity_if_failed="CRITICAL",
    ),
    ComplianceControl(
        control_id="PCI-11.3.1",
        framework="PCI-DSS-4.0",
        requirement="Internal vulnerability scans performed quarterly",
        category="vulnerability_management",
        related_vuln_types=["sqli", "xss_reflected", "xss_stored", "ssrf", "command_injection",
                            "path_traversal", "information_disclosure", "credential_exposure"],
        severity_if_failed="MEDIUM",
    ),
    ComplianceControl(
        control_id="PCI-11.4.1",
        framework="PCI-DSS-4.0",
        requirement="External penetration testing at least annually",
        category="penetration_testing",
        related_vuln_types=["sqli", "xss_reflected", "xss_stored", "rce", "auth_bypass",
                            "idor", "privilege_escalation", "ssrf", "command_injection"],
        severity_if_failed="MEDIUM",
    ),
]

# SOC 2 Type II relevant controls
SOC2_CONTROLS: List[ComplianceControl] = [
    ComplianceControl(
        control_id="CC6.1",
        framework="SOC2",
        requirement="Logical and physical access controls",
        category="access_control",
        related_cwes=["CWE-639", "CWE-287", "CWE-269"],
        related_vuln_types=["auth_bypass", "idor", "privilege_escalation"],
        severity_if_failed="HIGH",
    ),
    ComplianceControl(
        control_id="CC6.6",
        framework="SOC2",
        requirement="System boundaries protected by security measures",
        category="network_security",
        related_cwes=["CWE-918", "CWE-611"],
        related_vuln_types=["ssrf", "xxe", "open_redirect"],
        severity_if_failed="HIGH",
    ),
    ComplianceControl(
        control_id="CC7.1",
        framework="SOC2",
        requirement="Detection and monitoring of security events",
        category="monitoring",
        related_vuln_types=["information_disclosure"],
        severity_if_failed="MEDIUM",
    ),
    ComplianceControl(
        control_id="CC8.1",
        framework="SOC2",
        requirement="Changes to infrastructure and software are authorized, tested, and approved",
        category="change_management",
        related_cwes=["CWE-434", "CWE-502"],
        related_vuln_types=["file_upload", "deserialization"],
        severity_if_failed="HIGH",
    ),
]

# HIPAA relevant controls
HIPAA_CONTROLS: List[ComplianceControl] = [
    ComplianceControl(
        control_id="164.312(a)(1)",
        framework="HIPAA",
        requirement="Access control — technical safeguards",
        category="access_control",
        related_cwes=["CWE-287", "CWE-639", "CWE-269"],
        related_vuln_types=["auth_bypass", "idor", "privilege_escalation"],
        severity_if_failed="CRITICAL",
    ),
    ComplianceControl(
        control_id="164.312(c)(1)",
        framework="HIPAA",
        requirement="Integrity — protect ePHI from improper alteration",
        category="data_integrity",
        related_cwes=["CWE-89", "CWE-352"],
        related_vuln_types=["sqli", "csrf"],
        severity_if_failed="CRITICAL",
    ),
    ComplianceControl(
        control_id="164.312(d)",
        framework="HIPAA",
        requirement="Authentication — verify person seeking access to ePHI",
        category="authentication",
        related_cwes=["CWE-287", "CWE-798"],
        related_vuln_types=["auth_bypass", "credential_exposure"],
        severity_if_failed="CRITICAL",
    ),
    ComplianceControl(
        control_id="164.312(e)(1)",
        framework="HIPAA",
        requirement="Transmission security — protect ePHI during transmission",
        category="encryption",
        related_vuln_types=["information_disclosure"],
        severity_if_failed="HIGH",
    ),
]

# ISO 27001:2022 relevant controls
ISO27001_CONTROLS: List[ComplianceControl] = [
    ComplianceControl(
        control_id="A.8.3",
        framework="ISO-27001",
        requirement="Restriction of information access",
        category="access_control",
        related_cwes=["CWE-639", "CWE-287", "CWE-269", "CWE-284"],
        related_vuln_types=["auth_bypass", "idor", "privilege_escalation", "broken_access_control"],
        severity_if_failed="HIGH",
    ),
    ComplianceControl(
        control_id="A.8.5",
        framework="ISO-27001",
        requirement="Secure authentication",
        category="authentication",
        related_cwes=["CWE-287", "CWE-798", "CWE-345"],
        related_vuln_types=["auth_bypass", "credential_exposure", "jwt_bypass", "hardcoded_credentials"],
        severity_if_failed="CRITICAL",
    ),
    ComplianceControl(
        control_id="A.8.9",
        framework="ISO-27001",
        requirement="Configuration management",
        category="configuration",
        related_cwes=["CWE-16"],
        related_vuln_types=["security_misconfiguration", "cors_misconfiguration", "directory_listing"],
        severity_if_failed="MEDIUM",
    ),
    ComplianceControl(
        control_id="A.8.12",
        framework="ISO-27001",
        requirement="Data leakage prevention",
        category="data_protection",
        related_cwes=["CWE-200", "CWE-311", "CWE-548"],
        related_vuln_types=["information_disclosure", "sensitive_data_exposure", "directory_listing"],
        severity_if_failed="HIGH",
    ),
    ComplianceControl(
        control_id="A.8.25",
        framework="ISO-27001",
        requirement="Secure development life cycle",
        category="secure_development",
        related_cwes=["CWE-89", "CWE-79", "CWE-78"],
        related_vuln_types=["sqli", "xss_reflected", "xss_stored", "command_injection", "ssti"],
        severity_if_failed="HIGH",
    ),
    ComplianceControl(
        control_id="A.8.26",
        framework="ISO-27001",
        requirement="Application security requirements",
        category="web_security",
        related_cwes=["CWE-918", "CWE-611", "CWE-352"],
        related_vuln_types=["ssrf", "xxe", "csrf", "open_redirect"],
        severity_if_failed="HIGH",
    ),
    ComplianceControl(
        control_id="A.8.28",
        framework="ISO-27001",
        requirement="Secure coding",
        category="secure_development",
        related_cwes=["CWE-94", "CWE-502", "CWE-434"],
        related_vuln_types=["rce", "deserialization", "file_upload", "code_injection"],
        severity_if_failed="CRITICAL",
    ),
    ComplianceControl(
        control_id="A.8.24",
        framework="ISO-27001",
        requirement="Use of cryptography",
        category="encryption",
        related_cwes=["CWE-327", "CWE-328", "CWE-311"],
        related_vuln_types=["weak_crypto", "weak_hashing", "missing_encryption"],
        severity_if_failed="HIGH",
    ),
]

# NIST 800-53 Rev 5 relevant controls
NIST_800_53_CONTROLS: List[ComplianceControl] = [
    ComplianceControl(
        control_id="AC-3",
        framework="NIST-800-53",
        requirement="Access enforcement",
        category="access_control",
        related_cwes=["CWE-639", "CWE-284", "CWE-862"],
        related_vuln_types=["idor", "broken_access_control", "missing_authorization", "privilege_escalation"],
        severity_if_failed="HIGH",
    ),
    ComplianceControl(
        control_id="AC-7",
        framework="NIST-800-53",
        requirement="Unsuccessful logon attempts",
        category="authentication",
        related_cwes=["CWE-287", "CWE-307"],
        related_vuln_types=["auth_bypass", "credential_exposure"],
        severity_if_failed="MEDIUM",
    ),
    ComplianceControl(
        control_id="IA-2",
        framework="NIST-800-53",
        requirement="Identification and authentication (organizational users)",
        category="authentication",
        related_cwes=["CWE-287", "CWE-798", "CWE-306"],
        related_vuln_types=["auth_bypass", "hardcoded_credentials", "missing_authentication", "jwt_bypass"],
        severity_if_failed="CRITICAL",
    ),
    ComplianceControl(
        control_id="SC-8",
        framework="NIST-800-53",
        requirement="Transmission confidentiality and integrity",
        category="encryption",
        related_cwes=["CWE-311", "CWE-327"],
        related_vuln_types=["missing_encryption", "weak_crypto", "sensitive_data_exposure"],
        severity_if_failed="HIGH",
    ),
    ComplianceControl(
        control_id="SC-28",
        framework="NIST-800-53",
        requirement="Protection of information at rest",
        category="encryption",
        related_cwes=["CWE-311", "CWE-312"],
        related_vuln_types=["sensitive_data_exposure", "missing_encryption"],
        severity_if_failed="HIGH",
    ),
    ComplianceControl(
        control_id="SI-3",
        framework="NIST-800-53",
        requirement="Malicious code protection",
        category="web_security",
        related_cwes=["CWE-94", "CWE-434", "CWE-502"],
        related_vuln_types=["rce", "file_upload", "deserialization", "code_injection"],
        severity_if_failed="CRITICAL",
    ),
    ComplianceControl(
        control_id="SI-10",
        framework="NIST-800-53",
        requirement="Information input validation",
        category="secure_development",
        related_cwes=["CWE-89", "CWE-79", "CWE-78", "CWE-918"],
        related_vuln_types=["sqli", "xss_reflected", "xss_stored", "command_injection", "ssrf", "ssti", "xxe"],
        severity_if_failed="CRITICAL",
    ),
    ComplianceControl(
        control_id="SA-11",
        framework="NIST-800-53",
        requirement="Developer testing and evaluation",
        category="penetration_testing",
        related_vuln_types=["sqli", "xss_reflected", "rce", "auth_bypass", "idor"],
        severity_if_failed="MEDIUM",
    ),
    ComplianceControl(
        control_id="CM-6",
        framework="NIST-800-53",
        requirement="Configuration settings",
        category="configuration",
        related_cwes=["CWE-16", "CWE-942"],
        related_vuln_types=["security_misconfiguration", "cors_misconfiguration", "clickjacking"],
        severity_if_failed="MEDIUM",
    ),
    ComplianceControl(
        control_id="AU-6",
        framework="NIST-800-53",
        requirement="Audit record review, analysis, and reporting",
        category="monitoring",
        related_vuln_types=["information_disclosure"],
        severity_if_failed="MEDIUM",
    ),
]

ALL_CONTROLS: Dict[str, List[ComplianceControl]] = {
    "PCI-DSS-4.0": PCI_DSS_CONTROLS,
    "SOC2": SOC2_CONTROLS,
    "HIPAA": HIPAA_CONTROLS,
    "ISO-27001": ISO27001_CONTROLS,
    "NIST-800-53": NIST_800_53_CONTROLS,
}


# ---------------------------------------------------------------------------
# Compliance assessment data structures
# ---------------------------------------------------------------------------

@dataclass
class ControlAssessment:
    """Assessment of a single compliance control."""
    control: ComplianceControl = field(default_factory=ComplianceControl)
    status: str = "PASS"                    # PASS, FAIL, PARTIAL, NOT_TESTED
    findings: List[Dict[str, Any]] = field(default_factory=list)  # Related findings
    evidence: List[str] = field(default_factory=list)               # Evidence descriptions
    risk_level: str = ""                    # CRITICAL, HIGH, MEDIUM, LOW
    remediation: str = ""                   # Recommended fix
    remediation_deadline: str = ""          # Based on severity


@dataclass
class ComplianceReport:
    """Complete compliance assessment report."""
    report_id: str = ""
    frameworks: List[str] = field(default_factory=list)
    target: str = ""
    run_id: str = ""
    generated_at: float = 0.0
    assessments: List[ControlAssessment] = field(default_factory=list)
    total_controls: int = 0
    passing_controls: int = 0
    failing_controls: int = 0
    compliance_score: float = 0.0           # 0-100%
    executive_summary_md: str = ""
    framework_summaries: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self):
        if not self.report_id:
            self.report_id = f"comp-{uuid.uuid4().hex[:12]}"
        if not self.generated_at:
            self.generated_at = time.time()


# ---------------------------------------------------------------------------
# Compliance Engine
# ---------------------------------------------------------------------------

class ComplianceEngine:
    """
    Maps security findings to compliance framework violations.

    Takes findings from a VEXT run and produces audit-ready compliance reports
    with machine-verifiable evidence.
    """

    def __init__(self, llm_provider=None):
        self._llm = llm_provider

    def assess(
        self,
        findings: List[Dict[str, Any]],
        kill_chains: List[Dict[str, Any]] = None,
        frameworks: List[str] = None,
        target: str = "",
        run_id: str = "",
    ) -> ComplianceReport:
        """
        Assess compliance against selected frameworks.

        Args:
            findings: Validated findings from the run
            kill_chains: Discovered kill chains (for impact assessment)
            frameworks: Which frameworks to assess (default: all)
            target: Target being assessed
            run_id: Run that produced these findings
        """
        if frameworks is None:
            frameworks = list(ALL_CONTROLS.keys())

        report = ComplianceReport(
            frameworks=frameworks,
            target=target,
            run_id=run_id,
        )

        # Build finding index by vuln type and CWE
        finding_by_type: Dict[str, List[Dict[str, Any]]] = {}
        finding_by_cwe: Dict[str, List[Dict[str, Any]]] = {}

        for finding in findings:
            vuln_type = finding.get("finding_type", "unknown")
            finding_by_type.setdefault(vuln_type, []).append(finding)

            # Map vuln types to CWEs
            cwe = CWE_FROM_VULN.get(vuln_type, "")
            if cwe:
                finding_by_cwe.setdefault(cwe, []).append(finding)

        # Assess each control
        for framework in frameworks:
            controls = ALL_CONTROLS.get(framework, [])
            for control in controls:
                assessment = self._assess_control(
                    control, finding_by_type, finding_by_cwe, kill_chains or [],
                )
                report.assessments.append(assessment)

        # Calculate totals
        report.total_controls = len(report.assessments)
        report.passing_controls = sum(1 for a in report.assessments if a.status == "PASS")
        report.failing_controls = sum(1 for a in report.assessments if a.status == "FAIL")

        if report.total_controls > 0:
            report.compliance_score = (report.passing_controls / report.total_controls) * 100

        # Framework-level summaries
        for framework in frameworks:
            fw_assessments = [a for a in report.assessments if a.control.framework == framework]
            report.framework_summaries[framework] = {
                "total": len(fw_assessments),
                "passing": sum(1 for a in fw_assessments if a.status == "PASS"),
                "failing": sum(1 for a in fw_assessments if a.status == "FAIL"),
                "score": (sum(1 for a in fw_assessments if a.status == "PASS") / max(len(fw_assessments), 1)) * 100,
                "critical_failures": [
                    {
                        "control": a.control.control_id,
                        "requirement": a.control.requirement,
                        "findings_count": len(a.findings),
                    }
                    for a in fw_assessments
                    if a.status == "FAIL" and a.risk_level in ("CRITICAL", "HIGH")
                ],
            }

        # Generate executive summary
        report.executive_summary_md = self._generate_executive_summary(report)

        logger.info(
            "ComplianceEngine: assessed %d controls across %s — score: %.1f%% (%d/%d passing)",
            report.total_controls, frameworks, report.compliance_score,
            report.passing_controls, report.total_controls,
        )
        return report

    def generate_evidence_package(self, report: ComplianceReport) -> Dict[str, Any]:
        """
        Generate a machine-verifiable evidence package.

        Returns structured data that auditors can validate programmatically.
        """
        package = {
            "report_id": report.report_id,
            "generated_at": report.generated_at,
            "target": report.target,
            "run_id": report.run_id,
            "frameworks": report.frameworks,
            "compliance_score": report.compliance_score,
            "controls": [],
        }

        for assessment in report.assessments:
            control_evidence = {
                "control_id": assessment.control.control_id,
                "framework": assessment.control.framework,
                "requirement": assessment.control.requirement,
                "status": assessment.status,
                "risk_level": assessment.risk_level,
                "findings": [
                    {
                        "id": f.get("id", ""),
                        "title": f.get("title", ""),
                        "severity": f.get("severity", ""),
                        "finding_type": f.get("finding_type", ""),
                        "affected_target": f.get("affected_target", ""),
                        "validation_status": f.get("validation_status", ""),
                    }
                    for f in assessment.findings
                ],
                "evidence_descriptions": assessment.evidence,
                "remediation": assessment.remediation,
            }
            package["controls"].append(control_evidence)

        return package

    def format_report_md(self, report: ComplianceReport) -> str:
        """Format the compliance report as markdown."""
        lines = [
            f"# Compliance Assessment Report",
            f"",
            f"**Target**: {report.target}",
            f"**Run ID**: {report.run_id}",
            f"**Frameworks**: {', '.join(report.frameworks)}",
            f"**Overall Score**: {report.compliance_score:.1f}%",
            f"**Generated**: {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime(report.generated_at))}",
            f"",
            f"---",
            f"",
            report.executive_summary_md,
            f"",
        ]

        # Per-framework results
        for framework, summary in report.framework_summaries.items():
            lines.append(f"## {framework}")
            lines.append(f"Score: **{summary['score']:.1f}%** ({summary['passing']}/{summary['total']} controls passing)")
            lines.append("")

            if summary.get("critical_failures"):
                lines.append("### Critical Failures")
                for failure in summary["critical_failures"]:
                    lines.append(f"- **{failure['control']}**: {failure['requirement']} ({failure['findings_count']} findings)")
                lines.append("")

        # Detailed assessments
        lines.append("## Detailed Control Assessments")
        lines.append("")

        for assessment in report.assessments:
            status_icon = "PASS" if assessment.status == "PASS" else "FAIL" if assessment.status == "FAIL" else "PARTIAL"
            lines.append(f"### [{status_icon}] {assessment.control.control_id}: {assessment.control.requirement}")
            lines.append(f"*Framework: {assessment.control.framework} | Risk: {assessment.risk_level}*")
            lines.append("")

            if assessment.findings:
                lines.append(f"**{len(assessment.findings)} related finding(s):**")
                for f in assessment.findings[:5]:
                    lines.append(f"- {f.get('title', 'Unknown')} [{f.get('severity', '')}] on {f.get('affected_target', '')}")
                lines.append("")

            if assessment.remediation:
                lines.append(f"**Remediation**: {assessment.remediation}")
                lines.append("")

        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # Internal
    # -----------------------------------------------------------------------

    def _assess_control(
        self,
        control: ComplianceControl,
        by_type: Dict[str, List],
        by_cwe: Dict[str, List],
        kill_chains: List[Dict[str, Any]],
    ) -> ControlAssessment:
        """Assess a single compliance control."""
        assessment = ControlAssessment(control=control)

        # Find related findings
        related_findings = []
        for vuln_type in control.related_vuln_types:
            related_findings.extend(by_type.get(vuln_type, []))
        for cwe in control.related_cwes:
            related_findings.extend(by_cwe.get(cwe, []))

        # Deduplicate
        seen_ids = set()
        unique_findings = []
        for f in related_findings:
            fid = f.get("id", id(f))
            if fid not in seen_ids:
                seen_ids.add(fid)
                unique_findings.append(f)

        assessment.findings = unique_findings

        # Determine status
        if not control.related_vuln_types and not control.related_cwes:
            # Meta-control (e.g., "perform pentesting") — always PASS if we're running
            assessment.status = "PASS"
            assessment.evidence = ["Automated penetration testing performed by VEXT platform"]
            assessment.risk_level = "LOW"
        elif unique_findings:
            # Have related findings → FAIL
            validated = [f for f in unique_findings if f.get("validation_status") == "VALIDATED"]
            if validated:
                assessment.status = "FAIL"
                assessment.risk_level = control.severity_if_failed
                assessment.evidence = [
                    f"Validated finding: {f.get('title', '')} on {f.get('affected_target', '')}"
                    for f in validated[:5]
                ]
            else:
                assessment.status = "PARTIAL"
                assessment.risk_level = "MEDIUM"
                assessment.evidence = [
                    f"Unvalidated finding: {f.get('title', '')} — requires manual review"
                    for f in unique_findings[:3]
                ]
        else:
            # No related findings → PASS
            assessment.status = "PASS"
            assessment.risk_level = "LOW"
            assessment.evidence = [
                f"No {', '.join(control.related_vuln_types[:3])} vulnerabilities found during testing"
            ]

        # Generate remediation
        if assessment.status == "FAIL":
            assessment.remediation = self._generate_remediation(control, unique_findings)
            if control.severity_if_failed == "CRITICAL":
                assessment.remediation_deadline = "Immediate — within 24 hours"
            elif control.severity_if_failed == "HIGH":
                assessment.remediation_deadline = "Within 7 days"
            else:
                assessment.remediation_deadline = "Within 30 days"

        return assessment

    def _generate_remediation(
        self,
        control: ComplianceControl,
        findings: List[Dict[str, Any]],
    ) -> str:
        """Generate remediation recommendation."""
        remediations = {
            "secure_development": "Review and fix application code. Implement parameterized queries, output encoding, and input validation.",
            "web_security": "Deploy or update WAF rules. Implement automated vulnerability scanning in CI/CD pipeline.",
            "access_control": "Implement proper authorization checks at the API layer. Use role-based access control (RBAC).",
            "authentication": "Enforce multi-factor authentication. Rotate compromised credentials. Review session management.",
            "network_security": "Implement network segmentation. Restrict SSRF vectors with allowlists. Disable unnecessary XML parsers.",
            "monitoring": "Enable comprehensive logging and real-time alerting for security events.",
            "change_management": "Implement file upload validation (type, size, content). Disable dangerous deserialization.",
            "data_integrity": "Use parameterized queries exclusively. Implement CSRF tokens on all state-changing operations.",
            "encryption": "Enable TLS 1.2+ on all endpoints. Implement HSTS. Encrypt sensitive data at rest.",
        }
        base = remediations.get(control.category, "Review and remediate identified vulnerabilities.")

        if findings:
            count = len(findings)
            targets = list(set(f.get("affected_target", "") for f in findings[:5]))
            base += f" {count} finding(s) on: {', '.join(targets[:3])}"

        return base

    def _generate_executive_summary(self, report: ComplianceReport) -> str:
        """Generate executive summary."""
        failing_critical = sum(
            1 for a in report.assessments
            if a.status == "FAIL" and a.risk_level == "CRITICAL"
        )
        failing_high = sum(
            1 for a in report.assessments
            if a.status == "FAIL" and a.risk_level == "HIGH"
        )

        summary = f"## Executive Summary\n\n"
        summary += (
            f"Automated security assessment evaluated **{report.total_controls}** compliance controls "
            f"across {', '.join(report.frameworks)}. "
            f"Overall compliance score: **{report.compliance_score:.1f}%**.\n\n"
        )

        if failing_critical > 0:
            summary += (
                f"**{failing_critical} CRITICAL control failure(s)** require immediate remediation "
                f"(within 24 hours). "
            )
        if failing_high > 0:
            summary += (
                f"**{failing_high} HIGH-severity failure(s)** require remediation within 7 days. "
            )

        if report.compliance_score >= 90:
            summary += "\n\nThe target demonstrates strong compliance posture with minor gaps."
        elif report.compliance_score >= 70:
            summary += "\n\nThe target has moderate compliance gaps requiring structured remediation."
        else:
            summary += "\n\nThe target has significant compliance gaps requiring urgent attention."

        return summary


# ---------------------------------------------------------------------------
# CWE mapping helper
# ---------------------------------------------------------------------------

CWE_FROM_VULN: Dict[str, str] = {
    # Injection
    "sqli": "CWE-89",
    "nosql_injection": "CWE-943",
    "command_injection": "CWE-78",
    "os_command_injection": "CWE-78",
    "ldap_injection": "CWE-90",
    "xpath_injection": "CWE-643",
    "header_injection": "CWE-113",
    "crlf_injection": "CWE-93",
    "log_injection": "CWE-117",
    "expression_language_injection": "CWE-917",
    # XSS
    "xss_reflected": "CWE-79",
    "xss_stored": "CWE-79",
    "xss_dom": "CWE-79",
    # Code execution
    "rce": "CWE-94",
    "ssti": "CWE-1336",
    "deserialization": "CWE-502",
    "code_injection": "CWE-94",
    # Server-side request
    "ssrf": "CWE-918",
    "xxe": "CWE-611",
    # Access control
    "idor": "CWE-639",
    "auth_bypass": "CWE-287",
    "privilege_escalation": "CWE-269",
    "broken_access_control": "CWE-284",
    "missing_authorization": "CWE-862",
    "missing_authentication": "CWE-306",
    "jwt_bypass": "CWE-345",
    "oauth_misconfiguration": "CWE-346",
    # Credential / secrets
    "credential_exposure": "CWE-798",
    "hardcoded_credentials": "CWE-798",
    "sensitive_data_exposure": "CWE-311",
    "information_disclosure": "CWE-200",
    "directory_listing": "CWE-548",
    # File handling
    "file_upload": "CWE-434",
    "path_traversal": "CWE-22",
    "local_file_inclusion": "CWE-98",
    "remote_file_inclusion": "CWE-98",
    # CSRF / session
    "csrf": "CWE-352",
    "session_fixation": "CWE-384",
    "insecure_session": "CWE-613",
    # Redirect
    "open_redirect": "CWE-601",
    # Cryptography
    "weak_crypto": "CWE-327",
    "weak_hashing": "CWE-328",
    "insufficient_entropy": "CWE-330",
    "missing_encryption": "CWE-311",
    # Race conditions
    "race_condition": "CWE-362",
    "toctou": "CWE-367",
    # Business logic
    "business_logic": "CWE-840",
    "mass_assignment": "CWE-915",
    "prototype_pollution": "CWE-1321",
    # Misconfiguration
    "security_misconfiguration": "CWE-16",
    "cors_misconfiguration": "CWE-942",
    "http_request_smuggling": "CWE-444",
    "cache_poisoning": "CWE-349",
    "clickjacking": "CWE-1021",
    "subdomain_takeover": "CWE-923",
    # Buffer / memory
    "buffer_overflow": "CWE-120",
    "integer_overflow": "CWE-190",
    # Denial of service
    "dos": "CWE-400",
    "regex_dos": "CWE-1333",
}
