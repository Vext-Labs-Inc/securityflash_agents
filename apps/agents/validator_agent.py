"""
Validator Agent - Post-run validation of findings.

Purpose:
- Confirms all findings are valid (not false positives)
- Organizes screenshots and evidence
- Generates structured data for reports
- Assigns CVSS scores where missing
- Groups related findings

This agent runs after a pentest run completes to prepare findings for reporting.
"""
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from datetime import datetime

logger = logging.getLogger(__name__)


# CVSS v3.1 vector components for automated scoring
CVSS_VECTORS = {
    "sql_injection": {
        "base_score": 9.8,
        "vector": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H",
        "severity": "CRITICAL",
    },
    "xss_reflected": {
        "base_score": 6.1,
        "vector": "CVSS:3.1/AV:N/AC:L/PR:N/UI:R/S:C/C:L/I:L/A:N",
        "severity": "MEDIUM",
    },
    "xss_stored": {
        "base_score": 8.4,
        "vector": "CVSS:3.1/AV:N/AC:L/PR:L/UI:R/S:C/C:H/I:H/A:N",
        "severity": "HIGH",
    },
    "csrf": {
        "base_score": 6.5,
        "vector": "CVSS:3.1/AV:N/AC:L/PR:N/UI:R/S:U/C:N/I:H/A:N",
        "severity": "MEDIUM",
    },
    "idor": {
        "base_score": 7.5,
        "vector": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N",
        "severity": "HIGH",
    },
    "rce": {
        "base_score": 10.0,
        "vector": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H",
        "severity": "CRITICAL",
    },
    "ssrf": {
        "base_score": 7.5,
        "vector": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N",
        "severity": "HIGH",
    },
    "open_redirect": {
        "base_score": 4.7,
        "vector": "CVSS:3.1/AV:N/AC:L/PR:N/UI:R/S:C/C:N/I:L/A:N",
        "severity": "MEDIUM",
    },
    "info_disclosure": {
        "base_score": 5.3,
        "vector": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:N/A:N",
        "severity": "MEDIUM",
    },
    "missing_security_headers": {
        "base_score": 3.7,
        "vector": "CVSS:3.1/AV:N/AC:H/PR:N/UI:N/S:U/C:L/I:N/A:N",
        "severity": "LOW",
    },
    "default": {
        "base_score": 5.0,
        "vector": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:N/A:N",
        "severity": "MEDIUM",
    },
}


@dataclass
class ValidationResult:
    """Result of finding validation."""
    finding_id: str
    confirmed: bool
    confidence_score: float  # 0.0 - 1.0
    cvss_score: Optional[float] = None
    cvss_vector: Optional[str] = None
    severity: Optional[str] = None
    evidence_package: Optional[Dict[str, Any]] = None
    rejection_reason: Optional[str] = None
    notes: Optional[str] = None


@dataclass
class RunValidationResult:
    """Result of validating an entire run."""
    run_id: str
    total_findings: int
    confirmed_findings: int
    false_positives: int
    needs_review: int
    validation_results: List[ValidationResult]
    evidence_packages: Dict[str, Dict[str, Any]]
    generated_at: str


class ValidatorAgent:
    """Post-run agent to validate findings and prepare evidence."""

    def __init__(self, llm_provider=None, control_plane_client=None):
        """
        Initialize Validator Agent.

        Args:
            llm_provider: Optional LLM provider for advanced validation
            control_plane_client: Control plane API client
        """
        self.llm = llm_provider
        self.control_plane = control_plane_client

    async def validate_run(
        self,
        run_id: str,
        findings: List[Dict[str, Any]],
        evidence: Optional[List[Dict[str, Any]]] = None,
        screenshots: Optional[List[Dict[str, Any]]] = None,
    ) -> RunValidationResult:
        """
        Validate all findings from a completed run.

        Steps:
        1. Group findings by type/target
        2. Validate each finding (check evidence, reduce false positives)
        3. Assign CVSS scores where missing
        4. Organize screenshots by finding
        5. Generate evidence packages for reporting

        Args:
            run_id: The run ID
            findings: List of findings from the run
            evidence: Optional list of evidence items
            screenshots: Optional list of screenshots

        Returns:
            RunValidationResult with validation details
        """
        logger.info(f"Starting validation for run {run_id} with {len(findings)} findings")

        evidence = evidence or []
        screenshots = screenshots or []

        # Map evidence to findings
        evidence_map = self._map_evidence_to_findings(findings, evidence, screenshots)

        # Validate each finding
        validation_results = []
        confirmed = 0
        false_positives = 0
        needs_review = 0

        for finding in findings:
            finding_id = str(finding.get("id", ""))
            finding_evidence = evidence_map.get(finding_id, {})

            result = await self._validate_finding(finding, finding_evidence)
            validation_results.append(result)

            if result.confirmed:
                confirmed += 1
            elif result.rejection_reason:
                false_positives += 1
            else:
                needs_review += 1

        # Generate evidence packages for confirmed findings
        evidence_packages = {}
        for result in validation_results:
            if result.confirmed and result.evidence_package:
                evidence_packages[result.finding_id] = result.evidence_package

        return RunValidationResult(
            run_id=run_id,
            total_findings=len(findings),
            confirmed_findings=confirmed,
            false_positives=false_positives,
            needs_review=needs_review,
            validation_results=validation_results,
            evidence_packages=evidence_packages,
            generated_at=datetime.utcnow().isoformat(),
        )

    async def _validate_finding(
        self,
        finding: Dict[str, Any],
        evidence: Dict[str, Any],
    ) -> ValidationResult:
        """
        Validate a single finding.

        Args:
            finding: Finding data
            evidence: Associated evidence (screenshots, logs, etc.)

        Returns:
            ValidationResult
        """
        finding_id = str(finding.get("id", ""))
        title = finding.get("title", "")
        description = finding.get("description", "")
        severity = finding.get("severity", "")
        category = finding.get("category", "")
        existing_cvss = finding.get("cvss_score")

        logger.debug(f"Validating finding {finding_id}: {title}")

        # Check if finding has sufficient evidence
        has_evidence = bool(evidence.get("screenshots") or evidence.get("logs") or evidence.get("artifacts"))

        # Determine confidence based on evidence quality
        confidence_score = self._calculate_confidence(finding, evidence)

        # Check for common false positive patterns
        is_false_positive, rejection_reason = self._check_false_positive(finding, evidence)

        if is_false_positive:
            return ValidationResult(
                finding_id=finding_id,
                confirmed=False,
                confidence_score=confidence_score,
                rejection_reason=rejection_reason,
            )

        # Assign CVSS if missing
        cvss_score = existing_cvss
        cvss_vector = finding.get("cvss_vector")
        assigned_severity = severity

        if not cvss_score:
            cvss_data = self._assign_cvss(finding)
            cvss_score = cvss_data["base_score"]
            cvss_vector = cvss_data["vector"]
            assigned_severity = cvss_data["severity"]

        # Build evidence package
        evidence_package = self._build_evidence_package(finding, evidence)

        return ValidationResult(
            finding_id=finding_id,
            confirmed=confidence_score >= 0.7,  # 70% confidence threshold
            confidence_score=confidence_score,
            cvss_score=cvss_score,
            cvss_vector=cvss_vector,
            severity=assigned_severity,
            evidence_package=evidence_package,
            notes=f"Validated with {len(evidence.get('screenshots', []))} screenshots",
        )

    def _map_evidence_to_findings(
        self,
        findings: List[Dict[str, Any]],
        evidence: List[Dict[str, Any]],
        screenshots: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        """Map evidence items and screenshots to their associated findings."""
        evidence_map = {}

        for finding in findings:
            finding_id = str(finding.get("id", ""))
            evidence_map[finding_id] = {
                "screenshots": [],
                "logs": [],
                "artifacts": [],
            }

        # Map evidence by finding_id
        for item in evidence:
            finding_id = str(item.get("finding_id", ""))
            if finding_id in evidence_map:
                evidence_map[finding_id]["artifacts"].append(item)

        # Map screenshots
        for screenshot in screenshots:
            finding_id = str(screenshot.get("finding_id", ""))
            if finding_id in evidence_map:
                evidence_map[finding_id]["screenshots"].append(screenshot)

        return evidence_map

    def _calculate_confidence(
        self,
        finding: Dict[str, Any],
        evidence: Dict[str, Any],
    ) -> float:
        """
        Calculate confidence score for a finding based on evidence quality.

        Returns:
            Float between 0.0 and 1.0
        """
        score = 0.0

        # Base score from finding severity
        severity = finding.get("severity", "").upper()
        if severity == "CRITICAL":
            score += 0.3
        elif severity == "HIGH":
            score += 0.25
        elif severity == "MEDIUM":
            score += 0.2
        else:
            score += 0.1

        # Evidence-based scoring
        screenshots = evidence.get("screenshots", [])
        artifacts = evidence.get("artifacts", [])

        if screenshots:
            score += min(0.3, len(screenshots) * 0.1)  # Up to 0.3 for screenshots

        if artifacts:
            score += min(0.3, len(artifacts) * 0.1)  # Up to 0.3 for artifacts

        # Has description with reproduction steps
        description = finding.get("description", "")
        if "steps" in description.lower() or "reproduce" in description.lower():
            score += 0.1

        # Has evidence in description
        if finding.get("evidence"):
            score += 0.1

        return min(1.0, score)

    def _check_false_positive(
        self,
        finding: Dict[str, Any],
        evidence: Dict[str, Any],
    ) -> tuple[bool, Optional[str]]:
        """
        Check if a finding is likely a false positive.

        Returns:
            Tuple of (is_false_positive, rejection_reason)
        """
        title = finding.get("title", "").lower()
        description = finding.get("description", "").lower()

        # Common false positive patterns
        false_positive_patterns = [
            ("test", "Contains test/demo indicator"),
            ("example", "Contains example indicator"),
            ("placeholder", "Placeholder content detected"),
            ("lorem ipsum", "Lorem ipsum placeholder text"),
            ("http://localhost", "Localhost reference"),
            ("127.0.0.1", "Localhost IP reference"),
        ]

        for pattern, reason in false_positive_patterns:
            if pattern in title or pattern in description:
                logger.info(f"False positive detected: {reason}")
                return True, reason

        # No evidence at all for high-severity findings
        if finding.get("severity", "").upper() in ["CRITICAL", "HIGH"]:
            if not evidence.get("screenshots") and not evidence.get("artifacts"):
                return True, "High-severity finding without evidence"

        return False, None

    def _assign_cvss(self, finding: Dict[str, Any]) -> Dict[str, Any]:
        """
        Assign CVSS score based on finding type.

        Args:
            finding: Finding data

        Returns:
            Dict with base_score, vector, and severity
        """
        title = finding.get("title", "").lower()
        category = finding.get("category", "").lower()

        # Match against known vulnerability types
        for vuln_type, cvss_data in CVSS_VECTORS.items():
            if vuln_type.replace("_", " ") in title or vuln_type.replace("_", " ") in category:
                return cvss_data

        # Check for common patterns
        if "sql" in title and "injection" in title:
            return CVSS_VECTORS["sql_injection"]
        if "xss" in title or "cross-site scripting" in title:
            if "stored" in title:
                return CVSS_VECTORS["xss_stored"]
            return CVSS_VECTORS["xss_reflected"]
        if "csrf" in title or "cross-site request forgery" in title:
            return CVSS_VECTORS["csrf"]
        if "idor" in title or "insecure direct object" in title:
            return CVSS_VECTORS["idor"]
        if "remote code" in title or "rce" in title:
            return CVSS_VECTORS["rce"]
        if "ssrf" in title or "server-side request" in title:
            return CVSS_VECTORS["ssrf"]
        if "redirect" in title:
            return CVSS_VECTORS["open_redirect"]
        if "disclosure" in title or "exposed" in title:
            return CVSS_VECTORS["info_disclosure"]
        if "header" in title or "security header" in title:
            return CVSS_VECTORS["missing_security_headers"]

        return CVSS_VECTORS["default"]

    def _build_evidence_package(
        self,
        finding: Dict[str, Any],
        evidence: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Build a structured evidence package for reporting.

        Args:
            finding: Finding data
            evidence: Associated evidence

        Returns:
            Evidence package dict
        """
        return {
            "finding_id": str(finding.get("id", "")),
            "title": finding.get("title", ""),
            "severity": finding.get("severity", ""),
            "location": finding.get("location", ""),
            "screenshots": [
                {
                    "url": s.get("url") or s.get("s3_url"),
                    "description": s.get("description", ""),
                    "timestamp": s.get("created_at"),
                }
                for s in evidence.get("screenshots", [])
            ],
            "evidence_files": [
                {
                    "type": a.get("type", "artifact"),
                    "url": a.get("url") or a.get("s3_url"),
                    "description": a.get("description", ""),
                }
                for a in evidence.get("artifacts", [])
            ],
            "reproduction_steps": finding.get("remediation", ""),
            "impact": finding.get("impact", ""),
            "packaged_at": datetime.utcnow().isoformat(),
        }


# API endpoint handler for triggering validation
async def validate_run_findings(
    run_id: str,
    db_session,
    llm_provider=None,
) -> RunValidationResult:
    """
    Trigger validation for a completed run via API.

    Args:
        run_id: Run ID to validate
        db_session: Database session
        llm_provider: Optional LLM provider

    Returns:
        RunValidationResult
    """
    from apps.api.models.finding import Finding
    from apps.api.models.evidence import Evidence

    # Fetch findings
    findings = db_session.query(Finding).filter(Finding.run_id == run_id).all()
    findings_data = [f.to_dict() for f in findings]

    # Fetch evidence
    evidence = db_session.query(Evidence).filter(Evidence.run_id == run_id).all()
    evidence_data = [e.to_dict() for e in evidence]

    # Initialize and run validator
    validator = ValidatorAgent(llm_provider=llm_provider)
    return await validator.validate_run(
        run_id=run_id,
        findings=findings_data,
        evidence=evidence_data,
    )
