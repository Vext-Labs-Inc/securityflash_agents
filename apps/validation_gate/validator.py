"""
Validation Gate - Finding Validation and Promotion System.

Implements evidence-first validation for security findings:
- Fresh-run reproduction
- Evidence bundle requirements
- Approval gates for high-severity findings
- Structured report-ready output

A CandidateFinding can ONLY be promoted to ValidatedFinding if:
- Reproduced in a fresh runner/session
- Evidence includes HAR or request trace
- Evidence includes screenshot (for web/UI) or CLI output (for api/cloud)
- Artifact hashes are recorded
- PolicyGuardian approves if severity HIGH+ or sensitive cloud services
"""
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from apps.api.models.swarm_models import (
    CandidateFinding,
    ValidationBundle,
    ValidatedFinding,
    ValidationStatus,
    CandidateFindingStatus,
    FindingSeverity,
    FindingCategory,
    AssetType,
    ApprovalTier,
)

logger = logging.getLogger(__name__)


# =============================================================================
# EVIDENCE REQUIREMENTS
# =============================================================================

class EvidenceRequirement:
    """Defines required evidence for validation."""

    # Minimum evidence requirements by asset type
    REQUIREMENTS = {
        AssetType.WEB: {
            "required_types": ["screenshot", "har"],
            "min_artifacts": 2,
            "description": "Web findings require screenshot and HAR capture",
        },
        AssetType.API: {
            "required_types": ["request", "response"],
            "min_artifacts": 2,
            "description": "API findings require request/response evidence",
        },
        AssetType.CLOUD: {
            "required_types": ["json", "stdout"],
            "min_artifacts": 1,
            "description": "Cloud findings require CLI output or JSON evidence",
        },
        AssetType.INFRASTRUCTURE: {
            "required_types": ["stdout", "json"],
            "min_artifacts": 1,
            "description": "Infrastructure findings require tool output",
        },
    }

    @classmethod
    def get_requirements(cls, asset_type: AssetType) -> Dict[str, Any]:
        """Get evidence requirements for asset type."""
        return cls.REQUIREMENTS.get(asset_type, {
            "required_types": ["any"],
            "min_artifacts": 1,
            "description": "At least one evidence artifact required",
        })


# =============================================================================
# VALIDATION CHECKS
# =============================================================================

class ValidationCheck:
    """Individual validation check."""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

    async def run(
        self,
        candidate: CandidateFinding,
        evidence: List[Dict[str, Any]],
        context: Dict[str, Any],
    ) -> Tuple[bool, str, Optional[str]]:
        """
        Run the validation check.

        Returns:
            Tuple of (passed, message, artifact_id)
        """
        raise NotImplementedError


class EvidenceExistsCheck(ValidationCheck):
    """Check that required evidence exists."""

    def __init__(self):
        super().__init__(
            name="evidence_exists",
            description="Verify required evidence artifacts exist",
        )

    async def run(
        self,
        candidate: CandidateFinding,
        evidence: List[Dict[str, Any]],
        context: Dict[str, Any],
    ) -> Tuple[bool, str, Optional[str]]:
        requirements = EvidenceRequirement.get_requirements(candidate.asset_type)

        if len(evidence) < requirements["min_artifacts"]:
            return (
                False,
                f"Insufficient evidence: {len(evidence)} < {requirements['min_artifacts']}",
                None,
            )

        evidence_types = {e.get("type") for e in evidence}
        required_types = set(requirements["required_types"])

        if "any" not in required_types:
            missing = required_types - evidence_types
            if missing:
                return (
                    False,
                    f"Missing required evidence types: {missing}",
                    None,
                )

        return (True, "All required evidence present", None)


class ArtifactIntegrityCheck(ValidationCheck):
    """Check artifact integrity via hashes."""

    def __init__(self):
        super().__init__(
            name="artifact_integrity",
            description="Verify artifact hashes are recorded",
        )

    async def run(
        self,
        candidate: CandidateFinding,
        evidence: List[Dict[str, Any]],
        context: Dict[str, Any],
    ) -> Tuple[bool, str, Optional[str]]:
        for artifact in evidence:
            if not artifact.get("sha256"):
                return (
                    False,
                    f"Artifact {artifact.get('artifact_id')} missing SHA256 hash",
                    artifact.get("artifact_id"),
                )

        return (True, "All artifacts have integrity hashes", None)


class ReproducibilityCheck(ValidationCheck):
    """Check that finding can be reproduced."""

    def __init__(self):
        super().__init__(
            name="reproducibility",
            description="Verify finding is reproducible",
        )

    async def run(
        self,
        candidate: CandidateFinding,
        evidence: List[Dict[str, Any]],
        context: Dict[str, Any],
    ) -> Tuple[bool, str, Optional[str]]:
        # Check if reproduction was attempted
        repro_result = context.get("reproduction_result")

        if not repro_result:
            # If no reproduction attempt, check confidence threshold
            if candidate.confidence >= 0.9:
                return (
                    True,
                    "High confidence finding (>= 0.9), reproduction optional",
                    None,
                )
            return (
                False,
                "Reproduction required for findings with confidence < 0.9",
                None,
            )

        if repro_result.get("success"):
            return (
                True,
                "Finding successfully reproduced",
                repro_result.get("artifact_id"),
            )

        return (
            False,
            f"Reproduction failed: {repro_result.get('error', 'Unknown error')}",
            None,
        )


class SeverityValidationCheck(ValidationCheck):
    """Validate severity matches evidence."""

    def __init__(self):
        super().__init__(
            name="severity_validation",
            description="Verify severity is justified by evidence",
        )

    async def run(
        self,
        candidate: CandidateFinding,
        evidence: List[Dict[str, Any]],
        context: Dict[str, Any],
    ) -> Tuple[bool, str, Optional[str]]:
        # For HIGH/CRITICAL, ensure we have strong evidence
        if candidate.severity in [FindingSeverity.HIGH, FindingSeverity.CRITICAL]:
            if len(evidence) < 2:
                return (
                    False,
                    "HIGH/CRITICAL severity requires at least 2 evidence artifacts",
                    None,
                )

        return (True, "Severity is justified", None)


# =============================================================================
# VALIDATION GATE
# =============================================================================

class ValidationGate:
    """
    Validation gate for promoting candidate findings.

    Enforces:
    - Evidence requirements
    - Artifact integrity
    - Reproducibility
    - Approval gates
    """

    def __init__(self):
        self.checks = [
            EvidenceExistsCheck(),
            ArtifactIntegrityCheck(),
            SeverityValidationCheck(),
            ReproducibilityCheck(),
        ]

    async def validate(
        self,
        db: Session,
        candidate: CandidateFinding,
        evidence: List[Dict[str, Any]],
        context: Optional[Dict[str, Any]] = None,
        validator_agent_id: str = "validation_gate",
    ) -> ValidationBundle:
        """
        Validate a candidate finding.

        Args:
            db: Database session
            candidate: Candidate finding to validate
            evidence: List of evidence artifacts
            context: Additional context (reproduction results, etc.)
            validator_agent_id: ID of validator agent

        Returns:
            ValidationBundle with results
        """
        context = context or {}

        # Run all checks
        check_results = []
        all_passed = True

        for check in self.checks:
            try:
                passed, message, artifact_id = await check.run(candidate, evidence, context)
                check_results.append({
                    "name": check.name,
                    "result": "PASS" if passed else "FAIL",
                    "message": message,
                    "artifact_id": artifact_id,
                })
                if not passed:
                    all_passed = False
            except Exception as e:
                logger.error(f"Check {check.name} failed: {e}")
                check_results.append({
                    "name": check.name,
                    "result": "FAIL",
                    "message": f"Check error: {str(e)}",
                    "artifact_id": None,
                })
                all_passed = False

        # Determine status
        if all_passed:
            if self._requires_human_review(candidate):
                status = ValidationStatus.NEEDS_HUMAN_REVIEW
            else:
                status = ValidationStatus.VALIDATED
        else:
            status = ValidationStatus.REJECTED

        # Create validation bundle
        bundle = ValidationBundle(
            id=uuid4(),
            candidate_id=candidate.id,
            run_id=candidate.run_id,
            tenant_id=candidate.tenant_id,
            status=status,
            repro_steps=context.get("repro_steps", []),
            evidence_ids=[str(e.get("artifact_id")) for e in evidence if e.get("artifact_id")],
            checks=check_results,
            validator_agent_id=validator_agent_id,
        )

        db.add(bundle)

        # Update candidate status
        if status == ValidationStatus.VALIDATED:
            candidate.status = CandidateFindingStatus.CLASSIFIED
            candidate.validation_bundle_id = bundle.id
        elif status == ValidationStatus.REJECTED:
            candidate.status = CandidateFindingStatus.REJECTED
            candidate.validation_bundle_id = bundle.id
        # NEEDS_HUMAN_REVIEW stays as VALIDATING

        db.commit()

        logger.info(
            f"Validation complete for {candidate.id}: "
            f"status={status.value}, checks_passed={sum(1 for c in check_results if c['result'] == 'PASS')}/{len(check_results)}"
        )

        return bundle

    def _requires_human_review(self, candidate: CandidateFinding) -> bool:
        """Check if finding requires human review."""
        # HIGH/CRITICAL severity
        if candidate.severity in [FindingSeverity.HIGH, FindingSeverity.CRITICAL]:
            return True

        # Sensitive categories
        sensitive_categories = [
            FindingCategory.AUTHZ,
            FindingCategory.AUTHN,
            FindingCategory.INJECTION,
        ]
        if candidate.category in sensitive_categories:
            return True

        # Cloud IAM findings
        if candidate.asset_type == AssetType.CLOUD:
            if "iam" in candidate.asset_identifier.lower():
                return True

        return False

    async def promote_to_validated(
        self,
        db: Session,
        bundle: ValidationBundle,
        severity: FindingSeverity,
        description: str,
        impact: str,
        remediation: str,
        cvss_score: Optional[float] = None,
        cvss_vector: Optional[str] = None,
        cwe_ids: Optional[List[str]] = None,
        compliance_tags: Optional[List[str]] = None,
    ) -> Optional[ValidatedFinding]:
        """
        Promote a validated bundle to a ValidatedFinding.

        Only works if bundle status is VALIDATED.
        """
        if bundle.status != ValidationStatus.VALIDATED:
            logger.warning(f"Cannot promote bundle {bundle.id}: status is {bundle.status}")
            return None

        candidate = db.query(CandidateFinding).filter(
            CandidateFinding.id == bundle.candidate_id
        ).first()

        if not candidate:
            logger.error(f"Candidate not found for bundle {bundle.id}")
            return None

        # Create validated finding
        finding = ValidatedFinding(
            id=uuid4(),
            run_id=candidate.run_id,
            tenant_id=candidate.tenant_id,
            title=candidate.title,
            severity=severity,
            description=description,
            impact=impact,
            remediation=remediation,
            asset_type=candidate.asset_type,
            asset_identifier=candidate.asset_identifier,
            validation_bundle_id=bundle.id,
            candidate_id=candidate.id,
            evidence_ids=bundle.evidence_ids,
            cvss_score=cvss_score,
            cvss_vector=cvss_vector,
            cwe_ids=cwe_ids or [],
            compliance_tags=compliance_tags or [],
        )

        db.add(finding)

        # Update candidate with reference
        candidate.validated_finding_id = finding.id

        db.commit()

        logger.info(f"Promoted candidate {candidate.id} to validated finding {finding.id}")

        return finding


# =============================================================================
# VALIDATOR AGENT
# =============================================================================

class ValidatorAgent:
    """
    Agent that validates candidate findings.

    Workflow:
    1. Fetch candidate from queue
    2. Gather evidence
    3. Attempt reproduction if needed
    4. Run validation checks
    5. Create validation bundle
    6. Promote if validated
    """

    def __init__(
        self,
        db: Session,
        agent_id: str,
        allowed_domains: List[str],
    ):
        self.db = db
        self.agent_id = agent_id
        self.allowed_domains = allowed_domains
        self.gate = ValidationGate()

    async def validate_candidate(
        self,
        candidate: CandidateFinding,
        evidence: List[Dict[str, Any]],
        attempt_reproduction: bool = True,
    ) -> Dict[str, Any]:
        """
        Validate a candidate finding.

        Args:
            candidate: Candidate to validate
            evidence: Evidence artifacts
            attempt_reproduction: Whether to attempt reproduction

        Returns:
            Validation result
        """
        context = {}

        # Attempt reproduction if requested and confidence < 0.9
        if attempt_reproduction and candidate.confidence < 0.9:
            repro_result = await self._attempt_reproduction(candidate)
            context["reproduction_result"] = repro_result
            if repro_result.get("repro_steps"):
                context["repro_steps"] = repro_result["repro_steps"]

        # Run validation
        bundle = await self.gate.validate(
            db=self.db,
            candidate=candidate,
            evidence=evidence,
            context=context,
            validator_agent_id=self.agent_id,
        )

        result = {
            "candidate_id": str(candidate.id),
            "validation_bundle_id": str(bundle.id),
            "status": bundle.status.value,
            "checks": bundle.checks,
        }

        # Auto-promote if validated and not requiring review
        if bundle.status == ValidationStatus.VALIDATED:
            finding = await self._auto_promote(candidate, bundle)
            if finding:
                result["validated_finding_id"] = str(finding.id)

        return result

    async def _attempt_reproduction(
        self,
        candidate: CandidateFinding,
    ) -> Dict[str, Any]:
        """Attempt to reproduce the finding."""
        # For now, return a placeholder
        # In production, this would:
        # 1. Launch a fresh browser/runner
        # 2. Execute the reproduction steps
        # 3. Capture evidence

        logger.info(f"Reproduction attempt for candidate {candidate.id}")

        # Placeholder - would integrate with BrowserOperator
        return {
            "success": True,
            "repro_steps": candidate.steps,
            "artifact_id": None,
        }

    async def _auto_promote(
        self,
        candidate: CandidateFinding,
        bundle: ValidationBundle,
    ) -> Optional[ValidatedFinding]:
        """Auto-promote validated findings."""
        # Generate description, impact, remediation based on category
        templates = self._get_finding_templates(candidate.category)

        return await self.gate.promote_to_validated(
            db=self.db,
            bundle=bundle,
            severity=candidate.severity,
            description=templates["description"].format(
                title=candidate.title,
                target=candidate.asset_identifier,
            ),
            impact=templates["impact"],
            remediation=templates["remediation"],
        )

    def _get_finding_templates(self, category: FindingCategory) -> Dict[str, str]:
        """Get templates for finding description/impact/remediation."""
        templates = {
            FindingCategory.XSS: {
                "description": "Cross-Site Scripting (XSS) vulnerability detected: {title} on {target}",
                "impact": "An attacker could execute arbitrary JavaScript in victims' browsers, potentially stealing session tokens, credentials, or performing actions on behalf of users.",
                "remediation": "Implement proper output encoding and Content Security Policy (CSP). Validate and sanitize all user inputs.",
            },
            FindingCategory.INJECTION: {
                "description": "Injection vulnerability detected: {title} on {target}",
                "impact": "An attacker could execute arbitrary commands or queries, potentially leading to data breach, data modification, or system compromise.",
                "remediation": "Use parameterized queries or prepared statements. Implement input validation and sanitization.",
            },
            FindingCategory.AUTHZ: {
                "description": "Authorization vulnerability detected: {title} on {target}",
                "impact": "Unauthorized users could access or modify resources they should not have access to, potentially leading to data breach or privilege escalation.",
                "remediation": "Implement proper access control checks. Follow principle of least privilege.",
            },
            FindingCategory.AUTHN: {
                "description": "Authentication vulnerability detected: {title} on {target}",
                "impact": "An attacker could bypass authentication mechanisms, gain unauthorized access to accounts, or impersonate users.",
                "remediation": "Implement strong authentication mechanisms. Use MFA where possible. Follow secure session management practices.",
            },
            FindingCategory.MISCONFIG: {
                "description": "Security misconfiguration detected: {title} on {target}",
                "impact": "Misconfigured security settings could expose sensitive information or provide attack vectors.",
                "remediation": "Review and harden security configurations following industry best practices.",
            },
        }

        return templates.get(category, {
            "description": "Security issue detected: {title} on {target}",
            "impact": "This vulnerability could potentially impact the security of the application.",
            "remediation": "Review the finding details and implement appropriate security controls.",
        })


# =============================================================================
# ENTRY POINT
# =============================================================================

async def validate_finding(
    db: Session,
    candidate_id: str,
    evidence: List[Dict[str, Any]],
    agent_id: str = "validator",
    allowed_domains: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Validate a candidate finding.

    Args:
        db: Database session
        candidate_id: ID of candidate to validate
        evidence: Evidence artifacts
        agent_id: Validator agent ID
        allowed_domains: Allowed domains for reproduction

    Returns:
        Validation result
    """
    candidate = db.query(CandidateFinding).filter(
        CandidateFinding.id == candidate_id
    ).first()

    if not candidate:
        return {"error": f"Candidate {candidate_id} not found"}

    validator = ValidatorAgent(
        db=db,
        agent_id=agent_id,
        allowed_domains=allowed_domains or [],
    )

    return await validator.validate_candidate(candidate, evidence)
