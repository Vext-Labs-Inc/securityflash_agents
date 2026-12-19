"""
Coordinator Agent Logic - Validates and deduplicates findings from the swarm.

The coordinator agent (role #15) is responsible for:
1. Validating findings from other agents
2. Deduplicating similar findings
3. Prioritizing findings by severity/confidence
4. Orchestrating follow-up testing when needed
"""
import logging
import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple
from enum import Enum

logger = logging.getLogger(__name__)


class ValidationStatus(str, Enum):
    """Status of a finding validation."""
    PENDING = "pending"
    VALIDATING = "validating"
    CONFIRMED = "confirmed"
    FALSE_POSITIVE = "false_positive"
    NEEDS_MANUAL = "needs_manual"
    DUPLICATE = "duplicate"


@dataclass
class FindingSignature:
    """Signature for finding deduplication."""
    vuln_type: str
    location_hash: str
    param_hash: str
    response_pattern_hash: str

    def to_key(self) -> str:
        return f"{self.vuln_type}:{self.location_hash}:{self.param_hash}"


@dataclass
class ValidatedFinding:
    """A finding that has been validated by the coordinator."""
    original_finding_id: str
    title: str
    vulnerability_type: str
    location: str
    evidence: Dict[str, Any]
    severity: str
    confidence: float
    validation_status: ValidationStatus
    validation_notes: str = ""
    duplicate_of: Optional[str] = None
    validated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> Dict:
        return {
            "original_finding_id": self.original_finding_id,
            "title": self.title,
            "vulnerability_type": self.vulnerability_type,
            "location": self.location,
            "evidence": self.evidence,
            "severity": self.severity,
            "confidence": self.confidence,
            "validation_status": self.validation_status.value,
            "validation_notes": self.validation_notes,
            "duplicate_of": self.duplicate_of,
            "validated_at": self.validated_at.isoformat()
        }


class FindingDeduplicator:
    """
    Identifies duplicate and similar findings.

    Uses multiple signals to detect duplicates:
    - Same vulnerability type + location
    - Similar payload patterns
    - Similar response patterns
    - Same underlying root cause
    """

    def __init__(self):
        self._signatures: Dict[str, FindingSignature] = {}
        self._clusters: Dict[str, List[str]] = {}  # signature_key -> finding_ids

    def _hash_location(self, location: str) -> str:
        """Hash a location, normalizing dynamic parts."""
        # Remove UUIDs, IDs, timestamps
        normalized = re.sub(r'[a-f0-9-]{36}', '<UUID>', location)
        normalized = re.sub(r'\d+', '<ID>', normalized)
        normalized = re.sub(r'\?.*$', '', normalized)  # Remove query string
        return hashlib.sha256(normalized.encode()).hexdigest()[:16]

    def _hash_params(self, evidence: Dict) -> str:
        """Hash parameters used in the finding."""
        params = evidence.get("parameters", evidence.get("payload", ""))
        if isinstance(params, dict):
            params = str(sorted(params.keys()))
        return hashlib.sha256(str(params).encode()).hexdigest()[:16]

    def _hash_response_pattern(self, evidence: Dict) -> str:
        """Hash response patterns that indicate vulnerability."""
        response = evidence.get("response", evidence.get("output", ""))
        # Normalize and extract key patterns
        patterns = []
        if "error" in str(response).lower():
            patterns.append("error")
        if "sql" in str(response).lower():
            patterns.append("sql")
        if "<script" in str(response).lower():
            patterns.append("xss")
        return hashlib.sha256(str(patterns).encode()).hexdigest()[:16]

    def create_signature(self, finding: Dict) -> FindingSignature:
        """Create a deduplication signature for a finding."""
        return FindingSignature(
            vuln_type=finding.get("vulnerability_type", "unknown"),
            location_hash=self._hash_location(finding.get("location", "")),
            param_hash=self._hash_params(finding.get("evidence", {})),
            response_pattern_hash=self._hash_response_pattern(finding.get("evidence", {}))
        )

    def is_duplicate(self, finding: Dict) -> Tuple[bool, Optional[str]]:
        """
        Check if a finding is a duplicate.

        Returns (is_duplicate, original_finding_id)
        """
        signature = self.create_signature(finding)
        signature_key = signature.to_key()

        if signature_key in self._clusters:
            # Found duplicate cluster
            original_id = self._clusters[signature_key][0]
            return True, original_id

        return False, None

    def register_finding(self, finding_id: str, finding: Dict):
        """Register a finding for deduplication tracking."""
        signature = self.create_signature(finding)
        signature_key = signature.to_key()

        self._signatures[finding_id] = signature

        if signature_key not in self._clusters:
            self._clusters[signature_key] = []
        self._clusters[signature_key].append(finding_id)

    def get_cluster(self, finding_id: str) -> List[str]:
        """Get all findings in the same duplicate cluster."""
        if finding_id not in self._signatures:
            return [finding_id]

        signature = self._signatures[finding_id]
        signature_key = signature.to_key()
        return self._clusters.get(signature_key, [finding_id])


class FindingValidator:
    """
    Validates findings from agents.

    Validation includes:
    - Evidence-only checks (no payloads)
    - Checking for false positives
    - Assessing severity accurately
    - Determining impact
    """

    # Patterns that often indicate false positives
    FALSE_POSITIVE_PATTERNS = [
        r"404\s*not\s*found",
        r"403\s*forbidden",
        r"internal\s*server\s*error",
        r"connection\s*refused",
        r"timeout",
    ]

    # Patterns that strengthen finding confidence
    CONFIDENCE_BOOSTERS = {
        "xss": [r"reflection_context", r"unsafe_rendering"],
        "sqli": [r"sql\s*syntax", r"mysql", r"postgresql", r"ora-\d+", r"sqlite"],
        "idor": [r"unauthorized", r"forbidden.*other\s*user", r"access\s*denied"],
        "rce": [r"command_execution_signal"],
    }

    def __init__(self, llm_provider=None, browser_loop=None):
        self.llm = llm_provider
        self.browser = browser_loop
        self._validated_cache: Dict[str, ValidatedFinding] = {}

    def _check_false_positive_patterns(self, evidence: Dict) -> Tuple[bool, str]:
        """Check if evidence matches known false positive patterns."""
        response = str(evidence.get("response", evidence.get("output", "")))

        for pattern in self.FALSE_POSITIVE_PATTERNS:
            if re.search(pattern, response, re.IGNORECASE):
                return True, f"Matched false positive pattern: {pattern}"

        return False, ""

    def _calculate_confidence(self, finding: Dict) -> float:
        """Calculate confidence score based on evidence quality."""
        vuln_type = finding.get("vulnerability_type", "").lower()
        evidence = finding.get("evidence", {})
        response = str(evidence.get("response", evidence.get("output", "")))

        base_confidence = finding.get("confidence", 0.5)
        boost = 0.0

        # Check for confidence boosters
        if vuln_type in self.CONFIDENCE_BOOSTERS:
            for pattern in self.CONFIDENCE_BOOSTERS[vuln_type]:
                if re.search(pattern, response, re.IGNORECASE):
                    boost += 0.1

        # Cap at 1.0
        return min(1.0, base_confidence + boost)

    def _determine_severity(self, finding: Dict) -> str:
        """Determine accurate severity based on vulnerability type and context."""
        vuln_type = finding.get("vulnerability_type", "").lower()
        evidence = finding.get("evidence", {})

        # Critical vulnerabilities
        critical_types = ["rce", "command_injection", "sql_injection_auth_bypass"]
        if any(t in vuln_type for t in critical_types):
            return "critical"

        # High severity
        high_types = ["sqli", "sql_injection", "idor", "privilege_escalation", "auth_bypass"]
        if any(t in vuln_type for t in high_types):
            return "high"

        # Medium severity
        medium_types = ["xss", "csrf", "ssrf", "xxe", "lfi"]
        if any(t in vuln_type for t in medium_types):
            # Stored XSS is higher severity
            if "stored" in str(evidence).lower() and "xss" in vuln_type:
                return "high"
            return "medium"

        # Low severity
        low_types = ["information_disclosure", "header", "cors", "version"]
        if any(t in vuln_type for t in low_types):
            return "low"

        return finding.get("severity", "medium")

    async def validate_finding(self, finding: Dict, deduplicator: FindingDeduplicator) -> ValidatedFinding:
        """
        Validate a finding.

        Returns a ValidatedFinding with validation status and notes.
        """
        finding_id = finding.get("id", finding.get("title", "unknown"))

        # Check cache
        if finding_id in self._validated_cache:
            return self._validated_cache[finding_id]

        # Check for duplicates
        is_dup, original_id = deduplicator.is_duplicate(finding)
        if is_dup:
            validated = ValidatedFinding(
                original_finding_id=finding_id,
                title=finding.get("title", ""),
                vulnerability_type=finding.get("vulnerability_type", ""),
                location=finding.get("location", ""),
                evidence=finding.get("evidence", {}),
                severity=finding.get("severity", "medium"),
                confidence=finding.get("confidence", 0.5),
                validation_status=ValidationStatus.DUPLICATE,
                validation_notes=f"Duplicate of {original_id}",
                duplicate_of=original_id
            )
            self._validated_cache[finding_id] = validated
            return validated

        # Register for future deduplication
        deduplicator.register_finding(finding_id, finding)

        # Check for false positives
        is_fp, fp_reason = self._check_false_positive_patterns(finding.get("evidence", {}))
        if is_fp:
            validated = ValidatedFinding(
                original_finding_id=finding_id,
                title=finding.get("title", ""),
                vulnerability_type=finding.get("vulnerability_type", ""),
                location=finding.get("location", ""),
                evidence=finding.get("evidence", {}),
                severity=finding.get("severity", "medium"),
                confidence=0.1,
                validation_status=ValidationStatus.FALSE_POSITIVE,
                validation_notes=fp_reason
            )
            self._validated_cache[finding_id] = validated
            return validated

        # Calculate confidence and severity
        confidence = self._calculate_confidence(finding)
        severity = self._determine_severity(finding)

        # Determine validation status based on confidence
        if confidence >= 0.8:
            status = ValidationStatus.CONFIRMED
            notes = "High confidence finding"
        elif confidence >= 0.5:
            status = ValidationStatus.NEEDS_MANUAL
            notes = "Medium confidence - manual verification recommended"
        else:
            status = ValidationStatus.PENDING
            notes = "Low confidence - needs additional testing"

        validated = ValidatedFinding(
            original_finding_id=finding_id,
            title=finding.get("title", ""),
            vulnerability_type=finding.get("vulnerability_type", ""),
            location=finding.get("location", ""),
            evidence=finding.get("evidence", {}),
            severity=severity,
            confidence=confidence,
            validation_status=status,
            validation_notes=notes
        )

        self._validated_cache[finding_id] = validated
        return validated

    async def reproduce_finding(self, finding: Dict) -> Tuple[bool, str]:
        """
        Attempt to reproduce a finding.

        Returns (success, reproduction_notes)
        """
        if not self.browser:
            return False, "No browser available for reproduction"

        # This would use the browser to attempt reproduction
        # For now, return pending
        return False, "Reproduction not yet implemented"


class CoordinatorAgent:
    """
    The coordinator agent that manages finding validation.

    This is the agent with role COORDINATOR (#15).
    """

    def __init__(
        self,
        llm_provider=None,
        api_client=None,
        run_id: str = None
    ):
        self.llm = llm_provider
        self.api_client = api_client
        self.run_id = run_id

        self.deduplicator = FindingDeduplicator()
        self.validator = FindingValidator(llm_provider=llm_provider)

        self._pending_findings: List[Dict] = []
        self._validated_findings: List[ValidatedFinding] = []

    async def process_finding(self, finding: Dict) -> ValidatedFinding:
        """Process a single finding through validation."""
        validated = await self.validator.validate_finding(finding, self.deduplicator)
        self._validated_findings.append(validated)

        logger.info(
            f"Validated finding {finding.get('title', 'unknown')}: "
            f"{validated.validation_status.value} (confidence: {validated.confidence:.2f})"
        )

        return validated

    async def get_findings_for_review(self) -> List[ValidatedFinding]:
        """Get findings that need human review."""
        return [
            f for f in self._validated_findings
            if f.validation_status == ValidationStatus.NEEDS_MANUAL
        ]

    async def get_confirmed_findings(self) -> List[ValidatedFinding]:
        """Get confirmed findings."""
        return [
            f for f in self._validated_findings
            if f.validation_status == ValidationStatus.CONFIRMED
        ]

    def get_statistics(self) -> Dict[str, Any]:
        """Get validation statistics."""
        status_counts = {}
        for f in self._validated_findings:
            status = f.validation_status.value
            status_counts[status] = status_counts.get(status, 0) + 1

        return {
            "total_processed": len(self._validated_findings),
            "by_status": status_counts,
            "duplicate_clusters": len(self.deduplicator._clusters),
            "avg_confidence": (
                sum(f.confidence for f in self._validated_findings) / len(self._validated_findings)
                if self._validated_findings else 0
            )
        }
