"""
Finding Model - Evidence-backed security findings with review workflow.

Findings require evidence and reproducible steps for CONFIRMED status.
"""
import uuid
from datetime import datetime
from sqlalchemy import Column, String, DateTime, ForeignKey, Enum as SQLEnum, JSON, Text
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import relationship
import enum

from apps.api.db.base import Base


class FindingSeverity(str, enum.Enum):
    """Finding severity levels."""
    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class FindingCategory(str, enum.Enum):
    """Finding categorization."""
    RECON = "RECON"
    CONFIG = "CONFIG"
    EXPOSURE = "EXPOSURE"
    AUTHZ = "AUTHZ"
    INJECTION = "INJECTION"
    CRYPTO = "CRYPTO"
    NETWORK = "NETWORK"
    OTHER = "OTHER"


class FindingStatus(str, enum.Enum):
    """Finding review workflow states."""
    DRAFT = "DRAFT"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    CONFIRMED = "CONFIRMED"
    REJECTED = "REJECTED"


class DisclosureStatus(str, enum.Enum):
    """Bug bounty disclosure status."""
    NOT_SUBMITTED = "NOT_SUBMITTED"
    SUBMITTED = "SUBMITTED"
    TRIAGED = "TRIAGED"
    RESOLVED = "RESOLVED"
    DUPLICATE = "DUPLICATE"


class SubmissionState(str, enum.Enum):
    """Bug bounty submission workflow state."""
    NOT_SUBMITTED = "NOT_SUBMITTED"    # Not in submission pipeline
    PENDING_REVIEW = "PENDING_REVIEW"  # In human review queue
    QUEUED = "QUEUED"                  # Approved, queued for submission
    SUBMITTED = "SUBMITTED"            # Submitted to platform
    REJECTED = "REJECTED"              # Rejected by reviewer


class ProofVerdict(str, enum.Enum):
    """Canonical proof lifecycle for every finding."""
    HYPOTHESIS = "hypothesis"
    CANDIDATE = "candidate"
    PROVEN = "proven"
    ATTESTED = "attested"
    SUBMITTABLE = "submittable"
    SUBMITTED = "submitted"
    REJECTED = "rejected"
    OVERRIDDEN = "overridden"


class ReplayStatus(str, enum.Enum):
    """Status of independent replay validation."""
    NOT_REPLAYED = "NOT_REPLAYED"
    PENDING = "PENDING"
    CONFIRMED = "CONFIRMED"
    FAILED = "FAILED"
    INCONCLUSIVE = "INCONCLUSIVE"
    OVERRIDDEN = "OVERRIDDEN"


class FindingValidationStatus(str, enum.Enum):
    """Validator classification status - determines if finding is ready for display."""
    PENDING = "PENDING"                # Awaiting validator classification
    VALIDATING = "VALIDATING"          # Currently being validated
    VALIDATED = "VALIDATED"            # Validator has classified with CVSS/severity
    FALSE_POSITIVE = "FALSE_POSITIVE"  # Validator determined this is not a real vulnerability
    NEEDS_MANUAL = "NEEDS_MANUAL"      # Requires human review for classification


class Finding(Base):
    """
    Finding - Evidence-backed security finding with review workflow.

    Lifecycle: DRAFT → NEEDS_REVIEW → CONFIRMED/REJECTED
    CONFIRMED requires evidence_ids and reproducibility_md.
    """
    __tablename__ = "findings"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    run_id = Column(UUID(as_uuid=True), ForeignKey("runs.id", ondelete="CASCADE"), nullable=False, index=True)
    project_id = Column(UUID(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    scope_id = Column(UUID(as_uuid=True), ForeignKey("scopes.id", ondelete="CASCADE"), nullable=False)

    # Finding metadata
    title = Column(String, nullable=False)
    severity = Column(SQLEnum(FindingSeverity), nullable=False, index=True)
    category = Column(SQLEnum(FindingCategory), nullable=False, index=True)
    finding_type = Column(String(50), nullable=True, index=True)  # Granular type: sqli, xss_reflected, default_credentials, etc.
    affected_target = Column(String, nullable=False)

    # Finding content
    description_md = Column(Text, nullable=False)
    reproducibility_md = Column(Text, nullable=True)

    # Evidence backing
    evidence_ids = Column(JSONB, nullable=True, default=list)  # array of UUID strings
    exploit_evidence = Column(JSONB, nullable=True, default=dict)

    # Canonical proof lifecycle
    proof_verdict = Column(
        SQLEnum(ProofVerdict, name="proofverdict"),
        nullable=False,
        default=ProofVerdict.HYPOTHESIS,
        index=True,
    )
    verdict_reason = Column(Text, nullable=True)
    verdict_history = Column(JSONB, nullable=True, default=list)
    proof_contract_id = Column(String(100), nullable=True, index=True)
    proof_contract_version = Column(String(20), nullable=True, default="1.0")
    replay_status = Column(
        SQLEnum(ReplayStatus, name="findingreplaystatus"),
        nullable=False,
        default=ReplayStatus.NOT_REPLAYED,
        index=True,
    )
    replay_summary = Column(JSONB, nullable=True, default=dict)
    submission_ready_at = Column(DateTime, nullable=True)

    # Review workflow
    status = Column(SQLEnum(FindingStatus), nullable=False, default=FindingStatus.DRAFT, index=True)
    created_by = Column(String, nullable=True)  # agent_id or user_id
    reviewer_id = Column(String, nullable=True)

    # CVSS v3.1 Scoring
    cvss_v3_1_vector = Column(String, nullable=True)  # e.g., "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"
    cvss_v3_1_score = Column(String, nullable=True)  # Stored as string to preserve decimal precision

    # CWE/CVE Classification
    cwe_ids = Column(JSONB, nullable=True, default=list)  # ["CWE-89", "CWE-20"]
    cve_ids = Column(JSONB, nullable=True, default=list)  # ["CVE-2021-12345"]

    # Bug Bounty Program Association
    program_id = Column(UUID(as_uuid=True), ForeignKey("bug_bounty_programs.id", ondelete="SET NULL"), nullable=True, index=True)

    # Bug Bounty Platform Integration
    disclosure_status = Column(SQLEnum(DisclosureStatus), nullable=False, default=DisclosureStatus.NOT_SUBMITTED, index=True)
    submission_state = Column(SQLEnum(SubmissionState), nullable=False, default=SubmissionState.NOT_SUBMITTED, index=True)
    hackerone_report_id = Column(String, nullable=True, index=True)
    bugcrowd_submission_id = Column(String, nullable=True, index=True)
    submitted_at = Column(DateTime, nullable=True)

    # Validator classification status
    validation_status = Column(SQLEnum(FindingValidationStatus, name='findingvalidationstatus'), nullable=False, default=FindingValidationStatus.PENDING, index=True)

    # Validator confidence (from automated validation)
    validator_confidence = Column(String(10), nullable=True)  # e.g., "0.92"
    validator_notes = Column(Text, nullable=True)
    validated_at = Column(DateTime, nullable=True)  # When validator classified this finding

    # Timestamps
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow, index=True)
    updated_at = Column(DateTime, nullable=False, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    run = relationship("Run", back_populates="findings")
    project = relationship("Project")
    scope = relationship("Scope")
    program = relationship("BugBountyProgram", back_populates="findings")
    manual_tasks = relationship("ManualValidationTask", back_populates="finding", cascade="all, delete-orphan")
    validation_packs = relationship("ValidationPack", back_populates="finding")
    outcome = relationship("FindingOutcome", back_populates="finding", uselist=False, cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Finding {self.id} severity={self.severity.value} status={self.status.value} title='{self.title}'>"
