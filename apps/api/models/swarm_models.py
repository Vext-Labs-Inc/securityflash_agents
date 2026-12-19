"""
Database models for VEXT Swarm Architecture.

Implements persistent storage for:
- ScopePolicy: Signed scope rules for authorized testing
- CandidateFinding: Pre-validation security findings
- ValidationBundle: Validation evidence packages
- ValidatedFinding: Confirmed findings with remediation
- RunGraphAsset: Discovered assets for coverage tracking
- CoverageMetrics: Aggregate coverage metrics
"""
from datetime import datetime
from typing import Optional
from uuid import uuid4

from sqlalchemy import (
    Column, String, Integer, Float, Boolean, DateTime, Text, ForeignKey,
    Enum as SQLEnum, Index
)
from sqlalchemy.dialects.postgresql import UUID, JSONB, ARRAY
from sqlalchemy.orm import relationship
import enum

from apps.api.db.base import Base


# =============================================================================
# ENUMS
# =============================================================================

class AssetType(str, enum.Enum):
    WEB = "web"
    API = "api"
    CLOUD = "cloud"
    INFRASTRUCTURE = "infrastructure"


class FindingCategory(str, enum.Enum):
    AUTHZ = "authz"
    AUTHN = "authn"
    INJECTION = "injection"
    MISCONFIG = "misconfig"
    EXPOSURE = "exposure"
    LOGIC = "logic"
    CRYPTO = "crypto"
    XSS = "xss"
    SSRF = "ssrf"
    IDOR = "idor"
    OTHER = "other"


class FindingSeverity(str, enum.Enum):
    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class ValidationStatus(str, enum.Enum):
    PENDING = "PENDING"
    VALIDATING = "VALIDATING"
    REJECTED = "REJECTED"
    NEEDS_HUMAN_REVIEW = "NEEDS_HUMAN_REVIEW"
    VALIDATED = "VALIDATED"


class CandidateFindingStatus(str, enum.Enum):
    QUEUED = "QUEUED"
    VALIDATING = "VALIDATING"
    CLASSIFIED = "CLASSIFIED"
    REJECTED = "REJECTED"


class TaskStatus(str, enum.Enum):
    CREATED = "CREATED"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    BLOCKED = "BLOCKED"


class ApprovalTier(str, enum.Enum):
    A = "A"  # Auto-approve
    B = "B"  # Requires reviewer
    C = "C"  # Requires senior approval


# =============================================================================
# SCOPE POLICY
# =============================================================================

class ScopePolicy(Base):
    """
    Signed scope policy for authorized testing.

    Hard enforcement rules loaded before any tool execution.
    """
    __tablename__ = "scope_policies"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    tenant_id = Column(String(255), nullable=False, index=True)
    project_id = Column(UUID(as_uuid=True), nullable=True, index=True)
    scope_id = Column(UUID(as_uuid=True), nullable=True, index=True)
    run_id = Column(UUID(as_uuid=True), nullable=True, index=True)

    # Allowlists (JSONB arrays)
    allowlisted_domains = Column(JSONB, default=list)
    allowlisted_cidrs = Column(JSONB, default=list)
    allowed_ports = Column(JSONB, default=[80, 443])
    allowed_protocols = Column(JSONB, default=["http", "https"])

    # Cloud scope
    allowed_cloud_accounts = Column(JSONB, default=list)
    allowed_regions = Column(JSONB, default=list)
    allowed_services = Column(JSONB, default=list)

    # Authentication references
    auth_refs = Column(JSONB, default=list)

    # Budgets
    time_budget_minutes = Column(Integer, default=60)
    max_tasks = Column(Integer, default=1000)
    max_tool_calls = Column(Integer, default=500)

    # Approval gates
    approvals_required = Column(JSONB, default=list)

    # Metadata
    created_at = Column(DateTime, default=datetime.utcnow)
    created_by = Column(String(255), nullable=True)
    signature = Column(Text, nullable=True)  # Cryptographic signature

    __table_args__ = (
        Index("idx_scope_policy_tenant_run", "tenant_id", "run_id"),
    )


# =============================================================================
# CANDIDATE FINDING
# =============================================================================

class CandidateFinding(Base):
    """
    Pre-validation security finding.

    Created by tool executors or browser operators.
    Must pass ValidationGate to become ValidatedFinding.
    """
    __tablename__ = "candidate_findings"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    run_id = Column(UUID(as_uuid=True), nullable=False, index=True)
    tenant_id = Column(String(255), nullable=True, index=True)

    # Finding details
    title = Column(String(500), nullable=False)
    category = Column(SQLEnum(FindingCategory), nullable=False)
    severity = Column(SQLEnum(FindingSeverity), default=FindingSeverity.INFO)

    # Asset
    asset_type = Column(SQLEnum(AssetType), nullable=False)
    asset_identifier = Column(String(2048), nullable=False)

    # Steps (non-weaponized)
    steps = Column(JSONB, default=list)

    # Evidence (artifact IDs)
    evidence_ids = Column(JSONB, default=list)

    # Confidence and signals
    confidence = Column(Float, default=0.0)
    signals = Column(JSONB, default=dict)

    # Provenance
    created_by_agent_id = Column(String(255), nullable=False)
    source_tool = Column(String(100), nullable=True)

    # Status
    status = Column(
        SQLEnum(CandidateFindingStatus),
        default=CandidateFindingStatus.QUEUED,
        index=True
    )

    # Validation reference (after validation)
    validation_bundle_id = Column(UUID(as_uuid=True), nullable=True)
    validated_finding_id = Column(UUID(as_uuid=True), nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    __table_args__ = (
        Index("idx_candidate_run_status", "run_id", "status"),
        Index("idx_candidate_tenant", "tenant_id"),
    )


# =============================================================================
# VALIDATION BUNDLE
# =============================================================================

class ValidationBundle(Base):
    """
    Validation evidence package.

    Created by validator agents when reproducing findings.
    Required for promoting to ValidatedFinding.
    """
    __tablename__ = "validation_bundles"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    candidate_id = Column(UUID(as_uuid=True), ForeignKey("candidate_findings.id"), nullable=False)
    run_id = Column(UUID(as_uuid=True), nullable=False, index=True)
    tenant_id = Column(String(255), nullable=True, index=True)

    # Status
    status = Column(SQLEnum(ValidationStatus), nullable=False)

    # Reproduction steps (deterministic, safe)
    repro_steps = Column(JSONB, default=list)

    # Evidence from validation (artifact IDs)
    evidence_ids = Column(JSONB, default=list)

    # Individual checks
    checks = Column(JSONB, default=list)

    # Provenance
    validator_agent_id = Column(String(255), nullable=False)

    # Review
    reviewer_notes = Column(Text, nullable=True)
    reviewed_by = Column(String(255), nullable=True)
    reviewed_at = Column(DateTime, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationship
    candidate = relationship("CandidateFinding", backref="validation_bundles")

    __table_args__ = (
        Index("idx_validation_candidate", "candidate_id"),
        Index("idx_validation_run", "run_id"),
    )


# =============================================================================
# VALIDATED FINDING
# =============================================================================

class ValidatedFinding(Base):
    """
    Confirmed security finding with remediation.

    Created only after passing ValidationGate.
    Report-ready.
    """
    __tablename__ = "validated_findings"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    run_id = Column(UUID(as_uuid=True), nullable=False, index=True)
    tenant_id = Column(String(255), nullable=True, index=True)

    # Finding details
    title = Column(String(500), nullable=False)
    severity = Column(SQLEnum(FindingSeverity), nullable=False, index=True)
    description = Column(Text, nullable=False)
    impact = Column(Text, nullable=False)
    remediation = Column(Text, nullable=False)

    # Asset
    asset_type = Column(SQLEnum(AssetType), nullable=False)
    asset_identifier = Column(String(2048), nullable=False)

    # Validation reference
    validation_bundle_id = Column(UUID(as_uuid=True), ForeignKey("validation_bundles.id"), nullable=False)
    candidate_id = Column(UUID(as_uuid=True), ForeignKey("candidate_findings.id"), nullable=False)

    # Evidence chain (artifact IDs)
    evidence_ids = Column(JSONB, default=list)

    # Compliance mapping
    compliance_tags = Column(JSONB, default=list)

    # CVSS scoring
    cvss_score = Column(Float, nullable=True)
    cvss_vector = Column(String(100), nullable=True)

    # CWE/CVE references
    cwe_ids = Column(JSONB, default=list)
    cve_ids = Column(JSONB, default=list)

    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    validation_bundle = relationship("ValidationBundle", backref="validated_findings")
    candidate = relationship("CandidateFinding", backref="validated_finding")

    __table_args__ = (
        Index("idx_validated_run_severity", "run_id", "severity"),
        Index("idx_validated_tenant", "tenant_id"),
    )


# =============================================================================
# RUN GRAPH ASSET
# =============================================================================

class RunGraphAsset(Base):
    """
    Asset discovered during a run.

    Part of the RunGraph inventory for deduplication and coverage.
    """
    __tablename__ = "run_graph_assets"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    run_id = Column(UUID(as_uuid=True), nullable=False, index=True)
    tenant_id = Column(String(255), nullable=True, index=True)

    # Asset info
    asset_type = Column(SQLEnum(AssetType), nullable=False)
    identifier = Column(String(2048), nullable=False)
    display_name = Column(String(255), nullable=True)

    # Discovery
    discovered_by_task_id = Column(UUID(as_uuid=True), nullable=True)
    discovered_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    parent_asset_id = Column(UUID(as_uuid=True), ForeignKey("run_graph_assets.id"), nullable=True)

    # Testing status
    tested = Column(Boolean, default=False)
    last_tested_at = Column(DateTime, nullable=True)

    # Cloud-specific
    cloud_account = Column(String(20), nullable=True)
    cloud_region = Column(String(50), nullable=True)
    cloud_service = Column(String(50), nullable=True)
    resource_arn = Column(String(2048), nullable=True)

    # Deduplication
    dedupe_key = Column(String(512), nullable=True, index=True)

    __table_args__ = (
        Index("idx_asset_run", "run_id"),
        Index("idx_asset_type_run", "asset_type", "run_id"),
        Index("idx_asset_dedupe", "run_id", "dedupe_key"),
    )


# =============================================================================
# COVERAGE METRICS
# =============================================================================

class CoverageMetrics(Base):
    """
    Aggregate coverage metrics for stop condition evaluation.

    Used by SwarmManager to:
    - Prioritize unexplored surfaces
    - Detect diminishing returns
    - Trigger graceful termination
    """
    __tablename__ = "coverage_metrics"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    run_id = Column(UUID(as_uuid=True), nullable=False, unique=True)
    tenant_id = Column(String(255), nullable=True, index=True)

    # Web coverage
    web_pages_visited = Column(Integer, default=0)
    web_endpoints_observed = Column(Integer, default=0)
    web_forms_tested = Column(Integer, default=0)
    web_inputs_tested = Column(Integer, default=0)

    # API coverage
    api_endpoints_discovered = Column(Integer, default=0)
    api_endpoints_tested = Column(Integer, default=0)
    api_auth_contexts_covered = Column(Integer, default=0)

    # Cloud coverage
    cloud_services_inventoried = Column(Integer, default=0)
    cloud_regions_covered = Column(Integer, default=0)
    cloud_accounts_covered = Column(Integer, default=0)
    cloud_misconfig_rules_evaluated = Column(Integer, default=0)

    # Finding metrics
    candidates_created = Column(Integer, default=0)
    candidates_validated = Column(Integer, default=0)
    candidates_rejected = Column(Integer, default=0)
    findings_confirmed = Column(Integer, default=0)

    # Task metrics
    tasks_completed = Column(Integer, default=0)
    tasks_failed = Column(Integer, default=0)
    tasks_blocked = Column(Integer, default=0)

    # Cycle tracking
    cycles_completed = Column(Integer, default=0)
    new_assets_last_cycle = Column(Integer, default=0)
    new_endpoints_last_cycle = Column(Integer, default=0)

    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


# =============================================================================
# SCOPE VIOLATION
# =============================================================================

class ScopeViolation(Base):
    """
    Scope violation event for audit logging.

    Emitted when any request attempts out-of-scope access.
    """
    __tablename__ = "scope_violations"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    run_id = Column(UUID(as_uuid=True), nullable=False, index=True)
    policy_id = Column(UUID(as_uuid=True), nullable=False)
    tenant_id = Column(String(255), nullable=True, index=True)

    # What was attempted
    attempted_target = Column(String(2048), nullable=False)
    attempted_port = Column(Integer, nullable=True)
    attempted_protocol = Column(String(20), nullable=True)

    # What blocked it
    blocked_by = Column(String(50), nullable=False)

    # Context
    task_id = Column(UUID(as_uuid=True), nullable=True)
    agent_id = Column(String(255), nullable=True)
    tool_name = Column(String(100), nullable=True)

    # Action taken
    task_cancelled = Column(Boolean, default=False)

    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("idx_violation_run", "run_id"),
        Index("idx_violation_policy", "policy_id"),
    )


# =============================================================================
# SWARM TASK (Enhanced)
# =============================================================================

class SwarmTaskEnhanced(Base):
    """
    Enhanced swarm task with approval workflow.
    """
    __tablename__ = "swarm_tasks_v2"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    run_id = Column(UUID(as_uuid=True), nullable=False, index=True)
    tenant_id = Column(String(255), nullable=True, index=True)

    # Task type and status
    task_type = Column(String(50), nullable=False)
    status = Column(String(50), default="CREATED", index=True)

    # Target (use String to match API's SwarmTaskV2 model)
    asset_type = Column(String(50), nullable=True)
    asset_identifier = Column(String(2048), nullable=True)

    # Input parameters
    input_params = Column(JSONB, default=dict)

    # Command reference
    command_id = Column(String(100), nullable=True)

    # 15-phase lifecycle tracking
    phase = Column(String(50), nullable=True, index=True)

    # Auth context
    auth_context_id = Column(String(255), nullable=True)

    # Deduplication
    dedupe_key = Column(String(512), nullable=True, index=True)

    # Priority and dependencies
    priority = Column(Integer, default=0)
    depends_on = Column(JSONB, default=list)

    # Approval (use String to match API's SwarmTaskV2 model)
    approval_tier = Column(String(10), default="A")
    approved_by = Column(String(255), nullable=True)
    approved_at = Column(DateTime, nullable=True)

    # Execution tracking
    assigned_agent_id = Column(String(255), nullable=True)
    claimed_at = Column(DateTime, nullable=True)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)

    # Output
    output_artifacts = Column(JSONB, default=list)
    error_message = Column(Text, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("idx_swarm_task_run_status", "run_id", "status"),
        Index("idx_swarm_task_dedupe", "run_id", "dedupe_key"),
        Index("idx_swarm_task_approval", "approval_tier", "status"),
    )
