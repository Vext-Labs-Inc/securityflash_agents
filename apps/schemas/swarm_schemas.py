"""
Swarm Architecture Schemas for VEXT Security Platform.

Defines schemas for:
- ScopePolicy: Hard enforcement rules for authorized testing
- ArtifactRef: Evidence storage references
- CandidateFinding: Pre-validation security findings
- ValidationBundle: Validation evidence package
- ValidatedFinding: Confirmed security findings with remediation
- TaskSpec: Deterministic task definitions
- CoverageMetrics: Stop condition metrics
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import UUID

from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator


# =============================================================================
# ENUMS
# =============================================================================

class AssetType(str, Enum):
    """Asset classification for findings."""
    WEB = "web"
    API = "api"
    CLOUD = "cloud"
    INFRASTRUCTURE = "infrastructure"


class FindingCategory(str, Enum):
    """OWASP-aligned finding categories."""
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


class FindingSeverity(str, Enum):
    """CVSS-aligned severity levels."""
    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class ValidationStatus(str, Enum):
    """Validation workflow states."""
    REJECTED = "REJECTED"
    NEEDS_HUMAN_REVIEW = "NEEDS_HUMAN_REVIEW"
    VALIDATED = "VALIDATED"


class ArtifactType(str, Enum):
    """Evidence artifact types."""
    SCREENSHOT = "screenshot"
    HAR = "har"
    STDOUT = "stdout"
    STDERR = "stderr"
    JSON = "json"
    PCAP = "pcap"
    LOG = "log"
    REQUEST = "request"
    RESPONSE = "response"


class TaskType(str, Enum):
    """Task classification for orchestration."""
    INTAKE = "INTAKE"
    SCAN_WEB = "SCAN_WEB"
    SCAN_API = "SCAN_API"
    SCAN_CLOUD = "SCAN_CLOUD"
    BROWSE_OPERATOR = "BROWSE_OPERATOR"
    VALIDATE_FINDING = "VALIDATE_FINDING"
    RETEST = "RETEST"
    REPORT = "REPORT"


class TaskStatus(str, Enum):
    """Task state machine."""
    CREATED = "CREATED"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    BLOCKED = "BLOCKED"  # Awaiting approval


class ApprovalTier(str, Enum):
    """Risk-based approval tiers."""
    A = "A"  # Auto-approved
    B = "B"  # Requires review
    C = "C"  # Requires explicit approval


# =============================================================================
# SCOPE POLICY (HARD ENFORCEMENT)
# =============================================================================

class ScopePolicyAuthRef(BaseModel):
    """Authentication reference stored in AWS Secrets Manager."""
    type: str = Field(default="aws_secrets_manager")
    secret_arn: str
    key_path: Optional[str] = None  # JSON path within secret

    model_config = ConfigDict(extra="forbid")


class ScopePolicyApproval(BaseModel):
    """Approval requirements by category."""
    category: str  # e.g., "high_severity", "cloud_iam", "production"
    threshold: str  # e.g., "requires_human", "auto_approve"
    notify_channels: List[str] = Field(default_factory=list)

    model_config = ConfigDict(extra="forbid")


class ScopePolicy(BaseModel):
    """
    Signed scope policy for authorized testing.

    This is the source of truth for what is allowed. Must be loaded
    before any tool execution. Enforced at:
    - Kubernetes NetworkPolicy (egress control)
    - Egress Proxy (domain/CIDR allowlist)
    - DNS Control (resolver restrictions)
    - Tool Registry (input validation)
    """
    policy_id: UUID
    tenant_id: str
    run_id: UUID
    project_id: Optional[UUID] = None

    # Domain allowlist - enforced at proxy and K8s NetworkPolicy
    allowlisted_domains: List[str] = Field(
        default_factory=list,
        description="Domains that can be tested (supports wildcards: *.example.com)"
    )

    # CIDR allowlist - for cloud and private APIs
    allowlisted_cidrs: List[str] = Field(
        default_factory=list,
        description="IP ranges that can be tested (CIDR notation)"
    )

    # Port restrictions
    allowed_ports: List[int] = Field(
        default=[443, 80],
        description="Ports that can be tested"
    )

    # Protocol restrictions
    allowed_protocols: List[str] = Field(
        default=["http", "https"],
        description="Protocols allowed (http, https, dns)"
    )

    # Cloud scope (AWS)
    allowed_cloud_accounts: List[str] = Field(
        default_factory=list,
        description="AWS account IDs in scope"
    )
    allowed_regions: List[str] = Field(
        default_factory=list,
        description="AWS regions in scope (e.g., us-east-1)"
    )
    allowed_services: List[str] = Field(
        default_factory=list,
        description="AWS services in scope (e.g., s3, iam, ec2)"
    )

    # Authentication
    auth_refs: List[ScopePolicyAuthRef] = Field(
        default_factory=list,
        description="References to secrets for authenticated testing"
    )

    # Budgets
    time_budget_minutes: int = Field(
        default=60,
        ge=1,
        le=10080,  # 1 week max
        description="Maximum run time in minutes"
    )
    max_tasks: int = Field(
        default=1000,
        ge=1,
        le=50000,
        description="Maximum number of tasks"
    )
    max_tool_calls: int = Field(
        default=500,
        ge=1,
        le=10000,
        description="Maximum tool invocations"
    )

    # Approval gates
    approvals_required: List[ScopePolicyApproval] = Field(
        default_factory=list,
        description="Categories requiring approval"
    )

    # Metadata
    created_at: datetime = Field(default_factory=datetime.utcnow)
    created_by: Optional[str] = None
    signature: Optional[str] = None  # Optional cryptographic signature

    model_config = ConfigDict(extra="forbid")

    @field_validator("allowlisted_cidrs")
    @classmethod
    def validate_cidrs(cls, v: List[str]) -> List[str]:
        """Validate CIDR notation."""
        import ipaddress
        for cidr in v:
            try:
                ipaddress.ip_network(cidr, strict=False)
            except ValueError:
                raise ValueError(f"Invalid CIDR: {cidr}")
        return v

    @field_validator("allowed_ports")
    @classmethod
    def validate_ports(cls, v: List[int]) -> List[int]:
        """Validate port numbers."""
        for port in v:
            if not 1 <= port <= 65535:
                raise ValueError(f"Invalid port: {port}")
        return v

    def is_domain_allowed(self, domain: str) -> bool:
        """Check if a domain is in the allowlist."""
        domain = domain.lower().strip()
        for pattern in self.allowlisted_domains:
            pattern = pattern.lower().strip()
            if pattern.startswith("*."):
                # Wildcard match
                suffix = pattern[1:]  # Keep the dot
                if domain.endswith(suffix) or domain == pattern[2:]:
                    return True
            else:
                if domain == pattern:
                    return True
        return False

    def is_cidr_allowed(self, ip: str) -> bool:
        """Check if an IP is in the CIDR allowlist."""
        import ipaddress
        try:
            ip_addr = ipaddress.ip_address(ip)
            for cidr in self.allowlisted_cidrs:
                if ip_addr in ipaddress.ip_network(cidr, strict=False):
                    return True
        except ValueError:
            pass
        return False

    def is_cloud_resource_allowed(
        self,
        account_id: str,
        region: Optional[str] = None,
        service: Optional[str] = None
    ) -> bool:
        """Check if a cloud resource is in scope."""
        if account_id not in self.allowed_cloud_accounts:
            return False
        if region and self.allowed_regions and region not in self.allowed_regions:
            return False
        if service and self.allowed_services and service not in self.allowed_services:
            return False
        return True


# =============================================================================
# ARTIFACT REFERENCE
# =============================================================================

class ArtifactRef(BaseModel):
    """
    Reference to stored evidence artifact.

    Artifacts are stored in S3 with SHA256 hashes for integrity.
    """
    artifact_id: UUID
    run_id: UUID
    type: ArtifactType
    uri: str = Field(description="S3 URI (s3://bucket/path)")
    sha256: str = Field(
        min_length=64,
        max_length=64,
        description="SHA256 hash of artifact content"
    )
    created_at: datetime = Field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(extra="forbid")

    @field_validator("sha256")
    @classmethod
    def validate_sha256(cls, v: str) -> str:
        """Validate SHA256 hex format."""
        if not all(c in "0123456789abcdef" for c in v.lower()):
            raise ValueError("SHA256 must be hex string")
        return v.lower()


# =============================================================================
# ASSET IDENTIFIER
# =============================================================================

class AssetIdentifier(BaseModel):
    """Asset being tested or affected."""
    type: AssetType
    identifier: str = Field(description="URL, host, or resource ARN")
    display_name: Optional[str] = None

    model_config = ConfigDict(extra="forbid")


# =============================================================================
# CANDIDATE FINDING
# =============================================================================

class CandidateFinding(BaseModel):
    """
    Pre-validation security finding.

    Created by tool executors or browser operators. Must be promoted
    through ValidationGate to become a ValidatedFinding.
    """
    candidate_id: UUID
    run_id: UUID
    title: str = Field(min_length=1, max_length=500)
    category: FindingCategory
    asset: AssetIdentifier

    # High-level steps (not weaponized)
    steps: List[str] = Field(
        default_factory=list,
        description="High-level reproduction steps (non-weaponized)"
    )

    # Evidence references
    evidence: List[UUID] = Field(
        default_factory=list,
        description="Artifact IDs for evidence"
    )

    # Confidence and signals
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence score from detector"
    )
    signals: Dict[str, Any] = Field(
        default_factory=dict,
        description="Tool signals (tool name, rule ID, raw reference)"
    )

    # Provenance
    created_by_agent_id: str
    created_at: datetime = Field(default_factory=datetime.utcnow)

    model_config = ConfigDict(extra="forbid")


# =============================================================================
# VALIDATION CHECK
# =============================================================================

class ValidationCheck(BaseModel):
    """Individual validation check result."""
    name: str
    result: str = Field(description="PASS or FAIL")
    artifact_id: Optional[UUID] = None
    notes: Optional[str] = None

    model_config = ConfigDict(extra="forbid")

    @field_validator("result")
    @classmethod
    def validate_result(cls, v: str) -> str:
        if v.upper() not in ["PASS", "FAIL"]:
            raise ValueError("Result must be PASS or FAIL")
        return v.upper()


# =============================================================================
# VALIDATION BUNDLE
# =============================================================================

class ValidationBundle(BaseModel):
    """
    Validation evidence package.

    Created by validator agents when reproducing findings.
    Required for promotion to ValidatedFinding.
    """
    validation_id: UUID
    candidate_id: UUID
    run_id: UUID
    status: ValidationStatus

    # Deterministic reproduction steps
    repro_steps: List[str] = Field(
        default_factory=list,
        description="Deterministic, safe reproduction steps"
    )

    # Evidence from validation
    evidence: List[UUID] = Field(
        default_factory=list,
        description="Artifact IDs from validation"
    )

    # Individual checks
    checks: List[ValidationCheck] = Field(
        default_factory=list,
        description="Validation check results"
    )

    # Provenance
    validator_agent_id: str
    created_at: datetime = Field(default_factory=datetime.utcnow)

    # Review notes
    reviewer_notes: Optional[str] = None

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def validate_evidence_requirements(self):
        """Ensure validated findings have required evidence."""
        if self.status == ValidationStatus.VALIDATED:
            if not self.evidence:
                raise ValueError("Validated findings require at least one evidence artifact")
            if not any(c.result == "PASS" for c in self.checks):
                raise ValueError("Validated findings require at least one passing check")
        return self


# =============================================================================
# VALIDATED FINDING
# =============================================================================

class ValidatedFinding(BaseModel):
    """
    Confirmed security finding with remediation.

    Created only after passing ValidationGate. Report-ready.
    """
    finding_id: UUID
    run_id: UUID
    title: str = Field(min_length=1, max_length=500)
    severity: FindingSeverity
    asset: AssetIdentifier

    # Finding details
    description: str = Field(description="Technical description")
    impact: str = Field(description="Business/security impact")
    remediation: str = Field(description="Recommended remediation steps")

    # Validation reference
    validation_bundle_id: UUID

    # Evidence chain
    evidence: List[UUID] = Field(
        default_factory=list,
        description="All evidence artifact IDs"
    )

    # Compliance mapping
    compliance_tags: List[str] = Field(
        default_factory=list,
        description="Compliance framework tags (SOC2, ISO27001, etc.)"
    )

    # CVSS scoring
    cvss_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=10.0,
        description="CVSS 3.1 base score"
    )
    cvss_vector: Optional[str] = None

    # CWE/CVE references
    cwe_ids: List[str] = Field(
        default_factory=list,
        description="CWE IDs (e.g., CWE-79)"
    )
    cve_ids: List[str] = Field(
        default_factory=list,
        description="Related CVE IDs if applicable"
    )

    created_at: datetime = Field(default_factory=datetime.utcnow)

    model_config = ConfigDict(extra="forbid")


# =============================================================================
# TASK SPECIFICATION
# =============================================================================

class TaskSpec(BaseModel):
    """
    Deterministic task specification for orchestration.

    Tasks are atomic units of work that can be:
    - Tool execution (CLI scan)
    - Browser operation (Playwright workflow)
    - Validation (finding verification)
    """
    task_id: UUID
    run_id: UUID
    task_type: TaskType
    status: TaskStatus = Field(default=TaskStatus.CREATED)

    # Target specification
    asset: Optional[AssetIdentifier] = None

    # Input parameters
    input_params: Dict[str, Any] = Field(default_factory=dict)

    # Tool reference (for SCAN_* types)
    tool_name: Optional[str] = None
    tool_profile: Optional[str] = None

    # Auth context
    auth_context_id: Optional[str] = None

    # Deduplication
    dedupe_key: Optional[str] = None

    # Priority and dependencies
    priority: int = Field(default=0, ge=-100, le=100)
    depends_on: List[UUID] = Field(default_factory=list)

    # Approval
    approval_tier: ApprovalTier = Field(default=ApprovalTier.A)
    approved_by: Optional[str] = None
    approved_at: Optional[datetime] = None

    # Execution tracking
    assigned_agent_id: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    # Output
    output_artifacts: List[UUID] = Field(default_factory=list)
    error_message: Optional[str] = None

    model_config = ConfigDict(extra="forbid")


# =============================================================================
# COVERAGE METRICS
# =============================================================================

class WebCoverageMetrics(BaseModel):
    """Web application coverage tracking."""
    unique_pages_visited: int = 0
    unique_endpoints_observed: int = 0
    unique_forms_tested: int = 0
    unique_inputs_tested: int = 0
    auth_contexts_covered: int = 0

    model_config = ConfigDict(extra="forbid")


class ApiCoverageMetrics(BaseModel):
    """API coverage tracking."""
    endpoints_discovered: int = 0
    endpoints_tested: int = 0
    auth_contexts_covered: int = 0
    http_methods_tested: Dict[str, int] = Field(default_factory=dict)

    model_config = ConfigDict(extra="forbid")


class CloudCoverageMetrics(BaseModel):
    """Cloud resource coverage tracking."""
    services_inventoried: int = 0
    regions_covered: int = 0
    accounts_covered: int = 0
    misconfig_rules_evaluated: int = 0

    model_config = ConfigDict(extra="forbid")


class CoverageMetrics(BaseModel):
    """
    Aggregate coverage metrics for stop condition evaluation.

    Used by SwarmManager to:
    - Prioritize unexplored surfaces
    - Detect diminishing returns
    - Trigger graceful termination
    """
    run_id: UUID

    # Per-domain metrics
    web: WebCoverageMetrics = Field(default_factory=WebCoverageMetrics)
    api: ApiCoverageMetrics = Field(default_factory=ApiCoverageMetrics)
    cloud: CloudCoverageMetrics = Field(default_factory=CloudCoverageMetrics)

    # Finding metrics
    candidates_created: int = 0
    candidates_validated: int = 0
    candidates_rejected: int = 0
    findings_confirmed: int = 0

    # Task metrics
    tasks_completed: int = 0
    tasks_failed: int = 0
    tasks_blocked: int = 0

    # Cycle tracking (for diminishing returns)
    cycles_completed: int = 0
    new_assets_last_cycle: int = 0
    new_endpoints_last_cycle: int = 0

    # Timestamps
    updated_at: datetime = Field(default_factory=datetime.utcnow)

    model_config = ConfigDict(extra="forbid")

    def is_diminishing_returns(self, threshold_cycles: int = 2) -> bool:
        """Check if we're seeing diminishing returns."""
        if self.cycles_completed < threshold_cycles:
            return False
        return (
            self.new_assets_last_cycle == 0 and
            self.new_endpoints_last_cycle == 0
        )


# =============================================================================
# SCOPE VIOLATION EVENT
# =============================================================================

class ScopeViolation(BaseModel):
    """
    Scope violation event for audit logging.

    Emitted when any request attempts out-of-scope access.
    Triggers automatic task cancellation and manager review.
    """
    violation_id: UUID
    run_id: UUID
    policy_id: UUID

    # What was attempted
    attempted_target: str
    attempted_port: Optional[int] = None
    attempted_protocol: Optional[str] = None

    # What blocked it
    blocked_by: str = Field(description="Component that blocked (proxy, network_policy, dns)")

    # Context
    task_id: Optional[UUID] = None
    agent_id: Optional[str] = None
    tool_name: Optional[str] = None

    # Action taken
    task_cancelled: bool = False

    created_at: datetime = Field(default_factory=datetime.utcnow)

    model_config = ConfigDict(extra="forbid")


# =============================================================================
# RUN GRAPH ASSET
# =============================================================================

class RunGraphAsset(BaseModel):
    """
    Asset discovered during a run.

    Part of the RunGraph inventory for deduplication and coverage.
    """
    asset_id: UUID
    run_id: UUID
    asset_type: AssetType
    identifier: str

    # Discovery metadata
    discovered_by_task: Optional[UUID] = None
    discovered_at: datetime = Field(default_factory=datetime.utcnow)

    # Relationships
    parent_asset_id: Optional[UUID] = None

    # Testing status
    tested: bool = False
    last_tested_at: Optional[datetime] = None

    # Cloud-specific (for AWS resources)
    cloud_account: Optional[str] = None
    cloud_region: Optional[str] = None
    cloud_service: Optional[str] = None
    resource_arn: Optional[str] = None

    model_config = ConfigDict(extra="forbid")


# =============================================================================
# SSE EVENT PAYLOADS
# =============================================================================

class SwarmEventBase(BaseModel):
    """Base class for SSE event payloads."""
    run_id: UUID
    policy_id: Optional[UUID] = None
    agent_id: Optional[str] = None
    task_id: Optional[UUID] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    model_config = ConfigDict(extra="forbid")


class RunStartedEvent(SwarmEventBase):
    """Emitted when run starts."""
    event_type: str = "run.started"
    scope_summary: Dict[str, Any] = Field(default_factory=dict)


class TaskCreatedEvent(SwarmEventBase):
    """Emitted when task is created."""
    event_type: str = "task.created"
    task_type: TaskType
    priority: int = 0


class TaskCompletedEvent(SwarmEventBase):
    """Emitted when task completes."""
    event_type: str = "task.completed"
    task_type: TaskType
    status: TaskStatus
    duration_ms: Optional[int] = None
    artifacts: List[UUID] = Field(default_factory=list)


class CandidateCreatedEvent(SwarmEventBase):
    """Emitted when candidate finding is created."""
    event_type: str = "finding.candidate_created"
    candidate_id: UUID
    title: str
    category: FindingCategory
    confidence: float


class FindingValidatedEvent(SwarmEventBase):
    """Emitted when finding is validated."""
    event_type: str = "finding.validated"
    finding_id: UUID
    severity: FindingSeverity
    title: str


class ScopeViolationEvent(SwarmEventBase):
    """Emitted when scope violation detected."""
    event_type: str = "scope.violation"
    attempted_target: str
    blocked_by: str


class ApprovalRequestedEvent(SwarmEventBase):
    """Emitted when approval is required."""
    event_type: str = "approval.requested"
    approval_type: str
    description: str


class ApprovalResolvedEvent(SwarmEventBase):
    """Emitted when approval is resolved."""
    event_type: str = "approval.resolved"
    approved: bool
    resolved_by: Optional[str] = None
