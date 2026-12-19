"""
Swarm task model - manages queued agent tasks safely.
"""
from sqlalchemy import Column, String, DateTime, ForeignKey, Integer, Enum as SQLEnum, UniqueConstraint, Text, Float
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.sql import func
import uuid
import enum
from apps.api.db.base import Base


class SwarmTaskType(str, enum.Enum):
    # Core discovery tasks
    DISCOVER_TARGETS = "DISCOVER_TARGETS"
    ENUMERATE_HTTP = "ENUMERATE_HTTP"
    CRAWL_ENDPOINTS = "CRAWL_ENDPOINTS"
    FUZZ_PARAMS = "FUZZ_PARAMS"
    ANALYZE_EVIDENCE = "ANALYZE_EVIDENCE"
    RECON = "RECON"
    ENUM = "ENUM"
    ANALYZE = "ANALYZE"
    VALIDATE = "VALIDATE"
    WRITE_PACK = "WRITE_PACK"

    # Auth testing tasks
    AUTH_TEST = "AUTH_TEST"
    LOGIN_TEST = "LOGIN_TEST"
    SESSION_TEST = "SESSION_TEST"
    MFA_TEST = "MFA_TEST"

    # Injection testing tasks
    INJECTION_TEST = "INJECTION_TEST"
    XSS_TEST = "XSS_TEST"
    DATABASE_TEST = "DATABASE_TEST"
    COMMAND_INJECTION = "COMMAND_INJECTION"
    DOM_TEST = "DOM_TEST"

    # Access control tasks
    IDOR_TEST = "IDOR_TEST"
    ACCESS_CONTROL = "ACCESS_CONTROL"
    AUTHZ_TEST = "AUTHZ_TEST"
    PRIV_ESCALATION = "PRIV_ESCALATION"
    ROLE_TEST = "ROLE_TEST"

    # Upload/file tasks
    UPLOAD_TEST = "UPLOAD_TEST"
    FILE_INCLUSION = "FILE_INCLUSION"
    PATH_TRAVERSAL = "PATH_TRAVERSAL"

    # Infrastructure tasks
    INFRASTRUCTURE = "INFRASTRUCTURE"
    SECURITY_HEADERS = "SECURITY_HEADERS"
    TLS_TEST = "TLS_TEST"

    # Business logic tasks
    BUSINESS_LOGIC = "BUSINESS_LOGIC"
    WORKFLOW_TEST = "WORKFLOW_TEST"
    RACE_CONDITION = "RACE_CONDITION"

    # Token/session tasks
    CSRF_TEST = "CSRF_TEST"
    TOKEN_ANALYSIS = "TOKEN_ANALYSIS"
    JWT_TEST = "JWT_TEST"

    # Discovery tasks
    API_DISCOVERY = "API_DISCOVERY"
    API_FUZZ = "API_FUZZ"
    PARAM_TEST = "PARAM_TEST"
    FORM_TEST = "FORM_TEST"
    INPUT_TEST = "INPUT_TEST"
    SUBDOMAIN_ENUM = "SUBDOMAIN_ENUM"

    # Coordination tasks
    COORDINATE = "COORDINATE"
    DEDUPLICATE = "DEDUPLICATE"


class SwarmTaskStatus(str, enum.Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    DONE = "DONE"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class SwarmTask(Base):
    __tablename__ = "swarm_tasks"
    __table_args__ = (
        UniqueConstraint("run_id", "dedupe_key", name="uq_swarm_task_dedupe"),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    run_id = Column(UUID(as_uuid=True), ForeignKey("runs.id", ondelete="CASCADE"), nullable=False, index=True)
    task_type = Column(SQLEnum(SwarmTaskType), nullable=False, index=True)
    target_key = Column(String(255), nullable=False)
    objective = Column(String(2000), nullable=False)
    status = Column(SQLEnum(SwarmTaskStatus), nullable=False, default=SwarmTaskStatus.QUEUED, index=True)
    
    # Priority (lower = higher priority)
    priority = Column(Integer, nullable=False, default=100, index=True)

    # Task market metadata
    cost_estimate = Column(Float, nullable=True)
    expected_yield = Column(Float, nullable=True)
    required_capabilities = Column(JSONB, nullable=True)
    
    # Input/output JSON
    input_json = Column(JSONB, nullable=True)  # Task input parameters
    output_json = Column(JSONB, nullable=True)  # Task output/results
    
    # Task assignment
    assigned_agent_id = Column(String(255), nullable=True, index=True)
    locked_by_agent_id = Column(String(255), nullable=True, index=True)
    locked_at = Column(DateTime(timezone=True), nullable=True)

    # Specialized role targeting (tasks can target specific roles)
    target_role = Column(String(50), nullable=True, index=True)
    
    # Timing
    started_at = Column(DateTime(timezone=True), nullable=True)
    finished_at = Column(DateTime(timezone=True), nullable=True)
    
    # Retry and error handling
    attempts = Column(Integer, nullable=False, default=0)
    error_text = Column(Text, nullable=True)
    
    # Dedupe
    dedupe_key = Column(String(255), nullable=False, index=True)
    
    # Task completion data
    summary = Column(Text, nullable=True)  # Task completion summary
    referenced_evidence_ids = Column(JSONB, nullable=True)  # Array of evidence UUIDs referenced by this task
    proposals_created = Column(Integer, nullable=False, default=0)  # Number of ActionSpecs created
    
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
