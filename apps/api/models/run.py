"""
Run model - represents an agent execution session.
MUST-FIX A: status field with CREATED, RUNNING, COMPLETED, FAILED states.
"""
from sqlalchemy import Column, String, DateTime, ForeignKey, Integer, Enum as SQLEnum, Boolean, Text
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
import uuid
import enum
from apps.api.db.base import Base
from apps.api.models.engagement_intent import EngagementIntent, IntentSource


class RunStatus(str, enum.Enum):
    """Run status enum - MUST-FIX A."""
    CREATED = "CREATED"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    BLOCKED = "BLOCKED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    ABORTED = "ABORTED"
    CANCELED = "CANCELED"
    INVALID_RUN = "INVALID_RUN"


class Run(Base):
    __tablename__ = "runs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    project_id = Column(UUID(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    scope_id = Column(UUID(as_uuid=True), ForeignKey("scopes.id", ondelete="RESTRICT"), nullable=False, index=True)

    # Tenant isolation - denormalized from project for efficient queries
    tenant_id = Column(String(255), nullable=True, index=True)

    policy_version = Column(String(50), nullable=False)

    # MUST-FIX A: Status field
    status = Column(SQLEnum(RunStatus), nullable=False, default=RunStatus.QUEUED, index=True)

    started_at = Column(DateTime(timezone=True), nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    ended_at = Column(DateTime(timezone=True), nullable=True)

    # Agentic run fields (durable loop state)
    objective = Column(Text, nullable=True)
    scope = Column(JSONB, nullable=True)
    budgets = Column(JSONB, nullable=True)
    step_count = Column(Integer, nullable=False, default=0)
    tool_call_count = Column(Integer, nullable=False, default=0)
    stop_reason = Column(Text, nullable=True)

    iteration_count = Column(Integer, nullable=False, default=0)
    max_iterations = Column(Integer, nullable=False, default=100)

    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    created_by = Column(String(255), nullable=False)

    # PHASE 2: Agent daemon tracking
    agent_started_at = Column(DateTime(timezone=True), nullable=True)

    # Run lease/claim tracking
    claimed_by = Column(String(255), nullable=True, index=True)
    claimed_at = Column(DateTime(timezone=True), nullable=True)
    lease_expires_at = Column(DateTime(timezone=True), nullable=True, index=True)

    # PHASE 3: Monitored mode + kill switch
    monitored_mode_enabled = Column(Boolean, nullable=False, default=False)
    kill_switch_armed = Column(Boolean, nullable=False, default=True)
    kill_switch_activated_at = Column(DateTime(timezone=True), nullable=True)
    monitored_rate_limit_rpm = Column(Integer, nullable=False, default=60)
    monitored_max_concurrency = Column(Integer, nullable=False, default=10)
    monitored_started_by = Column(String(255), nullable=True)
    reviewer_approval = Column(String(255), nullable=True)
    engineer_approval = Column(String(255), nullable=True)
    started_by = Column(String(255), nullable=True)

    # Soft delete
    deleted_at = Column(DateTime(timezone=True), nullable=True)

    # 15-phase lifecycle tracking
    current_phase = Column(String(50), nullable=True, index=True)
    phase_history = Column(JSONB, nullable=True)
    browser_hunting_enabled = Column(Boolean, nullable=True, default=False)

    # Activity tracking
    last_activity_at = Column(DateTime(timezone=True), nullable=True)
    deadline_at = Column(DateTime(timezone=True), nullable=True)

    # Pentest plan
    pentest_plan_json = Column(JSONB, nullable=True)

    # Run profile selector (used by dedicated orchestrator stacks, e.g. CTF_HUNTER)
    run_profile = Column(String(50), nullable=True, index=True)
    # Canonical engagement intent contract (run_profile is compatibility-only).
    # Keep as strings in orchestrator compatibility model to tolerate mixed
    # historical casing/value formats in production rows.
    engagement_intent = Column(String(64), nullable=False, default=EngagementIntent.BUG_BOUNTY.value, index=True)
    intent_source = Column(String(64), nullable=False, default=IntentSource.DEFAULT.value)
    compliance_frameworks = Column(JSONB, nullable=False, default=list)

    # Note: Relationships removed for standalone orchestrator use
    # In the full API, these are: executions, findings, manual_tasks, validation_packs
