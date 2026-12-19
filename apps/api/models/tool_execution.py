"""
ToolExecution model - append-only tool invocation records for agentic runs.
"""
import uuid
import enum
from sqlalchemy import Column, DateTime, Integer, String, Text, Enum as SQLEnum, ForeignKey, Index
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.sql import func
from apps.api.db.base import Base


class ToolExecutionStatus(str, enum.Enum):
    REQUESTED = "REQUESTED"
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    ERROR = "ERROR"
    TIMEOUT = "TIMEOUT"
    BLOCKED = "BLOCKED"


class ToolExecution(Base):
    __tablename__ = "tool_executions"
    __table_args__ = (
        Index("ix_tool_executions_run_id", "run_id"),
        Index("ix_tool_executions_run_status", "run_id", "status"),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    run_id = Column(UUID(as_uuid=True), ForeignKey("runs.id", ondelete="CASCADE"), nullable=False)

    tool_name = Column(String(128), nullable=False, index=True)
    tool_version = Column(String(64), nullable=True)

    input = Column(JSONB, nullable=False)
    output = Column(JSONB, nullable=True)

    status = Column(SQLEnum(ToolExecutionStatus), nullable=False, default=ToolExecutionStatus.REQUESTED, index=True)
    error_detail = Column(Text, nullable=True)

    started_at = Column(DateTime(timezone=True), nullable=True)
    ended_at = Column(DateTime(timezone=True), nullable=True)
    duration_ms = Column(Integer, nullable=True)
    k8s_job_name = Column(String(255), nullable=True, index=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
