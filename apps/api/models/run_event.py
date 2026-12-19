"""
RunEvent model - append-only event stream for agentic runs (SSE + audit).
"""
import uuid
from sqlalchemy import Column, DateTime, String, Text, ForeignKey, Index
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.sql import func
from apps.api.db.base import Base


class RunEvent(Base):
    __tablename__ = "run_events"
    __table_args__ = (
        Index("ix_run_events_run_ts", "run_id", "ts"),
        Index("ix_run_events_run_id", "run_id", "id"),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    run_id = Column(UUID(as_uuid=True), ForeignKey("runs.id", ondelete="CASCADE"), nullable=False, index=True)

    ts = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), index=True)

    event_type = Column("type", String(64), nullable=False)
    level = Column(String(16), nullable=True)
    source = Column(String(128), nullable=True)
    message = Column(Text, nullable=True)
    data = Column(JSONB, nullable=True)
