"""Canonical session event model for client-facing replay and streaming."""
from sqlalchemy import Column, DateTime, String, Boolean, BigInteger, Index
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.sql import func, text

from apps.api.db.base import Base


class SessionEvent(Base):
    """Append-only event log per session (run)."""

    __tablename__ = "session_events"

    id = Column(UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()"))
    session_id = Column(UUID(as_uuid=True), nullable=False, index=True)
    run_id = Column(UUID(as_uuid=True), nullable=False, index=True)
    tenant_id = Column(String(255), nullable=False, index=True)
    sequence_number = Column(BigInteger, nullable=False)
    ts = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    event_type = Column(String(128), nullable=False)
    severity = Column(String(16), nullable=False, default="INFO")
    payload = Column(JSONB, nullable=True)
    redaction_applied = Column(Boolean, nullable=False, default=True)
    actor = Column(String(128), nullable=True)
    trace_id = Column(String(64), nullable=True)
    span_id = Column(String(64), nullable=True)

    __table_args__ = (
        Index("ix_session_events_tenant_session_seq", "tenant_id", "session_id", "sequence_number"),
        Index("ix_session_events_session_seq", "session_id", "sequence_number"),
        Index("ix_session_events_session_type", "session_id", "event_type"),
        Index("ix_session_events_session_ts", "session_id", "ts"),
    )

    def __repr__(self) -> str:
        return f"<SessionEvent session_id={self.session_id} seq={self.sequence_number} type={self.event_type}>"
