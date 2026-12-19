"""Session event sequence allocator."""
from sqlalchemy import Column, BigInteger
from sqlalchemy.dialects.postgresql import UUID

from apps.api.db.base import Base


class SessionEventSequence(Base):
    """Tracks the last sequence number per session (run)."""

    __tablename__ = "session_event_sequences"

    session_id = Column(UUID(as_uuid=True), primary_key=True)
    last_seq = Column(BigInteger, nullable=False, default=0)

    def __repr__(self) -> str:
        return f"<SessionEventSequence session_id={self.session_id} last_seq={self.last_seq}>"
