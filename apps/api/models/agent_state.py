"""
AgentState model - durable agentic loop state for a run.
"""
from sqlalchemy import Column, DateTime, ForeignKey, Text
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.sql import func, text
from apps.api.db.base import Base


class AgentState(Base):
    __tablename__ = "agent_state"

    run_id = Column(UUID(as_uuid=True), ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True)

    hypotheses = Column(JSONB, nullable=False, server_default=text("'[]'::jsonb"))
    plan = Column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    todo_queue = Column(JSONB, nullable=False, server_default=text("'[]'::jsonb"))
    completed_actions = Column(JSONB, nullable=False, server_default=text("'[]'::jsonb"))

    notes = Column(Text, nullable=True)
    last_observation = Column(JSONB, nullable=True)

    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
