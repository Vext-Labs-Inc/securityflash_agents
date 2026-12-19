"""
Swarm budget model - enforces limits for multi-agent coordination.
"""
from sqlalchemy import Column, Integer, DateTime, ForeignKey
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.sql import func
import uuid
from apps.api.db.base import Base


class SwarmBudget(Base):
    __tablename__ = "swarm_budgets"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    run_id = Column(UUID(as_uuid=True), ForeignKey("runs.id", ondelete="CASCADE"), nullable=False, unique=True, index=True)
    
    # Swarm concurrency and limits
    max_concurrent_tasks = Column(Integer, nullable=False, default=70)  # 70+ concurrent agents
    max_action_specs_total = Column(Integer, nullable=False, default=250)  # Total ActionSpecs limit
    max_action_specs_per_cycle = Column(Integer, nullable=False, default=5)  # Per cycle limit
    max_llm_calls_per_minute = Column(Integer, nullable=False, default=60)  # LLM rate limit
    max_runtime_minutes = Column(Integer, nullable=False, default=90)  # Max run time
    
    # Legacy fields (kept for compatibility)
    max_tasks_total = Column(Integer, nullable=False, default=500)  # Total tasks limit
    max_tasks_running = Column(Integer, nullable=False, default=70)  # Running tasks (same as max_concurrent_tasks)
    max_requests_total = Column(Integer, nullable=False, default=5000)
    max_requests_per_minute = Column(Integer, nullable=False, default=120)
    tokens_budget = Column(Integer, nullable=False, default=0)
    
    # Usage tracking
    used_tasks = Column(Integer, nullable=False, default=0)
    used_requests = Column(Integer, nullable=False, default=0)
    used_tokens = Column(Integer, nullable=False, default=0)
    used_action_specs = Column(Integer, nullable=False, default=0)  # Track ActionSpecs created
    used_llm_calls_last_minute = Column(Integer, nullable=False, default=0)  # For rate limiting
    
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
