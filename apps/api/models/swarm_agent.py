"""
Swarm agent model - tracks agent worker instances.
"""
from sqlalchemy import Column, String, DateTime, ForeignKey, Integer, Enum as SQLEnum, Float
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.sql import func
import uuid
import enum
from apps.api.db.base import Base


class SwarmAgentStatus(str, enum.Enum):
    """Agent worker status."""
    IDLE = "IDLE"
    WORKING = "WORKING"
    ERROR = "ERROR"
    STOPPED = "STOPPED"


class SwarmAgent(Base):
    __tablename__ = "swarm_agents"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    run_id = Column(UUID(as_uuid=True), ForeignKey("runs.id", ondelete="CASCADE"), nullable=False, index=True)
    
    agent_id = Column(String(255), nullable=False, index=True)  # Unique agent identifier
    status = Column(SQLEnum(SwarmAgentStatus), nullable=False, default=SwarmAgentStatus.IDLE, index=True)

    # Specialized agent role (AUTH_LOGIN, API_HUNTER, etc.)
    role = Column(String(50), nullable=True, index=True)
    role_config = Column(JSONB, nullable=True)  # Role-specific configuration overrides
    attacker_number = Column(Integer, nullable=True)  # 1-15 for display in UI
    
    current_task_id = Column(UUID(as_uuid=True), ForeignKey("swarm_tasks.id", ondelete="SET NULL"), nullable=True)
    
    # Metrics (also stored in stats_json for detailed tracking)
    tasks_completed = Column(Integer, nullable=False, default=0)
    proposals_created = Column(Integer, nullable=False, default=0)
    llm_calls_made = Column(Integer, nullable=False, default=0)
    last_error = Column(String(2000), nullable=True)
    
    # Detailed stats in JSONB
    stats_json = Column(JSONB, nullable=True)  # Detailed stats: {tasks_by_type: {}, llm_latency_ms: [], errors: []}

    # Utility tracking (reward/penalty)
    utility_score = Column(Float, nullable=False, default=0.0)
    utility_breakdown = Column(JSONB, nullable=True)
    
    # Agent metadata (using agent_metadata to avoid SQLAlchemy reserved name conflict)
    agent_metadata = Column(JSONB, nullable=True)  # Additional agent info (hostname, version, etc.)
    
    last_heartbeat_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    
    # Add name field for better identification
    name = Column(String(255), nullable=True)  # Human-readable agent name
