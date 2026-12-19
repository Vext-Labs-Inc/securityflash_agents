"""
Project model - represents a penetration testing engagement.
"""
from sqlalchemy import Column, String, DateTime, Text, Boolean, Integer
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.sql import func
import uuid
from apps.api.db.base import Base


class Project(Base):
    __tablename__ = "projects"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name = Column(String(255), nullable=False)
    customer_id = Column(String(255), nullable=False, index=True)
    primary_target_url = Column(String(500), nullable=True)  # Used to prefill first scope
    target_url = Column(String(500), nullable=True)  # Primary engagement target (V2 UI requirement)
    status = Column(String(50), nullable=False, default="active")
    start_date = Column(DateTime(timezone=True), nullable=True)
    end_date = Column(DateTime(timezone=True), nullable=True)
    rules_of_engagement = Column(Text, nullable=True)
    continuous_monitoring_enabled = Column(Boolean, nullable=False, default=False)
    is_system = Column(Boolean, nullable=False, default=False, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    created_by = Column(String(255), nullable=False)
    deleted_at = Column(DateTime(timezone=True), nullable=True)

    # Runtime configuration
    # Default max runtime for runs in this project (in minutes)
    # NULL = use system default (60 minutes)
    default_max_runtime_minutes = Column(Integer, nullable=True, default=60)

    # Maximum allowed runtime (in minutes)
    # NULL = unlimited (for bug bounty continuous hunting)
    max_runtime_minutes = Column(Integer, nullable=True)
