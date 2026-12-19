"""
Configuration management using Pydantic Settings.
"""
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # API
    PORT: int = 8000

    # Database
    DATABASE_URL: Optional[str] = None

    # Redis
    REDIS_URL: Optional[str] = None

    # MinIO/S3
    MINIO_ENDPOINT: Optional[str] = None
    MINIO_ACCESS_KEY: Optional[str] = None
    MINIO_SECRET_KEY: Optional[str] = None
    MINIO_BUCKET: Optional[str] = None

    # LLM Providers
    SF_LLM_PROVIDER: Optional[str] = None  # ollama, openai, anthropic, gemini, perplexity
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_MODEL: Optional[str] = None
    OPENAI_BASE_URL: Optional[str] = None
    ANTHROPIC_API_KEY: Optional[str] = None
    ANTHROPIC_MODEL: Optional[str] = None
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_MODEL: Optional[str] = None
    PERPLEXITY_API_KEY: Optional[str] = None
    PERPLEXITY_MODEL: Optional[str] = None
    # Ollama (local)
    SF_OLLAMA_URL: Optional[str] = None
    SF_LOCAL_LLM_MODEL: Optional[str] = None
    SF_OLLAMA_TIMEOUT: float = 90.0

    # Security (required in production, optional for development)
    POLICY_SIGNING_SECRET: str = "CHANGE_ME_IN_PRODUCTION_USE_RANDOM_STRING"
    SECRET_KEY: str = "CHANGE_ME_IN_PRODUCTION_USE_RANDOM_STRING"

    # Logging
    LOG_LEVEL: str = "INFO"

    # Worker Configuration
    WORKER_POLL_INTERVAL_SEC: int = 5
    WORKER_TIMEOUT_SEC: int = 30
    WORKER_MAX_OUTPUT_KB: int = 50

    # Agent Configuration
    AGENT_MAX_ITERATIONS: int = 100
    AGENT_CHECKPOINT_INTERVAL: int = 5

    # Control Plane URL (used by agents/workers when not explicitly provided)
    CONTROL_PLANE_API_URL: Optional[str] = None

    # Observability / Metrics
    WORKER_METRICS_PORT: int = 9101
    REDIS_STREAM_CONTROL_PLANE: str = "control_plane_events"
    REDIS_STREAM_AGENT: str = "agent_events"
    REDIS_STREAM_WORKER: str = "worker_events"
    REDIS_STREAM_CONTROL_PLANE_GROUP: str = "agent_group"
    REDIS_STREAM_AGENT_GROUP: str = "worker_group"
    REDIS_STREAM_WORKER_GROUP: str = "control_plane_group"
    REDIS_METRICS_INTERVAL_SEC: int = 15

    class Config:
        env_file = ".env"
        case_sensitive = True


# Singleton instance
settings = Settings()

# Only warn about default secrets in development (not in Railway/production)
# Railway will have these set, so we don't need to spam warnings
import os
is_development = os.getenv("ENVIRONMENT", "").lower() in ["dev", "development", "local"]
if is_development and (settings.SECRET_KEY == "CHANGE_ME_IN_PRODUCTION_USE_RANDOM_STRING" or \
   settings.POLICY_SIGNING_SECRET == "CHANGE_ME_IN_PRODUCTION_USE_RANDOM_STRING"):
    import warnings
    warnings.warn(
        "⚠️  SECURITY WARNING: Using default SECRET_KEY and POLICY_SIGNING_SECRET! "
        "Set these environment variables in production. "
        "Generate with: openssl rand -hex 32",
        UserWarning
    )
