"""
Database session management.
"""
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from typing import Generator
from apps.api.core.config import settings

# Convert asyncpg URL to psycopg2 for sync SQLAlchemy operations
import os

# Log database connection info (redact password)
import logging
db_logger = logging.getLogger(__name__)

# Use DATABASE_URL from environment (Railway provides this)
# Do NOT hardcode postgres.railway.internal or any specific hostname
raw_db_url = os.getenv("DATABASE_URL")
if not raw_db_url:
    # Fallback to settings or local dev default
    raw_db_url = settings.DATABASE_URL or "postgresql://postgres:postgres@localhost:5432/securityflash"
    db_logger.warning("DATABASE_URL not set in environment, using fallback")

# Normalize the URL format (convert asyncpg to psycopg2)
database_url = str(raw_db_url).replace("postgresql+asyncpg://", "postgresql+psycopg2://")
database_url = database_url.replace("postgres://", "postgresql+psycopg2://")
if not database_url.startswith("postgresql"):
    database_url = "postgresql+psycopg2://" + database_url.split("://", 1)[1] if "://" in database_url else database_url

# Handle SSL for AWS RDS (production) or Railway public URLs
# Skip SSL for local dev (localhost, 127.0.0.1) and Docker Compose
is_local_db = any(host in database_url for host in ["localhost", "127.0.0.1", "@postgres:"])
if not is_local_db and "sslmode" not in database_url:
    if "?" not in database_url:
        database_url += "?sslmode=require"
    else:
        database_url += "&sslmode=require"

# Validate connection at module load time (after engine is created)
def _validate_db_connection():
    """Validate database connection and log connection info."""
    if database_url:
        # Extract hostname for logging (without credentials)
        try:
            from urllib.parse import urlparse
            parsed = urlparse(database_url)
            hostname = parsed.hostname or "unknown"
            db_logger.info(f"Database connection configured: host={hostname}, database={parsed.path.lstrip('/')}")
        except Exception:
            db_logger.info(f"Database URL configured (hostname redacted)")
        
        # Test connection (will be done after engine creation)
        # We'll call this after engine is created

# Create engine with Railway-optimized settings
engine = create_engine(
    database_url,
    pool_pre_ping=True,  # Verify connections before using
    pool_size=10,
    max_overflow=20,
    pool_recycle=3600,  # Recycle connections after 1 hour
    echo=False
)

# Validate connection after engine creation
try:
    from sqlalchemy import text
    test_conn = engine.connect()
    test_conn.execute(text("SELECT 1"))
    test_conn.close()
    db_logger.info("✅ Database connection successful")
except Exception as e:
    db_logger.warning(f"Could not validate database connection at import time: {e}")
    db_logger.warning("   Connection will be validated on first use")

# Create session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator[Session, None, None]:
    """
    Dependency for FastAPI routes to get database session.

    Usage:
        @app.get("/items")
        def read_items(db: Session = Depends(get_db)):
            ...
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
