#!/usr/bin/env python3
"""
VEXT Agents Service Entrypoint

This service runs the agent workforce:
- Swarm agent workers that discover and process runs
- Tool execution workers
- Virtual environment management (future)

CRITICAL: Uses internal K8s service networking only (CONTROL_PLANE_INTERNAL_URL).
Requires INTERNAL_SERVICE_TOKEN for authentication.

Usage:
    python entrypoint.py
"""
import os
import sys
import logging
import time
import uuid
from datetime import datetime

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s',
    stream=sys.stdout
)
logger = logging.getLogger(__name__)

# Track startup time
STARTUP_TIME = datetime.utcnow()

# Global agent service ID (unique per instance)
AGENT_SERVICE_ID = f"agents-service-{uuid.uuid4().hex[:8]}"


def validate_environment():
    """
    Validate required environment variables.
    
    REQUIRED:
    - CONTROL_PLANE_INTERNAL_URL: Internal K8s service URL (e.g., http://vext-api.vext.svc.cluster.local:8000)
    - INTERNAL_SERVICE_TOKEN: Token for authenticating with control plane

    OPTIONAL (warn if set):
    - CONTROL_PLANE_API_URL: Will be ignored (use internal URL for security)
    """
    required_vars = {
        "CONTROL_PLANE_INTERNAL_URL": os.getenv("CONTROL_PLANE_INTERNAL_URL"),
        "INTERNAL_SERVICE_TOKEN": os.getenv("INTERNAL_SERVICE_TOKEN")
    }
    
    missing = [var for var, value in required_vars.items() if not value]
    if missing:
        logger.error("=" * 80)
        logger.error("❌ MISSING REQUIRED ENVIRONMENT VARIABLES:")
        for var in missing:
            logger.error(f"   - {var}")
        logger.error("")
        logger.error("This service requires:")
        logger.error("  CONTROL_PLANE_INTERNAL_URL: Internal K8s service URL")
        logger.error("    Example: http://vext-api.vext.svc.cluster.local:8000")
        logger.error("  INTERNAL_SERVICE_TOKEN: Token for control plane authentication")
        logger.error("    Must match the token configured in the control plane service")
        logger.error("=" * 80)
        sys.exit(1)
    
    # Warn if public URL is set (but don't fail)
    public_url = os.getenv("CONTROL_PLANE_API_URL", "")
    if public_url:
        logger.warning("=" * 80)
        logger.warning("⚠️  CONTROL_PLANE_API_URL is set but will be IGNORED")
        logger.warning("   This service uses CONTROL_PLANE_INTERNAL_URL for security")
        logger.warning("   Public URLs are not used to ensure internal networking")
        logger.warning("=" * 80)
    
    logger.info("✅ All required environment variables are set")


def register_agent_service(control_plane_client):
    """
    Register this agent service instance with the control plane.
    
    Args:
        control_plane_client: Initialized ControlPlaneClient
        
    Returns:
        Registration response
    """
    try:
        logger.info("=" * 80)
        logger.info("Registering agent service with control plane...")
        logger.info(f"  agent_service_id: {AGENT_SERVICE_ID}")
        logger.info(f"  control_plane_url: {control_plane_client.base_url}")
        logger.info("=" * 80)
        
        capabilities = {
            "swarm_size": int(os.getenv("VEXT_SWARM_SIZE", "10")),
            "max_llm_calls_per_minute": int(os.getenv("VEXT_MAX_LLM_CALLS_PER_MINUTE", "60")),
            "llm_provider": os.getenv("VEXT_LLM_PROVIDER", "openai"),
            "supports_queued_runs": True,
            "supports_running_runs": True
        }
        
        result = control_plane_client.register_agent_service(
            agent_service_id=AGENT_SERVICE_ID,
            capabilities=capabilities,
            hostname=os.getenv("HOSTNAME", "agents-service"),
            version=os.getenv("VEXT_VERSION", "1.0.0")
        )
        
        logger.info("✅ Agent service registered successfully")
        logger.info(f"  registered_at: {result.get('registered_at')}")
        logger.info(f"  status: {result.get('status')}")
        
        return result
        
    except Exception as e:
        logger.error("=" * 80)
        logger.error(f"❌ Failed to register agent service: {e}")
        logger.error("   This is a critical error - service cannot continue")
        logger.error("   Check:")
        logger.error("     1. CONTROL_PLANE_INTERNAL_URL is correct")
        logger.error("     2. Control plane service is running")
        logger.error("     3. INTERNAL_SERVICE_TOKEN matches control plane")
        logger.error("=" * 80)
        raise


def start_agent_worker(control_plane_client):
    """Start the swarm agent worker in auto-discovery mode (HTTP-only, no DB)."""
    logger.info("=" * 80)
    logger.info("VEXT Agents Service - HTTP-Only Mode")
    logger.info("=" * 80)
    logger.info("Starting swarm agent worker in auto-discovery mode...")
    logger.info(f"  agent_service_id: {AGENT_SERVICE_ID}")
    logger.info(f"  control_plane_url: {control_plane_client.base_url}")
    logger.info("  mode: HTTP-ONLY (no direct database access)")
    logger.info("=" * 80)
    
    # Import HTTP-only agent worker
    try:
        from apps.swarm.agent_worker_http import main as agent_worker_main
        logger.info("✅ Successfully imported HTTP-only agent worker")
    except ImportError as e:
        logger.error(f"❌ Failed to import agent worker: {e}", exc_info=True)
        sys.exit(1)
    
    # Set up sys.argv for "auto" mode
    original_argv = sys.argv
    sys.argv = ["agent_worker_http", "auto"]
    
    try:
        logger.info("Starting agent worker main loop (HTTP-only)...")
        agent_worker_main()
    except KeyboardInterrupt:
        logger.info("Agent worker interrupted")
    except Exception as e:
        logger.error(f"❌ Agent worker failed: {e}", exc_info=True)
        import traceback
        logger.error(f"Full traceback:\n{traceback.format_exc()}")
        sys.exit(1)
    finally:
        sys.argv = original_argv


def main():
    """Main entrypoint."""
    logger.info("=" * 80)
    logger.info("VEXT Agents Service Starting")
    logger.info(f"  Started at: {STARTUP_TIME.isoformat()}")
    logger.info(f"  agent_service_id: {AGENT_SERVICE_ID}")
    logger.info("=" * 80)
    
    # Validate environment (fail fast if misconfigured)
    validate_environment()
    
    # Log configuration (mask secrets)
    internal_url = os.getenv("CONTROL_PLANE_INTERNAL_URL", "")
    swarm_size = os.getenv("VEXT_SWARM_SIZE", "10")
    internal_token_set = "yes" if os.getenv("INTERNAL_SERVICE_TOKEN") else "no"
    llm_provider = os.getenv("VEXT_LLM_PROVIDER", "openai")
    max_llm_calls = os.getenv("VEXT_MAX_LLM_CALLS_PER_MINUTE", "60")
    
    logger.info("=" * 80)
    logger.info("Configuration:")
    logger.info(f"  CONTROL_PLANE_INTERNAL_URL: {internal_url}")
    logger.info(f"  INTERNAL_SERVICE_TOKEN: {internal_token_set}")
    logger.info(f"  VEXT_SWARM_SIZE: {swarm_size}")
    logger.info(f"  VEXT_LLM_PROVIDER: {llm_provider}")
    logger.info(f"  VEXT_MAX_LLM_CALLS_PER_MINUTE: {max_llm_calls}")
    logger.info(f"  AGENT_SERVICE_ID: {AGENT_SERVICE_ID}")
    logger.info("=" * 80)
    logger.info("✅ All required environment variables validated")
    logger.info("=" * 80)
    
    # Initialize control plane client (will fail fast if misconfigured)
    try:
        from apps.clients.control_plane_client import ControlPlaneClient
        control_plane_client = ControlPlaneClient()
        logger.info("=" * 80)
        logger.info("✅ Control plane client initialized")
        logger.info(f"   base_url: {control_plane_client.base_url}")
        logger.info("   authentication: X-Internal-Token header configured")
        logger.info("=" * 80)
    except ValueError as e:
        # This is raised when env vars are missing
        logger.error("=" * 80)
        logger.error(f"❌ Failed to initialize control plane client: {e}")
        logger.error("")
        logger.error("REQUIRED ENVIRONMENT VARIABLES:")
        logger.error("  CONTROL_PLANE_INTERNAL_URL: Internal K8s service URL")
        logger.error("    Example: http://vext-api.vext.svc.cluster.local:8000")
        logger.error("  INTERNAL_SERVICE_TOKEN: Token for control plane authentication")
        logger.error("    Must match the token configured in the control plane service")
        logger.error("")
        logger.error("ACTION: Set these variables in the K8s deployment and redeploy")
        logger.error("=" * 80)
        sys.exit(1)
    except Exception as e:
        logger.error("=" * 80)
        logger.error(f"❌ Failed to initialize control plane client: {e}")
        logger.error("   Check CONTROL_PLANE_INTERNAL_URL and INTERNAL_SERVICE_TOKEN")
        logger.error("=" * 80)
        sys.exit(1)
    
    # Set AGENT_SERVICE_ID in environment for agent workers to use
    os.environ["AGENT_SERVICE_ID"] = AGENT_SERVICE_ID
    
    # Register agent service with control plane
    try:
        registration_result = register_agent_service(control_plane_client)
        logger.info("=" * 80)
        logger.info("✅ Agent service registration successful")
        logger.info(f"   registered_at: {registration_result.get('registered_at')}")
        logger.info(f"   status: {registration_result.get('status')}")
        logger.info("=" * 80)
    except Exception as e:
        logger.error("=" * 80)
        logger.error(f"❌ Agent service registration failed: {e}")
        logger.error("   Service cannot continue without registration")
        logger.error("   Check:")
        logger.error("     1. Control plane service is running")
        logger.error("     2. CONTROL_PLANE_INTERNAL_URL is correct")
        logger.error("     3. INTERNAL_SERVICE_TOKEN matches control plane")
        logger.error("=" * 80)
        sys.exit(1)
    
    # Start agent worker (HTTP-only, no DB)
    logger.info("=" * 80)
    logger.info("Starting agent worker loop...")
    logger.info("   - Polling for QUEUED/RUNNING runs via HTTP")
    logger.info("   - Claiming runs and tasks via HTTP")
    logger.info("   - Sending heartbeats via HTTP")
    logger.info("   - Creating ActionSpecs via HTTP")
    logger.info("   - NO direct database access")
    logger.info("=" * 80)
    start_agent_worker(control_plane_client)


if __name__ == "__main__":
    main()
