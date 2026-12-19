"""
SecurityFlash Agent Runtime.

Uses swarm agent worker system for multi-agent execution.
"""
import sys
import logging
from apps.agents.swarm.agent_worker import AgentWorkerEnhanced, main as swarm_main

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("agent")


def main():
    """
    Agent runtime entrypoint.

    Usage:
        python -m apps.agents.runner auto  # Auto-discover active runs
        python -m apps.agents.runner <run_id> [agent_id]  # Specific run

    Examples:
        python -m apps.agents.runner auto
        python -m apps.agents.runner 550e8400-e29b-41d4-a716-446655440000
    """
    logger.info("=" * 80)
    logger.info("SecurityFlash Agent Runtime (Swarm)")
    logger.info("=" * 80)
    logger.info("CRITICAL: Agent NEVER executes tools (workers do this)")
    logger.info("=" * 80)

    # Delegate to swarm agent worker main
    swarm_main()


if __name__ == "__main__":
    main()

