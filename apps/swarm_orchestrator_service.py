"""
Swarm Orchestrator Service - runs as a background service to dispatch tasks.
"""
import logging
import time
import os
from sqlalchemy.orm import Session
from apps.api.db.session import SessionLocal
from apps.agents.swarm.orchestrator import SwarmOrchestratorEnhanced
from apps.api.models.run import Run, RunStatus
# Import Execution to ensure Run relationship can resolve
from apps.api.models.execution import Execution

logger = logging.getLogger(__name__)


class SwarmOrchestratorService:
    """
    Background service that periodically dispatches tasks to agent workers.
    Runs in a separate process/container.
    """

    def __init__(self, poll_interval: int = 5):
        self.poll_interval = poll_interval
        self.running = False

    def run(self):
        """Main orchestrator loop."""
        self.running = True
        logger.info("Swarm Orchestrator Service starting...")

        db = SessionLocal()
        orchestrator = SwarmOrchestratorEnhanced(db=db)

        try:
            while self.running:
                try:
                    # Get all active runs
                    active_runs = db.query(Run).filter(
                        Run.status == RunStatus.RUNNING
                    ).all()

                    for run in active_runs:
                        # Check kill switch
                        if run.kill_switch_activated_at or run.status == RunStatus.ABORTED:
                            continue

                        # Note: Tasks are claimed atomically by agents using claim_task_atomic()
                        # This service just monitors and can perform cleanup/maintenance tasks
                        # Agents handle their own task claiming in parallel
                        
                        # Log status for monitoring
                        from apps.api.models.swarm_task import SwarmTask, SwarmTaskStatus
                        queued = db.query(SwarmTask).filter(
                            SwarmTask.run_id == run.id,
                            SwarmTask.status == SwarmTaskStatus.QUEUED
                        ).count()
                        running = db.query(SwarmTask).filter(
                            SwarmTask.run_id == run.id,
                            SwarmTask.status == SwarmTaskStatus.RUNNING
                        ).count()
                        
                        if queued > 0 or running > 0:
                            logger.debug(f"Run {run.id}: {queued} queued, {running} running tasks")

                except Exception as e:
                    logger.error(f"Error in orchestrator loop: {e}", exc_info=True)

                time.sleep(self.poll_interval)

        except KeyboardInterrupt:
            logger.info("Swarm Orchestrator Service interrupted")
        finally:
            db.close()
            logger.info("Swarm Orchestrator Service stopped")

    def stop(self):
        """Stop the orchestrator."""
        self.running = False


def main():
    """Entry point for swarm orchestrator service."""
    poll_interval = int(os.getenv("VEXT_SWARM_ORCHESTRATOR_POLL_INTERVAL", "5"))
    service = SwarmOrchestratorService(poll_interval=poll_interval)
    service.run()


if __name__ == "__main__":
    main()
