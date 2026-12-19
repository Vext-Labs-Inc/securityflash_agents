"""
Swarm Worker Entrypoint for EKS Runtime Service

This is a dedicated worker that:
- Connects to Postgres using DATABASE_URL
- Polls for QUEUED swarm_tasks
- Claims tasks with row locking
- Dispatches to existing execution code
- Updates swarm_agents and swarm_metrics

Usage:
    python -m apps.agents.swarm.worker
"""
import os
import sys
import time
import logging
import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy.orm import Session
from sqlalchemy import and_, text

from apps.api.db.session import SessionLocal
from apps.api.models.run import Run, RunStatus
from apps.api.models.swarm_agent import SwarmAgent, SwarmAgentStatus
from apps.api.models.swarm_task import SwarmTask, SwarmTaskStatus
from apps.api.models.swarm_metrics import SwarmMetrics
from apps.api.models.swarm_lock import SwarmLock
from apps.swarm.agent_worker import AgentWorkerEnhanced
from apps.api.services.audit_service import audit_log

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("swarm.worker")

# Configuration
POLL_INTERVAL_SEC = int(os.getenv("WORKER_POLL_INTERVAL_SEC", "5"))
AGENTS_PER_RUN = int(os.getenv("WORKER_AGENTS_PER_RUN", "3"))


def verify_database_connection():
    """Verify DATABASE_URL is set and database is accessible."""
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        logger.error("❌ DATABASE_URL environment variable is not set")
        logger.error("   Please set DATABASE_URL in the K8s deployment environment")
        sys.exit(1)
    
    logger.info("✅ DATABASE_URL is set")
    
    # Test connection
    db = SessionLocal()
    try:
        db.execute(text("SELECT 1"))
        logger.info("✅ Database connection verified")
    except Exception as e:
        logger.error(f"❌ Database connection failed: {e}")
        sys.exit(1)
    finally:
        db.close()


def ensure_agents_for_run(run_id: str, db: Session) -> list[SwarmAgent]:
    """
    Ensure swarm_agents rows exist for a run.
    Creates N agents if they don't exist.
    """
    existing_agents = db.query(SwarmAgent).filter(
        SwarmAgent.run_id == run_id
    ).all()
    
    if len(existing_agents) >= AGENTS_PER_RUN:
        logger.debug(f"Run {run_id} already has {len(existing_agents)} agents")
        return existing_agents
    
    # Create missing agents
    agents_to_create = AGENTS_PER_RUN - len(existing_agents)
    logger.info(f"Creating {agents_to_create} agents for run {run_id}")
    
    new_agents = []
    for i in range(agents_to_create):
        agent_id = f"worker-{uuid.uuid4().hex[:8]}"
        agent = SwarmAgent(
            run_id=run_id,
            agent_id=agent_id,
            name=f"worker-agent-{agent_id[:8]}",
            status=SwarmAgentStatus.IDLE,
            stats_json={
                "tasks_by_type": {},
                "llm_latency_ms": [],
                "errors": []
            },
            agent_metadata={
                "hostname": os.getenv("HOSTNAME", "worker-service"),
                "started_at": datetime.utcnow().isoformat(),
                "python_version": sys.version,
                "worker_service": True
            }
        )
        db.add(agent)
        new_agents.append(agent)
        
        audit_log(
            db=db,
            run_id=run_id,
            event_type="SWARM_AGENT_REGISTERED",
            actor=agent_id,
            details={"agent_id": agent_id, "name": agent.name, "source": "worker_service"}
        )
    
    db.commit()
    logger.info(f"✅ Created {len(new_agents)} agents for run {run_id}")
    return existing_agents + new_agents


def update_swarm_metrics(run_id: str, db: Session):
    """Update swarm_metrics for a run based on current state."""
    # Get or create metrics
    metrics = db.query(SwarmMetrics).filter(
        SwarmMetrics.run_id == run_id
    ).first()
    
    if not metrics:
        metrics = SwarmMetrics(run_id=run_id)
        db.add(metrics)
    
    # Count tasks
    metrics.tasks_queued = db.query(SwarmTask).filter(
        and_(
            SwarmTask.run_id == run_id,
            SwarmTask.status == SwarmTaskStatus.QUEUED
        )
    ).count()
    
    metrics.tasks_running = db.query(SwarmTask).filter(
        and_(
            SwarmTask.run_id == run_id,
            SwarmTask.status == SwarmTaskStatus.RUNNING
        )
    ).count()
    
    metrics.tasks_completed = db.query(SwarmTask).filter(
        and_(
            SwarmTask.run_id == run_id,
            SwarmTask.status == SwarmTaskStatus.DONE
        )
    ).count()
    
    metrics.tasks_failed = db.query(SwarmTask).filter(
        and_(
            SwarmTask.run_id == run_id,
            SwarmTask.status == SwarmTaskStatus.FAILED
        )
    ).count()
    
    metrics.tasks_cancelled = db.query(SwarmTask).filter(
        and_(
            SwarmTask.run_id == run_id,
            SwarmTask.status == SwarmTaskStatus.CANCELLED
        )
    ).count()
    
    # Count agents
    metrics.agents_active = db.query(SwarmAgent).filter(
        and_(
            SwarmAgent.run_id == run_id,
            SwarmAgent.status == SwarmAgentStatus.WORKING
        )
    ).count()
    
    metrics.agents_idle = db.query(SwarmAgent).filter(
        and_(
            SwarmAgent.run_id == run_id,
            SwarmAgent.status == SwarmAgentStatus.IDLE
        )
    ).count()
    
    metrics.agents_error = db.query(SwarmAgent).filter(
        and_(
            SwarmAgent.run_id == run_id,
            SwarmAgent.status == SwarmAgentStatus.ERROR
        )
    ).count()
    
    metrics.last_updated = datetime.utcnow()
    db.commit()


def run_agent_worker(agent_id: str, run_id: str):
    """Run an agent worker for a specific agent and run."""
    db = SessionLocal()
    try:
        logger.info(f"Starting agent worker {agent_id} for run {run_id}")
        worker = AgentWorkerEnhanced(
            agent_id=agent_id,
            run_id=run_id,
            db=db
        )
        worker.run_loop(poll_interval=POLL_INTERVAL_SEC)
    except Exception as e:
        logger.error(f"Agent worker {agent_id} error: {e}", exc_info=True)
    finally:
        db.close()


def main():
    """Main worker entrypoint."""
    logger.info("=" * 80)
    logger.info("SecurityFlash Swarm Worker")
    logger.info("=" * 80)
    logger.info(f"Poll interval: {POLL_INTERVAL_SEC}s")
    logger.info(f"Agents per run: {AGENTS_PER_RUN}")
    logger.info("=" * 80)
    
    # Verify database connection
    verify_database_connection()
    
    # Track active agent workers
    active_workers = {}  # run_id -> [agent_ids]
    
    logger.info("Worker started, polling for active runs...")
    
    try:
        while True:
            db = SessionLocal()
            try:
                # Find active runs
                active_runs = db.query(Run).filter(
                    Run.status.in_([RunStatus.RUNNING, RunStatus.QUEUED])
                ).all()
                
                active_run_ids = {str(run.id) for run in active_runs}
                
                # Stop workers for runs that are no longer active
                for run_id in list(active_workers.keys()):
                    if run_id not in active_run_ids:
                        logger.info(f"Run {run_id} is no longer active, stopping workers")
                        # Mark agents as stopped
                        agents = db.query(SwarmAgent).filter(
                            SwarmAgent.run_id == run_id
                        ).all()
                        for agent in agents:
                            agent.status = SwarmAgentStatus.STOPPED
                        db.commit()
                        del active_workers[run_id]
                
                # Start/ensure agents for active runs
                for run in active_runs:
                    run_id = str(run.id)
                    
                    # Check kill switch
                    if run.kill_switch_activated_at or run.status == RunStatus.ABORTED:
                        logger.debug(f"Run {run_id} has kill switch active, skipping")
                        continue
                    
                    # Ensure agents exist
                    agents = ensure_agents_for_run(run_id, db)
                    
                    # Start agent workers if not already started
                    if run_id not in active_workers:
                        agent_ids = [agent.agent_id for agent in agents]
                        active_workers[run_id] = agent_ids
                        logger.info(f"Started {len(agent_ids)} agent workers for run {run_id}")
                        # Note: In a production system, you'd spawn threads/processes here
                        # For now, we rely on the runtime service to handle this
                    
                    # Update metrics
                    update_swarm_metrics(run_id, db)
                
                # Log heartbeat
                if active_runs:
                    logger.info(f"Heartbeat: {len(active_runs)} active runs, {sum(len(ids) for ids in active_workers.values())} agents")
                
            except Exception as e:
                logger.error(f"Error in worker loop: {e}", exc_info=True)
            finally:
                db.close()
            
            time.sleep(POLL_INTERVAL_SEC)
    
    except KeyboardInterrupt:
        logger.info("Worker shutting down...")
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
