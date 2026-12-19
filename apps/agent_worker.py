"""
Agent Worker - claims swarm tasks, calls LLM, and produces ActionSpecs.
"""
import logging
import uuid
import os
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional

from sqlalchemy.orm import Session
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from apps.api.models.swarm_task import SwarmTask, SwarmTaskStatus, SwarmTaskType
from apps.api.models.swarm_agent import SwarmAgent, SwarmAgentStatus
from apps.api.models.run import Run, RunStatus
from apps.api.models.action_spec import ActionSpec, ActionStatus
from apps.api.models.llm_call import LLMCall
from apps.api.models.evidence import Evidence
# LLM provider will be created via factory
from apps.agents.llm.base import LLMProvider
from apps.agents.clients.control_plane_client import ControlPlaneClient
from apps.agents.agents.recon_planner import ReconPlannerAgent, TIER_A_TOOLS
from apps.api.services.audit_service import audit_log

logger = logging.getLogger(__name__)


class AgentWorker:
    """
    Agent worker that:
    - Claims tasks from swarm queue
    - Calls LLM to propose ActionSpecs
    - Produces 1-3 ActionSpecs (PENDING_REVIEW)
    - Marks task completed with summary + referenced evidence
    """

    def __init__(
        self,
        agent_id: str,
        run_id: str,
        db: Session,
        llm_provider: Optional[LLMProvider] = None,
        control_plane_client: Optional[ControlPlaneClient] = None
    ):
        self.agent_id = agent_id
        self.run_id = run_id
        self.db = db
        from apps.agents.llm.provider_factory import LLMProviderFactory
        self.llm_provider = llm_provider or LLMProviderFactory.create_provider()
        self.control_plane = control_plane_client or ControlPlaneClient()
        self.recon_planner = ReconPlannerAgent(
            llm_provider=self.llm_provider,
            control_plane=self.control_plane
        )
        self.running = False

    def register_agent(self) -> SwarmAgent:
        """Register this agent in the swarm."""
        agent = self.db.query(SwarmAgent).filter(
            SwarmAgent.agent_id == self.agent_id,
            SwarmAgent.run_id == self.run_id
        ).first()

        if not agent:
            agent = SwarmAgent(
                run_id=self.run_id,
                agent_id=self.agent_id,
                status=SwarmAgentStatus.IDLE,
                agent_metadata={
                    "hostname": os.getenv("HOSTNAME", "unknown"),
                    "started_at": datetime.utcnow().isoformat()
                }
            )
            self.db.add(agent)
            self.db.commit()
            self.db.refresh(agent)

            audit_log(
                db=self.db,
                run_id=self.run_id,
                event_type="SWARM_AGENT_REGISTERED",
                actor=self.agent_id,
                details={"agent_id": self.agent_id}
            )

        return agent

    def claim_task(self) -> Optional[SwarmTask]:
        """Claim a task from the queue."""
        # Update heartbeat
        agent = self.db.query(SwarmAgent).filter(
            SwarmAgent.agent_id == self.agent_id,
            SwarmAgent.run_id == self.run_id
        ).first()

        if not agent:
            logger.error(f"Agent {self.agent_id} not registered")
            return None

        agent.last_heartbeat = datetime.utcnow()

        # Check kill switch
        run = self.db.query(Run).filter(Run.id == self.run_id).first()
        if not run:
            logger.error(f"Run {self.run_id} not found")
            return None

        if run.kill_switch_activated_at or run.status == RunStatus.ABORTED:
            logger.info(f"Kill switch active for run {self.run_id}, stopping agent")
            agent.status = SwarmAgentStatus.STOPPED
            self.db.commit()
            return None

        # Find a task assigned to this agent
        task = self.db.query(SwarmTask).filter(
            SwarmTask.run_id == self.run_id,
            SwarmTask.assigned_agent_id == self.agent_id,
            SwarmTask.status == SwarmTaskStatus.RUNNING
        ).first()

        if not task:
            # Try to claim a queued task (fallback)
            task = self.db.query(SwarmTask).filter(
                SwarmTask.run_id == self.run_id,
                SwarmTask.status == SwarmTaskStatus.QUEUED
            ).order_by(SwarmTask.created_at.asc()).first()

            if task:
                task.status = SwarmTaskStatus.RUNNING
                task.assigned_agent_id = self.agent_id
                task.updated_at = datetime.utcnow()
                self.db.commit()

        if task:
            agent.status = SwarmAgentStatus.WORKING
            agent.current_task_id = task.id
            self.db.commit()

        return task

    def process_task(self, task: SwarmTask) -> Dict[str, Any]:
        """
        Process a task: call LLM, produce ActionSpecs, mark complete.
        Returns summary with proposals created and evidence referenced.
        """
        try:
            logger.info(f"Processing task {task.id} (type={task.task_type.value}, target={task.target_key})")

            # Get run context
            run_context = self.control_plane.get_run_context(self.run_id)
            
            # Call LLM to plan actions
            proposals = self.recon_planner.plan_next_actions(
                run_context=run_context,
                max_proposals=3  # Produce 1-3 ActionSpecs per task
            )

            # Create ActionSpecs (PENDING_REVIEW)
            created_action_specs = []
            referenced_evidence_ids = []

            for proposal in proposals:
                try:
                    # Create ActionSpec via Control Plane API
                    action_spec_data = {
                        "tool": proposal.get("tool_name"),
                        "target": proposal.get("target"),
                        "arguments": proposal.get("args", {}),
                        "justification": proposal.get("justification", ""),
                        "expected_artifacts": proposal.get("expected_artifacts", []),
                        "correlation_id": proposal.get("correlation_id", str(uuid.uuid4()))
                    }

                    action_spec = self.control_plane.create_action_spec(
                        run_id=self.run_id,
                        payload={
                            "proposed_by": self.agent_id,
                            "action_json": action_spec_data
                        }
                    )

                    created_action_specs.append(action_spec)

                    # Log LLM call
                    llm_call = LLMCall(
                        run_id=self.run_id,
                        agent_id=self.agent_id,
                        model_name=self.llm_provider.model if hasattr(self.llm_provider, 'model') else "ollama",
                        prompt_tokens=0,  # Approximate
                        completion_tokens=0,  # Approximate
                        total_tokens=0,
                        cost_usd=0.0,
                        response_metadata={"proposal": proposal}
                    )
                    self.db.add(llm_call)

                    # Update agent metrics
                    agent = self.db.query(SwarmAgent).filter(
                        SwarmAgent.agent_id == self.agent_id
                    ).first()
                    if agent:
                        agent.proposals_created += 1
                        agent.llm_calls_made += 1

                    logger.info(f"Created ActionSpec {action_spec.get('id')} for task {task.id}")

                except Exception as e:
                    logger.error(f"Failed to create ActionSpec for proposal: {e}", exc_info=True)

            # Get referenced evidence (from recent executions)
            # This is simplified - in production, link evidence more precisely
            recent_evidence = self.db.query(Evidence).filter(
                Evidence.run_id == self.run_id
            ).order_by(Evidence.created_at.desc()).limit(10).all()
            
            referenced_evidence_ids = [str(e.id) for e in recent_evidence[:3]]  # Reference up to 3 pieces

            # Mark task complete
            task.status = SwarmTaskStatus.DONE
            task.summary = f"Created {len(created_action_specs)} ActionSpec proposals for {task.target_key}"
            task.referenced_evidence_ids = referenced_evidence_ids
            task.proposals_created = len(created_action_specs)
            task.updated_at = datetime.utcnow()

            # Update agent
            agent = self.db.query(SwarmAgent).filter(
                SwarmAgent.agent_id == self.agent_id
            ).first()
            if agent:
                agent.status = SwarmAgentStatus.IDLE
                agent.current_task_id = None
                agent.tasks_completed += 1

            self.db.commit()

            # Emit timeline event
            audit_log(
                db=self.db,
                run_id=self.run_id,
                event_type="SWARM_TASK_COMPLETED",
                actor=self.agent_id,
                details={
                    "task_id": str(task.id),
                    "task_type": task.task_type.value,
                    "proposals_created": len(created_action_specs),
                    "evidence_referenced": len(referenced_evidence_ids)
                }
            )

            return {
                "task_id": str(task.id),
                "proposals_created": len(created_action_specs),
                "action_spec_ids": [a.get("id") for a in created_action_specs],
                "evidence_referenced": referenced_evidence_ids,
                "summary": task.summary
            }

        except Exception as e:
            logger.error(f"Error processing task {task.id}: {e}", exc_info=True)
            
            # Mark task as failed
            task.status = SwarmTaskStatus.FAILED
            task.updated_at = datetime.utcnow()

            agent = self.db.query(SwarmAgent).filter(
                SwarmAgent.agent_id == self.agent_id
            ).first()
            if agent:
                agent.status = SwarmAgentStatus.ERROR
                agent.current_task_id = None
                agent.last_error = str(e)[:2000]

            self.db.commit()

            audit_log(
                db=self.db,
                run_id=self.run_id,
                event_type="SWARM_TASK_FAILED",
                actor=self.agent_id,
                details={
                    "task_id": str(task.id),
                    "error": str(e)[:500]
                }
            )

            raise

    def run_loop(self, poll_interval: int = 3):
        """Main worker loop: claim tasks and process them."""
        self.running = True
        logger.info(f"Agent worker {self.agent_id} starting for run {self.run_id}")

        # Register agent
        self.register_agent()

        while self.running:
            try:
                # Check kill switch
                run = self.db.query(Run).filter(Run.id == self.run_id).first()
                if run and (run.kill_switch_activated_at or run.status == RunStatus.ABORTED):
                    logger.info(f"Kill switch active, stopping agent {self.agent_id}")
                    break

                # Claim a task
                task = self.claim_task()
                
                if task:
                    # Process the task
                    result = self.process_task(task)
                    logger.info(f"Task {task.id} completed: {result['summary']}")
                else:
                    # No tasks available, wait
                    import time
                    time.sleep(poll_interval)

            except KeyboardInterrupt:
                logger.info(f"Agent worker {self.agent_id} interrupted")
                break
            except Exception as e:
                logger.error(f"Error in agent worker loop: {e}", exc_info=True)
                import time
                time.sleep(poll_interval)

        # Mark agent as stopped
        agent = self.db.query(SwarmAgent).filter(
            SwarmAgent.agent_id == self.agent_id
        ).first()
        if agent:
            agent.status = SwarmAgentStatus.STOPPED
            self.db.commit()

        logger.info(f"Agent worker {self.agent_id} stopped")

    def stop(self):
        """Stop the worker."""
        self.running = False


def main():
    """Entry point for agent worker."""
    import sys
    import os
    import time

    # Auto-discover active runs if "auto" is passed
    if len(sys.argv) >= 2 and sys.argv[1] == "auto":
        from apps.api.db.session import SessionLocal
        db = SessionLocal()
        
        while True:
            try:
                # Find active runs
                active_runs = db.query(Run).filter(Run.status == RunStatus.RUNNING).all()
                
                if not active_runs:
                    logger.info("No active runs found, waiting...")
                    time.sleep(10)
                    continue

                # For MVP, pick the first active run
                # In production, could use round-robin or other strategies
                run = active_runs[0]
                run_id = str(run.id)
                agent_id = f"agent-{uuid.uuid4().hex[:8]}"
                
                logger.info(f"Auto-discovered run {run_id}, starting agent {agent_id}")
                
                # Create worker
                worker = AgentWorker(
                    agent_id=agent_id,
                    run_id=run_id,
                    db=db
                )

                # Run loop (will exit if kill switch activated)
                worker.run_loop()
                
                # If worker stopped, wait before trying again
                time.sleep(5)
                
            except KeyboardInterrupt:
                logger.info("Agent worker interrupted")
                break
            except Exception as e:
                logger.error(f"Error in auto-discovery loop: {e}", exc_info=True)
                time.sleep(10)
        
        db.close()
        return

    if len(sys.argv) < 2:
        print("Usage: python -m apps.agents.agent_worker <run_id> [agent_id]")
        print("       python -m apps.agents.agent_worker auto  # Auto-discover active runs")
        sys.exit(1)

    run_id = sys.argv[1]
    agent_id = sys.argv[2] if len(sys.argv) > 2 else f"agent-{uuid.uuid4().hex[:8]}"

    # Setup database
    from apps.api.db.session import SessionLocal
    db = SessionLocal()

    # Create worker
    worker = AgentWorker(
        agent_id=agent_id,
        run_id=run_id,
        db=db
    )

    # Run loop
    try:
        worker.run_loop()
    finally:
        db.close()


if __name__ == "__main__":
    main()
