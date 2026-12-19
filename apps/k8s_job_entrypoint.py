"""
Kubernetes Job Entrypoint - Single Run, Single Pod

This entrypoint is designed for Kubernetes Job execution:
- Reads RUN_ID and PROGRAM_ID from environment variables
- Registers/heartbeats to runtime
- Claims tasks and executes tools
- Writes evidence and completes tasks
- Exits when all tasks complete or on timeout
- No DB access. No fallback to Ollama silently.
"""
import os
import sys
import logging
import signal
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from apps.clients.control_plane_client import ControlPlaneClient
from apps.swarm.agent_worker_http import AgentWorkerHTTP
from apps.llm.provider_factory import LLMProviderFactory

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("k8s_job")


class KubernetesJobAgent:
    """
    Kubernetes Job agent - single run, single pod.
    
    Requirements:
    - RUN_ID and PROGRAM_ID from env vars
    - Registers/heartbeats to runtime
    - Claims tasks and executes tools
    - Writes evidence and completes tasks
    - Exits when all tasks complete or on timeout
    """
    
    def __init__(self):
        # Required environment variables
        self.run_id = os.getenv("RUN_ID")
        self.program_id = os.getenv("PROGRAM_ID")
        
        if not self.run_id:
            logger.error("❌ RUN_ID environment variable is required")
            sys.exit(1)
        
        if not self.program_id:
            logger.error("❌ PROGRAM_ID environment variable is required")
            sys.exit(1)
        
        # Workspace directory: /work/runs/<run_id>/
        self.workspace_root = Path("/work/runs") / self.run_id
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        
        # Log workspace once
        logger.info(f"WORKSPACE run={self.run_id} workspace_path={self.workspace_root}")
        
        # Change to workspace directory
        os.chdir(str(self.workspace_root))
        logger.info(f"Changed working directory to {self.workspace_root}")
        
        # Validate LLM provider configuration (fail fast)
        self._validate_llm_provider()
        
        # Initialize control plane client
        control_plane_url = os.getenv("CONTROL_PLANE_INTERNAL_URL")
        if not control_plane_url:
            logger.error("❌ CONTROL_PLANE_INTERNAL_URL environment variable is required")
            sys.exit(1)
        
        internal_token = os.getenv("INTERNAL_SERVICE_TOKEN")
        if not internal_token:
            logger.error("❌ INTERNAL_SERVICE_TOKEN environment variable is required")
            sys.exit(1)
        
        self.control_plane = ControlPlaneClient(
            base_url=control_plane_url,
            internal_token=internal_token
        )
        
        # Create agent ID
        self.agent_id = f"k8s-job-{uuid.uuid4().hex[:8]}"
        
        # Timeout configuration
        self.job_timeout_seconds = int(os.getenv("JOB_TIMEOUT_SECONDS", "3600"))  # 1 hour default
        self.task_timeout_seconds = int(os.getenv("TASK_TIMEOUT_SECONDS", "300"))  # 5 minutes per task
        self.tool_timeout_seconds = int(os.getenv("TOOL_TIMEOUT_SECONDS", "120"))  # 2 minutes per tool
        
        # Concurrency limits
        self.max_concurrent_tasks = int(os.getenv("MAX_CONCURRENT_TASKS", "1"))
        self.max_concurrent_tools = int(os.getenv("MAX_CONCURRENT_TOOLS", "1"))
        
        # Start time
        self.start_time = datetime.now(timezone.utc)
        
        # Running flag
        self.running = True
        
        # Setup signal handlers
        signal.signal(signal.SIGTERM, self._handle_shutdown)
        signal.signal(signal.SIGINT, self._handle_shutdown)
        
        logger.info(f"K8S_JOB_START run={self.run_id} program={self.program_id} agent={self.agent_id} workspace={self.workspace_root}")
    
    def _validate_llm_provider(self):
        """Fail fast if LLM provider configuration is invalid."""
        llm_provider = os.getenv("VEXT_LLM_PROVIDER", "").lower()
        
        if llm_provider == "openai":
            if not os.getenv("OPENAI_API_KEY"):
                logger.error("❌ VEXT_LLM_PROVIDER=openai requires OPENAI_API_KEY environment variable")
                sys.exit(1)
            logger.info("✅ LLM provider: OpenAI (OPENAI_API_KEY configured)")
        elif llm_provider == "anthropic":
            if not os.getenv("ANTHROPIC_API_KEY"):
                logger.error("❌ VEXT_LLM_PROVIDER=anthropic requires ANTHROPIC_API_KEY environment variable")
                sys.exit(1)
            logger.info("✅ LLM provider: Anthropic (ANTHROPIC_API_KEY configured)")
        elif llm_provider == "gemini":
            if not os.getenv("GEMINI_API_KEY"):
                logger.error("❌ VEXT_LLM_PROVIDER=gemini requires GEMINI_API_KEY environment variable")
                sys.exit(1)
            logger.info("✅ LLM provider: Gemini (GEMINI_API_KEY configured)")
        elif llm_provider == "perplexity":
            if not os.getenv("PERPLEXITY_API_KEY"):
                logger.error("❌ VEXT_LLM_PROVIDER=perplexity requires PERPLEXITY_API_KEY environment variable")
                sys.exit(1)
            logger.info("✅ LLM provider: Perplexity (PERPLEXITY_API_KEY configured)")
        elif llm_provider == "ollama":
            ollama_url = os.getenv("SF_OLLAMA_URL")
            if not ollama_url:
                logger.error("❌ VEXT_LLM_PROVIDER=ollama requires SF_OLLAMA_URL environment variable")
                sys.exit(1)
            logger.info(f"✅ LLM provider: Ollama (SF_OLLAMA_URL={ollama_url})")
        else:
            # Auto-detect or fail
            try:
                provider = LLMProviderFactory.create_provider()
                logger.info(f"✅ LLM provider: Auto-detected ({provider.__class__.__name__})")
            except Exception as e:
                logger.error(f"❌ Failed to initialize LLM provider: {e}")
                sys.exit(1)
    
    def _handle_shutdown(self, signum, frame):
        """Handle shutdown signal."""
        logger.info(f"K8S_JOB_SHUTDOWN run={self.run_id} agent={self.agent_id} signal={signum}")
        self.running = False
    
    def _check_timeout(self) -> bool:
        """Check if job timeout exceeded."""
        elapsed = (datetime.now(timezone.utc) - self.start_time).total_seconds()
        if elapsed > self.job_timeout_seconds:
            logger.warning(f"K8S_JOB_TIMEOUT run={self.run_id} agent={self.agent_id} elapsed_sec={elapsed:.0f} timeout_sec={self.job_timeout_seconds}")
            return True
        return False
    
    def run(self):
        """Main execution loop."""
        try:
            # Create agent worker
            llm_provider = LLMProviderFactory.create_provider()
            worker = AgentWorkerHTTP(
                agent_id=self.agent_id,
                run_id=self.run_id,
                control_plane_client=self.control_plane,
                llm_provider=llm_provider
            )
            
            # Register agent
            logger.info(f"CLAIM_TASK run={self.run_id} agent={self.agent_id} action=register")
            worker.register_agent()
            
            # Send initial heartbeat
            worker.control_plane.send_heartbeat(
                run_id=self.run_id,
                agent_id=self.agent_id,
                status="IDLE"
            )
            logger.info(f"K8S_JOB_HEARTBEAT run={self.run_id} agent={self.agent_id} status=IDLE")
            
            # Main loop: claim tasks and execute
            poll_interval = 5
            last_heartbeat = time.time()
            heartbeat_interval = 30  # Heartbeat every 30 seconds
            
            while self.running:
                # Check timeout
                if self._check_timeout():
                    logger.warning(f"K8S_JOB_EXIT run={self.run_id} agent={self.agent_id} reason=timeout")
                    break
                
                # Send heartbeat periodically
                if time.time() - last_heartbeat > heartbeat_interval:
                    try:
                        worker.control_plane.send_heartbeat(
                            run_id=self.run_id,
                            agent_id=self.agent_id,
                            status="WORKING"
                        )
                        last_heartbeat = time.time()
                        logger.debug(f"K8S_JOB_HEARTBEAT run={self.run_id} agent={self.agent_id} status=WORKING")
                    except Exception as e:
                        logger.warning(f"Failed to send heartbeat: {e}")
                
                # Claim tasks
                try:
                    tasks = worker.claim_task(max_tasks=self.max_concurrent_tasks)
                    
                    if tasks:
                        for task in tasks:
                            task_id = task.get("id")
                            logger.info(f"CLAIM_TASK run={self.run_id} agent={self.agent_id} task={task_id} status=claimed")
                            
                            # Process task (with timeout tracking)
                            try:
                                task_start = time.time()
                                result = worker.process_task(task, timeout_seconds=self.task_timeout_seconds)
                                task_elapsed = time.time() - task_start
                                
                                if task_elapsed > self.task_timeout_seconds:
                                    logger.warning(f"Task {task_id} exceeded timeout: {task_elapsed:.2f}s > {self.task_timeout_seconds}s")
                                
                                logger.info(f"COMPLETE_TASK run={self.run_id} agent={self.agent_id} task={task_id} status=completed elapsed_sec={task_elapsed:.2f}")
                            except Exception as e:
                                logger.error(f"COMPLETE_TASK run={self.run_id} agent={self.agent_id} task={task_id} status=failed error={str(e)}")
                    else:
                        # No tasks available - check if run is complete
                        logger.info(f"K8S_JOB_POLL run={self.run_id} agent={self.agent_id} tasks_found=0")
                        try:
                            run_data = self.control_plane.get_run(self.run_id)
                            run_status = run_data.get("status")
                            logger.info(f"K8S_JOB_RUN_STATUS run={self.run_id} status={run_status}")

                            if run_status in ["COMPLETED", "FAILED", "ABORTED"]:
                                logger.info(f"K8S_JOB_EXIT run={self.run_id} agent={self.agent_id} reason=run_{run_status.lower()}")
                                break
                        except Exception as e:
                            logger.warning(f"Error checking run status: {e}")

                        # Sleep if no tasks
                        time.sleep(poll_interval)
                
                except Exception as e:
                    logger.error(f"Error in main loop: {e}", exc_info=True)
                    time.sleep(poll_interval)
            
            # Final heartbeat
            try:
                worker.control_plane.send_heartbeat(
                    run_id=self.run_id,
                    agent_id=self.agent_id,
                    status="STOPPED"
                )
            except:
                pass
            
            elapsed = (datetime.now(timezone.utc) - self.start_time).total_seconds()
            logger.info(f"K8S_JOB_COMPLETE run={self.run_id} agent={self.agent_id} elapsed_sec={elapsed:.0f}")
            
        except Exception as e:
            logger.error(f"K8S_JOB_ERROR run={self.run_id} agent={self.agent_id} error={str(e)}", exc_info=True)
            sys.exit(1)


def main():
    """Entry point for Kubernetes Job."""
    logger.info("=" * 80)
    logger.info("SecurityFlash Kubernetes Job Agent")
    logger.info("=" * 80)
    
    agent = KubernetesJobAgent()
    agent.run()
    
    logger.info("Kubernetes Job completed successfully")
    sys.exit(0)


if __name__ == "__main__":
    main()
