"""
Agent Runtime Service

Main loop that:
1. Fetches runs needing planning
2. Uses LLM to propose ActionSpecs
3. Submits proposals to Control Plane as PENDING_REVIEW
4. Polls for execution results
5. Iterates until stop condition
"""
import os
import time
import logging
from typing import List, Dict, Any, Optional
from apps.agents.llm.base import LLMProvider
from apps.agents.llm.ollama_provider import OllamaProvider
from apps.agents.clients.control_plane_client import ControlPlaneClient
from apps.agents.agents.recon_planner import ReconPlannerAgent

logger = logging.getLogger(__name__)


class AgentRuntime:
    """Main agent runtime loop."""
    
    def __init__(
        self,
        llm_provider: Optional[LLMProvider] = None,
        control_plane_client: Optional[ControlPlaneClient] = None,
        poll_interval: int = 3,
        max_proposals_per_cycle: int = 3
    ):
        """
        Initialize agent runtime.
        
        Args:
            llm_provider: LLM provider instance (default: OllamaProvider)
            control_plane_client: Control plane client (default: new instance)
            poll_interval: Seconds between polling cycles
            max_proposals_per_cycle: Max ActionSpecs to propose per cycle
        """
        self.llm_provider = llm_provider or self._create_llm_provider()
        self.control_plane = control_plane_client or ControlPlaneClient()
        self.poll_interval = poll_interval
        self.max_proposals_per_cycle = max_proposals_per_cycle
        
        # Initialize agents
        self.recon_planner = ReconPlannerAgent(
            llm_provider=self.llm_provider,
            control_plane=self.control_plane
        )
        
        logger.info(f"AgentRuntime initialized (poll_interval={poll_interval}s, max_proposals={max_proposals_per_cycle})")
    
    def _create_llm_provider(self) -> LLMProvider:
        """Create LLM provider based on env vars."""
        from apps.agents.llm.provider_factory import LLMProviderFactory
        return LLMProviderFactory.create_provider()
    
    def run(self, run_id: Optional[str] = None):
        """
        Main runtime loop.
        
        Args:
            run_id: Optional specific run to process. If None, processes all active runs.
        """
        logger.info("Agent Runtime starting...")
        
        if run_id:
            logger.info(f"Processing specific run: {run_id}")
            self._process_run(run_id)
        else:
            logger.info("Processing all active runs")
            while True:
                try:
                    self._process_all_runs()
                    time.sleep(self.poll_interval)
                except KeyboardInterrupt:
                    logger.info("Agent Runtime shutting down...")
                    break
                except Exception as e:
                    logger.error(f"Error in agent runtime loop: {e}", exc_info=True)
                    time.sleep(self.poll_interval)
    
    def _process_all_runs(self):
        """Process all active runs needing planning."""
        # Fetch active runs
        runs = self.control_plane.get_active_runs()
        
        if not runs:
            logger.debug("No active runs found")
            return
        
        logger.info(f"Found {len(runs)} active run(s)")
        
        for run in runs:
            try:
                self._process_run(run["id"])
            except Exception as e:
                logger.error(f"Error processing run {run['id']}: {e}", exc_info=True)
    
    def _process_run(self, run_id: str):
        """
        Process a single run.
        
        1. Fetch run context (scope, executions, findings, evidence)
        2. Use agent to propose next ActionSpecs
        3. Submit proposals to Control Plane
        """
        logger.info(f"Processing run {run_id}")
        
        # Fetch run context
        run_context = self.control_plane.get_run_context(run_id)
        
        if not run_context:
            logger.warning(f"Could not fetch context for run {run_id}")
            return
        
        # Check if run is still active
        if run_context["run"]["status"] not in ["RUNNING", "PENDING"]:
            logger.debug(f"Run {run_id} is not active (status: {run_context['run']['status']})")
            return
        
        # Check kill switch
        if run_context["run"].get("kill_switch_activated_at"):
            logger.info(f"Run {run_id} has kill switch activated, stopping")
            return
        
        # Use Recon Planner to propose actions
        try:
            proposals = self.recon_planner.plan_next_actions(
                run_context,
                max_proposals=self.max_proposals_per_cycle
            )
            
            if not proposals:
                logger.debug(f"No proposals generated for run {run_id}")
                return
            
            logger.info(f"Generated {len(proposals)} proposal(s) for run {run_id}")
            
            # Submit proposals to Control Plane
            for proposal in proposals:
                try:
                    self.control_plane.create_action_spec(run_id, proposal)
                    logger.info(f"Submitted proposal: {proposal.get('tool')} on {proposal.get('target')}")
                except Exception as e:
                    logger.error(f"Failed to submit proposal: {e}")
                    
        except Exception as e:
            logger.error(f"Error in planning for run {run_id}: {e}", exc_info=True)


def main():
    """Entry point for agent runtime."""
    import argparse
    
    parser = argparse.ArgumentParser(description="SecurityFlash Agent Runtime")
    parser.add_argument("--run-id", type=str, help="Process specific run ID")
    parser.add_argument("--poll-interval", type=int, default=3, help="Polling interval in seconds")
    parser.add_argument("--max-proposals", type=int, default=3, help="Max proposals per cycle")
    
    args = parser.parse_args()
    
    # Get config from env
    poll_interval = int(os.getenv("SF_AGENT_POLL_INTERVAL", args.poll_interval))
    max_proposals = int(os.getenv("SF_AGENT_MAX_PROPOSALS_PER_CYCLE", args.max_proposals))
    
    runtime = AgentRuntime(
        poll_interval=poll_interval,
        max_proposals_per_cycle=max_proposals
    )
    
    runtime.run(run_id=args.run_id)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    main()
