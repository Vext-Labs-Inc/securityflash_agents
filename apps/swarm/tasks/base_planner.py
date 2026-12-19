"""
Base planner for swarm tasks.
All task planners inherit from this.
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)


class BaseTaskPlanner(ABC):
    """
    Base class for task-specific planners.
    Each planner knows how to propose ActionSpecs for its task type.
    """

    def __init__(self, llm_provider, control_plane_client):
        self.llm_provider = llm_provider
        self.control_plane = control_plane_client

    @abstractmethod
    def plan(
        self,
        task: Any,  # SwarmTask
        run_context: Dict[str, Any],
        max_proposals: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Plan ActionSpecs for a task.
        
        Args:
            task: SwarmTask instance
            run_context: Run context from Control Plane
            max_proposals: Maximum number of ActionSpecs to propose
        
        Returns:
            List of ActionSpec proposals (dicts matching ActionSpecCreate schema)
        """
        pass

    def _validate_tool_args(self, tool: str, args: Dict[str, Any]) -> bool:
        """
        Validate tool arguments against allowlist.
        Returns True if valid, False otherwise.
        """
        from apps.agents.recon_planner import TIER_A_TOOLS
        
        if tool not in TIER_A_TOOLS:
            logger.warning(f"Tool {tool} not in Tier A allowlist")
            return False

        tool_spec = TIER_A_TOOLS[tool]
        safe_flags = tool_spec.get("safe_flags", [])

        # For masscan: enforce safe rate/port ranges
        if tool == "masscan":
            rate = args.get("rate")
            if rate and rate > 5000:
                logger.warning(f"masscan rate too high: {rate}")
                return False
            ports = args.get("ports")
            if isinstance(ports, str) and "-" in ports:
                start, end = ports.split("-")
                if int(end) - int(start) > 1000:
                    logger.warning(f"Port range too large: {ports}")
                    return False

        # For httpx/gospider/hakrawler: enforce concurrency bounds
        if tool in ["httpx", "gospider", "hakrawler"]:
            if args.get("concurrency", 10) > 20:
                logger.warning(f"{tool} concurrency too high: {args.get('concurrency')}")
                return False

        return True
