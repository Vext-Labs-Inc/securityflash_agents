"""
Planner for DISCOVER_TARGETS task type.
Proposes allowlisted subdomain enumeration actions (amass).
"""
from typing import List, Dict, Any, Optional
import logging
from apps.swarm.tasks.base_planner import BaseTaskPlanner

logger = logging.getLogger(__name__)

class DiscoverTargetsPlanner(BaseTaskPlanner):
    """Planner for discovering targets (subdomains, DNS records)."""

    def plan(
        self,
        task: Any,
        run_context: Dict[str, Any],
        max_proposals: int = 3
    ) -> List[Dict[str, Any]]:
        """Plan subdomain discovery actions using allowlisted tooling."""
        target = task.target_key
        proposals = []

        if max_proposals > 0:
            proposals.append({
                "tool_name": "amass",
                "target": target,
                "args": {"domain": target},
                "justification": f"Enumerate subdomains for {target} using amass",
                "risk_tier": "A",
                "expected_artifacts": ["amass_results.json"],
                "correlation_id": f"discover-{task.id}-amass"
            })

        logger.info(f"DiscoverTargetsPlanner generated {len(proposals)} proposal(s) for target {target}")
        return proposals
