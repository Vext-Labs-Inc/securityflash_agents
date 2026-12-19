"""
Planner for FUZZ_PARAMS task type.
Proposes allowlisted parameter discovery actions (paramspider/arjun).
"""
from typing import List, Dict, Any
import logging
from apps.swarm.tasks.base_planner import BaseTaskPlanner

logger = logging.getLogger(__name__)

class FuzzParamsPlanner(BaseTaskPlanner):
    """Planner for parameter discovery using allowlisted tools."""

    def plan(
        self,
        task: Any,
        run_context: Dict[str, Any],
        max_proposals: int = 3
    ) -> List[Dict[str, Any]]:
        """Plan parameter discovery actions using allowlisted tools."""
        target = task.target_key
        proposals = []

        fuzz_target = target if target.startswith("http") else f"https://{target}"

        if max_proposals > 0:
            proposals.append({
                "tool_name": "paramspider",
                "target": fuzz_target,
                "args": {"target": fuzz_target},
                "justification": f"Discover parameterized URLs for {fuzz_target} using paramspider",
                "risk_tier": "A",
                "expected_artifacts": ["paramspider_output.txt"],
                "correlation_id": f"paramspider-{task.id}"
            })
            max_proposals -= 1

        if max_proposals > 0:
            proposals.append({
                "tool_name": "arjun",
                "target": fuzz_target,
                "args": {"target": fuzz_target, "method": "GET"},
                "justification": f"Discover parameters for {fuzz_target} using arjun",
                "risk_tier": "A",
                "expected_artifacts": ["arjun_output.txt"],
                "correlation_id": f"arjun-{task.id}"
            })

        return proposals
