"""
Planner for ENUMERATE_HTTP task type.
Proposes httpx actions for HTTP endpoint discovery.
"""
from typing import List, Dict, Any
import logging
from apps.swarm.tasks.base_planner import BaseTaskPlanner

logger = logging.getLogger(__name__)

class EnumerateHttpPlanner(BaseTaskPlanner):
    """Planner for HTTP endpoint enumeration."""

    def plan(
        self,
        task: Any,
        run_context: Dict[str, Any],
        max_proposals: int = 3
    ) -> List[Dict[str, Any]]:
        """Plan HTTP enumeration actions using httpx."""
        # Extract target from task.target_key (format: "domain:example.com" or "url:https://example.com")
        target_key = task.target_key
        if target_key.startswith("domain:"):
            target = target_key.replace("domain:", "")
        elif target_key.startswith("url:"):
            target = target_key.replace("url:", "")
        elif target_key.startswith("target:"):
            target = target_key.replace("target:", "")
        else:
            target = target_key
        
        input_json = task.input_json or {}
        
        proposals = []

        targets_to_probe = [target]
        if not target.startswith("http"):
            targets_to_probe = [f"http://{target}", f"https://{target}"]

        for probe_target in targets_to_probe[:max_proposals]:
            proposals.append({
                "tool_name": "httpx",
                "target": probe_target,
                "args": {"url": probe_target, "timeout": 10},
                "justification": f"Probe HTTP endpoint {probe_target} for status and technology signals",
                "risk_tier": "A",
                "expected_artifacts": ["httpx_output.json"],
                "correlation_id": f"httpx-{task.id}-{probe_target}"
            })

        logger.info(f"EnumerateHttpPlanner generated {len(proposals)} proposal(s) for target {target}")
        return proposals
