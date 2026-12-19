"""
Planner for CRAWL_ENDPOINTS task type.
Proposes allowlisted crawling actions (gospider/hakrawler).
"""
from typing import List, Dict, Any
import logging
from apps.swarm.tasks.base_planner import BaseTaskPlanner

logger = logging.getLogger(__name__)

class CrawlEndpointsPlanner(BaseTaskPlanner):
    """Planner for crawling endpoints using allowlisted tools."""

    def plan(
        self,
        task: Any,
        run_context: Dict[str, Any],
        max_proposals: int = 3
    ) -> List[Dict[str, Any]]:
        """Plan endpoint crawling actions using allowlisted crawlers."""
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
        
        proposals = []

        crawl_target = target if target.startswith("http") else f"https://{target}"

        if max_proposals > 0:
            proposals.append({
                "tool_name": "gospider",
                "target": crawl_target,
                "args": {"target": crawl_target, "depth": 2},
                "justification": f"Crawl endpoints from {crawl_target} using gospider",
                "risk_tier": "A",
                "expected_artifacts": ["gospider_output.txt"],
                "correlation_id": f"gospider-{task.id}"
            })
            max_proposals -= 1

        if max_proposals > 0:
            proposals.append({
                "tool_name": "hakrawler",
                "target": crawl_target,
                "args": {"target": crawl_target, "depth": 2},
                "justification": f"Discover endpoints from {crawl_target} using hakrawler",
                "risk_tier": "A",
                "expected_artifacts": ["hakrawler_output.txt"],
                "correlation_id": f"hakrawler-{task.id}"
            })

        logger.info(f"CrawlEndpointsPlanner generated {len(proposals)} proposal(s) for target {target}")
        return proposals
