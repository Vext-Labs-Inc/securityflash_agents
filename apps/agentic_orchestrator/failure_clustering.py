"""
Failure Clustering — Detects systemic failure patterns across agents.

Runs periodically in the orchestrator. Groups failures by (endpoint, failure_class)
and identifies patterns where multiple agents independently hit the same wall.

When a systemic pattern is detected (3+ agents, same failure class, same endpoint),
the orchestrator can:
- DEPRIORITIZE: reduce adaptation budget for that endpoint
- THROTTLE: slow down retry rate
- MARK_HARDENED: stop testing the endpoint entirely

This prevents the swarm from wasting cycles on genuinely hardened endpoints.
"""
import logging
import os
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


@dataclass
class FailureCluster:
    """A group of similar failures across agents."""

    endpoint: str = ""
    failure_class: str = ""
    agent_ids: Set[str] = field(default_factory=set)
    total_failures: int = 0
    first_seen: str = ""
    last_seen: str = ""
    recommendation: str = ""  # DEPRIORITIZE, THROTTLE, MARK_HARDENED

    def to_dict(self) -> Dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "failure_class": self.failure_class,
            "agent_count": len(self.agent_ids),
            "agent_ids": list(self.agent_ids),
            "total_failures": self.total_failures,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "recommendation": self.recommendation,
        }


class FailureClusterAnalyzer:
    """Periodic analysis of ETR failures for systemic pattern detection.

    Usage in orchestrator (every Nth iteration):
        analyzer = FailureClusterAnalyzer()
        clusters = analyzer.analyze(etrs_since_last_analysis)
        for cluster in clusters:
            if cluster.recommendation == "MARK_HARDENED":
                mission_state.mark_hardened(run_id, cluster.endpoint)
    """

    def __init__(self):
        self._min_agents_for_systemic = int(
            os.getenv("FAILURE_CLUSTER_MIN_AGENTS", "3")
        )
        self._hardened_threshold = int(
            os.getenv("FAILURE_CLUSTER_HARDENED_THRESHOLD", "5")
        )
        # Running state across analyze() calls
        self._clusters: Dict[str, FailureCluster] = {}  # "endpoint:class" → cluster
        self._already_recommended: Set[str] = set()

    def ingest(self, etr_data: Dict[str, Any]) -> None:
        """Ingest a single ETR into the clustering state.

        Called for every failed ETR consumed by the orchestrator.
        """
        if etr_data.get("success", False):
            return  # Only track failures

        endpoint = etr_data.get("target_endpoint", "")
        failure_class = etr_data.get("failure_class", "UNKNOWN")
        agent_id = etr_data.get("agent_id", "")
        timestamp = etr_data.get("timestamp", datetime.now(timezone.utc).isoformat())

        if not endpoint or not failure_class:
            return

        key = f"{endpoint}:{failure_class}"

        if key not in self._clusters:
            self._clusters[key] = FailureCluster(
                endpoint=endpoint,
                failure_class=failure_class,
                first_seen=timestamp,
            )

        cluster = self._clusters[key]
        cluster.agent_ids.add(agent_id)
        cluster.total_failures += 1
        cluster.last_seen = timestamp

    def analyze(self, etrs: Optional[List[Dict[str, Any]]] = None) -> List[FailureCluster]:
        """Analyze accumulated failures and return actionable clusters.

        If etrs is provided, ingest them first. Then evaluate all clusters
        and assign recommendations.

        Returns only NEW clusters that haven't been recommended before.
        """
        # Ingest new ETRs if provided
        if etrs:
            for etr in etrs:
                self.ingest(etr)

        new_clusters = []

        for key, cluster in self._clusters.items():
            if key in self._already_recommended:
                continue  # Already reported

            agent_count = len(cluster.agent_ids)

            # Determine recommendation based on severity
            if (
                agent_count >= self._min_agents_for_systemic
                and cluster.total_failures >= self._hardened_threshold
            ):
                cluster.recommendation = "MARK_HARDENED"
                self._already_recommended.add(key)
                new_clusters.append(cluster)
                logger.info(
                    "Systemic failure: %s on %s — %d agents, %d failures → MARK_HARDENED",
                    cluster.failure_class,
                    cluster.endpoint[:60],
                    agent_count,
                    cluster.total_failures,
                )

            elif agent_count >= self._min_agents_for_systemic:
                cluster.recommendation = "THROTTLE"
                self._already_recommended.add(key)
                new_clusters.append(cluster)
                logger.info(
                    "Systemic failure: %s on %s — %d agents, %d failures → THROTTLE",
                    cluster.failure_class,
                    cluster.endpoint[:60],
                    agent_count,
                    cluster.total_failures,
                )

            elif cluster.total_failures >= self._hardened_threshold:
                cluster.recommendation = "DEPRIORITIZE"
                self._already_recommended.add(key)
                new_clusters.append(cluster)
                logger.info(
                    "Concentrated failure: %s on %s — %d failures → DEPRIORITIZE",
                    cluster.failure_class,
                    cluster.endpoint[:60],
                    cluster.total_failures,
                )

        return new_clusters

    def get_all_clusters(self) -> List[FailureCluster]:
        """Get all tracked failure clusters."""
        return list(self._clusters.values())

    def get_hardened_endpoints(self) -> List[str]:
        """Get endpoints recommended as MARK_HARDENED."""
        return [
            c.endpoint for c in self._clusters.values()
            if c.recommendation == "MARK_HARDENED"
        ]

    def get_stats(self) -> Dict[str, Any]:
        """Get clustering statistics."""
        return {
            "total_clusters": len(self._clusters),
            "systemic_clusters": sum(
                1 for c in self._clusters.values()
                if len(c.agent_ids) >= self._min_agents_for_systemic
            ),
            "hardened_endpoints": len(self.get_hardened_endpoints()),
            "total_failures_tracked": sum(
                c.total_failures for c in self._clusters.values()
            ),
        }
