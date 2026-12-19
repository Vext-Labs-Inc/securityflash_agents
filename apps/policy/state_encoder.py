"""
VEXT Brain - Live State Encoder

Converts live agent state (memory, ETR buffer, technique graph stats)
into the fixed-dimension vector that the policy network expects.

This is the runtime counterpart to ml.rl.state_encoder — it reads
from the agent's in-memory data structures instead of DB rows.

Inputs (from agent runtime):
  - AgentMemory: findings, endpoints, tech stack
  - ETR buffer: recent action history, failure classes
  - RuntimeTechniqueGraph: graph stats, endpoint stats
  - Run context: phase, specialty, cross-run learnings

Output:
  - np.ndarray of shape (RAW_STATE_DIM,) matching the training encoder
"""

import logging
from typing import Dict, List, Any, Optional, Tuple

import numpy as np

from ml.rl.state_encoder import (
    RawState, encode_state, RAW_STATE_DIM,
    ACTION_TYPE_TO_IDX, ACTION_TO_IDX,
    PHASE_TO_IDX, SPECIALTY_TO_IDX,
    TECH_TO_IDX, WAF_TO_IDX,
)

logger = logging.getLogger(__name__)


class LiveStateEncoder:
    """
    Encodes live agent state into policy network input vectors.

    Maintains a running RawState that gets updated after each action,
    then encodes it into the fixed-dimension vector.

    Usage:
        encoder = LiveStateEncoder(specialty="SQLI", phase="WEB_APPLICATION_TESTING")
        encoder.update_from_action(action_result)
        state_vec = encoder.encode()
        # state_vec.shape == (RAW_STATE_DIM,)
    """

    def __init__(
        self,
        specialty: str = "GENERALIST",
        phase: str = "PASSIVE_RECON",
        tech_stack: Optional[List[str]] = None,
    ):
        self._raw = RawState(
            current_phase=phase,
            specialty=specialty,
            tech_stack=tech_stack or [],
        )

        # Running counters
        self._tool_counts: Dict[str, Tuple[int, int]] = {}  # tool → (success, total)
        self._total_steps = 0

    @property
    def state_dim(self) -> int:
        return RAW_STATE_DIM

    def encode(self) -> np.ndarray:
        """
        Encode current state into a fixed-dimension vector.

        Returns:
            np.ndarray of shape (RAW_STATE_DIM,)
        """
        return encode_state(self._raw)

    def update_from_action(
        self,
        action_type: str,
        command_id: str,
        target_endpoint: str = "",
        success: bool = False,
        failure_class: Optional[str] = None,
        http_status: Optional[int] = None,
        parameters: Optional[Dict] = None,
    ):
        """
        Update state after an action is executed.

        Args:
            action_type: cli_tool, browser, shell, etc.
            command_id: Tool identifier.
            target_endpoint: Target URL.
            success: Whether action succeeded.
            failure_class: Failure classification.
            http_status: HTTP status code.
            parameters: Action parameters.
        """
        self._total_steps += 1

        # Update action history (keep last 10)
        self._raw.recent_actions = (self._raw.recent_actions + [{
            "action_type": action_type,
            "command_id": command_id,
            "success": success,
        }])[-10:]

        # Update per-tool success counts
        if command_id:
            s, t = self._tool_counts.get(command_id, (0, 0))
            t += 1
            if success:
                s += 1
            self._tool_counts[command_id] = (s, t)
            self._raw.tool_success_counts = dict(self._tool_counts)

        # Update endpoint context
        if target_endpoint:
            self._raw.current_endpoint = target_endpoint
            self._raw.endpoint_has_params = "?" in target_endpoint or "=" in target_endpoint
            self._raw.endpoint_depth = target_endpoint.count("/")

            if failure_class:
                self._raw.endpoint_failure_classes[failure_class] = (
                    self._raw.endpoint_failure_classes.get(failure_class, 0) + 1
                )
            if success:
                self._raw.endpoint_success_count += 1

        # Update HTTP code distribution
        if http_status:
            bucket = f"{http_status // 100}xx"
            self._raw.http_code_dist[bucket] = self._raw.http_code_dist.get(bucket, 0) + 1

        # WAF detection
        if failure_class == "WAF_BLOCK":
            self._raw.waf_detected = True

        # Update finding rate
        if self._total_steps > 0:
            self._raw.finding_rate = self._raw.total_findings / self._total_steps

    def update_from_finding(
        self,
        validated: bool = False,
        false_positive: bool = False,
    ):
        """Update state when a finding is discovered."""
        self._raw.total_findings += 1
        if validated:
            self._raw.validated_findings += 1
        if false_positive:
            self._raw.false_positives += 1
        self._raw.time_since_last_finding_sec = 0.0

    def update_phase(self, phase: str):
        """Update current pentesting phase."""
        self._raw.current_phase = phase

    def update_tech_stack(self, tech_stack: List[str]):
        """Update detected technology stack."""
        self._raw.tech_stack = tech_stack

    def update_waf(self, vendor: str):
        """Update detected WAF vendor."""
        self._raw.waf_detected = True
        self._raw.waf_vendor = vendor

    def update_cross_run_learnings(
        self,
        past_findings: int = 0,
        past_bypasses: int = 0,
        hardened_endpoints: int = 0,
        past_false_positives: int = 0,
        technique_effectiveness: Optional[Dict[str, float]] = None,
    ):
        """Update cross-run learning context."""
        self._raw.past_finding_count = past_findings
        self._raw.past_bypass_count = past_bypasses
        self._raw.hardened_endpoint_count = hardened_endpoints
        self._raw.past_false_positive_count = past_false_positives
        if technique_effectiveness:
            self._raw.technique_effectiveness = technique_effectiveness

    def update_discovery_state(
        self,
        unique_domains: int = 0,
        unique_params: int = 0,
        queue_depth: int = 0,
    ):
        """Update discovery metrics."""
        self._raw.unique_domains = unique_domains
        self._raw.unique_params = unique_params
        self._raw.queue_depth = queue_depth

    def update_from_agent_memory(self, memory: Any):
        """
        Bulk update from an AgentMemory instance.

        Reads findings, endpoints, tech stack, and other
        accumulated knowledge from the agent's memory.
        """
        # Findings
        if hasattr(memory, "findings"):
            self._raw.total_findings = len(getattr(memory, "findings", []))

        # Tech stack
        if hasattr(memory, "tech_stack"):
            self._raw.tech_stack = list(getattr(memory, "tech_stack", []))

        # WAF
        if hasattr(memory, "waf_detected"):
            self._raw.waf_detected = bool(memory.waf_detected)
        if hasattr(memory, "waf_vendor"):
            self._raw.waf_vendor = str(getattr(memory, "waf_vendor", "none"))

        # Endpoints
        if hasattr(memory, "discovered_endpoints"):
            self._raw.unique_params = len(getattr(memory, "discovered_endpoints", set()))

    def update_from_graph_stats(self, graph_stats: Dict[str, Dict[str, Any]]):
        """
        Update endpoint context from RuntimeTechniqueGraph stats.

        Args:
            graph_stats: Output of RuntimeTechniqueGraph.get_endpoint_stats()
        """
        if not graph_stats:
            return

        # Update endpoint action count for current endpoint
        ep = self._raw.current_endpoint
        if ep and ep in graph_stats:
            stats = graph_stats[ep]
            self._raw.endpoint_action_count = stats.get("action_count", 0)
            self._raw.endpoint_success_count = stats.get("success_count", 0)
            self._raw.endpoint_failure_classes = stats.get("failure_classes", {})

    def reset(self):
        """Reset encoder for a new run."""
        self._raw = RawState(
            current_phase=self._raw.current_phase,
            specialty=self._raw.specialty,
        )
        self._tool_counts.clear()
        self._total_steps = 0
