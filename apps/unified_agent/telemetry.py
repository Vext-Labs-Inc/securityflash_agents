"""
Execution Telemetry — Structured telemetry records for every agent action.

Replaces the crude {type, target, goal, outcome} action tracking with rich
structured data including HTTP status codes, response previews, WAF signatures,
timing data, and environmental context.

ETRs flow through the existing DiscoveryQueue Redis Streams mechanism using
discovery_type="etr". The orchestrator consumes them to build the global
MissionState and TechniqueGraph.
"""
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse
from uuid import uuid4

logger = logging.getLogger(__name__)


@dataclass
class ExecutionTelemetryRecord:
    """Structured telemetry for every agent action.

    Captures enough context to classify failures, reason about alternatives,
    and track technique lineage across adaptation cycles.
    """

    # Identity
    etr_id: str = ""
    run_id: str = ""
    agent_id: str = ""
    specialty: str = ""
    timestamp: str = ""

    # Action context
    action_type: str = ""           # browser, cli_tool, desktop, analyze, research
    command_id: Optional[str] = None  # e.g. "vuln.xss", "web.dast_scan"
    target_url: str = ""
    target_endpoint: str = ""       # path component of URL
    parameters: Dict[str, Any] = field(default_factory=dict)
    technique_id: Optional[str] = None  # link to TechniqueGraph node

    # Execution result
    success: bool = False
    exit_code: Optional[int] = None
    execution_time_sec: float = 0.0
    http_status: Optional[int] = None
    response_body_preview: str = ""  # first 500 chars
    stderr_preview: str = ""         # first 500 chars

    # Failure classification (populated by FailureClassifier in Phase 2)
    failure_class: Optional[str] = None
    failure_signals: Dict[str, Any] = field(default_factory=dict)

    # Environmental context
    env_context: Dict[str, Any] = field(default_factory=dict)

    # Adaptation metadata
    parent_etr_id: Optional[str] = None  # if adapted from a prior attempt
    adaptation_round: int = 0             # 0 = original, 1+ = adaptation

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dict for Redis/JSON transport."""
        return asdict(self)

    def to_summary_dict(self) -> Dict[str, Any]:
        """Compact summary for LLM prompt context (backward compat with _action_history)."""
        return {
            "type": self.action_type,
            "target": self.target_url[:100] if self.target_url else "",
            "goal": self.parameters.get("goal", "")[:80],
            "outcome": "success" if self.success else (self.failure_class or "failed"),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExecutionTelemetryRecord":
        """Deserialize from dict."""
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


class TelemetryCollector:
    """Collects and publishes Execution Telemetry Records.

    Runs in-process within the agent pod. Publishes to the existing
    DiscoveryQueue Redis Streams using discovery_type="etr".
    """

    # Max ETRs to buffer locally (for failure-per-endpoint queries)
    _MAX_LOCAL_BUFFER = 500

    def __init__(
        self,
        run_id: str,
        agent_id: str,
        specialty: str,
        discovery_queue=None,
    ):
        self.run_id = run_id
        self.agent_id = agent_id
        self.specialty = specialty
        self._discovery_queue = discovery_queue
        self._buffer: List[ExecutionTelemetryRecord] = []
        self._start_time = time.monotonic()
        self._enabled = os.getenv("TELEMETRY_ETR_ENABLED", "true").lower() in ("true", "1", "yes")

    @property
    def elapsed_minutes(self) -> float:
        """Minutes since collector was created (proxy for run duration on this agent)."""
        return (time.monotonic() - self._start_time) / 60.0

    def record(
        self,
        action: Dict[str, Any],
        result: Dict[str, Any],
        command_id: Optional[str] = None,
        **overrides,
    ) -> ExecutionTelemetryRecord:
        """Create an ETR from an action+result pair.

        Extracts structured telemetry fields from the result dict format used
        by _execute_cli_tool() and _execute_browser_action().

        Args:
            action: The action dict {action_type, target, params}
            result: The result dict from execution
            command_id: Explicit command_id override (e.g. "vuln.xss")
            **overrides: Additional field overrides (parent_etr_id, adaptation_round, etc.)
        """
        target_url = action.get("target", "")
        try:
            parsed = urlparse(target_url)
            target_endpoint = parsed.path or "/"
        except Exception:
            target_endpoint = target_url[:200]

        # Determine success from result
        success = result.get("success", False)
        if not success and result.get("status") in ("SUCCESS", "COMPLETED"):
            success = True

        # Extract command_id from action or result
        effective_command_id = command_id or result.get("tool") or action.get("target", "")
        if action.get("action_type") == "browser":
            effective_command_id = None  # browser actions don't have command_ids

        # Build the ETR
        etr = ExecutionTelemetryRecord(
            etr_id=str(uuid4()),
            run_id=self.run_id,
            agent_id=self.agent_id,
            specialty=self.specialty,
            timestamp=datetime.now(timezone.utc).isoformat(),
            action_type=action.get("action_type", ""),
            command_id=effective_command_id,
            target_url=target_url,
            target_endpoint=target_endpoint,
            parameters=action.get("params", {}),
            success=success,
            exit_code=result.get("exit_code"),
            execution_time_sec=result.get("execution_time_sec", 0.0),
            http_status=result.get("http_status"),
            response_body_preview=(result.get("stdout", "") or "")[:500],
            stderr_preview=(result.get("stderr", "") or "")[:500],
            env_context={
                "elapsed_min": round(self.elapsed_minutes, 1),
                "iteration": overrides.pop("iteration", 0),
                "prior_attempts_on_endpoint": self._count_attempts_for_endpoint(target_endpoint),
            },
        )

        # Apply overrides (parent_etr_id, adaptation_round, technique_id, etc.)
        for key, value in overrides.items():
            if hasattr(etr, key):
                setattr(etr, key, value)

        # Buffer locally
        self._buffer.append(etr)
        if len(self._buffer) > self._MAX_LOCAL_BUFFER:
            self._buffer = self._buffer[-self._MAX_LOCAL_BUFFER:]

        return etr

    def publish(self, etr: ExecutionTelemetryRecord) -> bool:
        """Publish ETR to Redis Streams via DiscoveryQueue.

        Uses discovery_type="etr" on the existing stream infrastructure:
        disc:{run_id}:etr
        """
        if not self._enabled:
            return False

        if not self._discovery_queue or not self._discovery_queue.available:
            return False

        try:
            return self._discovery_queue.publish("etr", etr.to_dict())
        except Exception as e:
            logger.debug("ETR publish failed: %s", e)
            return False

    def get_recent(self, count: int = 50) -> List[ExecutionTelemetryRecord]:
        """Return the most recent ETRs from the local buffer."""
        return self._buffer[-count:]

    def get_failures(self, count: int = 20) -> List[ExecutionTelemetryRecord]:
        """Return recent failed ETRs."""
        failures = [etr for etr in self._buffer if not etr.success]
        return failures[-count:]

    def get_failures_for_endpoint(
        self,
        endpoint: str,
        count: int = 10,
    ) -> List[ExecutionTelemetryRecord]:
        """Return failed ETRs for a specific endpoint."""
        matches = [
            etr for etr in self._buffer
            if not etr.success and etr.target_endpoint == endpoint
        ]
        return matches[-count:]

    def get_attempts_for_endpoint(
        self,
        endpoint: str,
        count: int = 20,
    ) -> List[ExecutionTelemetryRecord]:
        """Return all ETRs (success + failure) for a specific endpoint."""
        matches = [etr for etr in self._buffer if etr.target_endpoint == endpoint]
        return matches[-count:]

    def _count_attempts_for_endpoint(self, endpoint: str) -> int:
        """Count total attempts on an endpoint from local buffer."""
        return sum(1 for etr in self._buffer if etr.target_endpoint == endpoint)

    @property
    def total_recorded(self) -> int:
        return len(self._buffer)

    @property
    def total_failures(self) -> int:
        return sum(1 for etr in self._buffer if not etr.success)

    @property
    def total_successes(self) -> int:
        return sum(1 for etr in self._buffer if etr.success)
