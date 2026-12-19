"""
Mission State — Aggregated run-level state for the adaptive learning system.

Tracks per-endpoint attempt counts, failure classifications, active bypasses,
and adaptation budget consumption. Extends the IntelligenceStore pattern with
Redis hash storage and 2hr TTL.

Consumed by the orchestrator to:
- Track which endpoints are hardened (stop wasting agent cycles)
- Propagate working bypasses to all agents
- Enforce global adaptation budgets
- Cluster failures for systemic pattern detection
"""
import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class EndpointState:
    """Tracks adaptation state for a single endpoint."""

    url: str = ""
    total_attempts: int = 0
    successful_techniques: List[str] = field(default_factory=list)
    failed_techniques: List[str] = field(default_factory=list)
    failure_classes: Dict[str, int] = field(default_factory=dict)  # class → count
    is_hardened: bool = False
    last_attempt_at: str = ""
    last_failure_class: str = ""


@dataclass
class ActiveBypass:
    """A working bypass technique discovered by an agent."""

    technique_id: str = ""
    action_type: str = ""
    command_id: Optional[str] = None
    target_endpoint: str = ""
    failure_class_bypassed: str = ""
    parameters: Dict[str, Any] = field(default_factory=dict)
    discovered_by: str = ""            # agent_id
    discovered_at: str = ""
    reasoning: str = ""


@dataclass
class MissionState:
    """Aggregated run-level state for adaptive learning.

    Single source of truth for the current engagement, continuously updated
    by the orchestrator from ETR stream data.
    """

    run_id: str = ""
    current_phase: str = ""
    started_at: str = ""
    last_updated_at: str = ""

    # Telemetry counters
    total_etrs: int = 0
    total_failures: int = 0
    total_successes: int = 0
    total_adaptations: int = 0

    # Per-endpoint state
    endpoints: Dict[str, EndpointState] = field(default_factory=dict)

    # Working bypasses available for all agents
    active_bypasses: List[ActiveBypass] = field(default_factory=list)

    # Adaptation budget
    adaptation_budget_used: int = 0
    adaptation_budget_max: int = 50

    # Failure pattern clusters (populated by FailureClusterAnalyzer in Phase 4)
    systemic_patterns: List[Dict[str, Any]] = field(default_factory=list)


class MissionStateManager:
    """Manages the MissionState in Redis.

    Runs in the orchestrator pod. Consumes ETR records from the
    disc:{run_id}:etr stream and updates the aggregated state.
    """

    _REDIS_SECTION = "mission_state"
    _REDIS_TTL = 7200  # 2 hours

    def __init__(self, redis_client=None):
        self._redis = redis_client
        self._local_cache: Dict[str, MissionState] = {}

    def _key(self, run_id: str) -> str:
        return f"intel:{run_id}:{self._REDIS_SECTION}"

    def get_state(self, run_id: str) -> MissionState:
        """Get or create the MissionState for a run."""
        # Check local cache first
        if run_id in self._local_cache:
            return self._local_cache[run_id]

        # Try Redis
        state = self._load_from_redis(run_id)
        if state:
            self._local_cache[run_id] = state
            return state

        # Create new
        state = MissionState(
            run_id=run_id,
            started_at=datetime.now(timezone.utc).isoformat(),
        )
        self._local_cache[run_id] = state
        return state

    def update_from_etr(self, etr_data: Dict[str, Any]) -> None:
        """Update MissionState from a raw ETR dict (consumed from Redis Stream).

        This is called by the orchestrator for each ETR consumed from
        disc:{run_id}:etr.
        """
        run_id = etr_data.get("run_id", "")
        if not run_id:
            return

        state = self.get_state(run_id)

        # Update global counters
        state.total_etrs += 1
        state.last_updated_at = datetime.now(timezone.utc).isoformat()

        success = etr_data.get("success", False)
        if success:
            state.total_successes += 1
        else:
            state.total_failures += 1

        if etr_data.get("adaptation_round", 0) > 0:
            state.total_adaptations += 1

        # Update per-endpoint state
        endpoint = etr_data.get("target_endpoint", "")
        if endpoint:
            ep_state = state.endpoints.get(endpoint)
            if not ep_state:
                ep_state = EndpointState(url=etr_data.get("target_url", ""))
                state.endpoints[endpoint] = ep_state

            ep_state.total_attempts += 1
            ep_state.last_attempt_at = etr_data.get("timestamp", "")

            technique_id = etr_data.get("technique_id") or etr_data.get("etr_id", "")
            if success:
                if technique_id not in ep_state.successful_techniques:
                    ep_state.successful_techniques.append(technique_id)
            else:
                if technique_id not in ep_state.failed_techniques:
                    ep_state.failed_techniques.append(technique_id)

                failure_class = etr_data.get("failure_class", "UNKNOWN")
                ep_state.failure_classes[failure_class] = (
                    ep_state.failure_classes.get(failure_class, 0) + 1
                )
                ep_state.last_failure_class = failure_class

        # Update adaptation budget
        if etr_data.get("adaptation_round", 0) > 0:
            state.adaptation_budget_used += 1

        # Persist
        self._save_to_redis(run_id, state)

    def get_endpoint_state(
        self, run_id: str, endpoint: str
    ) -> Optional[EndpointState]:
        """Get the state for a specific endpoint."""
        state = self.get_state(run_id)
        return state.endpoints.get(endpoint)

    def mark_hardened(self, run_id: str, endpoint: str) -> None:
        """Mark an endpoint as hardened (stop wasting agent cycles on it)."""
        state = self.get_state(run_id)
        ep_state = state.endpoints.get(endpoint)
        if ep_state:
            ep_state.is_hardened = True
            logger.info("Endpoint marked as HARDENED: %s (run %s)", endpoint, run_id)
            self._save_to_redis(run_id, state)

    def register_bypass(self, run_id: str, bypass: ActiveBypass) -> None:
        """Register a working bypass for cross-agent sharing."""
        state = self.get_state(run_id)
        # Deduplicate by technique_id
        existing_ids = {b.technique_id for b in state.active_bypasses}
        if bypass.technique_id not in existing_ids:
            state.active_bypasses.append(bypass)
            logger.info(
                "Registered bypass: %s bypasses %s on %s (discovered by %s)",
                bypass.technique_id, bypass.failure_class_bypassed,
                bypass.target_endpoint, bypass.discovered_by,
            )
            self._save_to_redis(run_id, state)

    def get_active_bypasses(self, run_id: str) -> List[ActiveBypass]:
        """Get all active bypasses for a run."""
        state = self.get_state(run_id)
        return state.active_bypasses

    def get_hardened_endpoints(self, run_id: str) -> List[str]:
        """Get all endpoints marked as hardened."""
        state = self.get_state(run_id)
        return [ep for ep, s in state.endpoints.items() if s.is_hardened]

    def is_adaptation_budget_exhausted(self, run_id: str) -> bool:
        """Check if the global adaptation budget has been consumed."""
        state = self.get_state(run_id)
        return state.adaptation_budget_used >= state.adaptation_budget_max

    def cleanup(self, run_id: str) -> None:
        """Remove state for a completed run."""
        self._local_cache.pop(run_id, None)
        if self._redis:
            try:
                self._redis.delete(self._key(run_id))
            except Exception:
                pass

    # ── Redis persistence ──

    def _save_to_redis(self, run_id: str, state: MissionState) -> None:
        """Persist MissionState to Redis."""
        if not self._redis:
            return
        try:
            data = _serialize_mission_state(state)
            self._redis.set(self._key(run_id), json.dumps(data, default=str), ex=self._REDIS_TTL)
        except Exception as e:
            logger.debug("MissionState Redis save failed: %s", e)

    def _load_from_redis(self, run_id: str) -> Optional[MissionState]:
        """Load MissionState from Redis."""
        if not self._redis:
            return None
        try:
            raw = self._redis.get(self._key(run_id))
            if raw:
                data = json.loads(raw)
                return _deserialize_mission_state(data)
        except Exception as e:
            logger.debug("MissionState Redis load failed: %s", e)
        return None


def _serialize_mission_state(state: MissionState) -> Dict[str, Any]:
    """Serialize MissionState to a JSON-friendly dict."""
    data = {
        "run_id": state.run_id,
        "current_phase": state.current_phase,
        "started_at": state.started_at,
        "last_updated_at": state.last_updated_at,
        "total_etrs": state.total_etrs,
        "total_failures": state.total_failures,
        "total_successes": state.total_successes,
        "total_adaptations": state.total_adaptations,
        "adaptation_budget_used": state.adaptation_budget_used,
        "adaptation_budget_max": state.adaptation_budget_max,
        "systemic_patterns": state.systemic_patterns,
        "endpoints": {k: asdict(v) for k, v in state.endpoints.items()},
        "active_bypasses": [asdict(b) for b in state.active_bypasses],
    }
    return data


def _deserialize_mission_state(data: Dict[str, Any]) -> MissionState:
    """Deserialize MissionState from a dict."""
    endpoints = {}
    for k, v in data.get("endpoints", {}).items():
        if isinstance(v, dict):
            endpoints[k] = EndpointState(**{
                key: val for key, val in v.items()
                if key in EndpointState.__dataclass_fields__
            })

    bypasses = []
    for b in data.get("active_bypasses", []):
        if isinstance(b, dict):
            bypasses.append(ActiveBypass(**{
                key: val for key, val in b.items()
                if key in ActiveBypass.__dataclass_fields__
            }))

    return MissionState(
        run_id=data.get("run_id", ""),
        current_phase=data.get("current_phase", ""),
        started_at=data.get("started_at", ""),
        last_updated_at=data.get("last_updated_at", ""),
        total_etrs=data.get("total_etrs", 0),
        total_failures=data.get("total_failures", 0),
        total_successes=data.get("total_successes", 0),
        total_adaptations=data.get("total_adaptations", 0),
        adaptation_budget_used=data.get("adaptation_budget_used", 0),
        adaptation_budget_max=data.get("adaptation_budget_max", 50),
        systemic_patterns=data.get("systemic_patterns", []),
        endpoints=endpoints,
        active_bypasses=bypasses,
    )
