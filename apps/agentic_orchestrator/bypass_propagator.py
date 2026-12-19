"""
Bypass Propagator — Detects successful adaptations and broadcasts to all agents.

Runs in the orchestrator's polling loop. When an ETR shows success=True AND
has a parent_etr_id (meaning it's an adaptation), this is a working bypass.
The bypass is published to disc:{run_id}:bypass for all agents to consume.

Agents register received bypasses with their ReflectionEngine, which injects
them into LLM prompts so adapted techniques can leverage cross-agent discoveries.
"""
import json
import logging
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


@dataclass
class Bypass:
    """A working bypass discovered through adaptation."""

    bypass_id: str = ""             # technique_id of the successful adaptation
    agent_id: str = ""
    specialty: str = ""
    target_endpoint: str = ""
    failure_class_bypassed: str = ""  # what failure class was overcome
    original_technique_id: str = ""   # what was tried first (and failed)
    successful_action: Dict[str, Any] = field(default_factory=dict)
    adaptation_round: int = 0
    confidence: float = 0.0
    created_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BypassPropagator:
    """Detects and broadcasts working bypasses across the agent swarm.

    Usage in orchestrator:
        propagator = BypassPropagator(redis_client)
        # In ETR processing loop:
        bypass = propagator.process_etr(etr_data)
        if bypass:
            propagator.broadcast_bypass(run_id, bypass)
    """

    def __init__(self, redis_client=None):
        self._redis = redis_client
        self._broadcast_count = 0
        self._seen_bypasses: Set[str] = set()  # technique_ids already broadcast
        self._enabled = os.getenv("BYPASS_PROPAGATION_ENABLED", "false").lower() in (
            "true", "1", "yes",
        )

    @property
    def enabled(self) -> bool:
        return self._enabled

    def process_etr(self, etr_data: Dict[str, Any]) -> Optional[Bypass]:
        """Check if an ETR represents a working bypass.

        A bypass is detected when:
        1. The ETR is successful (success=True)
        2. It has a parent_etr_id (meaning it's an adaptation)
        3. The parent was a failure (implied by the adaptation chain)
        4. We haven't already broadcast this bypass

        Returns a Bypass object if detected, None otherwise.
        """
        if not self._enabled:
            return None

        if not etr_data.get("success", False):
            return None

        parent_id = etr_data.get("parent_etr_id")
        if not parent_id:
            return None  # Not an adaptation — original action

        technique_id = etr_data.get("technique_id", etr_data.get("etr_id", ""))
        if technique_id in self._seen_bypasses:
            return None  # Already broadcast

        self._seen_bypasses.add(technique_id)

        bypass = Bypass(
            bypass_id=technique_id,
            agent_id=etr_data.get("agent_id", ""),
            specialty=etr_data.get("specialty", ""),
            target_endpoint=etr_data.get("target_endpoint", ""),
            failure_class_bypassed=etr_data.get("failure_class", "UNKNOWN"),
            original_technique_id=parent_id,
            successful_action={
                "action_type": etr_data.get("action_type", ""),
                "command_id": etr_data.get("command_id"),
                "target_url": etr_data.get("target_url", ""),
                "parameters": etr_data.get("parameters", {}),
            },
            adaptation_round=int(etr_data.get("adaptation_round", 0)),
            confidence=0.8,  # Empirical: successful adaptation is high-confidence
            created_at=datetime.now(timezone.utc).isoformat(),
        )

        logger.info(
            "Bypass detected: agent %s bypassed %s on %s (technique %s, round %d)",
            bypass.agent_id,
            bypass.failure_class_bypassed,
            bypass.target_endpoint[:60],
            bypass.bypass_id[:12],
            bypass.adaptation_round,
        )

        return bypass

    def broadcast_bypass(self, run_id: str, bypass: Bypass) -> bool:
        """Publish a working bypass to the bypass stream.

        All agents in the run will consume from disc:{run_id}:bypass
        and register the bypass with their ReflectionEngine.
        """
        if not self._redis:
            logger.debug("BypassPropagator: no Redis client, skipping broadcast")
            return False

        stream_key = f"disc:{run_id}:bypass"
        try:
            data = json.dumps(bypass.to_dict(), default=str)
            self._redis.xadd(
                stream_key,
                {
                    "data": data,
                    "agent_id": bypass.agent_id,
                    "specialty": bypass.specialty,
                    "ts": bypass.created_at,
                },
                maxlen=1000,
            )
            self._broadcast_count += 1

            logger.info(
                "Broadcast bypass to %s: %s bypassed %s (total broadcasts: %d)",
                stream_key,
                bypass.bypass_id[:12],
                bypass.failure_class_bypassed,
                self._broadcast_count,
            )
            return True

        except Exception as e:
            logger.warning("BypassPropagator broadcast error: %s", e)
            return False

    def get_stats(self) -> Dict[str, Any]:
        """Get propagation statistics."""
        return {
            "bypasses_detected": len(self._seen_bypasses),
            "bypasses_broadcast": self._broadcast_count,
            "enabled": self._enabled,
        }
