"""
Adaptation Circuit Breaker — Redis-backed shared state across all agents in a run.

State machine:
- CLOSED: Normal operation, adaptations allowed
- OPEN: Endpoint is hardened, no more adaptations (budget exhausted)
- HALF_OPEN: One retry allowed after cooldown period

When ANY agent opens a circuit for an endpoint, ALL agents for that run
immediately see it and stop wasting requests. Prevents 15 agents × 8 attempts
= 120 wasted requests on hardened endpoints.

Redis key: circuit:{run_id}:{endpoint_hash}
"""
import hashlib
import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class CircuitState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


@dataclass
class EndpointCircuit:
    """Circuit state for a single endpoint (local cache)."""

    endpoint: str = ""
    state: CircuitState = CircuitState.CLOSED
    total_attempts: int = 0
    failure_count: int = 0
    success_count: int = 0
    failure_class_counts: Dict[str, int] = field(default_factory=dict)
    last_failure_class: str = ""
    opened_at: float = 0.0
    half_open_attempt: bool = False


class AdaptationCircuitBreaker:
    """Per-endpoint circuit breaker — Redis-backed for cross-agent sharing.

    Falls back to in-memory if Redis is unavailable.

    Configurable via environment variables:
    - CIRCUIT_BREAKER_MAX_ATTEMPTS: total attempts before OPEN (default 8)
    - CIRCUIT_BREAKER_MAX_SAME_CLASS: same failure class before OPEN (default 3)
    - CIRCUIT_BREAKER_COOLDOWN_SEC: seconds before HALF_OPEN (default 300)
    """

    def __init__(self, run_id: str = "", redis_url: str = ""):
        self._max_attempts = int(os.getenv("CIRCUIT_BREAKER_MAX_ATTEMPTS", "8"))
        self._max_same_class = int(os.getenv("CIRCUIT_BREAKER_MAX_SAME_CLASS", "3"))
        self._cooldown_sec = int(os.getenv("CIRCUIT_BREAKER_COOLDOWN_SEC", "300"))
        self._circuits: Dict[str, EndpointCircuit] = {}
        self._run_id = run_id
        self._redis = None
        self._redis_url = redis_url or os.getenv("REDIS_URL", "")
        if self._redis_url and self._run_id:
            try:
                import redis
                self._redis = redis.Redis.from_url(
                    self._redis_url,
                    decode_responses=True,
                    socket_connect_timeout=3,
                    socket_timeout=2,
                )
                self._redis.ping()
            except Exception as e:
                logger.debug("CircuitBreaker Redis unavailable (%s), local-only mode", e)
                self._redis = None

    def _endpoint_hash(self, endpoint: str) -> str:
        return hashlib.md5(endpoint.encode()).hexdigest()[:16]

    def _redis_key(self, endpoint: str) -> str:
        return f"circuit:{self._run_id}:{self._endpoint_hash(endpoint)}"

    def should_allow(self, endpoint: str, failure_class: str = None) -> bool:
        """Check if adaptation attempts are still allowed for this endpoint.

        Checks Redis first (shared state), falls back to local.
        """
        # Check Redis shared state
        if self._redis:
            try:
                key = self._redis_key(endpoint)
                state = self._redis.hget(key, "state")
                if state == "OPEN":
                    opened_at = float(self._redis.hget(key, "opened_at") or 0)
                    elapsed = time.time() - opened_at
                    if elapsed >= self._cooldown_sec:
                        self._redis.hset(key, mapping={
                            "state": "HALF_OPEN",
                            "half_open_attempt": "0",
                        })
                        logger.info("Circuit HALF_OPEN (shared): %s", endpoint[:60])
                        return True
                    return False
                if state == "HALF_OPEN":
                    attempt = self._redis.hget(key, "half_open_attempt")
                    if attempt == "0":
                        return True
                    return False
            except Exception:
                pass  # Fall through to local

        # Local fallback
        circuit = self._circuits.get(endpoint)
        if not circuit:
            return True

        if circuit.state == CircuitState.CLOSED:
            return True

        if circuit.state == CircuitState.OPEN:
            elapsed = time.monotonic() - circuit.opened_at
            if elapsed >= self._cooldown_sec:
                circuit.state = CircuitState.HALF_OPEN
                circuit.half_open_attempt = False
                logger.info("Circuit HALF_OPEN for endpoint %s (cooldown %.0fs)", endpoint[:60], elapsed)
                return True
            return False

        if circuit.state == CircuitState.HALF_OPEN:
            if not circuit.half_open_attempt:
                circuit.half_open_attempt = True
                return True
            return False

        return True

    def record_attempt(
        self, endpoint: str, success: bool, failure_class: str = None
    ) -> None:
        """Record an adaptation attempt — updates both Redis (shared) and local state."""
        # Update Redis shared state
        if self._redis:
            try:
                key = self._redis_key(endpoint)
                pipe = self._redis.pipeline()
                pipe.hincrby(key, "total_attempts", 1)

                if success:
                    pipe.hincrby(key, "success_count", 1)
                    pipe.execute()
                    # Check if HALF_OPEN → close
                    state = self._redis.hget(key, "state")
                    if state == "HALF_OPEN":
                        self._redis.hset(key, mapping={
                            "state": "CLOSED",
                            "failure_count": "0",
                        })
                        logger.info("Circuit CLOSED (shared): %s (recovery)", endpoint[:60])
                else:
                    new_failures = pipe.hincrby(key, "failure_count", 1)
                    if failure_class:
                        pipe.hincrby(key, f"fc:{failure_class}", 1)
                    pipe.execute()

                    # Re-read failure_count after pipeline
                    failure_count = int(self._redis.hget(key, "failure_count") or 0)
                    state = self._redis.hget(key, "state") or "CLOSED"

                    should_open = False
                    if failure_count >= self._max_attempts:
                        should_open = True
                    elif failure_class:
                        class_count = int(self._redis.hget(key, f"fc:{failure_class}") or 0)
                        if class_count >= self._max_same_class:
                            should_open = True

                    if state == "HALF_OPEN":
                        self._redis.hset(key, mapping={
                            "state": "OPEN",
                            "opened_at": str(time.time()),
                        })
                        logger.info("Circuit re-OPENED (shared): %s", endpoint[:60])
                    elif should_open and state == "CLOSED":
                        self._redis.hset(key, mapping={
                            "state": "OPEN",
                            "opened_at": str(time.time()),
                        })
                        logger.info("Circuit OPENED (shared): %s (%d failures)", endpoint[:60], failure_count)

                self._redis.expire(key, 7200)  # 2h TTL
            except Exception as e:
                logger.debug("CircuitBreaker Redis error: %s", e)

        # Also update local state
        circuit = self._get_or_create(endpoint)
        circuit.total_attempts += 1

        if success:
            circuit.success_count += 1
            if circuit.state == CircuitState.HALF_OPEN:
                circuit.state = CircuitState.CLOSED
                circuit.failure_count = 0
                circuit.failure_class_counts.clear()
        else:
            circuit.failure_count += 1
            if failure_class:
                circuit.last_failure_class = failure_class
                circuit.failure_class_counts[failure_class] = (
                    circuit.failure_class_counts.get(failure_class, 0) + 1
                )

            if circuit.state == CircuitState.HALF_OPEN:
                circuit.state = CircuitState.OPEN
                circuit.opened_at = time.monotonic()
            elif circuit.state == CircuitState.CLOSED:
                if circuit.failure_count >= self._max_attempts:
                    circuit.state = CircuitState.OPEN
                    circuit.opened_at = time.monotonic()
                elif failure_class:
                    class_count = circuit.failure_class_counts.get(failure_class, 0)
                    if class_count >= self._max_same_class:
                        circuit.state = CircuitState.OPEN
                        circuit.opened_at = time.monotonic()

    def get_state(self, endpoint: str) -> Optional[CircuitState]:
        """Get the current circuit state for an endpoint."""
        if self._redis:
            try:
                key = self._redis_key(endpoint)
                state = self._redis.hget(key, "state")
                if state:
                    return CircuitState(state)
            except Exception:
                pass
        circuit = self._circuits.get(endpoint)
        return circuit.state if circuit else None

    def get_hardened_endpoints(self) -> List[str]:
        """Return endpoints where the circuit is OPEN (stop testing these)."""
        return [
            ep for ep, circuit in self._circuits.items()
            if circuit.state == CircuitState.OPEN
        ]

    def get_stats(self) -> Dict[str, Dict]:
        """Get circuit stats for all tracked endpoints."""
        return {
            ep: {
                "state": circuit.state.value,
                "total_attempts": circuit.total_attempts,
                "failures": circuit.failure_count,
                "successes": circuit.success_count,
                "failure_classes": dict(circuit.failure_class_counts),
            }
            for ep, circuit in self._circuits.items()
        }

    def _get_or_create(self, endpoint: str) -> EndpointCircuit:
        """Get or create a circuit for an endpoint."""
        if endpoint not in self._circuits:
            self._circuits[endpoint] = EndpointCircuit(endpoint=endpoint)
        return self._circuits[endpoint]
