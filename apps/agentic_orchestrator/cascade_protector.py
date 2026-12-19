"""System-wide cascade protection for VEXT's multi-agent swarm.

Detects when multiple agents simultaneously trigger WAF blocks (429/403)
and coordinates a global throttle/pause to prevent target-wide IP bans.

The per-endpoint circuit breaker (8 attempts) and per-domain rate limiter
(60s window) are insufficient when 27 agents hit different endpoints on
the same target concurrently. This module provides swarm-level coordination.

Feature flag: VEXT_CASCADE_PROTECTION_ENABLED (default false)
"""
import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Any

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    redis = None

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

FEATURE_FLAG = "VEXT_CASCADE_PROTECTION_ENABLED"

# How many distinct agents must report blocks within the window to trigger
CASCADE_AGENT_THRESHOLD = 3
# Time window (seconds) in which blocks from N agents constitute a cascade
CASCADE_WINDOW_SEC = 30

# Cooldown durations per escalation level
THROTTLE_COOLDOWN_SEC = 60
PAUSE_COOLDOWN_SEC = 300

# Resume rate after first throttle (percentage of normal rate)
THROTTLE_RESUME_RATE_PCT = 50

# Window in which repeated cascades trigger escalation
ESCALATION_WINDOW_SEC = 600  # 10 minutes

# Per-domain global rate ceiling (requests per minute across ALL agents)
MAX_RPM_ENV = "VEXT_MAX_REQUESTS_PER_DOMAIN_PER_MINUTE"
DEFAULT_MAX_RPM = 120

# Redis key TTLs
STATE_TTL_SEC = 900   # 15 min
COUNTER_TTL_SEC = 120


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

class CascadeState(str, Enum):
    NORMAL = "NORMAL"
    THROTTLED = "THROTTLED"
    PAUSED = "PAUSED"
    EMERGENCY = "EMERGENCY"


@dataclass
class ThrottleDirective:
    state: CascadeState
    cooldown_seconds: int
    resume_rate_pct: int
    reason: str


# ---------------------------------------------------------------------------
# CascadeProtector
# ---------------------------------------------------------------------------

class CascadeProtector:
    """Swarm-wide cascade detection and throttle coordination via Redis."""

    def __init__(self, run_id: str, redis_url: str = None):
        self.run_id = run_id
        self.enabled = os.getenv(FEATURE_FLAG, "false").lower() in ("true", "1", "yes")
        self.max_rpm = int(os.getenv(MAX_RPM_ENV, str(DEFAULT_MAX_RPM)))
        self._redis: Optional[Any] = None

        if not self.enabled:
            logger.info("Cascade protection disabled (set %s=true to enable)", FEATURE_FLAG)
            return

        if redis_url and REDIS_AVAILABLE:
            try:
                self._redis = redis.from_url(redis_url, decode_responses=True)
                self._redis.ping()
                logger.info("CascadeProtector connected to Redis for run %s", run_id)
            except Exception as exc:
                logger.warning("CascadeProtector Redis connection failed: %s", exc)
                self._redis = None
        else:
            logger.warning("CascadeProtector: Redis unavailable, cascade protection inactive")

    # -- key helpers --------------------------------------------------------

    def _key(self, suffix: str) -> str:
        return f"cascade:{self.run_id}:{suffix}"

    # -- public API ---------------------------------------------------------

    def record_request(self, domain: str, agent_id: str) -> None:
        """Increment the global request counter for the current minute."""
        if not self._redis:
            return
        try:
            minute_bucket = int(time.time() // 60)
            pipe = self._redis.pipeline(transaction=False)
            # Global counter
            gkey = self._key(f"requests:{minute_bucket}")
            pipe.incr(gkey)
            pipe.expire(gkey, COUNTER_TTL_SEC)
            # Per-domain RPM counter
            dkey = self._key(f"domain:{domain}:rpm")
            pipe.incr(dkey)
            pipe.expire(dkey, 60)
            pipe.execute()
        except Exception as exc:
            logger.debug("record_request error: %s", exc)

    def record_block(self, domain: str, agent_id: str, status_code: int) -> None:
        """Record a WAF block event (429 or 403)."""
        if not self._redis:
            return
        if status_code not in (429, 403):
            return
        try:
            now = time.time()
            bkey = self._key("blocks")
            member = f"{agent_id}:{now}"
            self._redis.zadd(bkey, {member: now})
            self._redis.expire(bkey, STATE_TTL_SEC)
            # Prune entries older than the cascade window
            self._redis.zremrangebyscore(bkey, "-inf", now - CASCADE_WINDOW_SEC)
            logger.info(
                "WAF block recorded: domain=%s agent=%s code=%d",
                domain, agent_id, status_code,
            )
        except Exception as exc:
            logger.debug("record_block error: %s", exc)

    def check_cascade(self) -> CascadeState:
        """Evaluate current block telemetry and return the cascade state.

        Escalation logic:
          - 3+ distinct agents blocked in 30s -> THROTTLED
          - 2nd cascade within 10min        -> PAUSED
          - 3rd cascade within 10min        -> EMERGENCY
        """
        if not self._redis:
            return CascadeState.NORMAL

        try:
            # Check stored state first (may already be escalated)
            stored = self._redis.get(self._key("state"))
            if stored and stored in (CascadeState.PAUSED.value, CascadeState.EMERGENCY.value):
                # These states persist until their cooldown expires
                ttl = self._redis.ttl(self._key("state"))
                if ttl and ttl > 0:
                    return CascadeState(stored)

            # Count distinct agents with blocks in the window
            now = time.time()
            bkey = self._key("blocks")
            self._redis.zremrangebyscore(bkey, "-inf", now - CASCADE_WINDOW_SEC)
            entries = self._redis.zrangebyscore(bkey, now - CASCADE_WINDOW_SEC, now)

            distinct_agents = set()
            for entry in entries:
                # entry format: "agent_id:timestamp"
                agent_id = entry.rsplit(":", 1)[0]
                distinct_agents.add(agent_id)

            if len(distinct_agents) < CASCADE_AGENT_THRESHOLD:
                # No cascade — clear state if it was THROTTLED and cooldown expired
                if stored == CascadeState.THROTTLED.value:
                    self._redis.delete(self._key("state"))
                return CascadeState.NORMAL

            # Cascade detected — escalate
            esc_key = self._key("escalation_count")
            esc_count = int(self._redis.get(esc_key) or 0)

            if esc_count >= 2:
                new_state = CascadeState.EMERGENCY
                cooldown = 0  # requires manual intervention
            elif esc_count >= 1:
                new_state = CascadeState.PAUSED
                cooldown = PAUSE_COOLDOWN_SEC
            else:
                new_state = CascadeState.THROTTLED
                cooldown = THROTTLE_COOLDOWN_SEC

            # Persist state and bump escalation counter
            pipe = self._redis.pipeline(transaction=False)
            pipe.set(self._key("state"), new_state.value)
            if cooldown > 0:
                pipe.expire(self._key("state"), cooldown)
            pipe.incr(esc_key)
            pipe.expire(esc_key, ESCALATION_WINDOW_SEC)
            pipe.execute()

            logger.warning(
                "CASCADE %s: %d agents blocked in %ds (escalation #%d)",
                new_state.value, len(distinct_agents), CASCADE_WINDOW_SEC, esc_count + 1,
            )
            return new_state

        except Exception as exc:
            logger.debug("check_cascade error: %s", exc)
            return CascadeState.NORMAL

    def get_throttle_directive(self) -> Optional[ThrottleDirective]:
        """Return the current throttle directive, or None if NORMAL."""
        state = self.check_cascade()
        if state == CascadeState.NORMAL:
            return None

        if state == CascadeState.THROTTLED:
            return ThrottleDirective(
                state=state,
                cooldown_seconds=THROTTLE_COOLDOWN_SEC,
                resume_rate_pct=THROTTLE_RESUME_RATE_PCT,
                reason=f"{CASCADE_AGENT_THRESHOLD}+ agents received WAF blocks within {CASCADE_WINDOW_SEC}s",
            )
        elif state == CascadeState.PAUSED:
            return ThrottleDirective(
                state=state,
                cooldown_seconds=PAUSE_COOLDOWN_SEC,
                resume_rate_pct=25,
                reason="Repeated cascade within 10 minutes — extended pause",
            )
        else:  # EMERGENCY
            return ThrottleDirective(
                state=state,
                cooldown_seconds=0,
                resume_rate_pct=0,
                reason="3rd cascade — run paused, manual intervention required",
            )

    def should_allow_request(self, domain: str) -> bool:
        """Check whether a request to *domain* is within the global rate ceiling."""
        if not self._redis:
            return True

        try:
            # Check cascade state first
            stored = self._redis.get(self._key("state"))
            if stored in (CascadeState.PAUSED.value, CascadeState.EMERGENCY.value):
                return False
            if stored == CascadeState.THROTTLED.value:
                # Allow at reduced rate
                effective_rpm = int(self.max_rpm * THROTTLE_RESUME_RATE_PCT / 100)
            else:
                effective_rpm = self.max_rpm

            # Check per-domain RPM
            dkey = self._key(f"domain:{domain}:rpm")
            current = int(self._redis.get(dkey) or 0)
            return current < effective_rpm

        except Exception as exc:
            logger.debug("should_allow_request error: %s", exc)
            return True  # fail-open

    def get_stats(self) -> Dict[str, Any]:
        """Return a snapshot of cascade protection stats for observability."""
        if not self._redis:
            return {"enabled": self.enabled, "redis_connected": False}

        try:
            now = time.time()
            bkey = self._key("blocks")
            self._redis.zremrangebyscore(bkey, "-inf", now - CASCADE_WINDOW_SEC)
            recent_blocks = self._redis.zcard(bkey)
            esc_count = int(self._redis.get(self._key("escalation_count")) or 0)
            state = self._redis.get(self._key("state")) or CascadeState.NORMAL.value
            state_ttl = self._redis.ttl(self._key("state"))

            return {
                "enabled": self.enabled,
                "redis_connected": True,
                "run_id": self.run_id,
                "state": state,
                "state_ttl_sec": max(state_ttl, 0) if state_ttl else 0,
                "blocks_in_window": recent_blocks,
                "escalation_count": esc_count,
                "max_rpm": self.max_rpm,
            }
        except Exception as exc:
            logger.debug("get_stats error: %s", exc)
            return {"enabled": self.enabled, "redis_connected": False, "error": str(exc)}
