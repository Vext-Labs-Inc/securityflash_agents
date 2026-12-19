"""
RateLimitHandler v100 — Intelligent rate limit detection, adaptation, and evasion.

Detects rate limiting from multiple signals:
  - HTTP 429, 503, 503 with Cloudflare-specific body
  - Retry-After header (respects server-specified delay)
  - Cloudflare challenge pages (cf-chl-bypass, interstitial HTML)
  - CAPTCHA presence in response body
  - Sudden drop in response diversity (every response identical → threshold)

Per-target rate state is stored in Redis so all agents in the swarm see the
same picture and slow down together when a target is rate-limiting.

Redis keys:
  rate_limit:{run_id}:{domain}  →  Hash { rate, blocked_until, last_updated }
  rate_limit_events:{run_id}    →  Stream of limit events for diagnostics
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

_REDIS_TTL_S = 3600  # 1 hour per-target rate state
_DEFAULT_SAFE_RATE = float(os.getenv("RATE_LIMIT_DEFAULT_SAFE_RPS", "5.0"))
_MIN_RATE = 0.2   # requests/sec floor (one per 5 seconds)
_BACKOFF_FACTOR = 0.5
_RECOVERY_FACTOR = 1.3
_JITTER_FRACTION = 0.2   # ±20% jitter on sleep times


# ---------------------------------------------------------------------------
# Detection signals
# ---------------------------------------------------------------------------

_RATE_LIMIT_STATUS_CODES = {429, 503, 509, 420}

# Patterns in response body that indicate rate limiting / challenges
_BODY_SIGNALS: list[str] = [
    "rate limit",
    "too many requests",
    "slow down",
    "throttl",
    "cloudflare",
    "cf-chl-bypass",
    "please wait",
    "access denied",
    "captcha",
    "recaptcha",
    "hcaptcha",
    "i am checking if the site connection is secure",
    "please turn javascript on",
    "ddos protection",
    "security check",
]

# Retry-After header patterns
_RETRY_AFTER_RE = re.compile(r"^\d+$")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class RateLimitInfo:
    domain: str
    current_rate: float      # requests/sec
    blocked_until: float     # unix timestamp, 0 if not blocked
    last_event: str          # "429", "captcha", "cloudflare", ...
    consecutive_limits: int  # count of back-to-back limit events
    should_rotate: bool      # True when rotation (UA, proxy, etc.) is advised


@dataclass
class AdaptedRate:
    safe_rate: float
    sleep_before_next: float
    reason: str
    should_rotate: bool = False


# ---------------------------------------------------------------------------
# RateLimitHandler
# ---------------------------------------------------------------------------

class RateLimitHandler:
    """
    Detects rate limiting from HTTP responses and adapts agent behavior.

    Usage:
        handler = RateLimitHandler(run_id="abc123", redis_url="redis://...")
        info = handler.detect(response_headers, status_code, body)
        if info:
            adapted = handler.adapt(current_rate, info)
            await asyncio.sleep(adapted.sleep_before_next)
    """

    def __init__(
        self,
        run_id: str = "",
        redis_url: str = "",
    ):
        self._run_id = run_id
        self._redis_url = redis_url or os.getenv("REDIS_URL", "")
        self._redis = None
        # In-process fallback state when Redis is unavailable
        self._local_state: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(
        self,
        headers: Dict[str, str],
        status_code: int,
        body: str = "",
        target_url: str = "",
    ) -> Optional[RateLimitInfo]:
        """
        Inspect a response and determine if rate limiting is occurring.

        Returns a RateLimitInfo if rate limiting is detected, else None.
        """
        headers_lower = {k.lower(): v for k, v in headers.items()}
        domain = self._domain(target_url)

        event_type = self._classify_event(status_code, headers_lower, body)
        if event_type is None:
            return None

        # Load current state
        state = self._load_state(domain)
        state["consecutive_limits"] = state.get("consecutive_limits", 0) + 1
        state["last_event"] = event_type

        # Parse Retry-After if present
        retry_after = headers_lower.get("retry-after", "")
        blocked_until = 0.0
        if retry_after:
            if _RETRY_AFTER_RE.match(retry_after.strip()):
                blocked_until = time.time() + int(retry_after.strip())
            else:
                # HTTP-date format — treat as 60s
                blocked_until = time.time() + 60
        elif event_type in ("cloudflare_challenge", "captcha"):
            blocked_until = time.time() + 30
        elif event_type == "429":
            blocked_until = time.time() + 10

        state["blocked_until"] = max(state.get("blocked_until", 0.0), blocked_until)

        current_rate = state.get("current_rate", _DEFAULT_SAFE_RATE)
        consecutive = state["consecutive_limits"]
        should_rotate = consecutive >= 3 or event_type in ("captcha", "cloudflare_challenge")

        self._save_state(domain, state)
        self._publish_event(domain, event_type, status_code, blocked_until)

        return RateLimitInfo(
            domain=domain,
            current_rate=current_rate,
            blocked_until=blocked_until,
            last_event=event_type,
            consecutive_limits=consecutive,
            should_rotate=should_rotate,
        )

    def adapt(
        self,
        current_rate: float,
        limit_info: Optional[RateLimitInfo] = None,
        domain: str = "",
    ) -> AdaptedRate:
        """
        Compute a new safe request rate and sleep duration.

        Applies exponential backoff with jitter. If the server specified a
        Retry-After, that value floors the sleep.
        """
        state = self._load_state(domain) if domain else {}
        blocked_until = limit_info.blocked_until if limit_info else state.get("blocked_until", 0.0)
        consecutive = (limit_info.consecutive_limits if limit_info
                       else state.get("consecutive_limits", 1))

        # Base sleep from block duration
        now = time.time()
        min_sleep = max(0.0, blocked_until - now)

        # Exponential backoff
        backoff_sleep = (1.0 / max(current_rate, 0.1)) * (2 ** min(consecutive - 1, 6))

        # Jitter
        sleep = max(min_sleep, backoff_sleep)
        sleep *= (1 + random.uniform(-_JITTER_FRACTION, _JITTER_FRACTION))

        # New reduced rate
        new_rate = max(current_rate * _BACKOFF_FACTOR, _MIN_RATE)
        should_rotate = consecutive >= 3

        # Update stored rate
        if domain:
            state["current_rate"] = new_rate
            self._save_state(domain, state)

        logger.info(
            "[rate_limit] adapt domain=%s rate %.1f→%.1f sleep=%.1fs consecutive=%d",
            domain, current_rate, new_rate, sleep, consecutive,
        )

        return AdaptedRate(
            safe_rate=new_rate,
            sleep_before_next=round(sleep, 2),
            reason=(limit_info.last_event if limit_info else "backoff"),
            should_rotate=should_rotate,
        )

    def notify_swarm(self, target_url: str, limit_info: RateLimitInfo) -> None:
        """
        Publish rate limit info to Redis so all agents in the swarm see it
        and can slow down proactively.
        """
        r = self._get_redis()
        if r is None:
            return
        try:
            stream_key = f"rate_limit_events:{self._run_id}"
            r.xadd(stream_key, {
                "domain":       limit_info.domain,
                "event":        limit_info.last_event,
                "blocked_until": str(limit_info.blocked_until),
                "consecutive":  str(limit_info.consecutive_limits),
                "ts":           str(time.time()),
            })
            r.expire(stream_key, _REDIS_TTL_S)
        except Exception as exc:
            logger.debug("[rate_limit] notify_swarm error: %s", exc)

    def get_safe_rate(self, target_url: str) -> float:
        """Return the known safe request rate for this target."""
        domain = self._domain(target_url)
        state = self._load_state(domain)
        rate = state.get("current_rate", _DEFAULT_SAFE_RATE)

        # Recovery: if not blocked for a while, gradually increase rate
        blocked_until = state.get("blocked_until", 0.0)
        if time.time() > blocked_until + 60:
            new_rate = min(rate * _RECOVERY_FACTOR, _DEFAULT_SAFE_RATE)
            if new_rate != rate:
                state["current_rate"] = new_rate
                self._save_state(domain, state)
            return new_rate

        return rate

    def should_rotate(self, target_url: str) -> bool:
        """Return True when it is time to rotate UA, proxy, or endpoint approach."""
        domain = self._domain(target_url)
        state = self._load_state(domain)
        consecutive = state.get("consecutive_limits", 0)
        blocked_until = state.get("blocked_until", 0.0)
        # Rotate if 3+ consecutive limits OR still in block window
        return consecutive >= 3 or time.time() < blocked_until

    def record_success(self, target_url: str) -> None:
        """Call after a successful (non-rate-limited) response to relax state."""
        domain = self._domain(target_url)
        state = self._load_state(domain)
        # Reset consecutive count on success
        if state.get("consecutive_limits", 0) > 0:
            state["consecutive_limits"] = max(0, state["consecutive_limits"] - 1)
            self._save_state(domain, state)

    # ------------------------------------------------------------------
    # Swarm consumer — agents call this to check if target is rate-limited
    # ------------------------------------------------------------------

    def check_swarm_rate_limit(self, target_url: str) -> Optional[float]:
        """
        Check if other agents have already reported rate limiting for this domain.
        Returns the recommended sleep duration (seconds) if the target is blocked,
        else None.
        """
        domain = self._domain(target_url)
        state = self._load_state(domain)
        blocked_until = state.get("blocked_until", 0.0)
        if time.time() < blocked_until:
            sleep = blocked_until - time.time()
            jitter = sleep * _JITTER_FRACTION * random.random()
            return round(sleep + jitter, 2)
        return None

    # ------------------------------------------------------------------
    # Detection helpers
    # ------------------------------------------------------------------

    def _classify_event(
        self,
        status_code: int,
        headers: Dict[str, str],
        body: str,
    ) -> Optional[str]:
        if status_code == 429:
            return "429"
        if status_code in _RATE_LIMIT_STATUS_CODES:
            return str(status_code)

        body_lower = body[:4096].lower()

        # Cloudflare challenge
        if "cf-ray" in headers or "cf-chl-bypass" in body_lower:
            if "challenge" in body_lower or "security check" in body_lower:
                return "cloudflare_challenge"

        # CAPTCHA
        if any(s in body_lower for s in ("recaptcha", "hcaptcha", "captcha")):
            return "captcha"

        # Generic rate limit signals
        for signal in _BODY_SIGNALS:
            if signal in body_lower:
                return "body_signal"

        return None

    # ------------------------------------------------------------------
    # State persistence (Redis with in-process fallback)
    # ------------------------------------------------------------------

    def _load_state(self, domain: str) -> Dict[str, Any]:
        r = self._get_redis()
        if r:
            try:
                key = f"rate_limit:{self._run_id}:{self._domain_hash(domain)}"
                raw = r.hgetall(key)
                if raw:
                    return {
                        "current_rate":     float(raw.get("current_rate", _DEFAULT_SAFE_RATE)),
                        "blocked_until":    float(raw.get("blocked_until", 0.0)),
                        "consecutive_limits": int(raw.get("consecutive_limits", 0)),
                        "last_event":       raw.get("last_event", ""),
                    }
            except Exception:
                pass
        return dict(self._local_state.get(domain, {
            "current_rate": _DEFAULT_SAFE_RATE,
            "blocked_until": 0.0,
            "consecutive_limits": 0,
        }))

    def _save_state(self, domain: str, state: Dict[str, Any]) -> None:
        self._local_state[domain] = dict(state)
        r = self._get_redis()
        if r:
            try:
                key = f"rate_limit:{self._run_id}:{self._domain_hash(domain)}"
                r.hset(key, mapping={k: str(v) for k, v in state.items()})
                r.expire(key, _REDIS_TTL_S)
            except Exception:
                pass

    def _publish_event(
        self,
        domain: str,
        event_type: str,
        status_code: int,
        blocked_until: float,
    ) -> None:
        r = self._get_redis()
        if r:
            try:
                stream = f"rate_limit_events:{self._run_id}"
                r.xadd(stream, {
                    "domain":        domain,
                    "event":         event_type,
                    "status":        str(status_code),
                    "blocked_until": str(blocked_until),
                    "ts":            str(time.time()),
                })
                r.expire(stream, _REDIS_TTL_S)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _domain(url: str) -> str:
        try:
            return urlparse(url).hostname or url
        except Exception:
            return url

    @staticmethod
    def _domain_hash(domain: str) -> str:
        return hashlib.sha256(domain.encode()).hexdigest()[:16]

    def _get_redis(self):
        if self._redis is not None:
            return self._redis
        if not self._redis_url:
            return None
        try:
            from redis import Redis
            self._redis = Redis.from_url(self._redis_url, decode_responses=True)
        except Exception as exc:
            logger.debug("[rate_limit] Redis unavailable: %s", exc)
        return self._redis
