"""
Temporal Reasoning System — Time-aware exploitation.

Current agents treat each action as independent. No concept of time.
This system adds temporal awareness:

1. JWT/Token Expiry Tracking — "This token expires in 14 min, complete the chain first"
2. Rate Limit Window Modeling — "Reset happens every 60s, time requests to boundaries"
3. TOCTOU Race Detection — "Submit two requests within 50ms window"
4. Session Lifecycle — "Session expires at 15min idle, maintain keepalive"
5. Temporal Side Channels — "Login takes 200ms for valid users, 50ms for invalid"
6. Cron/Scheduled Job Detection — "Backup runs at 3am, error handling degrades"
7. Cache TTL Exploitation — "Cache refreshes every 5min, poison just before refresh"

These open entire vulnerability classes that no scanner touches because
they require understanding time as a dimension of the attack surface.
"""

from __future__ import annotations

import logging
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Temporal observations
# ---------------------------------------------------------------------------

@dataclass
class TimingObservation:
    """A single timing measurement."""
    endpoint: str = ""
    method: str = "GET"
    payload: str = ""
    response_time_ms: float = 0.0
    response_status: int = 0
    response_length: int = 0
    timestamp: float = 0.0
    category: str = ""              # "auth", "query", "file", "api"
    context: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TokenState:
    """Tracked state of an authentication token."""
    token_type: str = ""            # "jwt", "session", "api_key", "csrf", "oauth"
    token_value: str = ""
    obtained_at: float = 0.0
    expires_at: float = 0.0         # 0 = unknown
    last_used_at: float = 0.0
    idle_timeout_seconds: float = 0.0  # 0 = unknown
    refresh_available: bool = False
    endpoint_obtained_from: str = ""
    scopes: List[str] = field(default_factory=list)

    @property
    def remaining_seconds(self) -> float:
        """Seconds until expiry. Negative if expired."""
        if self.expires_at <= 0:
            return float('inf')
        return self.expires_at - time.time()

    @property
    def is_expired(self) -> bool:
        if self.expires_at <= 0:
            return False
        return time.time() > self.expires_at

    @property
    def idle_remaining(self) -> float:
        """Seconds until idle timeout."""
        if self.idle_timeout_seconds <= 0:
            return float('inf')
        return self.idle_timeout_seconds - (time.time() - self.last_used_at)


@dataclass
class RateLimitWindow:
    """Model of a rate limit window."""
    endpoint_pattern: str = ""
    max_requests: int = 0
    window_seconds: float = 60.0
    current_count: int = 0
    window_start: float = 0.0
    cooldown_seconds: float = 0.0
    per_ip: bool = True
    per_endpoint: bool = False
    per_user: bool = False
    last_429_at: float = 0.0
    observations: int = 0           # How many 429s we've seen (more = more confident)

    @property
    def window_remaining(self) -> float:
        """Seconds until current window resets."""
        elapsed = time.time() - self.window_start
        return max(0, self.window_seconds - elapsed)

    @property
    def requests_remaining(self) -> int:
        """Requests remaining in current window."""
        if time.time() - self.window_start > self.window_seconds:
            return self.max_requests  # Window reset
        return max(0, self.max_requests - self.current_count)

    @property
    def optimal_delay_ms(self) -> float:
        """Optimal delay between requests to avoid rate limiting."""
        if self.max_requests <= 0:
            return 0
        return (self.window_seconds / self.max_requests) * 1000 * 1.05  # 5% margin


@dataclass
class TimingSideChannel:
    """A detected timing side channel."""
    channel_id: str = ""
    endpoint: str = ""
    description: str = ""
    param: str = ""
    timing_differential_ms: float = 0.0  # Difference between true/false conditions
    true_condition_ms: float = 0.0
    false_condition_ms: float = 0.0
    confidence: float = 0.0
    sample_size: int = 0
    exploitable: bool = False
    information_leaked: str = ""         # "user_existence", "password_validity", etc.


@dataclass
class TOCTOUWindow:
    """A detected Time-of-Check-to-Time-of-Use vulnerability window."""
    window_id: str = ""
    check_endpoint: str = ""         # Where the check happens
    use_endpoint: str = ""           # Where the action happens
    window_ms: float = 0.0          # Time between check and use
    description: str = ""
    exploitation_strategy: str = ""
    confidence: float = 0.0


# ---------------------------------------------------------------------------
# Temporal Reasoning Engine
# ---------------------------------------------------------------------------

class TemporalReasoningEngine:
    """
    Adds time as a dimension to security testing.

    Tracks temporal state, detects timing-based vulnerabilities,
    and optimizes request timing for maximum effectiveness.
    """

    def __init__(self):
        self._timing_observations: List[TimingObservation] = []
        self._tokens: Dict[str, TokenState] = {}          # token_type → state
        self._rate_limits: Dict[str, RateLimitWindow] = {} # endpoint_pattern → model
        self._side_channels: List[TimingSideChannel] = []
        self._toctou_windows: List[TOCTOUWindow] = []

        # Timing baselines per endpoint
        self._baselines: Dict[str, Dict[str, float]] = {}  # endpoint → {mean, std, n}

        # Temporal attack scheduling
        self._scheduled_actions: List[Dict[str, Any]] = []

    # -----------------------------------------------------------------------
    # Token lifecycle management
    # -----------------------------------------------------------------------

    def track_token(
        self,
        token_type: str,
        token_value: str,
        obtained_from: str = "",
        ttl_seconds: float = 0,
        idle_timeout: float = 0,
    ) -> None:
        """Track a newly obtained authentication token."""
        now = time.time()
        self._tokens[token_type] = TokenState(
            token_type=token_type,
            token_value=token_value,
            obtained_at=now,
            expires_at=now + ttl_seconds if ttl_seconds > 0 else 0,
            last_used_at=now,
            idle_timeout_seconds=idle_timeout,
            endpoint_obtained_from=obtained_from,
        )

        if ttl_seconds > 0:
            logger.info("TemporalReasoner: tracking %s token, expires in %ds", token_type, ttl_seconds)

    def use_token(self, token_type: str) -> Optional[str]:
        """Get token value and update last-used time."""
        token = self._tokens.get(token_type)
        if not token:
            return None
        if token.is_expired:
            logger.warning("TemporalReasoner: %s token EXPIRED %.0fs ago", token_type, -token.remaining_seconds)
            return None
        token.last_used_at = time.time()
        return token.token_value

    def get_token_urgency(self) -> Dict[str, Any]:
        """
        Get urgency assessment for all tracked tokens.

        Returns recommendations about what needs to happen before tokens expire.
        """
        urgencies = {}
        for token_type, token in self._tokens.items():
            remaining = token.remaining_seconds
            idle_remaining = token.idle_remaining

            if token.is_expired:
                urgencies[token_type] = {
                    "status": "EXPIRED",
                    "action": "Re-authenticate immediately",
                    "remaining_seconds": 0,
                }
            elif remaining < 60:
                urgencies[token_type] = {
                    "status": "CRITICAL",
                    "action": f"Token expires in {remaining:.0f}s — complete current chain NOW or refresh",
                    "remaining_seconds": remaining,
                }
            elif remaining < 300:
                urgencies[token_type] = {
                    "status": "WARNING",
                    "action": f"Token expires in {remaining / 60:.1f}min — plan accordingly",
                    "remaining_seconds": remaining,
                }
            elif idle_remaining < 60:
                urgencies[token_type] = {
                    "status": "IDLE_WARNING",
                    "action": f"Session idle timeout in {idle_remaining:.0f}s — send keepalive",
                    "remaining_seconds": idle_remaining,
                }
            else:
                urgencies[token_type] = {
                    "status": "OK",
                    "remaining_seconds": min(remaining, idle_remaining),
                }

        return urgencies

    # -----------------------------------------------------------------------
    # Rate limit modeling
    # -----------------------------------------------------------------------

    def observe_response(self, obs: TimingObservation) -> None:
        """Record a response observation for timing analysis."""
        self._timing_observations.append(obs)
        self._update_baseline(obs)

        # Rate limit detection
        if obs.response_status == 429:
            self._update_rate_limit(obs)

    def _update_rate_limit(self, obs: TimingObservation) -> None:
        """Update rate limit model from 429 response."""
        pattern = self._endpoint_to_pattern(obs.endpoint)

        if pattern not in self._rate_limits:
            self._rate_limits[pattern] = RateLimitWindow(endpoint_pattern=pattern)

        rl = self._rate_limits[pattern]
        rl.last_429_at = obs.timestamp
        rl.observations += 1

        # Count requests in the window preceding the 429
        window_start = obs.timestamp - rl.window_seconds
        window_requests = sum(
            1 for o in self._timing_observations
            if o.timestamp > window_start
            and o.timestamp < obs.timestamp
            and self._endpoint_to_pattern(o.endpoint) == pattern
        )

        # Update max_requests estimate
        if window_requests > 0:
            if rl.max_requests == 0:
                rl.max_requests = window_requests
            else:
                # Running average with new observation
                rl.max_requests = int(
                    (rl.max_requests * (rl.observations - 1) + window_requests) / rl.observations
                )

        # Detect cooldown period
        if rl.observations >= 2:
            # Look at time between 429 and next successful request
            subsequent = [
                o for o in self._timing_observations
                if o.timestamp > obs.timestamp
                and o.response_status != 429
                and self._endpoint_to_pattern(o.endpoint) == pattern
            ]
            if subsequent:
                rl.cooldown_seconds = subsequent[0].timestamp - obs.timestamp

        logger.info(
            "TemporalReasoner: rate limit on %s — %d req / %ds window, cooldown %ds",
            pattern, rl.max_requests, rl.window_seconds, rl.cooldown_seconds,
        )

    def get_optimal_timing(self, endpoint: str) -> Dict[str, Any]:
        """Get optimal request timing for an endpoint."""
        pattern = self._endpoint_to_pattern(endpoint)
        rl = self._rate_limits.get(pattern)

        if not rl or rl.max_requests == 0:
            return {"delay_ms": 0, "reason": "no rate limit detected", "safe": True}

        remaining = rl.requests_remaining
        window_remaining = rl.window_remaining

        if remaining <= 0 and window_remaining > 0:
            # Out of requests, wait for window reset
            return {
                "delay_ms": window_remaining * 1000,
                "reason": f"Rate limit exhausted, window resets in {window_remaining:.0f}s",
                "safe": False,
                "window_reset_at": time.time() + window_remaining,
            }

        # Calculate optimal delay
        delay = rl.optimal_delay_ms

        # If we're close to the limit, add buffer
        if remaining <= 3:
            delay *= 2

        return {
            "delay_ms": delay,
            "reason": f"{remaining}/{rl.max_requests} requests remaining in window",
            "safe": remaining > 2,
            "requests_remaining": remaining,
            "window_remaining_seconds": window_remaining,
        }

    # -----------------------------------------------------------------------
    # Timing side-channel detection
    # -----------------------------------------------------------------------

    def detect_timing_side_channels(self) -> List[TimingSideChannel]:
        """
        Analyze timing observations to detect side channels.

        Looks for statistically significant timing differences that
        leak information (e.g., valid vs invalid username).
        """
        self._side_channels = []

        # Group observations by endpoint + param pattern
        groups: Dict[str, List[TimingObservation]] = defaultdict(list)
        for obs in self._timing_observations:
            if obs.response_time_ms > 0:
                key = f"{obs.endpoint}:{obs.category}"
                groups[key].append(obs)

        for key, obs_group in groups.items():
            if len(obs_group) < 10:
                continue

            # Cluster by response status (success vs failure often has timing diff)
            by_status: Dict[int, List[float]] = defaultdict(list)
            for obs in obs_group:
                by_status[obs.response_status].append(obs.response_time_ms)

            # Compare timing between status groups
            for status_a, times_a in by_status.items():
                for status_b, times_b in by_status.items():
                    if status_a >= status_b or len(times_a) < 3 or len(times_b) < 3:
                        continue

                    mean_a = sum(times_a) / len(times_a)
                    mean_b = sum(times_b) / len(times_b)
                    diff = abs(mean_a - mean_b)

                    # Statistical significance test (Welch's t-test simplified)
                    std_a = math.sqrt(sum((t - mean_a) ** 2 for t in times_a) / max(len(times_a) - 1, 1))
                    std_b = math.sqrt(sum((t - mean_b) ** 2 for t in times_b) / max(len(times_b) - 1, 1))

                    if std_a == 0 and std_b == 0:
                        continue

                    se = math.sqrt(std_a**2 / len(times_a) + std_b**2 / len(times_b))
                    if se == 0:
                        continue

                    t_stat = diff / se

                    # t > 2.5 and diff > 50ms = likely significant
                    if t_stat > 2.5 and diff > 50:
                        endpoint = key.split(":")[0]

                        # Infer what's being leaked
                        info_leaked = "unknown"
                        if obs_group[0].category == "auth":
                            if status_a in (200, 302) and status_b == 401:
                                info_leaked = "user_existence"
                            elif diff > 200:
                                info_leaked = "password_validity"
                        elif diff > 500:
                            info_leaked = "backend_processing_path"

                        channel = TimingSideChannel(
                            channel_id=f"tsc-{hash(key) % 10000:04d}",
                            endpoint=endpoint,
                            description=(
                                f"Timing difference of {diff:.0f}ms between "
                                f"HTTP {status_a} ({mean_a:.0f}ms) and "
                                f"HTTP {status_b} ({mean_b:.0f}ms) responses"
                            ),
                            timing_differential_ms=diff,
                            true_condition_ms=mean_a,
                            false_condition_ms=mean_b,
                            confidence=min(t_stat / 5.0, 0.99),
                            sample_size=len(times_a) + len(times_b),
                            exploitable=diff > 100,  # >100ms diff is reliably exploitable
                            information_leaked=info_leaked,
                        )
                        self._side_channels.append(channel)

        return self._side_channels

    # -----------------------------------------------------------------------
    # TOCTOU detection
    # -----------------------------------------------------------------------

    def detect_toctou_windows(self, check_endpoint: str, use_endpoint: str) -> Optional[TOCTOUWindow]:
        """
        Detect if there's a TOCTOU window between a check and use operation.

        Measures the time gap between when a check happens and when the
        result is used, which is the exploitation window.
        """
        check_times = [
            o.response_time_ms for o in self._timing_observations
            if check_endpoint in o.endpoint
        ]
        use_times = [
            o.response_time_ms for o in self._timing_observations
            if use_endpoint in o.endpoint
        ]

        if not check_times or not use_times:
            return None

        avg_check = sum(check_times) / len(check_times)
        avg_use = sum(use_times) / len(use_times)

        # The TOCTOU window is the server-side processing time between check and use
        # We can estimate this from the response time difference
        window_ms = abs(avg_check - avg_use)

        if window_ms < 10:
            return None  # Too tight to exploit

        toctou = TOCTOUWindow(
            check_endpoint=check_endpoint,
            use_endpoint=use_endpoint,
            window_ms=window_ms,
            description=(
                f"TOCTOU window of ~{window_ms:.0f}ms between check ({check_endpoint}) "
                f"and use ({use_endpoint})"
            ),
            exploitation_strategy=(
                f"Send concurrent requests: one to modify state between check and use. "
                f"Window is {window_ms:.0f}ms — {'easily exploitable' if window_ms > 100 else 'tight but possible with parallel requests'}."
            ),
            confidence=0.5 + min(len(check_times) + len(use_times), 20) / 40,
        )

        self._toctou_windows.append(toctou)
        return toctou

    # -----------------------------------------------------------------------
    # Temporal attack scheduling
    # -----------------------------------------------------------------------

    def schedule_timed_attack(
        self,
        action: str,
        target_time: float,
        reason: str,
        priority: int = 5,
    ) -> str:
        """
        Schedule an attack action for a specific time.

        Examples:
        - "Execute exploit chain at JWT refresh boundary"
        - "Send race condition payload at rate limit reset"
        - "Probe error handling during backup window"
        """
        task_id = f"sched-{hash(f'{action}{target_time}') % 10000:04d}"
        self._scheduled_actions.append({
            "task_id": task_id,
            "action": action,
            "target_time": target_time,
            "reason": reason,
            "priority": priority,
            "status": "pending",
        })

        self._scheduled_actions.sort(key=lambda t: t["target_time"])
        return task_id

    def get_due_actions(self) -> List[Dict[str, Any]]:
        """Get scheduled actions that are due now."""
        now = time.time()
        due = [a for a in self._scheduled_actions if a["target_time"] <= now and a["status"] == "pending"]
        for action in due:
            action["status"] = "executing"
        return due

    # -----------------------------------------------------------------------
    # Output formatting
    # -----------------------------------------------------------------------

    def format_for_prompt(self, max_chars: int = 2000) -> str:
        """Format temporal context for agent prompt injection."""
        lines = []
        chars = 0

        # Token urgency
        urgencies = self.get_token_urgency()
        critical_tokens = {k: v for k, v in urgencies.items() if v["status"] in ("CRITICAL", "EXPIRED")}
        if critical_tokens:
            section = "=== TOKEN URGENCY ==="
            lines.append(section)
            chars += len(section)
            for token_type, info in critical_tokens.items():
                line = f"  {token_type}: {info['action']}"
                lines.append(line)
                chars += len(line)

        # Rate limits
        active_limits = {k: v for k, v in self._rate_limits.items() if v.max_requests > 0}
        if active_limits:
            section = "\n=== RATE LIMITS ==="
            lines.append(section)
            chars += len(section)
            for pattern, rl in active_limits.items():
                remaining = rl.requests_remaining
                line = f"  {pattern}: {remaining}/{rl.max_requests} remaining, delay {rl.optimal_delay_ms:.0f}ms"
                if chars + len(line) > max_chars:
                    break
                lines.append(line)
                chars += len(line)

        # Side channels
        if self._side_channels:
            section = "\n=== TIMING SIDE CHANNELS ==="
            lines.append(section)
            chars += len(section)
            for sc in self._side_channels[:3]:
                line = f"  {sc.endpoint}: {sc.timing_differential_ms:.0f}ms diff → {sc.information_leaked}"
                if chars + len(line) > max_chars:
                    break
                lines.append(line)
                chars += len(line)

        # Scheduled actions
        pending = [a for a in self._scheduled_actions if a["status"] == "pending"]
        if pending:
            section = "\n=== SCHEDULED ATTACKS ==="
            lines.append(section)
            chars += len(section)
            for action in pending[:3]:
                remaining = action["target_time"] - time.time()
                line = f"  [{remaining:.0f}s] {action['action']} — {action['reason']}"
                if chars + len(line) > max_chars:
                    break
                lines.append(line)
                chars += len(line)

        return "\n".join(lines) if lines else ""

    def get_full_analysis(self) -> Dict[str, Any]:
        """Get complete temporal analysis."""
        return {
            "tokens": {
                k: {
                    "type": v.token_type,
                    "remaining_seconds": v.remaining_seconds,
                    "is_expired": v.is_expired,
                    "idle_remaining": v.idle_remaining,
                }
                for k, v in self._tokens.items()
            },
            "rate_limits": {
                k: {
                    "max_requests": v.max_requests,
                    "window_seconds": v.window_seconds,
                    "requests_remaining": v.requests_remaining,
                    "optimal_delay_ms": v.optimal_delay_ms,
                    "observations": v.observations,
                }
                for k, v in self._rate_limits.items()
                if v.max_requests > 0
            },
            "side_channels": [
                {
                    "endpoint": sc.endpoint,
                    "differential_ms": sc.timing_differential_ms,
                    "information": sc.information_leaked,
                    "exploitable": sc.exploitable,
                    "confidence": sc.confidence,
                }
                for sc in self._side_channels
            ],
            "toctou_windows": [
                {
                    "check": w.check_endpoint,
                    "use": w.use_endpoint,
                    "window_ms": w.window_ms,
                    "strategy": w.exploitation_strategy,
                }
                for w in self._toctou_windows
            ],
            "total_observations": len(self._timing_observations),
        }

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _update_baseline(self, obs: TimingObservation) -> None:
        """Update timing baseline for an endpoint."""
        key = obs.endpoint
        if key not in self._baselines:
            self._baselines[key] = {"mean": 0.0, "m2": 0.0, "n": 0}

        bl = self._baselines[key]
        bl["n"] += 1
        delta = obs.response_time_ms - bl["mean"]
        bl["mean"] += delta / bl["n"]
        delta2 = obs.response_time_ms - bl["mean"]
        bl["m2"] += delta * delta2

    def _endpoint_to_pattern(self, endpoint: str) -> str:
        """Normalize endpoint to pattern for rate limit grouping."""
        import re
        path = endpoint.split("://", 1)[-1]
        path = path.split("?")[0]
        path = re.sub(r'/\d+', '/:id', path)
        path = re.sub(r'/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}', '/:uuid', path)
        return path
