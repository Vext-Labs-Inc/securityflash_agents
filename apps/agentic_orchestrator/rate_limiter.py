"""Distributed rate limiter for bug bounty program compliance.

Uses Redis-backed token bucket algorithm to enforce per-domain request limits.
Prevents IP bans by respecting program-specific rate limits.
"""
import logging
import time
from typing import Optional, Dict, Any
from datetime import datetime, timezone

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    redis = None

logger = logging.getLogger(__name__)


class InMemoryRateLimiter:
    """Fallback in-memory rate limiter when Redis unavailable."""

    def __init__(self):
        self._buckets = {}  # domain -> (tokens, last_refill_time)
        self._default_rate = 60  # requests per minute

    def is_allowed(self, domain: str, rate_limit: int = None) -> bool:
        """Check if request to domain is allowed."""
        rate = rate_limit or self._default_rate
        now = time.time()

        if domain not in self._buckets:
            self._buckets[domain] = (rate - 1, now)
            return True

        tokens, last_refill = self._buckets[domain]

        # Refill tokens based on time elapsed
        elapsed = now - last_refill
        tokens_to_add = (elapsed / 60.0) * rate
        tokens = min(rate, tokens + tokens_to_add)

        if tokens >= 1:
            self._buckets[domain] = (tokens - 1, now)
            return True
        else:
            self._buckets[domain] = (tokens, now)
            return False


class DistributedRateLimiter:
    """Redis-backed distributed rate limiter using token bucket algorithm.

    Features:
    - Token bucket per domain
    - Sliding window tracking
    - Burst support
    - Program-specific rate limit profiles
    - Fallback to in-memory limiter if Redis unavailable

    Usage:
        limiter = DistributedRateLimiter(redis_url="redis://vext-redis.vext.svc.cluster.local:6379")
        if limiter.check_domain_quota("example.com"):
            # Proceed with request
            pass
        else:
            # Rate limited - wait or skip
            pass
    """

    # Default rate limit profiles (requests per minute)
    PROFILES = {
        "passive": {"requests_per_minute": 10, "burst_size": 3},
        "active": {"requests_per_minute": 60, "burst_size": 10},
        "aggressive": {"requests_per_minute": 120, "burst_size": 20},
        # WAF-aware profiles for production bug bounty targets
        "stealth": {"requests_per_minute": 6, "burst_size": 1},       # 1 req/10s — Cloudflare safe
        "waf_bypass": {"requests_per_minute": 12, "burst_size": 2},    # 1 req/5s — WAF-aware
        "api_only": {"requests_per_minute": 30, "burst_size": 5},      # API endpoints (less WAF)
        "ultra_stealth": {"requests_per_minute": 3, "burst_size": 1},  # 1 req/20s — max WAF evasion
    }

    # WAF provider → recommended profile mapping
    WAF_PROFILE_MAP = {
        "cloudflare": "stealth",
        "akamai": "waf_bypass",
        "aws_waf": "waf_bypass",
        "sucuri": "waf_bypass",
        "incapsula": "waf_bypass",
        "imperva": "waf_bypass",
        None: "active",  # No WAF detected
    }

    def __init__(self, redis_url: str = None, redis_client: Any = None):
        """Initialize rate limiter.

        Args:
            redis_url: Redis connection string (e.g., "redis://host:port")
            redis_client: Pre-configured Redis client (alternative to redis_url)
        """
        self.fallback_limiter = InMemoryRateLimiter()

        if redis_client:
            self.redis = redis_client
        elif redis_url and REDIS_AVAILABLE:
            try:
                self.redis = redis.from_url(redis_url, decode_responses=True)
                # Test connection
                self.redis.ping()
                logger.info(f"Connected to Redis at {redis_url}")
            except Exception as e:
                logger.warning(f"Redis connection failed: {e}. Falling back to in-memory limiter.")
                self.redis = None
        else:
            logger.warning("Redis not available. Using in-memory fallback limiter.")
            self.redis = None

    def check_domain_quota(
        self,
        domain: str,
        profile: str = "active",
        custom_limit: Optional[int] = None
    ) -> bool:
        """Check if domain has quota available for a request.

        Args:
            domain: Target domain (e.g., "example.com")
            profile: Rate limit profile ("passive", "active", "aggressive")
            custom_limit: Override requests_per_minute (e.g., from bug bounty program config)

        Returns:
            True if request is allowed, False if rate limited
        """
        if not self.redis:
            # Fallback to in-memory limiter
            rate = custom_limit or self.PROFILES.get(profile, self.PROFILES["active"])["requests_per_minute"]
            return self.fallback_limiter.is_allowed(domain, rate)

        try:
            return self._check_redis(domain, profile, custom_limit)
        except redis.RedisError as e:
            logger.warning(f"Redis error during rate limit check: {e}. Falling back to in-memory.")
            rate = custom_limit or self.PROFILES.get(profile, self.PROFILES["active"])["requests_per_minute"]
            return self.fallback_limiter.is_allowed(domain, rate)

    def _check_redis(
        self,
        domain: str,
        profile: str,
        custom_limit: Optional[int]
    ) -> bool:
        """Check rate limit using Redis token bucket."""
        # Get rate limit config
        if custom_limit:
            limit_config = {"requests_per_minute": custom_limit, "burst_size": max(10, custom_limit // 6)}
        else:
            limit_config = self.PROFILES.get(profile, self.PROFILES["active"])

        rate = limit_config["requests_per_minute"]
        burst_size = limit_config["burst_size"]

        # Redis keys for this domain
        key = f"ratelimit:{domain}:60"  # 60-second window
        now = time.time()

        # Use Redis sorted set to track requests in sliding window
        # Remove requests older than 60 seconds
        self.redis.zremrangebyscore(key, "-inf", now - 60)

        # Count requests in current window
        current_count = self.redis.zcard(key)

        # Check if within limit (with burst allowance)
        if current_count < rate + burst_size:
            # Add this request to the window
            self.redis.zadd(key, {f"{now}": now})
            # Set expiration to clean up old keys
            self.redis.expire(key, 120)
            return True
        else:
            # Rate limited
            logger.debug(f"Rate limited {domain}: {current_count}/{rate + burst_size} requests in last 60s")
            return False

    def record_violation(
        self,
        domain: str,
        run_id: str,
        response_code: Optional[int] = None,
        retry_after_sec: Optional[int] = None,
        task_id: Optional[str] = None
    ) -> None:
        """Record a rate limit violation for audit logging.

        This is informational only - violations are also logged to database
        by the orchestrator for compliance tracking.

        Args:
            domain: Target domain
            run_id: Run UUID
            response_code: HTTP status code (e.g., 429)
            retry_after_sec: Retry-After header value
            task_id: Task UUID
        """
        logger.warning(
            f"Rate limit violation: domain={domain}, run_id={run_id}, "
            f"code={response_code}, retry_after={retry_after_sec}, task_id={task_id}"
        )

    def get_current_usage(self, domain: str) -> Dict[str, Any]:
        """Get current rate limit usage for a domain.

        Returns:
            Dict with keys:
                - requests_in_window: Number of requests in last 60s
                - remaining: Estimated remaining quota
                - window_reset_at: When window fully resets (Unix timestamp)
        """
        if not self.redis:
            return {"requests_in_window": 0, "remaining": 60, "window_reset_at": time.time() + 60}

        try:
            key = f"ratelimit:{domain}:60"
            now = time.time()

            # Clean old entries
            self.redis.zremrangebyscore(key, "-inf", now - 60)

            # Count current requests
            count = self.redis.zcard(key)

            # Get oldest request in window to calculate reset time
            oldest = self.redis.zrange(key, 0, 0, withscores=True)
            if oldest:
                window_reset_at = oldest[0][1] + 60
            else:
                window_reset_at = now + 60

            return {
                "requests_in_window": count,
                "remaining": max(0, 60 - count),
                "window_reset_at": window_reset_at
            }
        except redis.RedisError as e:
            logger.warning(f"Redis error getting usage: {e}")
            return {"requests_in_window": 0, "remaining": 60, "window_reset_at": time.time() + 60}


class RateLimitException(Exception):
    """Raised when a rate limit is violated during tool execution."""

    def __init__(self, domain: str, retry_after_sec: Optional[int] = None):
        self.domain = domain
        self.retry_after_sec = retry_after_sec or 60
        super().__init__(f"Rate limited on {domain}. Retry after {self.retry_after_sec}s")
