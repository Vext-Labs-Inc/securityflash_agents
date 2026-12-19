"""
WAF Coordinator — Redis-backed cross-agent WAF state coordination.

All agents for a run share WAF block/cooldown state via Redis hashes.
When one agent detects a WAF block (403, Cloudflare challenge, rate limit),
ALL agents for that run see it and back off.

Includes rate limit evasion strategies (header rotation, method switching)
that agents try BEFORE falling back to exponential cooldown.

Keys:
  waf:{run_id}:{domain} → hash with block_type, blocked_at, cooldown_until, block_count
"""
import logging
import os
import random
import time
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Exponential backoff: 30s, 60s, 120s, 240s, 600s max
_BASE_COOLDOWN_SEC = 30
_MAX_COOLDOWN_SEC = 600


class WAFCoordinator:
    """Cross-agent WAF state via Redis."""

    def __init__(self, run_id: str, redis_url: str = ""):
        self.run_id = run_id
        self._redis = None
        self._redis_url = redis_url or os.getenv("REDIS_URL", "")
        if self._redis_url:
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
                logger.warning("WAFCoordinator: Redis unavailable (%s), running local-only", e)
                self._redis = None

    def _key(self, domain: str) -> str:
        return f"waf:{self.run_id}:{domain}"

    def record_block(
        self, domain: str, block_type: str, agent_id: str = ""
    ) -> None:
        """Record a WAF block for a domain. All agents for this run will see it."""
        if not self._redis:
            return
        try:
            key = self._key(domain)
            pipe = self._redis.pipeline()
            pipe.hincrby(key, "block_count", 1)
            pipe.hset(key, mapping={
                "block_type": block_type,
                "blocked_at": str(time.time()),
                "last_agent": agent_id,
            })
            pipe.execute()

            # Set cooldown based on new block_count
            block_count = int(self._redis.hget(key, "block_count") or 1)
            cooldown_sec = min(_BASE_COOLDOWN_SEC * (2 ** (block_count - 1)), _MAX_COOLDOWN_SEC)
            self._redis.hset(key, "cooldown_until", str(time.time() + cooldown_sec))
            # TTL on the key so it auto-expires after 2 hours
            self._redis.expire(key, 7200)

            logger.info(
                "WAF block recorded: domain=%s type=%s count=%d cooldown=%ds agent=%s",
                domain, block_type, block_count, cooldown_sec, agent_id[:12],
            )
        except Exception as e:
            logger.debug("WAFCoordinator.record_block error: %s", e)

    def record_success(self, domain: str) -> None:
        """Decay block_count on successful request (proves domain is accessible)."""
        if not self._redis:
            return
        try:
            key = self._key(domain)
            exists = self._redis.exists(key)
            if not exists:
                return
            block_count = int(self._redis.hget(key, "block_count") or 0)
            if block_count > 0:
                self._redis.hincrby(key, "block_count", -1)
        except Exception as e:
            logger.debug("WAFCoordinator.record_success error: %s", e)

    def check_domain_ok(self, domain: str) -> bool:
        """Return False if domain is in WAF cooldown (any agent blocked it recently)."""
        if not self._redis:
            return True
        try:
            key = self._key(domain)
            cooldown_until = self._redis.hget(key, "cooldown_until")
            if not cooldown_until:
                return True
            return time.time() >= float(cooldown_until)
        except Exception as e:
            logger.debug("WAFCoordinator.check_domain_ok error: %s", e)
            return True  # Fail open

    def get_backoff_seconds(self, domain: str) -> float:
        """Get remaining cooldown seconds for a domain (0 if clear)."""
        if not self._redis:
            return 0.0
        try:
            key = self._key(domain)
            cooldown_until = self._redis.hget(key, "cooldown_until")
            if not cooldown_until:
                return 0.0
            remaining = float(cooldown_until) - time.time()
            return max(0.0, remaining)
        except Exception as e:
            logger.debug("WAFCoordinator.get_backoff_seconds error: %s", e)
            return 0.0

    def get_block_count(self, domain: str) -> int:
        """Get the cumulative block count for a domain."""
        if not self._redis:
            return 0
        try:
            key = self._key(domain)
            return int(self._redis.hget(key, "block_count") or 0)
        except Exception:
            return 0

    def get_delay_multiplier(self, domain: str) -> float:
        """Adaptive delay multiplier based on block count.

        block_count 0   → 1x
        block_count 1-2 → 2x
        block_count 3-5 → 4x
        block_count 6+  → 8x
        """
        count = self.get_block_count(domain)
        if count == 0:
            return 1.0
        if count <= 2:
            return 2.0
        if count <= 5:
            return 4.0
        return 8.0

    # ── Rate limit evasion strategies ──

    def get_evasion_headers(self, domain: str) -> Dict[str, str]:
        """Generate rate-limit evasion headers for a domain.

        Agents should apply these headers to requests when a domain has
        active WAF blocks. Strategies (applied in escalation order):
        1. X-Forwarded-For with random IP (cheapest)
        2. User-Agent rotation
        3. Accept-Language variation
        """
        block_count = self.get_block_count(domain)
        headers: Dict[str, str] = {}

        if block_count >= 1:
            # L1: X-Forwarded-For spoofing
            random_ip = (
                f"{random.randint(1,254)}.{random.randint(0,255)}"
                f".{random.randint(0,255)}.{random.randint(1,254)}"
            )
            headers["X-Forwarded-For"] = random_ip
            headers["X-Real-IP"] = random_ip

        if block_count >= 2:
            # L2: User-Agent rotation
            user_agents = [
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15",
                "Mozilla/5.0 (X11; Linux x86_64; rv:121.0) Gecko/20100101 Firefox/121.0",
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0",
                "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)",
            ]
            headers["User-Agent"] = random.choice(user_agents)

        if block_count >= 3:
            # L3: Accept-Language variation (can affect rate-limit bucket key)
            languages = ["en-US,en;q=0.9", "en-GB,en;q=0.8", "fr-FR,fr;q=0.9",
                         "de-DE,de;q=0.9", "es-ES,es;q=0.9", "ja-JP,ja;q=0.9"]
            headers["Accept-Language"] = random.choice(languages)

        return headers

    def suggest_method_switch(self, domain: str, current_method: str = "POST") -> Optional[str]:
        """Suggest an alternative HTTP method to evade method-specific rate limits.

        Returns None if no switch is recommended.
        """
        block_count = self.get_block_count(domain)
        if block_count < 2:
            return None

        alternatives = {"GET": "POST", "POST": "PUT", "PUT": "PATCH", "PATCH": "POST"}
        return alternatives.get(current_method.upper())

    def get_endpoint_variation(self, path: str) -> str:
        """Generate endpoint path variations to hit separate rate-limit counters.

        /api/login → /api/Login, /api//login, /api/./login
        """
        variations = [
            path,
            path.rstrip("/") + "/",   # Trailing slash
            path.replace("/", "//", 1),  # Double slash
        ]

        # Case variation on last path segment
        parts = path.rsplit("/", 1)
        if len(parts) == 2 and parts[1]:
            last = parts[1]
            case_varied = last[0].upper() + last[1:] if last[0].islower() else last[0].lower() + last[1:]
            variations.append(f"{parts[0]}/{case_varied}")

        return random.choice(variations)

    # ── Adaptive pacing ──

    def get_recommended_profile(self, domain: str) -> str:
        """Auto-downgrade rate profile based on cumulative WAF block count.

        Returns the profile name for DistributedRateLimiter.
        """
        count = self.get_block_count(domain)
        if count == 0:
            return "active"
        if count <= 2:
            return "waf_bypass"
        if count <= 5:
            return "stealth"
        return "ultra_stealth"

    def acquire_request_slot(self, domain: str, agent_id: str) -> float:
        """Distributed delay to prevent agents from hitting the same domain simultaneously.

        Uses Redis sorted set to stagger requests across agents.
        Returns seconds to wait before making the request.
        """
        if not self._redis:
            return random.uniform(0.5, 3.0)

        try:
            slot_key = f"waf_slot:{self.run_id}:{domain}"
            now = time.time()

            # Clean entries older than 60s
            self._redis.zremrangebyscore(slot_key, "-inf", now - 60)

            # Get the most recent request timestamp
            latest = self._redis.zrange(slot_key, -1, -1, withscores=True)

            wait = 0.0
            if latest:
                last_request_time = latest[0][1]
                block_count = self.get_block_count(domain)
                if block_count >= 6:
                    min_gap = random.uniform(20, 30)
                elif block_count >= 3:
                    min_gap = random.uniform(10, 20)
                elif block_count >= 1:
                    min_gap = random.uniform(5, 10)
                else:
                    min_gap = random.uniform(1, 3)

                wait = max(0.0, last_request_time + min_gap - now)

            # Register this agent's upcoming request
            self._redis.zadd(slot_key, {agent_id: now + wait})
            self._redis.expire(slot_key, 120)

            # Add jitter to avoid periodic patterns
            wait += random.uniform(0.5, 3.0)
            return wait

        except Exception as e:
            logger.debug("acquire_request_slot error: %s", e)
            return random.uniform(1, 5)
