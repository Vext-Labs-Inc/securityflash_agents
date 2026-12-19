"""
LLM Response Cache

Redis-based caching for LLM responses to reduce API calls and costs.
Caches are keyed by hash of (system_prompt, messages, schema) for deterministic lookups.
"""
import hashlib
import json
import os
import logging
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

# Configuration
CACHE_TTL_SECONDS = int(os.getenv("LLM_CACHE_TTL_SECONDS", "3600"))  # 1 hour default
CACHE_ENABLED = os.getenv("LLM_CACHE_ENABLED", "true").lower() == "true"


class LLMCache:
    """Redis-based LLM response cache."""

    def __init__(
        self,
        redis_url: Optional[str] = None,
        ttl_seconds: int = CACHE_TTL_SECONDS,
        prefix: str = "llm:cache:"
    ):
        """
        Initialize LLM cache.

        Args:
            redis_url: Redis connection URL (default: from LLM_CACHE_REDIS_URL or REDIS_URL)
            ttl_seconds: Cache TTL in seconds
            prefix: Key prefix for cache entries
        """
        self.ttl = ttl_seconds
        self.prefix = prefix
        self._redis = None
        self._redis_url = redis_url or os.getenv("LLM_CACHE_REDIS_URL") or os.getenv("REDIS_URL")

        if not self._redis_url:
            logger.warning("No Redis URL configured for LLM cache - caching disabled")
            self._enabled = False
        else:
            self._enabled = CACHE_ENABLED
            if self._enabled:
                logger.info(f"LLM cache enabled: TTL={ttl_seconds}s, prefix={prefix}")

    @property
    def enabled(self) -> bool:
        """Check if cache is enabled."""
        return self._enabled

    @property
    def redis(self):
        """Lazy Redis connection."""
        if self._redis is None and self._redis_url:
            try:
                import redis
                self._redis = redis.from_url(
                    self._redis_url,
                    decode_responses=True,
                    socket_timeout=5.0,
                    socket_connect_timeout=5.0
                )
                # Test connection
                self._redis.ping()
                logger.info("LLM cache Redis connection established")
            except ImportError:
                logger.error("redis package not installed - LLM caching disabled")
                self._enabled = False
            except Exception as e:
                logger.error(f"Failed to connect to Redis for LLM cache: {e}")
                self._enabled = False
        return self._redis

    def _cache_key(
        self,
        system_prompt: str,
        messages: list,
        schema: Optional[Dict] = None
    ) -> str:
        """
        Generate deterministic cache key from request parameters.

        Args:
            system_prompt: System prompt text
            messages: List of message dicts
            schema: Optional JSON schema for structured output

        Returns:
            Cache key string
        """
        content = json.dumps({
            "system": system_prompt,
            "messages": messages,
            "schema": schema
        }, sort_keys=True)
        hash_digest = hashlib.sha256(content.encode()).hexdigest()[:32]
        return f"{self.prefix}{hash_digest}"

    def get(
        self,
        system_prompt: str,
        messages: list,
        schema: Optional[Dict] = None
    ) -> Optional[Dict]:
        """
        Get cached response if exists.

        Args:
            system_prompt: System prompt text
            messages: List of message dicts
            schema: Optional JSON schema

        Returns:
            Cached response dict or None if not found
        """
        if not self._enabled or not self.redis:
            return None

        try:
            key = self._cache_key(system_prompt, messages, schema)
            cached = self.redis.get(key)
            if cached:
                logger.debug(f"LLM cache HIT: {key[:20]}...")
                return json.loads(cached)
            logger.debug(f"LLM cache MISS: {key[:20]}...")
            return None
        except Exception as e:
            logger.warning(f"LLM cache get error: {e}")
            return None

    def set(
        self,
        system_prompt: str,
        messages: list,
        response: Dict,
        schema: Optional[Dict] = None,
        ttl: Optional[int] = None
    ) -> bool:
        """
        Cache a response.

        Args:
            system_prompt: System prompt text
            messages: List of message dicts
            response: Response to cache
            schema: Optional JSON schema
            ttl: Optional TTL override in seconds

        Returns:
            True if cached successfully
        """
        if not self._enabled or not self.redis:
            return False

        try:
            key = self._cache_key(system_prompt, messages, schema)
            ttl_to_use = ttl if ttl is not None else self.ttl
            self.redis.setex(key, ttl_to_use, json.dumps(response))
            logger.debug(f"LLM cache SET: {key[:20]}... (TTL={ttl_to_use}s)")
            return True
        except Exception as e:
            logger.warning(f"LLM cache set error: {e}")
            return False

    def invalidate(
        self,
        system_prompt: str,
        messages: list,
        schema: Optional[Dict] = None
    ) -> bool:
        """
        Invalidate a cached entry.

        Args:
            system_prompt: System prompt text
            messages: List of message dicts
            schema: Optional JSON schema

        Returns:
            True if entry was deleted
        """
        if not self._enabled or not self.redis:
            return False

        try:
            key = self._cache_key(system_prompt, messages, schema)
            deleted = self.redis.delete(key)
            logger.debug(f"LLM cache INVALIDATE: {key[:20]}... (deleted={deleted})")
            return deleted > 0
        except Exception as e:
            logger.warning(f"LLM cache invalidate error: {e}")
            return False

    def clear_all(self, pattern: str = "*") -> int:
        """
        Clear all cache entries matching pattern.

        Args:
            pattern: Glob pattern to match (default: all)

        Returns:
            Number of entries deleted
        """
        if not self._enabled or not self.redis:
            return 0

        try:
            full_pattern = f"{self.prefix}{pattern}"
            keys = list(self.redis.scan_iter(match=full_pattern, count=100))
            if keys:
                deleted = self.redis.delete(*keys)
                logger.info(f"LLM cache CLEAR: deleted {deleted} entries matching {full_pattern}")
                return deleted
            return 0
        except Exception as e:
            logger.warning(f"LLM cache clear error: {e}")
            return 0

    def stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        if not self._enabled or not self.redis:
            return {"enabled": False, "reason": "disabled or not connected"}

        try:
            # Count cache keys
            keys = list(self.redis.scan_iter(match=f"{self.prefix}*", count=1000))
            return {
                "enabled": True,
                "entries": len(keys),
                "ttl_seconds": self.ttl,
                "prefix": self.prefix
            }
        except Exception as e:
            return {"enabled": True, "error": str(e)}


# Global cache instance
_cache: Optional[LLMCache] = None


def get_llm_cache() -> Optional[LLMCache]:
    """Get the global LLM cache instance."""
    global _cache
    if _cache is None and CACHE_ENABLED:
        _cache = LLMCache()
    return _cache


def init_llm_cache(redis_url: Optional[str] = None, ttl: int = CACHE_TTL_SECONDS) -> LLMCache:
    """Initialize the global LLM cache instance."""
    global _cache
    _cache = LLMCache(redis_url=redis_url, ttl_seconds=ttl)
    return _cache
