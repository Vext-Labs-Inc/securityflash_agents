"""
Fallback LLM Provider - Automatic failover between LLM providers

When the primary provider (e.g., Claude) hits rate limits or quota exhaustion,
automatically falls back to the next provider in the chain (e.g., OpenAI).

Includes Redis-based caching to reduce LLM calls by 50-70%.
"""
import logging
from typing import List, Dict, Any, Optional

from apps.llm.base import LLMProvider
from apps.llm.cache import LLMCache, get_llm_cache

logger = logging.getLogger(__name__)

# Errors that trigger fallback (vs errors that shouldn't retry)
FALLBACK_ERRORS = [
    "rate_limit",
    "rate limit",
    "quota_exceeded",
    "insufficient_quota",
    "overloaded",
    "timeout",
    "503",
    "529",
    "credit",
    "exceeded",
    "capacity",
    "too many requests",
    "429",
]


class FallbackLLMProvider(LLMProvider):
    """Wraps multiple providers with automatic failover and caching."""

    def __init__(
        self,
        providers: List[LLMProvider],
        cache: Optional[LLMCache] = None,
        enable_cache: bool = True
    ):
        """
        Initialize with ordered list of providers (first = primary).

        Args:
            providers: List of LLMProvider instances in priority order
            cache: Optional LLMCache instance. If None and enable_cache=True,
                   uses the global cache instance.
            enable_cache: Whether to enable response caching (default True)
        """
        if not providers:
            raise ValueError("At least one provider required")
        self.providers = providers
        self.current_provider_idx = 0

        # Initialize cache
        if enable_cache:
            self.cache = cache or get_llm_cache()
        else:
            self.cache = None

        provider_names = [p.__class__.__name__ for p in providers]
        cache_status = "enabled" if self.cache and self.cache.enabled else "disabled"
        logger.info(f"FallbackLLMProvider initialized with {len(providers)} providers: {provider_names} (cache: {cache_status})")

    def _should_fallback(self, error: Exception) -> bool:
        """Check if error should trigger fallback vs fail."""
        error_str = str(error).lower()
        return any(e in error_str for e in FALLBACK_ERRORS)

    def chat_json(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        json_schema: Dict[str, Any],
        temperature: float = 0.3
    ) -> Dict[str, Any]:
        """Try cache first, then providers in order until one succeeds."""
        # Check cache first (only for deterministic requests)
        if self.cache and temperature <= 0.1:
            cached = self.cache.get(system_prompt, messages, json_schema)
            if cached:
                logger.debug("LLM cache hit - returning cached response")
                return cached

        last_error = None

        for idx, provider in enumerate(self.providers):
            provider_name = provider.__class__.__name__
            try:
                if idx > 0:
                    logger.info(f"Trying fallback provider {idx + 1}/{len(self.providers)}: {provider_name}")
                else:
                    logger.debug(f"Using primary provider: {provider_name}")

                result = provider.chat_json(system_prompt, messages, json_schema, temperature)

                if idx != self.current_provider_idx:
                    logger.warning(f"⚠️ Fell back from provider {self.current_provider_idx + 1} to {idx + 1} ({provider_name})")
                    self.current_provider_idx = idx

                # Cache the result (only for deterministic requests)
                if self.cache and temperature <= 0.1:
                    self.cache.set(system_prompt, messages, result, json_schema)

                return result

            except Exception as e:
                last_error = e
                logger.warning(f"Provider {provider_name} failed: {e}")

                if not self._should_fallback(e):
                    logger.error(f"Error not recoverable (not a rate limit/quota issue), not trying fallback: {e}")
                    raise

                if idx < len(self.providers) - 1:
                    logger.info(f"Falling back to next provider...")
                else:
                    logger.error(f"All {len(self.providers)} providers exhausted")

        raise last_error or ValueError("All providers failed")

    def chat(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        response_format: Optional[Dict[str, Any]] = None
    ) -> str:
        """Try providers in order until one succeeds."""
        last_error = None

        for idx, provider in enumerate(self.providers):
            provider_name = provider.__class__.__name__
            try:
                if idx > 0:
                    logger.info(f"Trying fallback provider {idx + 1}/{len(self.providers)}: {provider_name}")

                result = provider.chat(system_prompt, messages, temperature, response_format)

                if idx != self.current_provider_idx:
                    logger.warning(f"⚠️ Fell back to {provider_name}")
                    self.current_provider_idx = idx

                return result

            except Exception as e:
                last_error = e
                logger.warning(f"Provider {provider_name} failed: {e}")

                if not self._should_fallback(e):
                    raise

                if idx < len(self.providers) - 1:
                    logger.info(f"Falling back to next provider...")

        raise last_error or ValueError("All providers failed")

    @property
    def current_provider(self) -> LLMProvider:
        """Get the currently active provider."""
        return self.providers[self.current_provider_idx]

    @property
    def current_provider_name(self) -> str:
        """Get the name of the currently active provider."""
        return self.providers[self.current_provider_idx].__class__.__name__
