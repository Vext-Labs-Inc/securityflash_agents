"""
Unified LLM Model Router

Routes LLM requests to the appropriate provider based on the VEXT_LLM_PROVIDER
environment variable. Supports automatic fallback from CIPHER (self-hosted vLLM)
to Bedrock when the vLLM endpoint is unavailable.

Supported providers:
    - "cipher":  CipherProvider (self-hosted vLLM, falls back to Bedrock)
    - "bedrock": BedrockProvider (AWS Bedrock, Claude models)
    - "alloy":   AlloyBedrockProvider (multi-model random rotation)

Environment variables:
    VEXT_LLM_PROVIDER: Provider selection ("cipher", "bedrock", "alloy")
    CIPHER_VLLM_URL:   vLLM endpoint for cipher provider
    CIPHER_MODEL:      Model name for cipher provider
    BEDROCK_MODEL_ID:  Model ID for bedrock provider
    BEDROCK_ALLOY_MODELS: Comma-separated model keys for alloy provider

Usage:
    from apps.llm.model_router import get_provider, ModelRouter

    # Simple — uses VEXT_LLM_PROVIDER env var
    llm = get_provider()
    response = llm.chat(system_prompt="...", messages=[...])

    # Explicit provider selection
    llm = get_provider("cipher")

    # Router singleton with stats
    router = ModelRouter.instance()
    llm = router.get_provider()
    print(router.get_stats())
"""
import logging
import os
import threading
import time
from typing import Dict, Any, List, Optional

from apps.llm.base import LLMProvider

logger = logging.getLogger(__name__)


class ModelRouter:
    """
    Unified LLM routing layer.

    Manages provider lifecycle, health monitoring, and automatic fallback.
    Thread-safe singleton pattern for use across agent threads.
    """

    _instance: Optional["ModelRouter"] = None
    _instance_lock = threading.Lock()

    def __init__(self):
        self._providers: Dict[str, LLMProvider] = {}
        self._provider_lock = threading.Lock()
        self._route_counts: Dict[str, int] = {}
        self._fallback_counts: Dict[str, int] = {}
        self._total_calls = 0

    @classmethod
    def instance(cls) -> "ModelRouter":
        """Get or create the global ModelRouter singleton."""
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
                    logger.info("ModelRouter singleton initialized")
        return cls._instance

    @classmethod
    def reset(cls):
        """Reset the singleton (for testing)."""
        with cls._instance_lock:
            cls._instance = None

    # ------------------------------------------------------------------
    # Provider creation
    # ------------------------------------------------------------------

    def _create_provider(self, provider_type: str, **kwargs) -> LLMProvider:
        """
        Create an LLM provider by type.

        Args:
            provider_type: One of "cipher", "bedrock", "alloy"
            **kwargs: Additional arguments passed to provider constructor

        Returns:
            LLMProvider instance
        """
        if provider_type == "cipher":
            from apps.llm.cipher_provider import CipherProvider
            return CipherProvider(
                base_url=kwargs.get("base_url"),
                model=kwargs.get("model"),
                max_tokens=kwargs.get("max_tokens", 0),
                timeout=kwargs.get("timeout", 0.0),
                fallback_to_bedrock=kwargs.get("fallback_to_bedrock", True),
            )

        elif provider_type == "bedrock":
            from apps.llm.bedrock_provider import BedrockProvider
            return BedrockProvider(
                model_id=kwargs.get("model_id") or os.getenv("BEDROCK_MODEL_ID"),
                region=kwargs.get("region") or os.getenv("AWS_REGION", "us-east-1"),
                max_tokens=kwargs.get("max_tokens", 0) or int(os.getenv("BEDROCK_MAX_TOKENS", "8192")),
            )

        elif provider_type == "alloy":
            from apps.llm.alloy_provider import AlloyBedrockProvider
            return AlloyBedrockProvider(
                models=kwargs.get("models"),
                weights=kwargs.get("weights"),
                region=kwargs.get("region") or os.getenv("AWS_REGION", "us-east-1"),
                max_tokens=kwargs.get("max_tokens", 0) or int(os.getenv("BEDROCK_MAX_TOKENS", "8192")),
            )

        else:
            raise ValueError(
                f"Unknown provider type for ModelRouter: '{provider_type}'. "
                f"Supported: cipher, bedrock, alloy"
            )

    def get_provider(
        self,
        provider_type: Optional[str] = None,
        **kwargs,
    ) -> LLMProvider:
        """
        Get an LLM provider, creating it if necessary.

        When provider_type is "cipher" and CIPHER is unhealthy, the CipherProvider
        itself handles fallback to Bedrock transparently. The router does NOT
        re-route at this level — fallback is handled inside CipherProvider for
        per-call granularity.

        Args:
            provider_type: Provider type override (default: from VEXT_LLM_PROVIDER env)
            **kwargs: Arguments passed to provider constructor on first creation

        Returns:
            LLMProvider instance
        """
        if not provider_type:
            provider_type = os.getenv("VEXT_LLM_PROVIDER", "bedrock").lower()

        # Normalize aliases
        provider_type = _normalize_provider(provider_type)

        self._total_calls += 1
        self._route_counts[provider_type] = self._route_counts.get(provider_type, 0) + 1

        with self._provider_lock:
            if provider_type not in self._providers:
                logger.info("ModelRouter: creating provider '%s'", provider_type)
                self._providers[provider_type] = self._create_provider(
                    provider_type, **kwargs
                )

        return self._providers[provider_type]

    # ------------------------------------------------------------------
    # Health & stats
    # ------------------------------------------------------------------

    def is_cipher_healthy(self) -> bool:
        """Check if the CIPHER vLLM endpoint is currently healthy."""
        with self._provider_lock:
            cipher = self._providers.get("cipher")

        if cipher is None:
            # Not initialized yet — try a health check without creating the full provider
            from apps.llm.cipher_provider import CipherProvider
            temp = CipherProvider(fallback_to_bedrock=False)
            return temp.is_healthy()

        if hasattr(cipher, "is_healthy"):
            return cipher.is_healthy()
        return True

    def get_stats(self) -> Dict[str, Any]:
        """Return routing statistics."""
        stats: Dict[str, Any] = {
            "total_calls": self._total_calls,
            "route_counts": dict(self._route_counts),
            "active_providers": list(self._providers.keys()),
        }

        # Include per-provider stats if available
        for name, provider in self._providers.items():
            if hasattr(provider, "get_stats"):
                stats[f"{name}_stats"] = provider.get_stats()

        return stats


# ------------------------------------------------------------------
# Module-level convenience functions
# ------------------------------------------------------------------

def _normalize_provider(provider_type: str) -> str:
    """Normalize provider type aliases to canonical names."""
    aliases = {
        "cipher": "cipher",
        "cipher-v100": "cipher",
        "vllm": "cipher",
        "self-hosted": "cipher",
        "bedrock": "bedrock",
        "aws": "bedrock",
        "claude": "bedrock",
        "alloy": "alloy",
        "multi": "alloy",
    }
    return aliases.get(provider_type, provider_type)


def get_provider(
    provider_type: Optional[str] = None,
    **kwargs,
) -> LLMProvider:
    """
    Get an LLM provider via the global ModelRouter.

    This is the primary entry point for agent code that needs an LLM.

    Args:
        provider_type: Provider type ("cipher", "bedrock", "alloy").
                       Default: from VEXT_LLM_PROVIDER env var, or "bedrock".
        **kwargs: Additional arguments for provider creation.

    Returns:
        LLMProvider instance

    Examples:
        # Use default from env var
        llm = get_provider()

        # Force CIPHER
        llm = get_provider("cipher")

        # Force Bedrock with specific model
        llm = get_provider("bedrock", model_id="us.anthropic.claude-opus-4-6-v1")
    """
    return ModelRouter.instance().get_provider(provider_type, **kwargs)


def get_cipher_or_bedrock(**kwargs) -> LLMProvider:
    """
    Get CIPHER provider with automatic Bedrock fallback.

    Convenience function that always tries CIPHER first, regardless of
    VEXT_LLM_PROVIDER setting. Useful for code paths that specifically
    want to use the self-hosted model when available.

    Returns:
        CipherProvider (with Bedrock fallback built in)
    """
    return get_provider("cipher", fallback_to_bedrock=True, **kwargs)
