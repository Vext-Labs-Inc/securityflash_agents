"""
LLM Provider Factory

Creates the appropriate LLM provider based on configuration.
"""
import os
import shutil
import logging
from typing import Optional
from apps.llm.base import LLMProvider, VLLM_PLACEHOLDER_KEY
from apps.llm.ollama_provider import OllamaProvider
from apps.llm.openai_provider import OpenAIProvider
from apps.llm.anthropic_provider import AnthropicProvider
from apps.llm.gemini_provider import GeminiProvider
from apps.llm.perplexity_provider import PerplexityProvider
from apps.llm.modal_provider import ModalProvider
from apps.llm.deepseek_provider import DeepSeekProvider
from apps.llm.groq_provider import GroqProvider
from apps.llm.bedrock_provider import BedrockProvider
from apps.llm.alloy_provider import AlloyBedrockProvider
from apps.llm.hybrid_provider import HybridLLMProvider
from apps.llm.claude_code_provider import ClaudeCodeProvider
from apps.llm.cipher_provider import CipherProvider

logger = logging.getLogger(__name__)


class LLMProviderFactory:
    """Factory for creating LLM providers."""
    
    @staticmethod
    def create_provider(
        provider_type: Optional[str] = None,
        **kwargs
    ) -> LLMProvider:
        """
        Create an LLM provider based on configuration.
        
        Priority:
        1. provider_type parameter
        2. VEXT_LLM_PROVIDER env var
        3. Auto-detect based on available API keys
        
        Args:
            provider_type: One of 'ollama', 'openai', 'anthropic', 'gemini', 'perplexity'
            **kwargs: Additional arguments passed to provider constructor
        
        Returns:
            LLMProvider instance
        """
        # Determine provider type
        if not provider_type:
            provider_type = os.getenv("VEXT_LLM_PROVIDER", "").lower()
        
        # Auto-detect if not specified
        if not provider_type:
            if os.getenv("OPENAI_API_KEY"):
                provider_type = "openai"
                logger.info("Auto-detected OpenAI provider (OPENAI_API_KEY found)")
            elif os.getenv("ANTHROPIC_API_KEY"):
                provider_type = "anthropic"
                logger.info("Auto-detected Anthropic provider (ANTHROPIC_API_KEY found)")
            elif os.getenv("GEMINI_API_KEY"):
                provider_type = "gemini"
                logger.info("Auto-detected Gemini provider (GEMINI_API_KEY found)")
            elif os.getenv("PERPLEXITY_API_KEY"):
                provider_type = "perplexity"
                logger.info("Auto-detected Perplexity provider (PERPLEXITY_API_KEY found)")
            elif os.getenv("DEEPSEEK_API_KEY"):
                provider_type = "deepseek"
                logger.info("Auto-detected DeepSeek provider (DEEPSEEK_API_KEY found)")
            elif os.getenv("GROQ_API_KEY"):
                provider_type = "groq"
                logger.info("Auto-detected Groq provider (GROQ_API_KEY found) - FREE tier")
            elif os.getenv("VEXT_OLLAMA_URL"):
                provider_type = "ollama"
                logger.info("Auto-detected Ollama provider (VEXT_OLLAMA_URL found)")
            elif shutil.which("claude"):
                provider_type = "claude-code"
                logger.info("Auto-detected Claude Code CLI provider (claude binary found)")
            else:
                # Fail-fast: do NOT default to Ollama in production
                error_msg = (
                    "No LLM provider configured. Set one of: "
                    "VEXT_LLM_PROVIDER=openai (with OPENAI_API_KEY), "
                    "VEXT_LLM_PROVIDER=anthropic (with ANTHROPIC_API_KEY), "
                    "VEXT_LLM_PROVIDER=gemini (with GEMINI_API_KEY), "
                    "VEXT_LLM_PROVIDER=perplexity (with PERPLEXITY_API_KEY), "
                    "or VEXT_OLLAMA_URL for local Ollama."
                )
                logger.error(f"❌ {error_msg}")
                raise ValueError(error_msg)
        
        # Create provider
        if provider_type == "ollama":
            return OllamaProvider(
                base_url=kwargs.get("base_url") or os.getenv("VEXT_OLLAMA_URL"),
                model=kwargs.get("model") or os.getenv("VEXT_LOCAL_LLM_MODEL", "llama3.1:8b-instruct"),
                timeout=kwargs.get("timeout", 90.0)
            )
        elif provider_type == "openai":
            api_key = kwargs.get("api_key") or os.getenv("OPENAI_API_KEY")
            if not api_key:
                error_msg = "VEXT_LLM_PROVIDER=openai requires OPENAI_API_KEY environment variable"
                logger.error(f"❌ {error_msg}")
                raise ValueError(error_msg)
            return OpenAIProvider(
                api_key=api_key,
                model=kwargs.get("model") or os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                base_url=kwargs.get("base_url") or os.getenv("OPENAI_BASE_URL"),
                timeout=kwargs.get("timeout", float(os.getenv("OPENAI_TIMEOUT", "240.0")))
            )
        elif provider_type == "anthropic":
            return AnthropicProvider(
                api_key=kwargs.get("api_key") or os.getenv("ANTHROPIC_API_KEY"),
                model=kwargs.get("model") or os.getenv("ANTHROPIC_MODEL", "claude-opus-4-6"),
                timeout=kwargs.get("timeout", 60.0)
            )
        elif provider_type == "gemini":
            return GeminiProvider(
                api_key=kwargs.get("api_key") or os.getenv("GEMINI_API_KEY"),
                model=kwargs.get("model") or os.getenv("GEMINI_MODEL", "gemini-3-pro-preview"),
                timeout=kwargs.get("timeout", float(os.getenv("GEMINI_TIMEOUT", "120.0")))
            )
        elif provider_type == "perplexity":
            return PerplexityProvider(
                api_key=kwargs.get("api_key") or os.getenv("PERPLEXITY_API_KEY"),
                model=kwargs.get("model") or os.getenv("PERPLEXITY_MODEL", "pplx-70b-online"),
                timeout=kwargs.get("timeout", 60.0)
            )
        elif provider_type == "modal" or provider_type == "vext":
            return ModalProvider(
                base_url=kwargs.get("base_url") or os.getenv("VEXT_MODEL_URL"),
                model=kwargs.get("model") or os.getenv("VEXT_MODEL_NAME", "vext-security-v1"),
                timeout=kwargs.get("timeout", 120.0)
            )
        elif provider_type == "deepseek":
            return DeepSeekProvider(
                api_key=kwargs.get("api_key") or os.getenv("DEEPSEEK_API_KEY"),
                model=kwargs.get("model") or os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
                timeout=kwargs.get("timeout", 60.0)
            )
        elif provider_type == "groq":
            return GroqProvider(
                api_key=kwargs.get("api_key") or os.getenv("GROQ_API_KEY"),
                model=kwargs.get("model") or os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
                timeout=kwargs.get("timeout", 60.0)
            )
        elif provider_type == "cipher":
            return CipherProvider(
                base_url=kwargs.get("base_url"),
                model=kwargs.get("model"),
                max_tokens=kwargs.get("max_tokens", 0),
                timeout=kwargs.get("timeout", 0.0),
                fallback_to_bedrock=kwargs.get("fallback_to_bedrock", True),
            )
        elif provider_type == "bedrock":
            return BedrockProvider(
                model_id=kwargs.get("model_id") or os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-sonnet-4-6"),
                region=kwargs.get("region") or os.getenv("AWS_REGION", "us-east-1"),
                max_tokens=kwargs.get("max_tokens") or int(os.getenv("BEDROCK_MAX_TOKENS", "8192")),
            )
        elif provider_type == "alloy":
            return AlloyBedrockProvider(
                models=kwargs.get("models"),
                weights=kwargs.get("weights"),
                region=kwargs.get("region") or os.getenv("AWS_REGION", "us-east-1"),
                max_tokens=kwargs.get("max_tokens") or int(os.getenv("BEDROCK_MAX_TOKENS", "8192")),
            )
        elif provider_type in ("claude-code", "claude_code", "claudecode"):
            # Claude Code CLI provider — uses Max subscription, no API key needed
            return ClaudeCodeProvider(
                model=kwargs.get("model") or os.getenv("CLAUDE_CODE_MODEL", "sonnet"),
                timeout=kwargs.get("timeout", 300.0)
            )
        elif provider_type == "hybrid":
            # Hybrid provider tries multiple backends in order
            logger.info("Creating hybrid LLM provider (vLLM -> Bedrock -> Grok -> Claude -> Groq)")
            return HybridLLMProvider()
        else:
            raise ValueError(
                f"Unknown LLM provider: {provider_type}. "
                f"Supported: cipher, alloy, claude-code, hybrid, bedrock, groq, deepseek, openai, anthropic, gemini, perplexity, modal, vext, ollama"
            )

    @staticmethod
    def create_fallback_provider(**kwargs) -> LLMProvider:
        """
        Create a provider chain with automatic fallback.

        Priority: self-hosted vLLM first, external APIs as last resort.
        1. vLLM brain / vext-security-v1 (T1 — unlimited, in-cluster)
        2. vLLM deepseek / DeepSeek V3.2 (T2a — in-cluster)
        3. Groq (free external)
        4. DeepSeek API (cheap external backup)
        5. Anthropic (expensive, safety-critical only)

        Returns:
            FallbackLLMProvider wrapping multiple providers
        """
        from apps.llm.fallback_provider import FallbackLLMProvider

        providers = []

        # 1. T1: vLLM brain / vext-security-v1 (self-hosted, unlimited)
        vllm_url = os.getenv("VEXT_VLLM_URL") or os.getenv("VLLM_BASE_URL") or os.getenv("OPENAI_BASE_URL")
        if vllm_url and "vllm" in vllm_url.lower() or "vext-llm" in (vllm_url or ""):
            try:
                brain = OpenAIProvider(
                    api_key=VLLM_PLACEHOLDER_KEY,
                    model=os.getenv("VEXT_MODEL_NAME", os.getenv("OPENAI_MODEL", "vext-security-v1")),
                    base_url=vllm_url,
                    timeout=30.0,
                )
                providers.append(brain)
                logger.info("Added T1 vext-security-v1 to fallback chain (PRIMARY — unlimited)")
            except Exception as e:
                logger.warning(f"Could not add vLLM brain to fallback chain: {e}")

        # 2. T2a: vLLM deepseek / DeepSeek V3.2 (self-hosted)
        deepseek_vllm_url = os.getenv("VLLM_DEEPSEEK_URL")
        if deepseek_vllm_url:
            try:
                deepseek_vllm = OpenAIProvider(
                    api_key=VLLM_PLACEHOLDER_KEY,
                    model=os.getenv("VLLM_DEEPSEEK_MODEL", "deepseek-ai/DeepSeek-V3.2"),
                    base_url=deepseek_vllm_url,
                    timeout=60.0,
                )
                providers.append(deepseek_vllm)
                logger.info("Added T2a DeepSeek V3.2 to fallback chain (self-hosted)")
            except Exception as e:
                logger.warning(f"Could not add vLLM DeepSeek to fallback chain: {e}")

        # 3. Groq — free external fallback
        if os.getenv("GROQ_API_KEY"):
            try:
                providers.append(GroqProvider(**kwargs))
                logger.info("Added Groq to fallback chain (FREE external)")
            except Exception as e:
                logger.warning(f"Could not add Groq to fallback chain: {e}")

        # 4. DeepSeek API — cheap external backup
        if os.getenv("DEEPSEEK_API_KEY"):
            try:
                providers.append(DeepSeekProvider(**kwargs))
                logger.info("Added DeepSeek API to fallback chain (cheap external)")
            except Exception as e:
                logger.warning(f"Could not add DeepSeek to fallback chain: {e}")

        # 5. Anthropic — expensive, last resort
        if os.getenv("ANTHROPIC_API_KEY"):
            try:
                providers.append(AnthropicProvider(**kwargs))
                logger.info("Added Anthropic to fallback chain (expensive, last resort)")
            except Exception as e:
                logger.warning(f"Could not add Anthropic to fallback chain: {e}")

        if not providers:
            raise ValueError(
                "No LLM providers available for fallback chain. "
                "Set VEXT_VLLM_URL/OPENAI_BASE_URL for in-cluster vLLM, "
                "or at least one of: GROQ_API_KEY, DEEPSEEK_API_KEY, ANTHROPIC_API_KEY"
            )

        logger.info(f"Created fallback chain with {len(providers)} providers")
        return FallbackLLMProvider(providers)

    @staticmethod
    def create(fallback: bool = None, **kwargs) -> LLMProvider:
        """
        Create an LLM provider, optionally with fallback support.

        Args:
            fallback: If True, create a fallback provider chain.
                     If None, check VEXT_LLM_FALLBACK env var.
            **kwargs: Additional arguments passed to provider constructor

        Returns:
            LLMProvider instance (single or fallback chain)
        """
        # Check if fallback mode is enabled
        if fallback is None:
            fallback = os.getenv("VEXT_LLM_FALLBACK", "").lower() in ("true", "1", "yes")

        if fallback:
            return LLMProviderFactory.create_fallback_provider(**kwargs)
        else:
            return LLMProviderFactory.create_provider(**kwargs)
