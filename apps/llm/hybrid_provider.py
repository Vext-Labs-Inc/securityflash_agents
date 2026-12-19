"""
Hybrid LLM Provider — Tiered fallback chain

Tries self-hosted models first, external APIs only as last resort:
1. T1: vLLM brain / vext-security-v1 (primary — unlimited, security-tuned)
2. T2a: vLLM deepseek / DeepSeek V3.2 (strategic reasoning)
3. T3: AWS Bedrock Claude Haiku (fallback — uses IAM, no extra billing)
4. Groq (external fallback — free, rate limited)
"""
import os
import logging
from typing import List, Dict, Any, Optional

from apps.llm.base import LLMProvider, VLLM_PLACEHOLDER_KEY
from apps.llm.openai_provider import OpenAIProvider
from apps.llm.anthropic_provider import AnthropicProvider
from apps.llm.bedrock_provider import BedrockProvider

logger = logging.getLogger(__name__)


class GrokProvider(OpenAIProvider):
    """xAI Grok provider (OpenAI-compatible API)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 120.0,
    ):
        self.api_key = api_key or os.getenv("XAI_API_KEY") or os.getenv("GROK_API_KEY")
        if not self.api_key:
            raise ValueError("XAI_API_KEY or GROK_API_KEY environment variable is required")

        self.model = model or os.getenv("GROK_MODEL", "grok-2-latest")
        self.base_url = "https://api.x.ai/v1"
        self.timeout = timeout

        # Initialize httpx client
        import httpx
        self.client = httpx.Client(timeout=timeout)

        logger.info("GrokProvider initialized: model=%s", self.model)


class HybridLLMProvider(LLMProvider):
    """
    Hybrid LLM provider — self-hosted first, external fallback.

    Order of preference:
    1. vext-security-v1 on vLLM brain (T1 — unlimited, security-tuned)
    2. DeepSeek V3.2 on vLLM deepseek (T2a — strategic reasoning)
    3. AWS Bedrock Claude Haiku (T3 — IAM auth, no extra billing)
    4. Groq (external — free, rate limited)
    """

    def __init__(self):
        self.providers: List[tuple[str, LLMProvider]] = []
        self._init_providers()

    def _init_providers(self):
        """Initialize available providers in priority order — self-hosted first."""

        # 1. T1: vLLM brain / vext-security-v1 (primary — unlimited, security-tuned)
        vllm_url = os.getenv("VEXT_VLLM_URL") or os.getenv("VLLM_BASE_URL") or os.getenv("OPENAI_BASE_URL")
        if vllm_url:
            try:
                vllm = OpenAIProvider(
                    api_key=VLLM_PLACEHOLDER_KEY,
                    model=os.getenv("VEXT_MODEL_NAME", os.getenv("OPENAI_MODEL", "vext-security-v1")),
                    base_url=vllm_url,
                    timeout=30.0,
                )
                self.providers.append(("vext-security-v1", vllm))
                logger.info("Hybrid: Added T1 vext-security-v1 at %s (unlimited)", vllm_url)
            except Exception as e:
                logger.warning("Hybrid: Failed to init vLLM brain provider: %s", e)

        # 2. T2a: vLLM deepseek / DeepSeek V3.2 (strategic reasoning)
        deepseek_url = os.getenv("VLLM_DEEPSEEK_URL")
        if deepseek_url:
            try:
                deepseek = OpenAIProvider(
                    api_key=VLLM_PLACEHOLDER_KEY,
                    model=os.getenv("VLLM_DEEPSEEK_MODEL", "deepseek-ai/DeepSeek-V3.2"),
                    base_url=deepseek_url,
                    timeout=60.0,
                )
                self.providers.append(("deepseek-v3.2", deepseek))
                logger.info("Hybrid: Added T2a DeepSeek V3.2 at %s", deepseek_url)
            except Exception as e:
                logger.warning("Hybrid: Failed to init DeepSeek V3.2 provider: %s", e)

        # 3. AWS Bedrock Claude (T3 fallback — uses IAM, no extra billing)
        bedrock_enabled = os.getenv("BEDROCK_ENABLED", "true").lower() == "true"
        if bedrock_enabled:
            try:
                bedrock = BedrockProvider(
                    model_id=os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-3-haiku-20240307-v1:0"),
                    region=os.getenv("AWS_REGION", "us-east-1")
                )
                self.providers.append(("bedrock", bedrock))
                logger.info("Hybrid: Added T3 Bedrock Claude (fallback)")
            except Exception as e:
                logger.warning("Hybrid: Failed to init Bedrock provider: %s", e)

        # 4. Groq (external fallback — free, rate limited)
        groq_key = os.getenv("GROQ_API_KEY")
        if groq_key:
            try:
                groq = OpenAIProvider(
                    api_key=groq_key,
                    model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
                    base_url="https://api.groq.com/openai/v1",
                )
                self.providers.append(("groq", groq))
                logger.info("Hybrid: Added Groq (external fallback, rate limited)")
            except Exception as e:
                logger.warning("Hybrid: Failed to init Groq provider: %s", e)

        if not self.providers:
            raise ValueError("No LLM providers could be initialized")

        logger.info(
            "Hybrid provider initialized with %d backends: %s",
            len(self.providers),
            [name for name, _ in self.providers]
        )

    def chat_json(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        json_schema: Dict[str, Any],
        temperature: float = 0.3,
        max_retries: int = 2,
    ) -> Dict[str, Any]:
        """Try each provider until one succeeds."""
        last_error: Optional[Exception] = None

        for name, provider in self.providers:
            try:
                logger.info("Hybrid: Trying %s provider...", name)
                result = provider.chat_json(
                    system_prompt, messages, json_schema, temperature, max_retries
                )
                logger.info("Hybrid: %s succeeded", name)
                return result
            except Exception as e:
                logger.warning("Hybrid: %s failed: %s", name, str(e)[:100])
                last_error = e
                continue

        raise ValueError(
            f"All {len(self.providers)} providers failed. Last error: {last_error}"
        )

    def chat(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Try each provider until one succeeds."""
        last_error: Optional[Exception] = None

        for name, provider in self.providers:
            try:
                logger.info("Hybrid: Trying %s provider...", name)
                result = provider.chat(
                    system_prompt, messages, temperature, response_format
                )
                logger.info("Hybrid: %s succeeded", name)
                return result
            except Exception as e:
                logger.warning("Hybrid: %s failed: %s", name, str(e)[:100])
                last_error = e
                continue

        raise ValueError(
            f"All {len(self.providers)} providers failed. Last error: {last_error}"
        )


def get_hybrid_provider() -> HybridLLMProvider:
    """Get a configured hybrid LLM provider."""
    return HybridLLMProvider()
