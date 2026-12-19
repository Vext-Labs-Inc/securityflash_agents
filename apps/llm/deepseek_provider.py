"""
DeepSeek LLM Provider — supports both self-hosted vLLM and external API

Self-hosted (preferred): Set VLLM_DEEPSEEK_URL to point at in-cluster vLLM
External API (fallback): Uses api.deepseek.com with DEEPSEEK_API_KEY
"""
import os
import logging
import json
from typing import List, Dict, Any, Optional

import httpx

from apps.llm.base import LLMProvider, VLLM_PLACEHOLDER_KEY

logger = logging.getLogger(__name__)

# Prefer self-hosted vLLM endpoint if available, else external API
DEEPSEEK_API_URL = os.getenv(
    "VLLM_DEEPSEEK_URL",
    os.getenv("DEEPSEEK_API_URL", "https://api.deepseek.com/v1/chat/completions"),
)


class DeepSeekProvider(LLMProvider):
    """DeepSeek LLM provider - ultra-cheap, OpenAI-compatible."""

    def __init__(
        self,
        api_key: str = None,
        model: str = None,
        timeout: float = 120.0,
        max_tokens: int = 4096,
    ):
        """
        Initialize DeepSeek provider.

        Supports both self-hosted vLLM and external API:
        - Self-hosted: Set VLLM_DEEPSEEK_URL (no API key needed)
        - External: Set DEEPSEEK_API_KEY

        Args:
            api_key: DeepSeek API key (not needed for self-hosted vLLM)
            model: Model name (default: deepseek-chat for API, or VLLM_DEEPSEEK_MODEL)
            timeout: Request timeout in seconds
            max_tokens: Max output tokens (default: 4096)
        """
        self.is_self_hosted = bool(os.getenv("VLLM_DEEPSEEK_URL"))
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY") or (VLLM_PLACEHOLDER_KEY if self.is_self_hosted else None)
        if not self.api_key:
            raise ValueError("DEEPSEEK_API_KEY environment variable required (or set VLLM_DEEPSEEK_URL for self-hosted)")

        self.model = model or os.getenv("VLLM_DEEPSEEK_MODEL", os.getenv("DEEPSEEK_MODEL", "deepseek-chat"))
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.client = httpx.Client(timeout=httpx.Timeout(timeout))

        mode = "self-hosted vLLM" if self.is_self_hosted else "API"
        logger.info(f"DeepSeekProvider initialized (model={self.model}, mode={mode}, url={DEEPSEEK_API_URL[:60]})")

    def chat(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Generate a chat response."""
        full_messages = [{"role": "system", "content": system_prompt}] + messages

        try:
            response = self.client.post(
                DEEPSEEK_API_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "messages": full_messages,
                    "temperature": temperature,
                    "max_tokens": self.max_tokens,
                },
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]

        except httpx.HTTPStatusError as e:
            logger.error(f"DeepSeek HTTP error: {e.response.status_code} - {e.response.text}")
            raise

        except Exception as e:
            logger.error(f"DeepSeek request failed: {e}")
            raise

    def chat_json(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        json_schema: Dict[str, Any],
        temperature: float = 0.3,
    ) -> Dict[str, Any]:
        """Generate a structured JSON response."""
        # Enhance system prompt with JSON instruction
        enhanced_prompt = f"""{system_prompt}

IMPORTANT: You must respond with valid JSON that matches this schema:
{json.dumps(json_schema, indent=2)}

Respond ONLY with the JSON object, no additional text or markdown."""

        full_messages = [{"role": "system", "content": enhanced_prompt}] + messages

        for attempt in range(3):
            try:
                response = self.client.post(
                    DEEPSEEK_API_URL,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.model,
                        "messages": full_messages,
                        "temperature": temperature,
                        "max_tokens": self.max_tokens,
                    },
                )
                response.raise_for_status()
                data = response.json()
                content = data["choices"][0]["message"]["content"]

                # Extract and parse JSON
                result = self._extract_json(content)
                logger.info(f"DeepSeek response validated (attempt {attempt + 1})")
                return result

            except json.JSONDecodeError as e:
                logger.warning(f"DeepSeek JSON parse failed (attempt {attempt + 1}): {e}")
                if attempt == 2:
                    raise ValueError(f"Failed to get valid JSON after 3 attempts: {e}")

            except httpx.HTTPStatusError as e:
                logger.error(f"DeepSeek HTTP error: {e.response.status_code}")
                raise

        raise ValueError("Failed to get valid JSON after 3 attempts")

    def _extract_json(self, text: str) -> Dict[str, Any]:
        """Extract JSON from response text."""
        # Try to parse as-is first
        try:
            return json.loads(text.strip())
        except json.JSONDecodeError:
            pass

        # Remove markdown code blocks
        if "```json" in text:
            start = text.find("```json") + 7
            end = text.find("```", start)
            if end > start:
                try:
                    return json.loads(text[start:end].strip())
                except json.JSONDecodeError:
                    pass

        if "```" in text:
            start = text.find("```") + 3
            end = text.find("```", start)
            if end > start:
                try:
                    return json.loads(text[start:end].strip())
                except json.JSONDecodeError:
                    pass

        # Try to find JSON object in text
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end])
            except json.JSONDecodeError:
                pass

        raise json.JSONDecodeError("No valid JSON found", text, 0)

    def __del__(self):
        """Cleanup HTTP client."""
        if hasattr(self, "client"):
            self.client.close()
