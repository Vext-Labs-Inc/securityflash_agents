"""
Modal LLM Provider - Self-hosted VEXT Security Model

Connects to the fine-tuned VEXT model running on Modal.com.
Drop-in replacement for OpenAI/Anthropic providers.
"""
import os
import logging
import httpx
from typing import List, Dict, Any, Optional

from apps.llm.base import LLMProvider

logger = logging.getLogger(__name__)

# Default Modal endpoint (update after deployment)
DEFAULT_MODAL_URL = os.getenv(
    "VEXT_MODEL_URL",
    "https://your-workspace--vext-security-model-chat-completions.modal.run"
)


class ModalProvider(LLMProvider):
    """
    LLM Provider for self-hosted VEXT Security Model on Modal.

    Uses the OpenAI-compatible endpoint for seamless integration.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: str = "vext-security-v1",
        timeout: float = 120.0,
    ):
        """
        Initialize Modal provider.

        Args:
            base_url: Modal endpoint URL. Uses VEXT_MODEL_URL env var if not provided.
            model: Model name (for logging/tracking)
            timeout: Request timeout in seconds
        """
        self.base_url = base_url or DEFAULT_MODAL_URL
        self.model = model
        self.timeout = timeout

        # HTTP client with retries
        self.client = httpx.Client(
            timeout=httpx.Timeout(timeout),
            limits=httpx.Limits(max_keepalive_connections=5, max_connections=10),
        )

        logger.info(f"ModalProvider initialized: {self.base_url} (model={model})")

    def chat(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Generate a chat response.

        Args:
            system_prompt: System prompt
            messages: Conversation messages
            temperature: Sampling temperature
            response_format: Optional response format (e.g., {"type": "json_object"})

        Returns:
            Generated text response
        """
        full_messages = [{"role": "system", "content": system_prompt}] + messages

        try:
            response = self.client.post(
                self.base_url,
                json={
                    "messages": full_messages,
                    "temperature": temperature,
                    "max_tokens": 2048,
                    "model": self.model,
                },
            )
            response.raise_for_status()
            data = response.json()

            return data["choices"][0]["message"]["content"]

        except httpx.TimeoutException:
            logger.error(f"Modal request timed out after {self.timeout}s")
            raise

        except httpx.HTTPStatusError as e:
            logger.error(f"Modal HTTP error: {e.response.status_code} - {e.response.text}")
            raise

        except Exception as e:
            logger.error(f"Modal request failed: {e}")
            raise

    def chat_json(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        json_schema: Dict[str, Any],
        temperature: float = 0.3,
    ) -> Dict[str, Any]:
        """
        Generate a structured JSON response.

        Args:
            system_prompt: System prompt
            messages: Conversation messages
            json_schema: Expected JSON schema
            temperature: Sampling temperature

        Returns:
            Parsed JSON response
        """
        import json

        # Enhance system prompt with JSON instruction
        enhanced_prompt = f"""{system_prompt}

IMPORTANT: You must respond with valid JSON that matches this schema:
{json.dumps(json_schema, indent=2)}

Respond ONLY with the JSON object, no additional text."""

        full_messages = [{"role": "system", "content": enhanced_prompt}] + messages

        try:
            response = self.client.post(
                self.base_url,
                json={
                    "messages": full_messages,
                    "temperature": temperature,
                    "max_tokens": 2048,
                    "model": self.model,
                },
            )
            response.raise_for_status()
            data = response.json()

            content = data["choices"][0]["message"]["content"]

            # Extract and parse JSON
            return self._extract_json(content)

        except httpx.TimeoutException:
            logger.error(f"Modal request timed out after {self.timeout}s")
            raise

        except httpx.HTTPStatusError as e:
            logger.error(f"Modal HTTP error: {e.response.status_code} - {e.response.text}")
            raise

    def _extract_json(self, text: str) -> Dict[str, Any]:
        """Extract JSON from response text."""
        import json

        # Try to parse as-is first
        try:
            return json.loads(text.strip())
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

        # Try to find JSON array
        start = text.find("[")
        end = text.rfind("]") + 1

        if start >= 0 and end > start:
            try:
                return {"items": json.loads(text[start:end])}
            except json.JSONDecodeError:
                pass

        logger.warning(f"Could not extract JSON from response: {text[:200]}...")
        raise ValueError(f"Invalid JSON response: {text[:500]}")

    def health_check(self) -> bool:
        """Check if Modal endpoint is healthy."""
        try:
            response = self.client.post(
                self.base_url,
                json={
                    "messages": [{"role": "user", "content": "test"}],
                    "max_tokens": 1,
                },
                timeout=10.0,
            )
            return response.status_code == 200
        except Exception as e:
            logger.warning(f"Modal health check failed: {e}")
            return False

    def __del__(self):
        """Cleanup HTTP client."""
        if hasattr(self, "client"):
            self.client.close()
