"""
Groq LLM Provider - FREE, ultra-fast inference

Groq offers:
- FREE tier with generous limits (14,400 requests/day for Llama 3.1 8B)
- Blazing fast inference (custom LPU hardware)
- OpenAI-compatible API
- Models: Llama 3.1 70B, Llama 3.1 8B, Mixtral 8x7B
"""
import os
import logging
import json
from typing import List, Dict, Any, Optional

import httpx

from apps.llm.base import LLMProvider

logger = logging.getLogger(__name__)

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqProvider(LLMProvider):
    """Groq LLM provider - FREE and ultra-fast."""

    def __init__(
        self,
        api_key: str = None,
        model: str = "llama-3.1-8b-instant",  # Fast, free, good quality
        timeout: float = 60.0,
    ):
        """
        Initialize Groq provider.

        Args:
            api_key: Groq API key. Uses GROQ_API_KEY env var if not provided.
            model: Model to use. Options:
                   - llama-3.1-8b-instant (fastest, 14,400 req/day free)
                   - llama-3.1-70b-versatile (best quality, 14,400 req/day free)
                   - mixtral-8x7b-32768 (good for long context)
            timeout: Request timeout in seconds
        """
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY environment variable required")

        self.model = model
        self.timeout = timeout
        self.client = httpx.Client(timeout=httpx.Timeout(timeout))

        logger.info(f"GroqProvider initialized (model={model}) - FREE tier")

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
                GROQ_API_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "messages": full_messages,
                    "temperature": temperature,
                    "max_tokens": 2048,
                },
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]

        except httpx.HTTPStatusError as e:
            logger.error(f"Groq HTTP error: {e.response.status_code} - {e.response.text}")
            raise

        except Exception as e:
            logger.error(f"Groq request failed: {e}")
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
                    GROQ_API_URL,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.model,
                        "messages": full_messages,
                        "temperature": temperature,
                        "max_tokens": 2048,
                    },
                )
                response.raise_for_status()
                data = response.json()
                content = data["choices"][0]["message"]["content"]

                # Extract and parse JSON
                result = self._extract_json(content)
                logger.info(f"Groq response validated (attempt {attempt + 1})")
                return result

            except json.JSONDecodeError as e:
                logger.warning(f"Groq JSON parse failed (attempt {attempt + 1}): {e}")
                if attempt == 2:
                    raise ValueError(f"Failed to get valid JSON after 3 attempts: {e}")

            except httpx.HTTPStatusError as e:
                logger.error(f"Groq HTTP error: {e.response.status_code}")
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
