"""
Anthropic Claude LLM Provider

Uses the official Anthropic Python SDK for agent reasoning.
Handles content block types (text, thinking), API versioning, and retries.
"""
import os
import json
import time
import logging
from typing import List, Dict, Any, Optional

import anthropic
from apps.llm.base import LLMProvider

logger = logging.getLogger(__name__)


class AnthropicProvider(LLMProvider):
    """Anthropic Claude provider using the official SDK."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 120.0,
    ):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable is required")

        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
        self.client = anthropic.Anthropic(api_key=self.api_key, timeout=timeout)

        logger.info("AnthropicProvider initialized: model=%s", self.model)

    def chat_json(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        json_schema: Dict[str, Any],
        temperature: float = 0.3,
        max_retries: int = 2,
    ) -> Dict[str, Any]:
        """Generate structured JSON response from Anthropic."""
        schema_str = json.dumps(json_schema, indent=2)
        enhanced_system = (
            f"{system_prompt}\n\n"
            f"CRITICAL: You MUST respond with ONLY valid JSON matching this schema:\n"
            f"{schema_str}\n\n"
            f"Respond with ONLY the JSON object, no markdown, no code blocks."
        )

        anthropic_messages = [
            {"role": m["role"], "content": m["content"]} for m in messages
        ]
        # Prefill assistant response with "{" to force JSON output
        # Only add prefill if last message is from user (multi-turn safety)
        needs_prefill = bool(anthropic_messages) and anthropic_messages[-1]["role"] == "user"
        if needs_prefill:
            anthropic_messages.append({"role": "assistant", "content": "{"})

        last_error: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            text = ""
            try:
                logger.info(
                    "Calling Anthropic API (attempt %d/%d, %d messages)...",
                    attempt + 1,
                    max_retries + 1,
                    len(anthropic_messages),
                )
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=4096,
                    system=enhanced_system,
                    messages=anthropic_messages,
                    temperature=temperature,
                )

                # Extract text from content blocks (skip thinking blocks)
                for block in response.content:
                    if block.type == "text":
                        text = block.text
                        break

                if not text.strip():
                    block_types = [b.type for b in response.content]
                    logger.error(
                        "Empty text response. stop_reason=%s, block_types=%s",
                        response.stop_reason,
                        block_types,
                    )
                    last_error = ValueError(
                        f"Empty text from Anthropic (stop={response.stop_reason}, blocks={block_types})"
                    )
                    if attempt < max_retries:
                        time.sleep(1.0 * (attempt + 1))
                    continue

                # Parse JSON — prepend "{" only if we used prefill
                cleaned = ("{" + text.strip()) if needs_prefill else text.strip()
                if cleaned.startswith("```json"):
                    cleaned = cleaned[7:]
                if cleaned.startswith("```"):
                    cleaned = cleaned[3:]
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3]
                cleaned = cleaned.strip()

                parsed = json.loads(cleaned)

                # Validate schema
                validation_result = self._validate_schema(parsed, json_schema)
                if validation_result["valid"]:
                    logger.info("✅ Anthropic response validated (attempt %d)", attempt + 1)
                    return parsed
                else:
                    last_error = ValueError(
                        f"Schema validation failed: {validation_result.get('missing_fields', [])}"
                    )

            except json.JSONDecodeError as e:
                logger.error("JSON parse error: %s | Raw text (first 300): %s", e, text[:300] if text else "<empty>")
                last_error = e
            except anthropic.APIError as e:
                logger.error("Anthropic API error: %s", e)
                last_error = e
            except Exception as e:
                logger.error("Unexpected error calling Anthropic: %s", e)
                last_error = e

            if attempt < max_retries:
                time.sleep(1.0 * (attempt + 1))

        raise ValueError(
            f"Failed to get valid JSON after {max_retries + 1} attempts: {last_error}"
        )

    def chat(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Generate text response from Anthropic."""
        # Note: Anthropic doesn't support response_format directly
        # If JSON is requested, we handle it through the system prompt
        effective_system = system_prompt
        if response_format and response_format.get("type") == "json_object":
            effective_system = f"{system_prompt}\n\nRespond with valid JSON only."

        response = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            system=effective_system,
            messages=[{"role": m["role"], "content": m["content"]} for m in messages],
            temperature=temperature,
        )
        for block in response.content:
            if block.type == "text":
                return block.text
        return ""

    def _validate_schema(
        self, data: Dict[str, Any], schema: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Validate data against schema."""
        result: Dict[str, Any] = {
            "valid": True,
            "missing_fields": [],
            "errors": [],
        }

        if "properties" not in schema:
            return result

        required = schema.get("required", [])
        for field in required:
            if field not in data:
                result["valid"] = False
                result["missing_fields"].append(field)

        return result
