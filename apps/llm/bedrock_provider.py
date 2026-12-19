"""
AWS Bedrock LLM Provider

Uses Claude models via AWS Bedrock. Supports both:
- IAM-based authentication (default)
- API Key authentication (for channel program accounts)
"""
import json
import logging
import os
import time
from typing import List, Dict, Any, Optional

from apps.llm.base import LLMProvider

logger = logging.getLogger(__name__)

# Default model - Claude Opus 4.6 via US inference profile (best for security reasoning)
DEFAULT_MODEL = "us.anthropic.claude-opus-4-6-v1"
# Fast/cheap model for high volume
FAST_MODEL = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
# Best quality model for vulnerability discovery
BEST_MODEL = "us.anthropic.claude-opus-4-6-v1"


def _get_bedrock_api_key() -> Optional[str]:
    """Get Bedrock API key from env var or Secrets Manager."""
    # First check environment variable
    api_key = os.getenv("BEDROCK_API_KEY")
    if api_key:
        logger.info("Using Bedrock API key from environment variable")
        return api_key

    # Try to fetch from Secrets Manager
    try:
        import boto3
        client = boto3.client("secretsmanager", region_name="us-east-1")
        response = client.get_secret_value(SecretId="vext/bedrock-api-key")
        secret = response.get("SecretString", "")
        if secret:
            logger.info("Using Bedrock API key from Secrets Manager")
            return secret
    except Exception as e:
        logger.debug("Could not fetch API key from Secrets Manager: %s", e)

    return None


class BedrockProvider(LLMProvider):
    """AWS Bedrock provider using Claude models."""

    def __init__(
        self,
        model_id: Optional[str] = None,
        region: Optional[str] = None,
        max_tokens: int = 4096,
        api_key: Optional[str] = None,
    ):
        """
        Initialize Bedrock provider.

        Args:
            model_id: Bedrock model ID (default: claude-opus-4-6)
            region: AWS region (default: us-east-1)
            max_tokens: Max tokens to generate
            api_key: Bedrock API key (optional, uses IAM if not provided)
        """
        self.model_id = model_id or os.getenv("BEDROCK_MODEL_ID", DEFAULT_MODEL)
        self.region = region or os.getenv("AWS_REGION", "us-east-1")
        self.max_tokens = max_tokens or int(os.getenv("BEDROCK_MAX_TOKENS", "4096"))

        # AWS Bedrock uses IAM authentication (SigV4), not API keys
        # Initialize boto3 client - it will use IAM role credentials from the pod
        try:
            import boto3
            from botocore.config import Config
            _read_timeout = int(os.getenv("BEDROCK_READ_TIMEOUT", "600"))
            self.client = boto3.client(
                "bedrock-runtime",
                region_name=self.region,
                config=Config(read_timeout=_read_timeout, connect_timeout=15, retries={"max_attempts": 2}),
            )
            logger.info("BedrockProvider initialized with IAM auth: model=%s, region=%s",
                       self.model_id, self.region)
        except ImportError:
            raise ValueError("boto3 package required for Bedrock provider")
        except Exception as e:
            raise ValueError(f"Failed to initialize Bedrock client: {e}")

        # Keep for compatibility but not used
        self.api_key = None
        self.use_api_key = False

    def _invoke_with_api_key(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Invoke Bedrock model - API key not supported, fallback to IAM."""
        # AWS Bedrock doesn't support simple API key auth - it uses IAM/SigV4
        # If we got here with an "API key", it's likely misconfigured
        # Fall back to creating a boto3 client with IAM credentials
        logger.warning("Bedrock API key auth not supported, falling back to IAM auth")

        if self.client is None:
            import boto3
            self.client = boto3.client(
                "bedrock-runtime",
                region_name=self.region
            )

        response = self.client.invoke_model(
            modelId=self.model_id,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(body)
        )
        return json.loads(response["body"].read())

    def _invoke_model_sync(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Synchronous invoke_model call using boto3/IAM auth."""
        response = self.client.invoke_model(
            modelId=self.model_id,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(body)
        )
        return json.loads(response["body"].read())

    def chat_json(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        json_schema: Optional[Dict[str, Any]] = None,
        temperature: float = 0.3,
        max_retries: int = 2,
    ) -> Dict[str, Any]:
        """Generate structured JSON response from Bedrock Claude.

        Synchronous — matches the LLMProvider base class contract.
        """
        return self.chat_json_sync(
            system_prompt, messages, json_schema, temperature, max_retries
        )

    def _chat_sync(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float,
        response_format: Optional[Dict[str, Any]],
    ) -> str:
        """Synchronous implementation of chat."""
        # Handle JSON format request
        effective_system = system_prompt
        if response_format and response_format.get("type") == "json_object":
            effective_system = f"{system_prompt}\n\nRespond with valid JSON only."

        # Extract system-role messages from the messages array and merge into system prompt
        # (Bedrock requires system content in top-level 'system' param, not in messages)
        extra_system_parts = []
        non_system_messages = []
        for m in messages:
            if m.get("role") == "system":
                extra_system_parts.append(m.get("content", ""))
            else:
                non_system_messages.append({"role": m["role"], "content": m["content"]})

        if extra_system_parts:
            effective_system = "\n\n".join(extra_system_parts + [effective_system])

        bedrock_messages = non_system_messages

        # v104b: Prompt caching — use structured system format with cache_control
        # Anthropic Bedrock models cache the system prompt prefix for 5 min,
        # reducing input token costs by ~90% for repeated calls from same agent pod
        if "anthropic" in self.model_id or "claude" in self.model_id:
            system_payload = [
                {
                    "type": "text",
                    "text": effective_system,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        else:
            system_payload = effective_system

        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": self.max_tokens,
            "system": system_payload,
            "messages": bedrock_messages,
            "temperature": temperature,
        }

        response_body = self._invoke_model_sync(body)

        for block in response_body.get("content", []):
            if block.get("type") == "text":
                return block.get("text", "")
        return ""

    def chat(
        self,
        system_prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        temperature: float = 0.3,
        response_format: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> str:
        """Generate text response from Bedrock Claude.

        Synchronous — matches the LLMProvider base class contract.
        """
        return self.chat_sync(system_prompt, messages, temperature, response_format)

    def chat_sync(
        self,
        system_prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        temperature: float = 0.3,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Generate text response from Bedrock Claude (sync version).

        Use this when NOT in async context.
        """
        # Handle case where messages is passed as first positional arg
        if isinstance(system_prompt, list):
            messages = system_prompt
            system_prompt = "You are a helpful assistant."

        # Default values
        if system_prompt is None:
            system_prompt = "You are a helpful assistant."
        if messages is None:
            messages = []

        return self._chat_sync(system_prompt, messages, temperature, response_format)

    def chat_json_sync(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        json_schema: Optional[Dict[str, Any]] = None,
        temperature: float = 0.3,
        max_retries: int = 2,
    ) -> Dict[str, Any]:
        """Generate structured JSON response from Bedrock Claude (sync version).

        Use this when NOT in async context (e.g., from the strategist).
        """
        # Build enhanced system prompt with schema (if provided)
        if json_schema:
            schema_str = json.dumps(json_schema, indent=2)
            enhanced_system = (
                f"{system_prompt}\n\n"
                f"CRITICAL: You MUST respond with ONLY valid JSON matching this schema:\n"
                f"{schema_str}\n\n"
                f"Respond with ONLY the JSON object, no markdown, no code blocks."
            )
        else:
            enhanced_system = (
                f"{system_prompt}\n\n"
                f"CRITICAL: Respond with ONLY valid JSON. No markdown, no code blocks."
            )

        # Extract system-role messages and merge into system prompt
        extra_system_parts = []
        non_system_messages = []
        for m in messages:
            if m.get("role") == "system":
                extra_system_parts.append(m.get("content", ""))
            else:
                non_system_messages.append({"role": m["role"], "content": m["content"]})

        if extra_system_parts:
            enhanced_system = "\n\n".join(extra_system_parts + [enhanced_system])

        bedrock_messages = non_system_messages

        last_error: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            try:
                logger.info(
                    "Calling Bedrock %s (attempt %d/%d, auth=%s)...",
                    self.model_id,
                    attempt + 1,
                    max_retries + 1,
                    "api_key" if self.use_api_key else "iam"
                )

                # v104b: Prompt caching for JSON calls too
                if "anthropic" in self.model_id or "claude" in self.model_id:
                    system_for_body = [
                        {
                            "type": "text",
                            "text": enhanced_system,
                            "cache_control": {"type": "ephemeral"},
                        }
                    ]
                else:
                    system_for_body = enhanced_system

                # Build request body
                body = {
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": self.max_tokens,
                    "system": system_for_body,
                    "messages": bedrock_messages,
                    "temperature": temperature,
                }

                # Invoke model synchronously
                response_body = self._invoke_model_sync(body)

                text = ""
                for block in response_body.get("content", []):
                    if block.get("type") == "text":
                        text = block.get("text", "")
                        break

                if not text.strip():
                    last_error = ValueError("Empty response from Bedrock")
                    if attempt < max_retries:
                        time.sleep(1.0 * (attempt + 1))
                    continue

                # Robust JSON extraction (4-tier fallback)
                parsed = self._extract_json(text)

                # Validate schema
                validation_result = self._validate_schema(parsed, json_schema)
                if validation_result["valid"]:
                    logger.info("Bedrock response validated (attempt %d)", attempt + 1)
                    return parsed
                else:
                    last_error = ValueError(
                        f"Schema validation failed: {validation_result.get('missing_fields', [])}"
                    )

            except (json.JSONDecodeError, ValueError) as e:
                logger.error("JSON parse error: %s (raw text[:500]: %s)", e, text[:500] if text else "<empty>")
                last_error = e
            except Exception as e:
                logger.error("Bedrock error: %s", e)
                last_error = e

            if attempt < max_retries:
                time.sleep(1.0 * (attempt + 1))

        raise ValueError(
            f"Failed to get valid JSON after {max_retries + 1} attempts: {last_error}"
        )

    def _extract_json(self, text: str) -> Dict[str, Any]:
        """4-tier JSON extraction from LLM response text.

        Handles preamble text, markdown fences, <think> blocks, and partial JSON.
        """
        import re

        # Strip <think>...</think> blocks (DeepSeek R1 reasoning)
        if "<think>" in text:
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

        cleaned = text.strip()

        # Tier 1: Direct parse
        try:
            return json.loads(cleaned)
        except (json.JSONDecodeError, ValueError):
            pass

        # Tier 2: Strip ```json ... ``` blocks
        if "```json" in cleaned:
            start = cleaned.find("```json") + 7
            end = cleaned.find("```", start)
            if end > start:
                try:
                    return json.loads(cleaned[start:end].strip())
                except (json.JSONDecodeError, ValueError):
                    pass

        # Tier 3: Strip ``` ... ``` blocks
        if "```" in cleaned:
            start = cleaned.find("```") + 3
            end = cleaned.find("```", start)
            if end > start:
                try:
                    return json.loads(cleaned[start:end].strip())
                except (json.JSONDecodeError, ValueError):
                    pass

        # Tier 4: Find first { to last } (catches preamble text + JSON)
        brace_start = cleaned.find("{")
        brace_end = cleaned.rfind("}") + 1
        if brace_start >= 0 and brace_end > brace_start:
            try:
                return json.loads(cleaned[brace_start:brace_end])
            except (json.JSONDecodeError, ValueError):
                pass

        # All tiers failed
        raise json.JSONDecodeError("No valid JSON found in response", text[:200], 0)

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


def get_bedrock_provider(
    model: str = "opus",
    region: str = "us-east-1"
) -> BedrockProvider:
    """
    Get a Bedrock provider with the specified model.

    Args:
        model: "haiku" (fast/cheap), "sonnet" (balanced), "opus" (best), or full model ID
        region: AWS region

    Returns:
        Configured BedrockProvider
    """
    model_map = {
        "haiku": FAST_MODEL,
        "sonnet": "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        "opus": DEFAULT_MODEL,
        "fast": FAST_MODEL,
        "best": BEST_MODEL,
    }
    model_id = model_map.get(model.lower(), model)
    return BedrockProvider(model_id=model_id, region=region)
