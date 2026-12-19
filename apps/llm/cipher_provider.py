"""
CIPHER LLM Provider — Self-hosted vLLM (OpenAI-compatible API)

Routes to the CIPHER model served via vLLM at an in-cluster endpoint.
Uses the OpenAI-compatible /v1/chat/completions API that vLLM exposes.

Environment variables:
    CIPHER_VLLM_URL: Base URL for the vLLM endpoint
        (default: http://cipher-vllm.vext.svc.cluster.local:8000/v1)
    CIPHER_MODEL: Model name served by vLLM
        (default: cipher-v100)
    CIPHER_MAX_TOKENS: Max tokens to generate (default: 8192)
    CIPHER_TIMEOUT: Request timeout in seconds (default: 300)
    CIPHER_HEALTH_TIMEOUT: Health check timeout in seconds (default: 5)

Falls back to Bedrock if the vLLM endpoint is unreachable (health check).
"""
import json
import logging
import os
import re
import time
import threading
from typing import List, Dict, Any, Optional

import httpx

from apps.llm.base import LLMProvider

logger = logging.getLogger(__name__)

DEFAULT_CIPHER_URL = "http://cipher-vllm.vext.svc.cluster.local:8000/v1"
DEFAULT_CIPHER_MODEL = "cipher-v100"
# Chat adapter model name — vLLM serves this as a LoRA adapter on top of base
CIPHER_CHAT_MODEL = "cipher-v100-chat"


class CipherProvider(LLMProvider):
    """
    Self-hosted CIPHER model provider via vLLM (OpenAI-compatible API).

    Implements the same LLMProvider interface as BedrockProvider.
    Automatically falls back to Bedrock when the vLLM endpoint is unhealthy.

    Supports adapter selection: use model="cipher-v100-chat" for conversational
    mode (chat adapter LoRA), or "cipher-v100" for agent tool-use mode.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: int = 0,
        timeout: float = 0.0,
        fallback_to_bedrock: bool = True,
        adapter: Optional[str] = None,
    ):
        """
        Initialize CIPHER provider.

        Args:
            base_url: vLLM base URL (default: from CIPHER_VLLM_URL env)
            model: Model name (default: from CIPHER_MODEL env)
            max_tokens: Max tokens to generate (default: from CIPHER_MAX_TOKENS env)
            timeout: Request timeout in seconds (default: from CIPHER_TIMEOUT env)
            fallback_to_bedrock: Whether to fall back to Bedrock on failure
            adapter: LoRA adapter name to use (e.g. "chat" for cipher-v100-chat)
        """
        self.base_url = (
            base_url
            or os.getenv("CIPHER_VLLM_URL", DEFAULT_CIPHER_URL)
        ).rstrip("/")
        self.model = model or os.getenv("CIPHER_MODEL", DEFAULT_CIPHER_MODEL)
        self.chat_model = CIPHER_CHAT_MODEL
        self.adapter = adapter
        self.max_tokens = max_tokens or int(os.getenv("CIPHER_MAX_TOKENS", "8192"))
        self.timeout = timeout or float(os.getenv("CIPHER_TIMEOUT", "300"))
        self.health_timeout = float(os.getenv("CIPHER_HEALTH_TIMEOUT", "5"))
        self.fallback_to_bedrock = fallback_to_bedrock

        # HTTP client with connection pooling
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(self.timeout, connect=15.0),
            headers={"Content-Type": "application/json"},
        )

        # Health state — cached to avoid per-call latency
        self._healthy: Optional[bool] = None
        self._health_checked_at: float = 0.0
        self._health_cache_ttl: float = float(os.getenv("CIPHER_HEALTH_CACHE_TTL", "30"))
        self._health_lock = threading.Lock()

        # Lazy-loaded Bedrock fallback
        self._bedrock_fallback: Optional[LLMProvider] = None

        # Stats
        self._call_count = 0
        self._fallback_count = 0

        logger.info(
            "CipherProvider initialized: url=%s, model=%s, max_tokens=%d, fallback=%s",
            self.base_url, self.model, self.max_tokens, self.fallback_to_bedrock,
        )

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    def is_healthy(self) -> bool:
        """
        Check if the CIPHER vLLM endpoint is reachable.

        Caches result for `_health_cache_ttl` seconds to avoid per-call overhead.
        """
        now = time.monotonic()
        with self._health_lock:
            if self._healthy is not None and (now - self._health_checked_at) < self._health_cache_ttl:
                return self._healthy

        # Perform health check outside the lock to avoid blocking
        healthy = self._do_health_check()

        with self._health_lock:
            self._healthy = healthy
            self._health_checked_at = time.monotonic()

        return healthy

    def _do_health_check(self) -> bool:
        """Ping the vLLM /models endpoint to verify the service is up."""
        try:
            resp = self._client.get("/models", timeout=self.health_timeout)
            if resp.status_code == 200:
                data = resp.json()
                models = [m.get("id", "") for m in data.get("data", [])]
                if self.model in models or len(models) > 0:
                    logger.debug("CIPHER health check passed: models=%s", models)
                    return True
                logger.warning("CIPHER health check: model %s not found in %s", self.model, models)
                return False
            logger.warning("CIPHER health check failed: status=%d", resp.status_code)
            return False
        except Exception as e:
            logger.warning("CIPHER health check failed: %s", e)
            return False

    def invalidate_health_cache(self):
        """Force re-check on next call (e.g., after a failure)."""
        with self._health_lock:
            self._healthy = None
            self._health_checked_at = 0.0

    # ------------------------------------------------------------------
    # Bedrock fallback
    # ------------------------------------------------------------------

    def _get_bedrock_fallback(self) -> LLMProvider:
        """Lazy-load a Bedrock provider for fallback."""
        if self._bedrock_fallback is None:
            from apps.llm.bedrock_provider import BedrockProvider
            self._bedrock_fallback = BedrockProvider(
                max_tokens=self.max_tokens,
            )
            logger.info("CipherProvider: initialized Bedrock fallback provider")
        return self._bedrock_fallback

    def _should_fallback(self) -> bool:
        """Check if we should use the Bedrock fallback."""
        if not self.fallback_to_bedrock:
            return False
        return not self.is_healthy()

    # ------------------------------------------------------------------
    # Core vLLM API call
    # ------------------------------------------------------------------

    def _resolve_model(self, use_chat_adapter: bool = False) -> str:
        """Resolve which model/adapter to use for a request."""
        if use_chat_adapter or self.adapter == "chat":
            return self.chat_model
        return self.model

    def chat_conversational(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = 2048,
    ) -> str:
        """
        Generate a conversational response using the CIPHER chat adapter.

        Uses the chat LoRA adapter for natural, conversational security
        responses (not tool-use traces). Falls back to base model if
        the chat adapter isn't loaded in vLLM.

        Args:
            messages: OpenAI-format messages (role/content)
            temperature: Higher for chat (0.7 default)
            max_tokens: Lower than agent mode (2048 default)

        Returns:
            Natural language response string
        """
        if self._should_fallback():
            self._fallback_count += 1
            return self._get_bedrock_fallback().chat(
                messages=messages,
                temperature=temperature,
            )

        self._call_count += 1

        # Try chat adapter first, fall back to base model
        try:
            return self._call_vllm(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                use_chat_adapter=True,
            )
        except Exception as e:
            logger.warning("Chat adapter call failed (%s), trying base model", e)
            try:
                return self._call_vllm(
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    use_chat_adapter=False,
                )
            except Exception:
                if self.fallback_to_bedrock:
                    self._fallback_count += 1
                    return self._get_bedrock_fallback().chat(
                        messages=messages,
                        temperature=temperature,
                    )
                raise

    def _call_vllm(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.3,
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, Any]] = None,
        stream: bool = False,
        use_chat_adapter: bool = False,
    ) -> str:
        """
        Call the vLLM OpenAI-compatible chat completions endpoint.

        Args:
            messages: OpenAI-format messages (role/content)
            temperature: Sampling temperature
            max_tokens: Override max tokens for this call
            response_format: Optional response format constraint
            stream: Whether to use streaming (returns full text after collecting)

        Returns:
            Generated text string

        Raises:
            httpx.HTTPStatusError: On 4xx/5xx responses
            httpx.ConnectError: If the endpoint is unreachable
        """
        resolved_model = self._resolve_model(use_chat_adapter)

        body: Dict[str, Any] = {
            "model": resolved_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens or self.max_tokens,
            "repetition_penalty": 1.3,
        }

        if response_format:
            body["response_format"] = response_format

        if stream:
            return self._call_vllm_streaming(body)

        resp = self._client.post("/chat/completions", json=body)
        resp.raise_for_status()
        data = resp.json()

        # Extract text from OpenAI-format response
        choices = data.get("choices", [])
        if choices:
            message = choices[0].get("message", {})
            content = message.get("content", "")
            return content

        logger.warning("CIPHER: empty choices in response")
        return ""

    def _call_vllm_streaming(self, body: Dict[str, Any]) -> str:
        """
        Call vLLM with streaming enabled, collect all chunks into final text.

        Used for long-running generations where we want to avoid timeout on
        first byte while the model is still generating.
        """
        body["stream"] = True
        collected = []

        with self._client.stream("POST", "/chat/completions", json=body) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                payload = line[6:]  # Strip "data: " prefix
                if payload.strip() == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                    delta = chunk.get("choices", [{}])[0].get("delta", {})
                    content = delta.get("content", "")
                    if content:
                        collected.append(content)
                except json.JSONDecodeError:
                    continue

        return "".join(collected)

    # ------------------------------------------------------------------
    # Tool calling support
    # ------------------------------------------------------------------

    def chat_with_tools(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        temperature: float = 0.3,
    ) -> Dict[str, Any]:
        """
        Call vLLM with tool/function calling support.

        vLLM supports OpenAI-compatible tool calling when the served model
        has been fine-tuned for it (e.g., Hermes-format, ChatML tool tags).

        Args:
            system_prompt: System-level instructions
            messages: Conversation history
            tools: OpenAI-format tool definitions
            temperature: Sampling temperature

        Returns:
            Full OpenAI-format response dict including tool_calls if present
        """
        if self._should_fallback():
            logger.info("CIPHER unavailable, tool calling not supported via Bedrock fallback")
            raise NotImplementedError("Tool calling requires CIPHER vLLM endpoint")

        oai_messages = [{"role": "system", "content": system_prompt}]
        oai_messages.extend(messages)

        body: Dict[str, Any] = {
            "model": self.model,
            "messages": oai_messages,
            "temperature": temperature,
            "max_tokens": self.max_tokens,
            "tools": tools,
        }

        try:
            resp = self._client.post("/chat/completions", json=body)
            resp.raise_for_status()
            data = resp.json()

            choices = data.get("choices", [])
            if choices:
                return choices[0].get("message", {})
            return {}
        except Exception as e:
            logger.error("CIPHER tool calling failed: %s", e)
            self.invalidate_health_cache()
            raise

    # ------------------------------------------------------------------
    # LLMProvider interface
    # ------------------------------------------------------------------

    def chat(
        self,
        system_prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        temperature: float = 0.3,
        response_format: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> str:
        """Generate text response from CIPHER (or Bedrock fallback)."""
        # Handle case where messages is passed as first positional arg
        if isinstance(system_prompt, list):
            messages = system_prompt
            system_prompt = "You are a helpful assistant."

        system_prompt = system_prompt or "You are a helpful assistant."
        messages = messages or []

        # Check fallback
        if self._should_fallback():
            self._fallback_count += 1
            logger.info(
                "CIPHER unhealthy, falling back to Bedrock (fallback #%d)",
                self._fallback_count,
            )
            return self._get_bedrock_fallback().chat(
                system_prompt=system_prompt,
                messages=messages,
                temperature=temperature,
                response_format=response_format,
                timeout=timeout,
            )

        self._call_count += 1

        # Build OpenAI-format messages
        oai_messages = self._build_messages(system_prompt, messages)

        # Handle JSON format request
        oai_response_format = None
        if response_format and response_format.get("type") == "json_object":
            oai_response_format = {"type": "json_object"}

        try:
            return self._call_vllm(
                messages=oai_messages,
                temperature=temperature,
                response_format=oai_response_format,
            )
        except Exception as e:
            logger.error("CIPHER chat failed: %s", e)
            self.invalidate_health_cache()

            if self.fallback_to_bedrock:
                self._fallback_count += 1
                logger.info("Falling back to Bedrock after CIPHER error")
                return self._get_bedrock_fallback().chat(
                    system_prompt=system_prompt,
                    messages=messages,
                    temperature=temperature,
                    response_format=response_format,
                    timeout=timeout,
                )
            raise

    def chat_json(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        json_schema: Optional[Dict[str, Any]] = None,
        temperature: float = 0.3,
        max_retries: int = 2,
    ) -> Dict[str, Any]:
        """Generate structured JSON response from CIPHER (or Bedrock fallback)."""
        # Check fallback before retries
        if self._should_fallback():
            self._fallback_count += 1
            logger.info(
                "CIPHER unhealthy, falling back to Bedrock for chat_json (fallback #%d)",
                self._fallback_count,
            )
            return self._get_bedrock_fallback().chat_json(
                system_prompt=system_prompt,
                messages=messages,
                json_schema=json_schema,
                temperature=temperature,
                max_retries=max_retries,
            )

        self._call_count += 1

        # Build enhanced system prompt with schema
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

        oai_messages = self._build_messages(enhanced_system, messages)

        last_error: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            try:
                logger.info(
                    "Calling CIPHER %s (attempt %d/%d)...",
                    self.model, attempt + 1, max_retries + 1,
                )

                text = self._call_vllm(
                    messages=oai_messages,
                    temperature=temperature,
                    response_format={"type": "json_object"} if json_schema else None,
                )

                if not text.strip():
                    last_error = ValueError("Empty response from CIPHER")
                    if attempt < max_retries:
                        time.sleep(1.0 * (attempt + 1))
                    continue

                # Robust JSON extraction (same 4-tier as BedrockProvider)
                parsed = self._extract_json(text)

                # Validate schema
                if json_schema:
                    validation = self._validate_schema(parsed, json_schema)
                    if validation["valid"]:
                        logger.info("CIPHER response validated (attempt %d)", attempt + 1)
                        return parsed
                    else:
                        last_error = ValueError(
                            f"Schema validation failed: {validation.get('missing_fields', [])}"
                        )
                else:
                    return parsed

            except (json.JSONDecodeError, ValueError) as e:
                logger.error("CIPHER JSON parse error: %s", e)
                last_error = e
            except Exception as e:
                logger.error("CIPHER error: %s", e)
                last_error = e
                self.invalidate_health_cache()

                # On connection error, try Bedrock for remaining retries
                if self.fallback_to_bedrock:
                    self._fallback_count += 1
                    logger.info("Falling back to Bedrock after CIPHER error on attempt %d", attempt + 1)
                    return self._get_bedrock_fallback().chat_json(
                        system_prompt=system_prompt,
                        messages=messages,
                        json_schema=json_schema,
                        temperature=temperature,
                        max_retries=max(0, max_retries - attempt),
                    )

            if attempt < max_retries:
                time.sleep(1.0 * (attempt + 1))

        # All CIPHER retries exhausted — try Bedrock as last resort
        if self.fallback_to_bedrock:
            self._fallback_count += 1
            logger.warning(
                "CIPHER exhausted %d retries, final fallback to Bedrock", max_retries + 1
            )
            return self._get_bedrock_fallback().chat_json(
                system_prompt=system_prompt,
                messages=messages,
                json_schema=json_schema,
                temperature=temperature,
                max_retries=1,
            )

        raise ValueError(
            f"CIPHER failed to get valid JSON after {max_retries + 1} attempts: {last_error}"
        )

    def chat_json_with_reasoning(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        json_schema: Dict[str, Any],
        temperature: float = 0.3,
    ) -> tuple:
        """
        Generate structured JSON with reasoning trace.

        CIPHER models may include <think>...</think> blocks for chain-of-thought.
        This method extracts both the reasoning and the JSON response.
        """
        if self._should_fallback():
            self._fallback_count += 1
            return self._get_bedrock_fallback().chat_json_with_reasoning(
                system_prompt=system_prompt,
                messages=messages,
                json_schema=json_schema,
                temperature=temperature,
            )

        self._call_count += 1

        # Build enhanced prompt asking for reasoning
        schema_str = json.dumps(json_schema, indent=2)
        enhanced_system = (
            f"{system_prompt}\n\n"
            f"Think step-by-step in <think>...</think> tags, then respond with "
            f"ONLY valid JSON matching this schema:\n{schema_str}\n\n"
            f"Format: <think>your reasoning</think>{{\"your\": \"json\"}}"
        )

        oai_messages = self._build_messages(enhanced_system, messages)

        try:
            text = self._call_vllm(messages=oai_messages, temperature=temperature)

            # Extract reasoning from <think> blocks
            reasoning = ""
            think_match = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
            if think_match:
                reasoning = think_match.group(1).strip()

            # Strip <think> blocks before JSON extraction
            json_text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
            parsed = self._extract_json(json_text)

            return parsed, reasoning

        except Exception as e:
            logger.error("CIPHER reasoning call failed: %s", e)
            self.invalidate_health_cache()

            if self.fallback_to_bedrock:
                self._fallback_count += 1
                return self._get_bedrock_fallback().chat_json_with_reasoning(
                    system_prompt=system_prompt,
                    messages=messages,
                    json_schema=json_schema,
                    temperature=temperature,
                )
            raise

    def chat_vision(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        json_schema: Dict[str, Any],
        temperature: float = 0.3,
    ) -> Dict[str, Any]:
        """
        Generate structured JSON from multi-modal input (text + images).

        vLLM supports vision if the served model has multi-modal capabilities.
        Falls back to Bedrock (Claude) for vision if CIPHER model lacks support.
        """
        if self._should_fallback():
            self._fallback_count += 1
            return self._get_bedrock_fallback().chat_vision(
                system_prompt=system_prompt,
                messages=messages,
                json_schema=json_schema,
                temperature=temperature,
            )

        self._call_count += 1

        schema_str = json.dumps(json_schema, indent=2)
        enhanced_system = (
            f"{system_prompt}\n\n"
            f"CRITICAL: Respond with ONLY valid JSON matching this schema:\n"
            f"{schema_str}\n\nNo markdown, no code blocks."
        )

        oai_messages = [{"role": "system", "content": enhanced_system}]
        oai_messages.extend(messages)

        try:
            text = self._call_vllm(messages=oai_messages, temperature=temperature)
            return self._extract_json(text)
        except Exception as e:
            logger.error("CIPHER vision call failed: %s", e)
            self.invalidate_health_cache()

            if self.fallback_to_bedrock:
                self._fallback_count += 1
                return self._get_bedrock_fallback().chat_vision(
                    system_prompt=system_prompt,
                    messages=messages,
                    json_schema=json_schema,
                    temperature=temperature,
                )
            raise

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------

    def _build_messages(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
    ) -> List[Dict[str, str]]:
        """
        Build OpenAI-format message list from system prompt + messages.

        Merges any system-role messages from the array into the system prompt
        (consistent with BedrockProvider behavior).
        """
        extra_system_parts = []
        non_system_messages = []

        for m in messages:
            if m.get("role") == "system":
                extra_system_parts.append(m.get("content", ""))
            else:
                non_system_messages.append({"role": m["role"], "content": m["content"]})

        if extra_system_parts:
            system_prompt = "\n\n".join(extra_system_parts + [system_prompt])

        oai_messages = [{"role": "system", "content": system_prompt}]
        oai_messages.extend(non_system_messages)
        return oai_messages

    def _extract_json(self, text: str) -> Dict[str, Any]:
        """4-tier JSON extraction from LLM response text.

        Identical to BedrockProvider._extract_json for consistency.
        Handles preamble text, markdown fences, <think> blocks, and partial JSON.
        """
        # Strip <think>...</think> blocks (chain-of-thought reasoning)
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

        # Tier 4: Find first { to last }
        brace_start = cleaned.find("{")
        brace_end = cleaned.rfind("}") + 1
        if brace_start >= 0 and brace_end > brace_start:
            try:
                return json.loads(cleaned[brace_start:brace_end])
            except (json.JSONDecodeError, ValueError):
                pass

        raise json.JSONDecodeError("No valid JSON found in response", text[:200], 0)

    def _validate_schema(
        self, data: Dict[str, Any], schema: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Validate data against JSON schema (required fields only)."""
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

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def get_stats(self) -> Dict[str, Any]:
        """Return provider usage statistics."""
        return {
            "provider": "cipher",
            "model": self.model,
            "base_url": self.base_url,
            "total_calls": self._call_count,
            "fallback_calls": self._fallback_count,
            "healthy": self._healthy,
        }


def get_cipher_provider(
    fallback_to_bedrock: bool = True,
    adapter: Optional[str] = None,
) -> CipherProvider:
    """
    Get a CIPHER provider with default configuration from environment.

    Args:
        fallback_to_bedrock: Whether to fall back to Bedrock on failure
        adapter: LoRA adapter to use ("chat" for conversational mode)

    Returns:
        Configured CipherProvider
    """
    return CipherProvider(fallback_to_bedrock=fallback_to_bedrock, adapter=adapter)


def get_cipher_chat_provider() -> CipherProvider:
    """Get a CIPHER provider configured for conversational chat mode."""
    return CipherProvider(fallback_to_bedrock=True, adapter="chat")
