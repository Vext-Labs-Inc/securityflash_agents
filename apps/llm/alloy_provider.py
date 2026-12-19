"""
Alloy LLM Provider — Multi-Cloud Model Alloys

Randomly alternates between multiple LLM models per API call to prevent
pattern fixation (technique from XBOW, #1 on HackerOne).

Supports: AWS Bedrock (Claude, DeepSeek, Llama, Mistral), Google Gemini, OpenAI GPT.
Each model doesn't know about the others — each thinks it wrote all previous messages.
"""
import json
import logging
import os
import random
import time
from typing import List, Dict, Any, Optional

import httpx

from apps.llm.base import LLMProvider
from apps.llm.bedrock_provider import BedrockProvider

logger = logging.getLogger(__name__)

# Alloy model map — friendly keys to Bedrock model IDs
# 6-model alloy: Claude + DeepSeek V3.2 + DeepSeek R1 + Mistral + Qwen + Kimi
ALLOY_MODELS = {
    "claude": "us.anthropic.claude-sonnet-4-6",
    "opus": "us.anthropic.claude-opus-4-6-v1",
    "deepseek-v3": "deepseek.v3.2",
    "deepseek-r1": "us.deepseek.r1-v1:0",
    "mistral": "mistral.mistral-large-3-675b-instruct",
    "qwen": "qwen.qwen3-coder-next",
    "kimi": "moonshotai.kimi-k2.5",
    # Additional options:
    "nova": "us.amazon.nova-premier-v1:0",
    "llama": "us.meta.llama3-3-70b-instruct-v1:0",
    "maverick": "meta.llama4-maverick-17b-instruct-v1:0",
}

# Models that use the Anthropic invoke_model format
_ANTHROPIC_MODELS = {"anthropic"}


class _ConverseProvider(LLMProvider):
    """Lightweight Bedrock Converse API wrapper for non-Claude models."""

    def __init__(self, model_id: str, region: str = "us-east-1", max_tokens: int = 8192):
        self.model_id = model_id
        self.region = region
        self.max_tokens = max_tokens
        import boto3
        from botocore.config import Config
        _read_timeout = int(os.getenv("BEDROCK_READ_TIMEOUT", "600"))
        self.client = boto3.client(
            "bedrock-runtime", region_name=self.region,
            config=Config(read_timeout=_read_timeout, connect_timeout=15, retries={"max_attempts": 2}),
        )
        logger.info("ConverseProvider initialized: model=%s, region=%s", self.model_id, self.region)

    def _converse(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
    ) -> str:
        """Call Bedrock Converse API (unified across all model families)."""
        # Build Converse-format messages
        converse_messages = []
        for m in messages:
            if m.get("role") == "system":
                # Merge system messages into system prompt
                system_prompt = f"{m.get('content', '')}\n\n{system_prompt}"
                continue
            converse_messages.append({
                "role": m["role"],
                "content": [{"text": m["content"]}],
            })

        # Ensure messages alternate user/assistant
        if not converse_messages:
            converse_messages = [{"role": "user", "content": [{"text": "Continue."}]}]

        response = self.client.converse(
            modelId=self.model_id,
            messages=converse_messages,
            system=[{"text": system_prompt}],
            inferenceConfig={
                "maxTokens": self.max_tokens,
                "temperature": temperature,
            },
        )

        # Extract text from response
        output = response.get("output", {})
        message = output.get("message", {})
        content_blocks = message.get("content", [])
        for block in content_blocks:
            if "text" in block:
                return block["text"]
        return ""

    def chat(
        self,
        system_prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        temperature: float = 0.3,
        response_format: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> str:
        if isinstance(system_prompt, list):
            messages = system_prompt
            system_prompt = "You are a helpful assistant."
        system_prompt = system_prompt or "You are a helpful assistant."
        messages = messages or []

        effective_system = system_prompt
        if response_format and response_format.get("type") == "json_object":
            effective_system = f"{system_prompt}\n\nRespond with valid JSON only."

        return self._converse(effective_system, messages, temperature)

    def chat_json(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        json_schema: Dict[str, Any],
        temperature: float = 0.3,
        max_retries: int = 2,
    ) -> Dict[str, Any]:
        schema_str = json.dumps(json_schema, indent=2)
        enhanced_system = (
            f"{system_prompt}\n\n"
            f"CRITICAL: You MUST respond with ONLY valid JSON matching this schema:\n"
            f"{schema_str}\n\n"
            f"Respond with ONLY the JSON object, no markdown, no code blocks."
        )

        last_error = None
        for attempt in range(max_retries + 1):
            try:
                text = self._converse(enhanced_system, messages, temperature)
                if not text.strip():
                    last_error = ValueError("Empty response")
                    continue

                # Clean JSON from markdown blocks
                cleaned = text.strip()
                if cleaned.startswith("```json"):
                    cleaned = cleaned[7:]
                if cleaned.startswith("```"):
                    cleaned = cleaned[3:]
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3]

                # DeepSeek R1 may include <think>...</think> blocks — strip them
                if "<think>" in cleaned:
                    import re
                    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL)
                cleaned = cleaned.strip()

                parsed = json.loads(cleaned)

                # Basic schema validation
                required = json_schema.get("required", [])
                missing = [f for f in required if f not in parsed]
                if missing:
                    last_error = ValueError(f"Missing fields: {missing}")
                    continue
                return parsed

            except json.JSONDecodeError as e:
                logger.warning("Converse JSON parse error (model=%s, attempt=%d): %s",
                             self.model_id, attempt + 1, e)
                last_error = e
            except Exception as e:
                logger.warning("Converse error (model=%s, attempt=%d): %s",
                             self.model_id, attempt + 1, e)
                last_error = e

            if attempt < max_retries:
                time.sleep(1.0 * (attempt + 1))

        raise ValueError(f"Failed after {max_retries + 1} attempts ({self.model_id}): {last_error}")


class _GeminiProvider(LLMProvider):
    """Google Gemini API provider via REST."""

    GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, model: str = "gemini-2.5-flash", api_key: Optional[str] = None, max_tokens: int = 8192):
        self.model = model
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.max_tokens = max_tokens
        self._client = httpx.Client(timeout=300)
        logger.info("GeminiProvider initialized: model=%s", self.model)

    def _call(self, system_prompt: str, messages: List[Dict[str, str]], temperature: float = 0.3) -> str:
        # Convert to Gemini format
        contents = []
        for m in messages:
            role = "model" if m["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": m["content"]}]})
        if not contents:
            contents = [{"role": "user", "parts": [{"text": "Continue."}]}]

        url = f"{self.GEMINI_URL}/{self.model}:generateContent?key={self.api_key}"
        body = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": self.max_tokens,
            },
        }
        resp = self._client.post(url, json=body)
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates", [])
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            return parts[0].get("text", "") if parts else ""
        return ""

    def chat(self, system_prompt=None, messages=None, temperature=0.3, response_format=None, timeout=None) -> str:
        system_prompt = system_prompt or "You are a helpful assistant."
        messages = messages or []
        if isinstance(system_prompt, list):
            messages = system_prompt
            system_prompt = "You are a helpful assistant."
        effective_system = system_prompt
        if response_format and response_format.get("type") == "json_object":
            effective_system = f"{system_prompt}\n\nRespond with valid JSON only."
        return self._call(effective_system, messages, temperature)

    def chat_json(self, system_prompt, messages, json_schema, temperature=0.3, max_retries=2) -> Dict[str, Any]:
        schema_str = json.dumps(json_schema, indent=2)
        enhanced = (
            f"{system_prompt}\n\nCRITICAL: Respond with ONLY valid JSON matching this schema:\n"
            f"{schema_str}\n\nNo markdown, no code blocks."
        )
        last_error = None
        for attempt in range(max_retries + 1):
            try:
                text = self._call(enhanced, messages, temperature)
                cleaned = text.strip()
                if cleaned.startswith("```json"):
                    cleaned = cleaned[7:]
                if cleaned.startswith("```"):
                    cleaned = cleaned[3:]
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3]
                parsed = json.loads(cleaned.strip())
                required = json_schema.get("required", [])
                missing = [f for f in required if f not in parsed]
                if missing:
                    last_error = ValueError(f"Missing fields: {missing}")
                    continue
                return parsed
            except (json.JSONDecodeError, Exception) as e:
                logger.warning("Gemini JSON parse error (attempt=%d): %s", attempt + 1, e)
                last_error = e
            if attempt < max_retries:
                time.sleep(1.0 * (attempt + 1))
        raise ValueError(f"Gemini failed after {max_retries + 1} attempts: {last_error}")


class _OpenAIProvider(LLMProvider):
    """OpenAI GPT API provider via REST."""

    def __init__(self, model: str = "gpt-4o", api_key: Optional[str] = None, max_tokens: int = 8192):
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_GPT_API_KEY", "")
        self.max_tokens = max_tokens
        self._client = httpx.Client(timeout=300)
        logger.info("OpenAIProvider initialized: model=%s", self.model)

    def _call(self, system_prompt: str, messages: List[Dict[str, str]], temperature: float = 0.3) -> str:
        msgs = [{"role": "system", "content": system_prompt}]
        msgs.extend(messages)
        resp = self._client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={"model": self.model, "messages": msgs, "temperature": temperature, "max_tokens": self.max_tokens},
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    def chat(self, system_prompt=None, messages=None, temperature=0.3, response_format=None, timeout=None) -> str:
        system_prompt = system_prompt or "You are a helpful assistant."
        messages = messages or []
        if isinstance(system_prompt, list):
            messages = system_prompt
            system_prompt = "You are a helpful assistant."
        return self._call(system_prompt, messages, temperature)

    def chat_json(self, system_prompt, messages, json_schema, temperature=0.3, max_retries=2) -> Dict[str, Any]:
        schema_str = json.dumps(json_schema, indent=2)
        enhanced = (
            f"{system_prompt}\n\nCRITICAL: Respond with ONLY valid JSON matching this schema:\n"
            f"{schema_str}\n\nNo markdown, no code blocks."
        )
        last_error = None
        for attempt in range(max_retries + 1):
            try:
                text = self._call(enhanced, messages, temperature)
                cleaned = text.strip()
                if cleaned.startswith("```json"):
                    cleaned = cleaned[7:]
                if cleaned.startswith("```"):
                    cleaned = cleaned[3:]
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3]
                parsed = json.loads(cleaned.strip())
                required = json_schema.get("required", [])
                missing = [f for f in required if f not in parsed]
                if missing:
                    last_error = ValueError(f"Missing fields: {missing}")
                    continue
                return parsed
            except (json.JSONDecodeError, Exception) as e:
                logger.warning("OpenAI JSON parse error (attempt=%d): %s", attempt + 1, e)
                last_error = e
            if attempt < max_retries:
                time.sleep(1.0 * (attempt + 1))
        raise ValueError(f"OpenAI failed after {max_retries + 1} attempts: {last_error}")


# Non-Bedrock model keys → provider factories
_EXTERNAL_MODELS = {
    "gemini": lambda max_tokens: _GeminiProvider(model="gemini-2.5-flash", max_tokens=max_tokens),
    "gemini-pro": lambda max_tokens: _GeminiProvider(model="gemini-2.5-pro", max_tokens=max_tokens),
    "gpt": lambda max_tokens: _OpenAIProvider(model="gpt-4o", max_tokens=max_tokens),
    "gpt-4.1": lambda max_tokens: _OpenAIProvider(model="gpt-4.1", max_tokens=max_tokens),
}


class AlloyBedrockProvider(LLMProvider):
    """
    Model Alloy — randomly alternates between multiple LLM models per API call.

    XBOW technique: different models have different blind spots. Randomly mixing
    prevents pattern fixation and increases diversity of attack approaches.

    Each call picks a random model (weighted). Models don't know about each other —
    each thinks it wrote all previous messages in the conversation.
    """

    def __init__(
        self,
        models: Optional[str] = None,
        weights: Optional[str] = None,
        region: Optional[str] = None,
        max_tokens: int = 8192,
    ):
        self.region = region or os.getenv("AWS_REGION", "us-east-1")
        self.max_tokens = max_tokens

        # Parse model keys from env or param
        model_keys_str = models or os.getenv("BEDROCK_ALLOY_MODELS", "claude,deepseek-v3,deepseek-r1,mistral,qwen,kimi")
        model_keys = [k.strip() for k in model_keys_str.split(",")]

        # Parse weights
        weight_str = weights or os.getenv("BEDROCK_ALLOY_WEIGHTS", "")
        if weight_str:
            self._weights = [float(w) for w in weight_str.split(",")]
        else:
            self._weights = None  # uniform random

        # Create providers for each model
        self._providers: Dict[str, LLMProvider] = {}
        for key in model_keys:
            if key in _EXTERNAL_MODELS:
                # Non-Bedrock: Gemini, GPT via direct API
                self._providers[key] = _EXTERNAL_MODELS[key](self.max_tokens)
            else:
                model_id = ALLOY_MODELS.get(key, key)  # allow raw model IDs
                if "anthropic" in model_id:
                    self._providers[key] = BedrockProvider(
                        model_id=model_id,
                        region=self.region,
                        max_tokens=self.max_tokens,
                    )
                else:
                    self._providers[key] = _ConverseProvider(
                        model_id=model_id,
                        region=self.region,
                        max_tokens=self.max_tokens,
                    )

        self._keys = list(self._providers.keys())
        self._call_count = 0
        self._model_counts: Dict[str, int] = {k: 0 for k in self._keys}

        logger.info(
            "AlloyBedrockProvider initialized: models=%s, weights=%s",
            self._keys, self._weights,
        )

    def _pick(self) -> tuple:
        """Randomly pick a provider (weighted). Returns (key, provider)."""
        self._call_count += 1
        chosen = random.choices(self._keys, weights=self._weights, k=1)[0]
        self._model_counts[chosen] += 1
        logger.info(
            "ALLOY: call #%d → %s (total: %s)",
            self._call_count, chosen, self._model_counts,
        )
        return chosen, self._providers[chosen]

    def _call_with_retry(self, method: str, chosen_key: str, **kwargs):
        """Try chosen provider, then try ALL others with backoff on throttle."""
        # Build ordered list: chosen first, then all others
        order = [chosen_key] + [k for k in self._keys if k != chosen_key]
        last_error = None

        for i, key in enumerate(order):
            provider = self._providers[key]
            try:
                fn = getattr(provider, method)
                return fn(**kwargs)
            except Exception as e:
                err_str = str(e)
                is_throttle = "throttl" in err_str.lower() or "429" in err_str or "too many" in err_str.lower()
                logger.warning("ALLOY: %s failed on %s (%s)%s",
                             method, key, err_str[:120],
                             " [THROTTLED]" if is_throttle else "")
                last_error = e

                # Backoff with jitter before trying next provider
                if i < len(order) - 1:
                    backoff = min(2.0 * (i + 1) + random.uniform(0, 2), 10.0)
                    logger.info("ALLOY: backoff %.1fs before trying %s", backoff, order[i + 1])
                    time.sleep(backoff)

        # All providers failed — one final retry on a random provider after longer wait
        backoff = 5.0 + random.uniform(0, 5)
        logger.warning("ALLOY: all %d providers failed, final retry after %.1fs backoff", len(order), backoff)
        time.sleep(backoff)
        retry_key = random.choice(self._keys)
        fn = getattr(self._providers[retry_key], method)
        return fn(**kwargs)  # Let this one raise if it fails

    # --- LLMProvider interface delegation ---

    def chat(
        self,
        system_prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        temperature: float = 0.3,
        response_format: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> str:
        chosen_key, _ = self._pick()
        return self._call_with_retry(
            "chat", chosen_key,
            system_prompt=system_prompt,
            messages=messages,
            temperature=temperature,
            response_format=response_format,
            timeout=timeout,
        )

    def chat_json(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        json_schema: Dict[str, Any],
        temperature: float = 0.3,
        max_retries: int = 2,
    ) -> Dict[str, Any]:
        chosen_key, _ = self._pick()
        return self._call_with_retry(
            "chat_json", chosen_key,
            system_prompt=system_prompt,
            messages=messages,
            json_schema=json_schema,
            temperature=temperature,
            max_retries=max_retries,
        )

    def chat_json_with_reasoning(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        json_schema: Dict[str, Any],
        temperature: float = 0.3,
    ) -> tuple:
        chosen_key, _ = self._pick()
        return self._call_with_retry(
            "chat_json_with_reasoning", chosen_key,
            system_prompt=system_prompt,
            messages=messages,
            json_schema=json_schema,
            temperature=temperature,
        )

    def chat_vision(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        json_schema: Dict[str, Any],
        temperature: float = 0.3,
    ) -> Dict[str, Any]:
        # Vision only supported by Claude on Bedrock — always use Claude
        if "claude" in self._providers:
            return self._providers["claude"].chat_vision(
                system_prompt=system_prompt,
                messages=messages,
                json_schema=json_schema,
                temperature=temperature,
            )
        raise NotImplementedError("AlloyBedrockProvider: no Claude provider for vision")

    def get_stats(self) -> Dict[str, Any]:
        """Return alloy usage statistics."""
        return {
            "total_calls": self._call_count,
            "model_distribution": dict(self._model_counts),
            "models": self._keys,
            "weights": self._weights,
        }
