"""
OpenAI LLM Provider

Uses OpenAI API (GPT-4, GPT-3.5, etc.) for agent reasoning.
"""
import os
import json
import httpx
import logging
from typing import List, Dict, Any, Optional
from apps.llm.base import LLMProvider

logger = logging.getLogger(__name__)


def _extract_json_object(text: str) -> Optional[str]:
    """Extract the first balanced JSON object from text, handling arbitrary nesting."""
    start = text.find('{')
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        c = text[i]
        if escape:
            escape = False
            continue
        if c == '\\' and in_string:
            escape = True
            continue
        if c == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


class OpenAIProvider(LLMProvider):
    """OpenAI provider using GPT models."""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 240.0
    ):
        """
        Initialize OpenAI provider.
        
        Args:
            api_key: OpenAI API key (default: from OPENAI_API_KEY env)
            model: Model name (default: gpt-4o-mini)
            base_url: API base URL (default: https://api.openai.com/v1)
            timeout: Request timeout in seconds
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required")
        
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.base_timeout = float(os.getenv("OPENAI_TIMEOUT", str(timeout)))
        self.max_timeout = max(
            self.base_timeout,
            float(os.getenv("OPENAI_MAX_TIMEOUT", str(max(900.0, self.base_timeout)))),
        )
        self.timeout_per_1k_chars = max(
            0.0,
            float(os.getenv("OPENAI_TIMEOUT_PER_1K_CHARS", "6.0")),
        )
        max_tokens_default = int(os.getenv("OPENAI_MAX_TOKENS", "4096"))
        self.max_tokens_json = max(
            256, int(os.getenv("OPENAI_MAX_TOKENS_JSON", str(max_tokens_default)))
        )
        self.max_tokens_json_cap = max(
            self.max_tokens_json,
            int(os.getenv("OPENAI_MAX_TOKENS_JSON_CAP", "8192")),
        )
        self.max_tokens_text = max(
            256, int(os.getenv("OPENAI_MAX_TOKENS_TEXT", str(max_tokens_default)))
        )
        self.max_tokens_vision = max(
            256, int(os.getenv("OPENAI_MAX_TOKENS_VISION", str(self.max_tokens_json)))
        )
        self.default_max_retries = max(0, int(os.getenv("OPENAI_MAX_RETRIES", "1")))
        self.default_max_retries_vision = max(
            0, int(os.getenv("OPENAI_MAX_RETRIES_VISION", str(self.default_max_retries)))
        )
        self._compaction_count = 0
        self._emergency_truncation_count = 0
        self._last_reasoning = ""  # Captured by chat_json, returned by chat_json_with_reasoning
        # Use a permissive client timeout; per-request adaptive timeout is applied below.
        self.client = httpx.Client(timeout=httpx.Timeout(self.max_timeout))

        logger.info(
            "OpenAIProvider initialized: model=%s, base_url=%s, timeout_base=%.1fs, timeout_max=%.1fs, max_tokens(json/json_cap/text/vision)=%d/%d/%d/%d",
            self.model, self.base_url, self.base_timeout, self.max_timeout,
            self.max_tokens_json, self.max_tokens_json_cap, self.max_tokens_text, self.max_tokens_vision,
        )

    @property
    def _json_mode_enabled(self) -> bool:
        """Whether to use response_format: json_object for structured output.

        "auto" (default when set) enables JSON mode for non-reasoning models
        (e.g. GLM-4.7) but disables it for reasoning models (R1, MiMo, QwQ)
        where it suppresses <think> tags and causes empty {} output.
        """
        override = os.getenv("ENABLE_JSON_RESPONSE_FORMAT", "false").lower()
        if override == "true":
            return True
        if override == "false":
            return False
        # "auto" — enable unless model is a reasoning model
        reasoning_patterns = ("deepseek-r1", "r1-", "mimo", "qwq", "o1-", "o3-")
        model_lower = self.model.lower()
        return not any(p in model_lower for p in reasoning_patterns)

    def _estimate_payload_chars(self, payload: Dict[str, Any]) -> int:
        """Estimate payload size to scale timeout for long-context prompts."""
        chars = 0
        for msg in payload.get("messages", []):
            content = msg.get("content", "")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict):
                        if part.get("type") == "text":
                            chars += len(str(part.get("text", "")))
                        else:
                            chars += len(json.dumps(part))
                    else:
                        chars += len(str(part))
            else:
                chars += len(str(content))
        return chars

    def _request_timeout(self, payload: Dict[str, Any]) -> tuple[httpx.Timeout, float, int]:
        """Return adaptive timeout based on prompt size."""
        payload_chars = self._estimate_payload_chars(payload)
        adaptive_total = self.base_timeout + ((payload_chars / 1000.0) * self.timeout_per_1k_chars)
        total = min(self.max_timeout, max(self.base_timeout, adaptive_total))
        timeout = httpx.Timeout(
            connect=min(30.0, total),
            read=total,
            write=min(120.0, total),
            pool=min(30.0, total),
        )
        return timeout, total, payload_chars

    def context_overflow_metrics(self) -> Dict[str, int]:
        """Expose compaction and emergency truncation counters for observability."""
        return {
            "compaction_count": int(self._compaction_count),
            "emergency_truncation_count": int(self._emergency_truncation_count),
        }

    def _compact_overflow_messages(
        self,
        messages: List[Dict[str, Any]],
        *,
        keep_recent: int = 10,
        max_summary_chars: int = 2400,
    ) -> List[Dict[str, Any]]:
        """
        Compact message history on overflow while preserving more context than a last-N fallback.

        Strategy:
        - Keep system prompt
        - Keep the most recent `keep_recent` messages
        - Compress middle history into a synthetic system summary message
        """
        if not messages or len(messages) <= keep_recent + 1:
            return messages

        system = messages[0]
        middle = messages[1:-keep_recent]
        recent = messages[-keep_recent:]

        chunks: List[str] = []
        remaining = max_summary_chars
        for msg in middle[-24:]:
            role = str(msg.get("role", "user"))
            content = msg.get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    str(part.get("text", part)) if isinstance(part, dict) else str(part)
                    for part in content
                )
            content = str(content).strip().replace("\n", " ")
            if len(content) > 220:
                content = content[:220] + "..."
            line = f"{role}: {content}"
            if len(line) + 1 > remaining:
                break
            chunks.append(line)
            remaining -= len(line) + 1

        if not chunks:
            self._emergency_truncation_count += 1
            return [system] + recent

        self._compaction_count += 1
        summary_msg = {
            "role": "system",
            "content": (
                "Compacted prior context for token budget. Key earlier exchanges:\n"
                + "\n".join(chunks)
            ),
        }
        return [system, summary_msg] + recent
    
    def chat_json(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        json_schema: Dict[str, Any],
        temperature: float = 0.3,
        max_retries: Optional[int] = None
    ) -> Dict[str, Any]:
        """Generate structured JSON response from OpenAI."""
        if max_retries is None:
            max_retries = self.default_max_retries

        url = f"{self.base_url}/chat/completions"
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt}
            ] + messages,
            "temperature": temperature,
            "max_tokens": self.max_tokens_json,
        }
        # Enable response_format: json_object for non-reasoning models (GLM, Qwen-chat, etc.)
        # Disabled for reasoning models (R1, MiMo, QwQ) where it suppresses <think> tags.
        if self._json_mode_enabled:
            payload["response_format"] = {"type": "json_object"}

        last_error = None
        for attempt in range(max_retries + 1):
            truncated_by_length = False
            try:
                request_timeout, timeout_sec, payload_chars = self._request_timeout(payload)
                logger.info(
                    "Calling OpenAI API (attempt %d/%d, timeout=%.1fs, payload_chars=%d)...",
                    attempt + 1, max_retries + 1, timeout_sec, payload_chars,
                )
                response = self.client.post(url, json=payload, headers=headers, timeout=request_timeout)
                response.raise_for_status()
                
                data = response.json()
                choice = data["choices"][0]
                content = choice["message"].get("content")
                # MiMo/reasoning models may put response in reasoning_content with content=None
                raw_reasoning = choice["message"].get("reasoning_content") or ""
                if content is None:
                    if raw_reasoning:
                        logger.info("MiMo reasoning model: extracting from reasoning_content (%d chars)", len(raw_reasoning))
                        content = raw_reasoning
                    else:
                        content = ""
                finish_reason = choice.get("finish_reason", "unknown")
                usage = data.get("usage", {})
                truncated_by_length = finish_reason == "length"

                if truncated_by_length:
                    logger.warning(
                        "LLM output truncated (finish_reason=length, "
                        "completion_tokens=%s, prompt_tokens=%s) — may cause JSON parse failure",
                        usage.get("completion_tokens", "?"),
                        usage.get("prompt_tokens", "?"),
                    )

                # Capture reasoning from <think> tags before stripping
                import re
                think_match = re.search(r'<think>(.*?)</think>', content, re.DOTALL)
                captured_thinking = think_match.group(1).strip() if think_match else ""
                # Combine reasoning_content + <think> tags
                combined_reasoning = ""
                if raw_reasoning and captured_thinking:
                    combined_reasoning = raw_reasoning + "\n" + captured_thinking
                elif raw_reasoning:
                    combined_reasoning = raw_reasoning
                elif captured_thinking:
                    combined_reasoning = captured_thinking
                self._last_reasoning = combined_reasoning

                # Strip thinking tags before JSON parsing
                content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()

                # Parse JSON — try content directly, then extract via bracket-counting
                parsed = None
                try:
                    parsed = json.loads(content)
                except json.JSONDecodeError:
                    pass

                if parsed is None:
                    # Try stripping markdown fences
                    fence_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?\s*```', content, re.DOTALL)
                    if fence_match:
                        try:
                            parsed = json.loads(fence_match.group(1).strip())
                        except json.JSONDecodeError:
                            pass

                if parsed is None:
                    # Bracket-counting extraction handles arbitrary nesting depth
                    extracted = _extract_json_object(content)
                    if extracted:
                        try:
                            parsed = json.loads(extracted)
                        except json.JSONDecodeError:
                            pass

                if parsed is None:
                    raise json.JSONDecodeError(
                        "No valid JSON found in LLM response",
                        content[:200], 0,
                    )

                # Validate schema
                validation_result = self._validate_schema(parsed, json_schema)
                if validation_result["valid"]:
                    logger.info(f"✅ OpenAI response validated (attempt {attempt + 1})")
                    return parsed

                # Try fuzzy key mapping before giving up
                fixed = self._fuzzy_fix_keys(parsed, json_schema)
                if fixed:
                    validation_result = self._validate_schema(fixed, json_schema)
                    if validation_result["valid"]:
                        logger.info(f"✅ OpenAI response validated after key fix (attempt {attempt + 1})")
                        return fixed

                # Try fixing invalid action names (common LLM hallucination)
                action_fixed = self._fix_action_name(parsed, json_schema)
                if action_fixed:
                    validation_result = self._validate_schema(action_fixed, json_schema)
                    if validation_result["valid"]:
                        logger.info(f"✅ OpenAI response validated after action name fix (attempt {attempt + 1})")
                        return action_fixed

                # Try to infer action from response keys (common 7B model failure)
                inferred = self._infer_action(parsed, json_schema)
                if inferred:
                    logger.info(f"✅ OpenAI response validated after action inference (attempt {attempt + 1})")
                    return inferred

                logger.warning(
                    "Schema validation failed: missing=%s, errors=%s, got_keys=%s, response=%.300s",
                    validation_result.get("missing_fields", []),
                    validation_result.get("errors", []),
                    list(parsed.keys()),
                    json.dumps(parsed),
                )
                if truncated_by_length and payload.get("max_tokens", self.max_tokens_json) < self.max_tokens_json_cap:
                    current_max = int(payload.get("max_tokens", self.max_tokens_json))
                    bumped_max = min(self.max_tokens_json_cap, max(current_max + 512, int(current_max * 1.5)))
                    if bumped_max > current_max:
                        logger.warning(
                            "Schema failure after truncation — increasing max_tokens %d -> %d and retrying",
                            current_max, bumped_max,
                        )
                        payload["max_tokens"] = bumped_max
                        continue
                last_error = ValueError(f"Schema validation failed: {validation_result}")

            except json.JSONDecodeError as e:
                logger.error(f"JSON parse error: {e}")
                if truncated_by_length and payload.get("max_tokens", self.max_tokens_json) < self.max_tokens_json_cap:
                    current_max = int(payload.get("max_tokens", self.max_tokens_json))
                    bumped_max = min(self.max_tokens_json_cap, max(current_max + 512, int(current_max * 1.5)))
                    if bumped_max > current_max:
                        logger.warning(
                            "JSON parse failed after truncation — increasing max_tokens %d -> %d and retrying",
                            current_max, bumped_max,
                        )
                        payload["max_tokens"] = bumped_max
                        continue
                last_error = e
            except httpx.HTTPStatusError as e:
                # Log error response body for debugging (vLLM returns details in body)
                body = ""
                try:
                    body = e.response.text[:500]
                except Exception:
                    pass
                logger.error("OpenAI API error (status=%d): %s | body: %s", e.response.status_code, e, body)

                # Auto-reduce max_tokens on context overflow (400 error)
                if e.response.status_code == 400 and "input tokens" in body:
                    import re as _re_err
                    if "max_tokens" in body:
                        # Case 1: max_tokens + input > context — reduce max_tokens
                        m = _re_err.search(r'context length is (\d+).*?(\d+) input tokens', body)
                        if m:
                            ctx_len = int(m.group(1))
                            input_toks = int(m.group(2))
                            new_max = max(512, ctx_len - input_toks - 128)
                            logger.warning("Auto-reducing max_tokens: %d → %d (ctx=%d, input=%d)",
                                           payload.get("max_tokens", self.max_tokens_json), new_max, ctx_len, input_toks)
                            payload["max_tokens"] = new_max
                            continue
                    else:
                        # Case 2: input tokens alone exceed context — truncate messages
                        m = _re_err.search(r'context length is (\d+).*?(\d+) input tokens', body)
                        if m and len(payload.get("messages", [])) > 3:
                            ctx_len = int(m.group(1))
                            input_toks = int(m.group(2))
                            msgs = payload["messages"]
                            compacted = self._compact_overflow_messages(msgs, keep_recent=10)
                            logger.warning(
                                "Input overflow (%d > %d) — compacting messages %d → %d "
                                "(compactions=%d emergency=%d)",
                                input_toks, ctx_len, len(msgs), len(compacted),
                                self._compaction_count, self._emergency_truncation_count,
                            )
                            payload["messages"] = compacted
                            continue

                last_error = e
            except Exception as e:
                logger.error(f"OpenAI API error: {e}")
                last_error = e

            if attempt < max_retries:
                import time
                time.sleep(1.0 * (attempt + 1))
        
        raise ValueError(f"Failed to get valid JSON after {max_retries + 1} attempts: {last_error}")

    def chat_json_with_reasoning(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        json_schema: Dict[str, Any],
        temperature: float = 0.3,
    ) -> tuple:
        """Generate structured JSON response with reasoning trace preserved.

        Returns (parsed_json, reasoning_text). The reasoning comes from MiMo's
        reasoning_content field and/or <think> tags which chat_json normally strips.
        """
        self._last_reasoning = ""
        parsed = self.chat_json(system_prompt, messages, json_schema, temperature)
        return parsed, self._last_reasoning

    def chat(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        response_format: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> str:
        """Generate text response from OpenAI."""
        url = f"{self.base_url}/chat/completions"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt}
            ] + messages,
            "temperature": temperature,
            "max_tokens": self.max_tokens_text,
        }

        # Add response_format if provided (e.g., {"type": "json_object"})
        if response_format:
            payload["response_format"] = response_format

        request_timeout, timeout_sec, payload_chars = self._request_timeout(payload)
        # Allow caller to override timeout (e.g. reflection uses 30s)
        if timeout is not None:
            timeout_sec = timeout
            request_timeout = httpx.Timeout(
                connect=min(15.0, timeout), read=timeout,
                write=min(30.0, timeout), pool=min(15.0, timeout),
            )
        logger.info(
            "Calling OpenAI text API (timeout=%.1fs, payload_chars=%d)",
            timeout_sec, payload_chars,
        )
        response = self.client.post(url, json=payload, headers=headers, timeout=request_timeout)
        response.raise_for_status()

        data = response.json()
        content = data["choices"][0]["message"].get("content")
        # MiMo/reasoning models: fallback to reasoning_content if content is None
        if content is None:
            content = data["choices"][0]["message"].get("reasoning_content") or ""
            if content:
                import re
                content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()
        return content

    def _validate_schema(self, data: Dict[str, Any], schema: Dict[str, Any]) -> Dict[str, Any]:
        """Validate data against schema, including enum constraints."""
        result = {
            "valid": True,
            "missing_fields": [],
            "errors": []
        }

        if "properties" not in schema:
            return result

        required = schema.get("required", [])
        for field in required:
            if field not in data:
                result["valid"] = False
                result["missing_fields"].append(field)

        # Check enum constraints on present fields
        props = schema.get("properties", {})
        for field, field_schema in props.items():
            if field in data and "enum" in field_schema:
                val = data[field]
                # v52d: Normalize dotted CLI tool IDs and common aliases before enum check.
                # M2.5 generates "api.endpoint_probe", "web.crawl" etc. as action_type.
                if field == "action_type" and isinstance(val, str) and val not in field_schema["enum"]:
                    _AT_ALIASES = {
                        "navigate": "browser", "browse": "browser", "crawl": "browser",
                        "web": "browser", "tool": "cli_tool", "think": "analyze",
                        "reason": "analyze", "review": "analyze", "search": "research",
                        "lookup": "research", "investigate": "research",
                        "exploit": "script", "code": "script", "python": "script",
                        "curl": "http_request", "fetch": "http_request", "request": "http_request",
                        "exec": "shell", "command": "shell", "run": "shell",
                        "save": "write_file", "write": "write_file",
                        "load": "read_file", "open": "read_file",
                        "broadcast": "share", "publish": "share",
                    }
                    low = val.lower()
                    if low in _AT_ALIASES:
                        data[field] = _AT_ALIASES[low]
                        val = data[field]
                    elif "." in low:
                        # Dotted tool ID (e.g. "api.endpoint_probe") → cli_tool
                        data[field] = "cli_tool"
                        val = "cli_tool"
                if val not in field_schema["enum"]:
                    result["valid"] = False
                    result["errors"].append(
                        f"'{field}' value '{data[field]}' not in allowed: {field_schema['enum']}"
                    )

        return result

    def chat_vision(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        json_schema: Dict[str, Any],
        temperature: float = 0.3,
        max_retries: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Generate structured JSON response from multi-modal (text + image) input.

        Uses the OpenAI multi-modal message format, compatible with vLLM vision models.
        Messages may contain image_url content blocks alongside text.
        """
        url = f"{self.base_url}/chat/completions"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system_prompt}] + messages,
            "temperature": temperature,
            "max_tokens": self.max_tokens_vision,
        }

        if max_retries is None:
            max_retries = self.default_max_retries_vision

        last_error = None
        for attempt in range(max_retries + 1):
            try:
                request_timeout, timeout_sec, payload_chars = self._request_timeout(payload)
                logger.info(
                    "Calling OpenAI vision API (attempt %d/%d, timeout=%.1fs, payload_chars=%d)...",
                    attempt + 1, max_retries + 1, timeout_sec, payload_chars,
                )
                response = self.client.post(url, json=payload, headers=headers, timeout=request_timeout)
                response.raise_for_status()

                data = response.json()
                content = data["choices"][0]["message"].get("content")
                # MiMo/reasoning models: fallback to reasoning_content if content is None
                if content is None:
                    content = data["choices"][0]["message"].get("reasoning_content") or ""

                # Strip DeepSeek R1 / MiMo thinking tags before parsing
                import re as _re
                content = _re.sub(r'<think>.*?</think>', '', content, flags=_re.DOTALL).strip()

                parsed = None
                try:
                    parsed = json.loads(content)
                except json.JSONDecodeError:
                    pass

                if parsed is None:
                    fence_match = _re.search(r'```(?:json)?\s*\n?(.*?)\n?\s*```', content, _re.DOTALL)
                    if fence_match:
                        try:
                            parsed = json.loads(fence_match.group(1).strip())
                        except json.JSONDecodeError:
                            pass

                if parsed is None:
                    extracted = _extract_json_object(content)
                    if extracted:
                        try:
                            parsed = json.loads(extracted)
                        except json.JSONDecodeError:
                            pass

                if parsed is None:
                    raise json.JSONDecodeError(
                        "No valid JSON found in vision response",
                        content[:200], 0,
                    )

                validation_result = self._validate_schema(parsed, json_schema)
                if validation_result["valid"]:
                    return parsed

                fixed = self._fuzzy_fix_keys(parsed, json_schema)
                if fixed:
                    validation_result = self._validate_schema(fixed, json_schema)
                    if validation_result["valid"]:
                        return fixed

                inferred = self._infer_action(parsed, json_schema)
                if inferred:
                    return inferred

                logger.warning(
                    "Vision schema validation failed: missing=%s, got_keys=%s, response=%.300s",
                    validation_result.get("missing_fields", []),
                    list(parsed.keys()),
                    json.dumps(parsed),
                )
                last_error = ValueError(f"Schema validation failed: {validation_result.get('missing_fields', [])}")

            except json.JSONDecodeError as e:
                logger.error("Vision JSON parse error: %s", e)
                last_error = e
            except httpx.HTTPStatusError as e:
                body = ""
                try:
                    body = e.response.text[:500]
                except Exception:
                    pass
                logger.error("Vision API error (status=%d): %s | body: %s", e.response.status_code, e, body)

                if e.response.status_code == 400 and "input tokens" in body:
                    import re as _re_err
                    if "max_tokens" in body:
                        m = _re_err.search(r'context length is (\d+).*?(\d+) input tokens', body)
                        if m:
                            ctx_len, input_toks = int(m.group(1)), int(m.group(2))
                            new_max = max(512, ctx_len - input_toks - 128)
                            logger.warning("Auto-reducing vision max_tokens: %d → %d", payload.get("max_tokens", self.max_tokens_vision), new_max)
                            payload["max_tokens"] = new_max
                            continue
                    else:
                        m = _re_err.search(r'context length is (\d+).*?(\d+) input tokens', body)
                        if m and len(payload.get("messages", [])) > 3:
                            ctx_len = int(m.group(1))
                            input_toks = int(m.group(2))
                            msgs = payload["messages"]
                            compacted = self._compact_overflow_messages(msgs, keep_recent=10)
                            logger.warning(
                                "Vision input overflow (%d > %d) — compacting messages %d → %d "
                                "(compactions=%d emergency=%d)",
                                input_toks, ctx_len, len(msgs), len(compacted),
                                self._compaction_count, self._emergency_truncation_count,
                            )
                            payload["messages"] = compacted
                            continue

                last_error = e
            except Exception as e:
                logger.error("Vision API error: %s", e)
                last_error = e

            if attempt < max_retries:
                import time
                time.sleep(1.0 * (attempt + 1))

        raise ValueError(f"Failed to get valid vision JSON after {max_retries + 1} attempts: {last_error}")

    @staticmethod
    def _fuzzy_fix_keys(data: Dict[str, Any], schema: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Attempt to map non-standard keys to required schema keys.

        Models sometimes return e.g. {"type": "browser", "url": "...", "reason": "..."}
        instead of {"action_type": "browser", "target": "...", "reasoning": "..."}.
        """
        required = schema.get("required", [])
        if not required:
            return data

        # Common aliases the model uses instead of the expected keys
        ALIASES = {
            "action_type": ["type", "action", "tool_type", "tool", "command", "mode"],
            "target": ["url", "host", "endpoint", "command_id", "cmd", "address", "domain", "tool"],
            "reasoning": ["reason", "rationale", "explanation", "thought", "thinking", "justification", "description", "why"],
            "params": ["parameters", "args", "arguments", "options", "config", "input"],
        }

        fixed = dict(data)
        # Two-pass: resolve action_type first (highest priority), then remaining
        for req_key in ["action_type"] + [k for k in required if k != "action_type"]:
            if req_key in fixed:
                continue
            # Try aliases
            for alias in ALIASES.get(req_key, []):
                if alias in fixed:
                    fixed[req_key] = fixed.pop(alias)
                    break

        # v60: If most required keys are inside a "params" wrapper, flatten them up
        if isinstance(fixed.get("params"), dict):
            params_dict = fixed["params"]
            missing_at_root = [k for k in required if k not in fixed]
            found_in_params = [k for k in missing_at_root if k in params_dict]
            if len(found_in_params) >= 2:  # At least 2 required keys inside params → flatten
                for k in found_in_params:
                    fixed[k] = params_dict[k]

        # Hoist target from params if still missing
        if "target" not in fixed and isinstance(fixed.get("params"), dict):
            nested_target = (
                fixed["params"].get("target")
                or fixed["params"].get("url")
                or fixed["params"].get("command")
                or fixed["params"].get("endpoint")
            )
            if nested_target:
                fixed["target"] = nested_target

        # Fill reasoning-contract defaults for fields the model commonly omits
        _REASONING_DEFAULTS = {
            "reasoning": "Executing action based on available context",
            "hypothesis_id": "H-auto",
            "expected_signal": "observable change in target behavior",
            "success_criteria": "collect reproducible evidence",
            "abort_condition": "stop after 3 equivalent failures",
        }
        for field, default in _REASONING_DEFAULTS.items():
            if field in required and field not in fixed:
                fixed[field] = default

        # Check if all required keys are now present
        if all(k in fixed for k in required):
            return fixed

        # Last resort: if there's a nested object that has the keys, flatten it
        for v in list(data.values()):
            if isinstance(v, dict) and all(k in v for k in required):
                return v

        return None

    @staticmethod
    def _fix_action_name(data: Dict[str, Any], schema: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Fix hallucinated action names to valid enum values.

        Models sometimes generate 'navigate_to_url' instead of 'click',
        'click_browser_element' instead of 'click', etc.
        """
        if "action" not in data:
            return None

        props = schema.get("properties", {})
        action_schema = props.get("action", {})
        action_enum = action_schema.get("enum", [])
        if not action_enum or data["action"] in action_enum:
            return None  # Already valid or no enum to check against

        # Common hallucinated action name → correct action mapping
        ACTION_ALIASES = {
            "navigate_to_url": "click",
            "navigate_url": "click",
            "navigate": "click",
            "go_to_url": "click",
            "open_url": "click",
            "visit_url": "click",
            "click_browser_element": "click",
            "click_element": "click",
            "click_link": "click",
            "click_button": "click",
            "view_page_source": "execute_command",
            "run_command": "execute_command",
            "run_tool": "execute_command",
            "shell_command": "execute_command",
            "exec": "execute_command",
            "run": "execute_command",
            "bash": "execute_command",
            "command": "execute_command",
            "type_text": "type",
            "input_text": "type",
            "enter_text": "type",
            "keyboard_shortcut": "hotkey",
            "key_combo": "hotkey",
            "press_key": "hotkey",
            "scroll_down": "scroll",
            "scroll_up": "scroll",
            "take_screenshot": "screenshot_only",
            "observe": "screenshot_only",
            "finish": "done",
            "complete": "done",
            "stop": "done",
        }

        wrong_action = data["action"].lower().strip()
        correct_action = ACTION_ALIASES.get(wrong_action)
        if correct_action and correct_action in action_enum:
            fixed = dict(data)
            fixed["action"] = correct_action
            return fixed

        return None

    @staticmethod
    def _infer_action(data: Dict[str, Any], schema: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Infer missing 'action' field from response keys/values.

        7B models frequently return valid JSON but forget the 'action' key.
        E.g. {"url": "http://...", "description": "go to login"} → action=navigate
        """
        required = schema.get("required", [])
        if "action" not in required or "action" in data:
            return None

        # Check allowed actions from schema
        action_enum = []
        props = schema.get("properties", {})
        if "action" in props:
            action_enum = props["action"].get("enum", [])

        # Inference rules: match on keys present
        inferred_action = None

        # If a key in the response IS an action name, use it
        for key in data:
            if key in action_enum:
                inferred_action = key
                break

        # If 'tool_name' or 'command' present → request_tool (CLI agent in browser context)
        if not inferred_action and ("tool_name" in data or "command" in data) and "request_tool" in action_enum:
            fixed = dict(data)
            fixed["action"] = "request_tool"
            tool_name = fixed.pop("tool_name", None) or fixed.pop("command", "")
            target = fixed.pop("target", None) or fixed.pop("url", "")
            params = fixed.pop("parameters", None) or fixed.pop("args", {})
            fixed["tool_request"] = {
                "tool_name": tool_name,
                "target": target,
                "parameters": params if isinstance(params, dict) else {},
            }
            return fixed
        # If 'summary' key present → done
        if not inferred_action and "summary" in data and "done" in action_enum:
            inferred_action = "done"
        # If 'url' key present (without selector) → navigate
        elif not inferred_action and "url" in data and "selector" not in data and "navigate" in action_enum:
            inferred_action = "navigate"
        # If 'selector' + 'text' present → type
        elif not inferred_action and "selector" in data and "text" in data and "type" in action_enum:
            inferred_action = "type"
        # If 'selector' present (without text) → click
        elif not inferred_action and "selector" in data and "click" in action_enum:
            inferred_action = "click"
        # If 'direction' present → scroll
        elif not inferred_action and "direction" in data and "scroll" in action_enum:
            inferred_action = "scroll"

        if inferred_action:
            fixed = dict(data)
            fixed["action"] = inferred_action
            return fixed

        return None
