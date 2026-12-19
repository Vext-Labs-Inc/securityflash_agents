"""
Google Gemini LLM Provider

Uses Google Gemini API for agent reasoning.
"""
import os
import json
import httpx
import logging
import random
import time
import re
from typing import List, Dict, Any, Optional
from apps.llm.base import LLMProvider

logger = logging.getLogger(__name__)


class GeminiProvider(LLMProvider):
    """Google Gemini provider."""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 120.0
    ):
        """
        Initialize Gemini provider.
        
        Args:
            api_key: Google API key (default: from GEMINI_API_KEY env)
            model: Model name (default: gemini-1.5-pro)
            timeout: Request timeout in seconds
        """
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY environment variable is required")

        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3-pro-preview")
        fallback_models_raw = os.getenv("GEMINI_FALLBACK_MODELS", "gemini-2.5-flash")
        fallback_models = [m.strip() for m in fallback_models_raw.split(",") if m.strip()]
        self.models = [self.model]
        for candidate in fallback_models:
            if candidate not in self.models:
                self.models.append(candidate)

        self.max_retries = max(0, int(os.getenv("GEMINI_MAX_RETRIES", "6") or "6"))
        self.max_retries_json = max(
            0,
            int(os.getenv("GEMINI_MAX_RETRIES_JSON", str(self.max_retries)) or str(self.max_retries)),
        )
        self.global_cooldown_seconds = float(os.getenv("GEMINI_GLOBAL_COOLDOWN_SECONDS", "20") or "20")
        self.max_cooldown_seconds = float(os.getenv("GEMINI_MAX_COOLDOWN_SECONDS", "120") or "120")
        self.rpm_limit = max(0, int(os.getenv("GEMINI_RPM_LIMIT", "0") or "0"))
        self.rps_limit = max(0, int(os.getenv("GEMINI_RPS_LIMIT", "0") or "0"))
        self.cooldown_key = os.getenv("GEMINI_GLOBAL_COOLDOWN_KEY", "llm:gemini:cooldown_until")
        self._local_cooldown_until = 0.0
        self._consecutive_429 = 0

        self._redis = None
        if os.getenv("GEMINI_USE_REDIS_THROTTLE", "true").lower() in ("true", "1", "yes"):
            redis_url = os.getenv("REDIS_URL") or os.getenv("REDIS_RATE_LIMIT_URL")
            if redis_url:
                try:
                    import redis  # type: ignore

                    self._redis = redis.from_url(
                        redis_url,
                        decode_responses=True,
                        socket_connect_timeout=1.0,
                        socket_timeout=1.0,
                    )
                    self._redis.ping()
                except Exception as e:
                    logger.warning("GeminiProvider Redis throttle disabled: %s", e)
                    self._redis = None

        self.base_url = (os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")).rstrip("/")
        self.timeout = float(os.getenv("GEMINI_TIMEOUT", str(timeout)))
        self.client = httpx.Client(timeout=self.timeout)

        logger.info(
            "GeminiProvider initialized: primary=%s fallbacks=%s retries=%d/%d redis_throttle=%s rps=%d rpm=%d cooldown=%.1fs",
            self.model,
            ",".join(self.models[1:]) if len(self.models) > 1 else "none",
            self.max_retries,
            self.max_retries_json,
            bool(self._redis),
            self.rps_limit,
            self.rpm_limit,
            self.global_cooldown_seconds,
        )
    
    def _build_contents(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        contents: List[Dict[str, Any]] = []
        for msg in messages:
            role = str(msg.get("role", "user")).lower()
            gemini_role = "model" if role == "assistant" else "user"
            content = msg.get("content", "")
            if isinstance(content, list):
                text = " ".join(
                    str(part.get("text", "")) if isinstance(part, dict) else str(part)
                    for part in content
                ).strip()
            else:
                text = str(content).strip()
            if not text:
                continue
            contents.append({"role": gemini_role, "parts": [{"text": text}]})
        if not contents:
            contents.append({"role": "user", "parts": [{"text": "Continue."}]})
        return contents

    @staticmethod
    def _extract_text(data: Dict[str, Any]) -> str:
        candidates = data.get("candidates") or []
        if not candidates:
            raise ValueError("Gemini response missing candidates")
        content = candidates[0].get("content") or {}
        parts = content.get("parts") or []
        text_parts = [str(p.get("text", "")) for p in parts if isinstance(p, dict) and p.get("text")]
        if not text_parts:
            raise ValueError("Gemini response missing text content")
        return "\n".join(text_parts)

    @staticmethod
    def _redact_secrets(raw: str) -> str:
        if not raw:
            return raw
        redacted = re.sub(r'AIza[0-9A-Za-z_\-]{20,}', "[REDACTED]", raw)
        redacted = re.sub(r'([?&]key=)[^&\s]+', r'\1[REDACTED]', redacted, flags=re.IGNORECASE)
        redacted = re.sub(r'("x-goog-api-key"\s*:\s*")[^"]+(")', r"\1[REDACTED]\2", redacted, flags=re.IGNORECASE)
        return redacted

    @staticmethod
    def _extract_retry_after_seconds(response: httpx.Response) -> float:
        for header in ("retry-after", "x-ratelimit-reset", "x-rate-limit-reset", "x-goog-ratelimit-reset"):
            raw = response.headers.get(header)
            if not raw:
                continue
            try:
                return max(0.0, float(raw))
            except ValueError:
                continue
        try:
            data = response.json()
            message = str((data.get("error") or {}).get("message") or "")
        except Exception:
            message = response.text if getattr(response, "text", None) else ""
        m = re.search(r"(?:try|retry)\s+again\s+in\s+([0-9]+(?:\.[0-9]+)?)\s*s", message, flags=re.IGNORECASE)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                return 0.0
        return 0.0

    @classmethod
    def _retry_delay_seconds(cls, exc: Exception, attempt: int, floor: float = 0.0) -> float:
        """Compute retry delay with 429 awareness (attempt is 0-indexed)."""
        delay = float(min(30, 2 ** attempt))
        if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
            delay = max(delay, cls._extract_retry_after_seconds(exc.response))
        return max(delay, max(0.0, floor))

    @classmethod
    def _error_summary(cls, exc: Exception) -> str:
        if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
            status = exc.response.status_code
            retry_after = cls._extract_retry_after_seconds(exc.response)
            body = ""
            try:
                body = exc.response.text or ""
            except Exception:
                body = ""
            body = cls._redact_secrets(body)[:300]
            return f"status={status} retry_after={retry_after:.1f}s body={body}"
        return cls._redact_secrets(str(exc))

    def _model_for_attempt(self, attempt: int) -> str:
        """Downshift model after repeated failures."""
        idx = min(attempt, len(self.models) - 1)
        return self.models[idx]

    def _shared_cooldown_until(self) -> float:
        if not self._redis:
            return 0.0
        try:
            raw = self._redis.get(self.cooldown_key)
            return float(raw) if raw else 0.0
        except Exception:
            return 0.0

    def _set_cooldown(self, seconds: float) -> None:
        if seconds <= 0:
            return
        until = time.time() + seconds
        self._local_cooldown_until = max(self._local_cooldown_until, until)
        if not self._redis:
            return
        try:
            current = self._redis.get(self.cooldown_key)
            if current:
                try:
                    if float(current) >= until:
                        return
                except ValueError:
                    pass
            self._redis.setex(self.cooldown_key, int(max(1, seconds)) + 1, f"{until:.3f}")
        except Exception:
            pass

    def _consume_rate_slot(self) -> None:
        """Best-effort distributed request shaping to reduce Gemini 429 storms."""
        if not self._redis:
            return
        # Global requests/second
        if self.rps_limit > 0:
            while True:
                now = int(time.time())
                sec_key = f"{self.cooldown_key}:rps:{now}"
                try:
                    count = int(self._redis.incr(sec_key))
                    if count == 1:
                        self._redis.expire(sec_key, 2)
                except Exception:
                    break
                if count <= self.rps_limit:
                    break
                time.sleep(0.15 + random.uniform(0.01, 0.10))

        # Global requests/minute
        if self.rpm_limit > 0:
            while True:
                now = int(time.time())
                minute = now // 60
                min_key = f"{self.cooldown_key}:rpm:{minute}"
                try:
                    count = int(self._redis.incr(min_key))
                    if count == 1:
                        self._redis.expire(min_key, 120)
                except Exception:
                    break
                if count <= self.rpm_limit:
                    break
                wait_s = (60 - (now % 60)) + random.uniform(0.05, 0.25)
                logger.warning(
                    "Gemini RPM throttle active (%d/%d); waiting %.1fs",
                    count, self.rpm_limit, wait_s,
                )
                time.sleep(wait_s)

    def _respect_quota_window(self) -> None:
        shared_until = self._shared_cooldown_until()
        until = max(self._local_cooldown_until, shared_until)
        now = time.time()
        if until > now:
            wait_s = (until - now) + random.uniform(0.03, 0.15)
            logger.info("Gemini global cooldown active; waiting %.1fs", wait_s)
            time.sleep(wait_s)
        self._consume_rate_slot()

    def chat_json(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        json_schema: Dict[str, Any],
        temperature: float = 0.3,
        max_retries: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Generate structured JSON response from Gemini."""
        retries = self.max_retries_json if max_retries is None else max(0, int(max_retries))
        
        # Add JSON schema instruction
        schema_str = json.dumps(json_schema, indent=2)
        enhanced_system = f"""{system_prompt}

CRITICAL: You MUST respond with ONLY valid JSON matching this schema:
{schema_str}

Respond with ONLY the JSON object, no markdown, no code blocks.
"""

        payload = {
            "systemInstruction": {"parts": [{"text": enhanced_system}]},
            "contents": self._build_contents(messages),
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            }
        }

        headers = {"x-goog-api-key": self.api_key}

        last_error = None
        for attempt in range(retries + 1):
            model_name = self._model_for_attempt(attempt)
            url = f"{self.base_url}/models/{model_name}:generateContent"
            try:
                self._respect_quota_window()
                logger.info(
                    "Calling Gemini API model=%s (attempt %d/%d)...",
                    model_name, attempt + 1, retries + 1,
                )
                response = self.client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                
                data = response.json()
                content = self._extract_text(data)
                self._consecutive_429 = 0
                
                # Parse JSON
                parsed = json.loads(content)
                
                # Validate schema
                validation_result = self._validate_schema(parsed, json_schema)
                if validation_result["valid"]:
                    logger.info(f"✅ Gemini response validated (attempt {attempt + 1})")
                    return parsed
                else:
                    last_error = ValueError(f"Schema validation failed: {validation_result.get('missing_fields', [])}")
                    
            except json.JSONDecodeError as e:
                logger.error(f"JSON parse error: {e}")
                last_error = e
            except httpx.HTTPStatusError as e:
                # Retry on 429/5xx, fail fast on other client-side errors.
                if e.response is not None and e.response.status_code not in (429, 500, 502, 503, 504):
                    raise
                if e.response is not None and e.response.status_code == 429:
                    self._consecutive_429 += 1
                logger.error("Gemini API error: %s", self._error_summary(e))
                last_error = e
            except Exception as e:
                logger.error("Gemini API error: %s", self._error_summary(e))
                last_error = e
            
            if attempt < retries:
                delay = self._retry_delay_seconds(last_error, attempt)
                if isinstance(last_error, httpx.HTTPStatusError) and last_error.response is not None:
                    if last_error.response.status_code == 429:
                        multiplier = min(8.0, float(2 ** max(0, self._consecutive_429 - 1)))
                        floor = self.global_cooldown_seconds * multiplier
                        delay = self._retry_delay_seconds(last_error, attempt, floor=floor)
                delay = min(self.max_cooldown_seconds, delay)
                self._set_cooldown(delay)
                logger.info(
                    "Gemini retrying in %.1fs (attempt %d/%d, next_model=%s)",
                    delay, attempt + 1, retries + 1, self._model_for_attempt(attempt + 1),
                )
        
        raise ValueError(f"Failed to get valid JSON after {retries + 1} attempts: {last_error}")
    
    def chat(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        response_format: Optional[Dict[str, Any]] = None
    ) -> str:
        """Generate text response from Gemini."""
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": self._build_contents(messages),
            "generationConfig": {
                "temperature": temperature
            }
        }

        headers = {"x-goog-api-key": self.api_key}

        max_retries = self.max_retries
        last_error: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            model_name = self._model_for_attempt(attempt)
            url = f"{self.base_url}/models/{model_name}:generateContent"
            try:
                self._respect_quota_window()
                response = self.client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                data = response.json()
                self._consecutive_429 = 0
                return self._extract_text(data)
            except httpx.HTTPStatusError as e:
                if e.response is not None and e.response.status_code not in (429, 500, 502, 503, 504):
                    raise
                if e.response is not None and e.response.status_code == 429:
                    self._consecutive_429 += 1
                logger.error("Gemini API error: %s", self._error_summary(e))
                last_error = e
            except Exception as e:
                logger.error("Gemini API error: %s", self._error_summary(e))
                last_error = e
            if attempt < max_retries:
                delay = self._retry_delay_seconds(last_error, attempt)
                if isinstance(last_error, httpx.HTTPStatusError) and last_error.response is not None:
                    if last_error.response.status_code == 429:
                        multiplier = min(8.0, float(2 ** max(0, self._consecutive_429 - 1)))
                        floor = self.global_cooldown_seconds * multiplier
                        delay = self._retry_delay_seconds(last_error, attempt, floor=floor)
                delay = min(self.max_cooldown_seconds, delay)
                self._set_cooldown(delay)
                logger.info(
                    "Gemini text retrying in %.1fs (attempt %d/%d, next_model=%s)",
                    delay, attempt + 1, max_retries + 1, self._model_for_attempt(attempt + 1),
                )

        raise ValueError(f"Gemini text generation failed after {max_retries + 1} attempts: {last_error}")
    
    def _validate_schema(self, data: Dict[str, Any], schema: Dict[str, Any]) -> Dict[str, Any]:
        """Validate data against schema."""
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
        
        return result
