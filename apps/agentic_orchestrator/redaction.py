"""Lightweight redaction helpers for tool outputs/logs."""
import re
from typing import Any, Dict

_REDACT_PATTERNS = [
    (re.compile(r"(Authorization:\s*)([^\s]+)", re.I), r"\1[REDACTED]"),
    (re.compile(r"(Cookie:\s*)([^\r\n]+)", re.I), r"\1[REDACTED]"),
    (re.compile(r"(Set-Cookie:\s*)([^\r\n]+)", re.I), r"\1[REDACTED]"),
    (re.compile(r"([?&](?:token|auth|api[_-]?key|password|session|cookie|secret)=)[^&\s]+", re.I), r"\1[REDACTED]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b"), "[REDACTED_JWT]"),
]

_SENSITIVE_KEYS = (
    "authorization",
    "cookie",
    "set-cookie",
    "token",
    "secret",
    "password",
    "session",
    "jwt",
    "bearer",
)


def redact_message(message: str) -> str:
    if not message:
        return message
    result = message
    for pattern, replacement in _REDACT_PATTERNS:
        result = pattern.sub(replacement, result)
    return result


def redact_meta(meta: Dict[str, Any]) -> Dict[str, Any]:
    if not meta:
        return meta
    redacted: Dict[str, Any] = {}
    for key, value in meta.items():
        key_lower = key.lower()
        if any(sensitive in key_lower for sensitive in _SENSITIVE_KEYS):
            redacted[key] = "[REDACTED]"
        elif isinstance(value, dict):
            redacted[key] = redact_meta(value)
        elif isinstance(value, list):
            redacted[key] = [redact_message(v) if isinstance(v, str) else v for v in value]
        elif isinstance(value, str):
            redacted[key] = redact_message(value)
        else:
            redacted[key] = value
    return redacted
