"""
Failure Classifier — Deterministic pattern matching for ETR failure categorization.

Classifies agent action failures into actionable categories using HTTP status codes,
response body keywords, stderr patterns, and header analysis. No LLM calls —
sub-millisecond per classification.

Used by the ReflectionEngine to determine what kind of alternative approach to generate.
"""
import logging
import re
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class FailureClass(str, Enum):
    """Categories of failure that agents encounter during pentesting."""

    WAF_BLOCK = "WAF_BLOCK"
    """Web Application Firewall blocked the request (403 + WAF signatures)."""

    RATE_LIMIT = "RATE_LIMIT"
    """Target is rate limiting requests (429, progressive degradation)."""

    SANITIZATION = "SANITIZATION"
    """Input was sanitized — payload reflected but neutralized (HTML-encoded, stripped)."""

    AUTH_BARRIER = "AUTH_BARRIER"
    """Authentication or authorization required (401, 403, 302-to-login)."""

    HARDENING = "HARDENING"
    """Security hardening detected — CSP, HSTS, X-Frame-Options, RASP."""

    INCORRECT_ASSUMPTION = "INCORRECT_ASSUMPTION"
    """Target tech stack differs from assumed profile."""

    TOOL_ERROR = "TOOL_ERROR"
    """Tool crashed, binary not found, or configuration error."""

    TIMEOUT = "TIMEOUT"
    """Action timed out before completing."""

    UNKNOWN = "UNKNOWN"
    """Failure doesn't match any known pattern."""


# ── Pattern databases ──

# WAF vendor signatures in response bodies and headers
_WAF_BODY_PATTERNS = [
    (re.compile(r"cloudflare", re.I), "Cloudflare"),
    (re.compile(r"cf-ray", re.I), "Cloudflare"),
    (re.compile(r"mod_security|modsecurity", re.I), "ModSecurity"),
    (re.compile(r"aws\s*waf|awselb", re.I), "AWS WAF"),
    (re.compile(r"akamai|ghost", re.I), "Akamai"),
    (re.compile(r"imperva|incapsula", re.I), "Imperva"),
    (re.compile(r"sucuri", re.I), "Sucuri"),
    (re.compile(r"f5\s*big-?ip|asm", re.I), "F5 BIG-IP"),
    (re.compile(r"barracuda", re.I), "Barracuda"),
    (re.compile(r"fortiweb|fortigate", re.I), "Fortinet"),
    (re.compile(r"access\s+denied|forbidden.*policy", re.I), "Generic WAF"),
    (re.compile(r"request\s+blocked|blocked\s+by\s+security", re.I), "Generic WAF"),
    (re.compile(r"web\s+application\s+firewall", re.I), "Generic WAF"),
    (re.compile(r"protection\s+by|security\s+module", re.I), "Generic WAF"),
]

# Rate limit indicators
_RATE_LIMIT_PATTERNS = [
    re.compile(r"rate\s*limit", re.I),
    re.compile(r"too\s+many\s+requests", re.I),
    re.compile(r"retry[\s-]*after", re.I),
    re.compile(r"throttl", re.I),
    re.compile(r"slow\s+down", re.I),
    re.compile(r"request\s+quota", re.I),
]

# Auth barrier indicators
_AUTH_PATTERNS = [
    re.compile(r"unauthorized", re.I),
    re.compile(r"authentication\s+required", re.I),
    re.compile(r"login[\s_-]*required", re.I),
    re.compile(r"please\s+(log\s*in|sign\s*in)", re.I),
    re.compile(r"session\s+(expired|invalid|timeout)", re.I),
    re.compile(r"access[\s_-]?token", re.I),
]

# Security hardening headers
_HARDENING_HEADERS = [
    "content-security-policy",
    "x-content-type-options",
    "x-frame-options",
    "strict-transport-security",
    "x-xss-protection",
    "permissions-policy",
    "cross-origin-embedder-policy",
    "cross-origin-opener-policy",
]

# Tool error patterns in stderr
_TOOL_ERROR_PATTERNS = [
    re.compile(r"command\s+not\s+found", re.I),
    re.compile(r"no\s+such\s+file", re.I),
    re.compile(r"permission\s+denied", re.I),
    re.compile(r"is\s+not\s+installed", re.I),
    re.compile(r"binary\s+not\s+found", re.I),
    re.compile(r"ModuleNotFoundError", re.I),
    re.compile(r"ImportError", re.I),
    re.compile(r"ConnectionRefusedError", re.I),
    re.compile(r"ECONNREFUSED", re.I),
    re.compile(r"DNS\s+resolution\s+failed", re.I),
]

# Sanitization indicators (payload appears modified)
_SANITIZATION_PATTERNS = [
    re.compile(r"&lt;|&gt;|&amp;|&quot;", re.I),  # HTML-encoded
    re.compile(r"\\x[0-9a-f]{2}", re.I),            # Hex-escaped
    re.compile(r"%[0-9a-f]{2}", re.I),               # URL-encoded
]


class FailureClassifier:
    """Deterministic failure classification from ETR data.

    Classification is cascading — first match wins:
    WAF_BLOCK → RATE_LIMIT → AUTH_BARRIER → SANITIZATION → HARDENING →
    TOOL_ERROR → TIMEOUT → INCORRECT_ASSUMPTION → UNKNOWN
    """

    def classify(
        self,
        etr_data: Dict[str, Any],
    ) -> Tuple[FailureClass, Dict[str, Any]]:
        """Classify a failure from ETR data.

        Args:
            etr_data: Dict with keys like success, http_status, response_body_preview,
                      stderr_preview, exit_code, action_type, etc.

        Returns:
            Tuple of (FailureClass, evidence_signals_dict)
        """
        if etr_data.get("success", False):
            return FailureClass.UNKNOWN, {}

        # Cascade through classifiers
        checks = [
            self._check_waf_block,
            self._check_rate_limit,
            self._check_auth_barrier,
            self._check_sanitization,
            self._check_hardening,
            self._check_tool_error,
            self._check_timeout,
            self._check_incorrect_assumption,
        ]

        for check in checks:
            result = check(etr_data)
            if result is not None:
                return result

        return FailureClass.UNKNOWN, {"reason": "no pattern matched"}

    def _check_waf_block(
        self, etr: Dict[str, Any]
    ) -> Optional[Tuple[FailureClass, Dict[str, Any]]]:
        """Check for WAF/IPS blocking signatures."""
        http_status = etr.get("http_status")
        body = etr.get("response_body_preview", "") or ""
        stderr = etr.get("stderr_preview", "") or ""
        combined = body + " " + stderr

        # Status-based: 403 is strong WAF signal when combined with signatures
        if http_status in (403, 406, 418, 503):
            for pattern, vendor in _WAF_BODY_PATTERNS:
                if pattern.search(combined):
                    return FailureClass.WAF_BLOCK, {
                        "vendor": vendor,
                        "http_status": http_status,
                        "matched_pattern": pattern.pattern,
                    }

        # Even without status code, WAF body patterns are definitive
        if http_status is None or http_status >= 400:
            for pattern, vendor in _WAF_BODY_PATTERNS:
                if pattern.search(combined):
                    return FailureClass.WAF_BLOCK, {
                        "vendor": vendor,
                        "http_status": http_status,
                        "matched_pattern": pattern.pattern,
                    }

        # 403 without WAF signature is still likely WAF (common miscategorization)
        if http_status == 403 and len(body) < 500:
            return FailureClass.WAF_BLOCK, {
                "vendor": "Unknown",
                "http_status": 403,
                "reason": "bare 403 with short body",
            }

        return None

    def _check_rate_limit(
        self, etr: Dict[str, Any]
    ) -> Optional[Tuple[FailureClass, Dict[str, Any]]]:
        """Check for rate limiting."""
        http_status = etr.get("http_status")
        body = etr.get("response_body_preview", "") or ""
        stderr = etr.get("stderr_preview", "") or ""
        combined = body + " " + stderr

        if http_status == 429:
            return FailureClass.RATE_LIMIT, {
                "http_status": 429,
                "reason": "429 Too Many Requests",
            }

        for pattern in _RATE_LIMIT_PATTERNS:
            if pattern.search(combined):
                return FailureClass.RATE_LIMIT, {
                    "http_status": http_status,
                    "matched_pattern": pattern.pattern,
                }

        return None

    def _check_auth_barrier(
        self, etr: Dict[str, Any]
    ) -> Optional[Tuple[FailureClass, Dict[str, Any]]]:
        """Check for authentication/authorization barriers."""
        http_status = etr.get("http_status")
        body = etr.get("response_body_preview", "") or ""

        if http_status == 401:
            return FailureClass.AUTH_BARRIER, {
                "http_status": 401,
                "reason": "401 Unauthorized",
            }

        # 302 redirect to login page
        if http_status == 302:
            if any(kw in body.lower() for kw in ["login", "signin", "auth", "sso"]):
                return FailureClass.AUTH_BARRIER, {
                    "http_status": 302,
                    "reason": "redirect to login",
                }

        # 403 with auth-specific language (not WAF — WAF check runs first)
        if http_status == 403:
            for pattern in _AUTH_PATTERNS:
                if pattern.search(body):
                    return FailureClass.AUTH_BARRIER, {
                        "http_status": 403,
                        "matched_pattern": pattern.pattern,
                    }

        # Body-based auth detection
        for pattern in _AUTH_PATTERNS:
            if pattern.search(body):
                return FailureClass.AUTH_BARRIER, {
                    "http_status": http_status,
                    "matched_pattern": pattern.pattern,
                }

        return None

    def _check_sanitization(
        self, etr: Dict[str, Any]
    ) -> Optional[Tuple[FailureClass, Dict[str, Any]]]:
        """Check if input was sanitized (payload reflected but neutralized)."""
        http_status = etr.get("http_status")
        body = etr.get("response_body_preview", "") or ""

        # Sanitization typically occurs on 200 responses where payload is reflected but encoded
        if http_status in (200, 201) or http_status is None:
            # Check if common attack characters were encoded in the response
            encoded_count = 0
            for pattern in _SANITIZATION_PATTERNS:
                if pattern.search(body):
                    encoded_count += 1

            if encoded_count >= 2:
                return FailureClass.SANITIZATION, {
                    "http_status": http_status,
                    "reason": "payload appears HTML/URL-encoded in response",
                    "encoded_patterns": encoded_count,
                }

        return None

    def _check_hardening(
        self, etr: Dict[str, Any]
    ) -> Optional[Tuple[FailureClass, Dict[str, Any]]]:
        """Check for security hardening indicators."""
        body = etr.get("response_body_preview", "") or ""
        stderr = etr.get("stderr_preview", "") or ""
        combined = (body + " " + stderr).lower()

        # CSP violations
        if "content-security-policy" in combined or "csp" in combined:
            if any(kw in combined for kw in ["violated", "blocked", "refused", "not allowed"]):
                return FailureClass.HARDENING, {
                    "defense": "Content-Security-Policy",
                    "reason": "CSP blocked the payload",
                }

        # CORS blocking
        if "cross-origin" in combined and any(kw in combined for kw in ["blocked", "not allowed"]):
            return FailureClass.HARDENING, {
                "defense": "CORS",
                "reason": "Cross-origin request blocked",
            }

        # SRI (Subresource Integrity) failures
        if "integrity" in combined and "failed" in combined:
            return FailureClass.HARDENING, {
                "defense": "SRI",
                "reason": "Subresource integrity check failed",
            }

        return None

    def _check_tool_error(
        self, etr: Dict[str, Any]
    ) -> Optional[Tuple[FailureClass, Dict[str, Any]]]:
        """Check for tool execution errors."""
        stderr = etr.get("stderr_preview", "") or ""
        error_msg = etr.get("error", "") or ""
        combined = stderr + " " + error_msg
        exit_code = etr.get("exit_code")

        # Explicit tool errors
        for pattern in _TOOL_ERROR_PATTERNS:
            if pattern.search(combined):
                return FailureClass.TOOL_ERROR, {
                    "exit_code": exit_code,
                    "matched_pattern": pattern.pattern,
                    "stderr_preview": stderr[:200],
                }

        # Non-zero exit codes > 1 (exit code 1 often means "no findings")
        if exit_code is not None and exit_code > 1:
            return FailureClass.TOOL_ERROR, {
                "exit_code": exit_code,
                "reason": f"non-zero exit code {exit_code}",
                "stderr_preview": stderr[:200],
            }

        return None

    def _check_timeout(
        self, etr: Dict[str, Any]
    ) -> Optional[Tuple[FailureClass, Dict[str, Any]]]:
        """Check for timeout conditions."""
        status = etr.get("status", "") or ""
        stderr = etr.get("stderr_preview", "") or ""

        if status.upper() in ("TIMEOUT", "TIMED_OUT"):
            return FailureClass.TIMEOUT, {
                "reason": f"status={status}",
                "execution_time_sec": etr.get("execution_time_sec", 0),
            }

        if "timeout" in stderr.lower() or "timed out" in stderr.lower():
            return FailureClass.TIMEOUT, {
                "reason": "timeout detected in stderr",
                "execution_time_sec": etr.get("execution_time_sec", 0),
            }

        # HTTP 408 or 504
        http_status = etr.get("http_status")
        if http_status in (408, 504):
            return FailureClass.TIMEOUT, {
                "http_status": http_status,
                "reason": f"HTTP {http_status} timeout",
            }

        return None

    def _check_incorrect_assumption(
        self, etr: Dict[str, Any]
    ) -> Optional[Tuple[FailureClass, Dict[str, Any]]]:
        """Check if the technique was based on an incorrect assumption about the target."""
        body = etr.get("response_body_preview", "") or ""
        stderr = etr.get("stderr_preview", "") or ""
        http_status = etr.get("http_status")
        combined = body + " " + stderr

        # 404/405 suggest the endpoint doesn't exist or method isn't supported
        if http_status == 404:
            return FailureClass.INCORRECT_ASSUMPTION, {
                "http_status": 404,
                "reason": "endpoint not found — may not exist",
            }

        if http_status == 405:
            return FailureClass.INCORRECT_ASSUMPTION, {
                "http_status": 405,
                "reason": "HTTP method not allowed",
            }

        # Content-type mismatch (e.g., expected JSON API, got HTML)
        if "content-type" in combined.lower() and "unexpected" in combined.lower():
            return FailureClass.INCORRECT_ASSUMPTION, {
                "reason": "content-type mismatch",
            }

        return None
