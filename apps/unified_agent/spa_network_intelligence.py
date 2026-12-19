"""
SPA Network Intelligence module for VEXT browser agents.

Modern SPAs (React, Angular, Vue) render as empty HTML shells — all real
content arrives via XHR/fetch API calls.  The browser's NetworkCapture
already hooks every response, but that data never reaches the LLM.

This module processes captured network responses, scores them by security
relevance, and produces a budget-aware text block that is injected into
the LLM context so the agent can reason about API structure, auth
patterns, and hidden endpoints even when the DOM is nearly empty.

Feature flag: VEXT_SPA_INJECTION_ENABLED (default false).
"""

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

SPA_INJECTION_ENABLED = os.getenv("VEXT_SPA_INJECTION_ENABLED", "false").lower() in (
    "true",
    "1",
    "yes",
)

# ---------------------------------------------------------------------------
# Analytics / noise domains to drop
# ---------------------------------------------------------------------------
_ANALYTICS_PATTERNS: List[str] = [
    "google-analytics.com",
    "googletagmanager.com",
    "segment.io",
    "segment.com",
    "cdn.segment.com",
    "hotjar.com",
    "mixpanel.com",
    "amplitude.com",
    "sentry.io",
    "fullstory.com",
    "clarity.ms",
    "doubleclick.net",
    "facebook.net",
    "intercom.io",
    "newrelic.com",
    "nr-data.net",
    "datadoghq.com",
]

_STATIC_EXTENSIONS = frozenset([
    ".js", ".css", ".png", ".jpg", ".jpeg", ".gif", ".svg",
    ".woff", ".woff2", ".ttf", ".eot", ".ico", ".map",
    ".mp4", ".webm", ".webp", ".avif",
])

_AUTH_HEADER_NAMES = frozenset([
    "authorization", "x-auth-token", "x-api-key",
    "x-csrf-token", "x-xsrf-token",
])

_SENSITIVE_KEY_PATTERNS = re.compile(
    r"(token|secret|password|passwd|key|auth|session|cookie|"
    r"role|admin|permission|email|user|account|credit|ssn|"
    r"phone|address|api_key|apikey|access)",
    re.IGNORECASE,
)

# Max times to see the same endpoint pattern before dedup kicks in
_DEDUP_THRESHOLD = 3


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class APIEndpoint:
    """A discovered API endpoint with security metadata."""

    url: str
    method: str
    status: int
    content_type: str
    has_auth: bool
    response_keys: List[str] = field(default_factory=list)
    security_score: float = 0.0


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------
class SPANetworkIntelligence:
    """Processes intercepted XHR/fetch responses and produces LLM context."""

    def __init__(self, context_budget: int = 4096) -> None:
        self._budget = context_budget
        self._endpoints: List[APIEndpoint] = []
        # (method, path_pattern) -> count for dedup
        self._pattern_counts: Dict[str, int] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_response(
        self,
        url: str,
        method: str,
        status: int,
        headers: Dict[str, str],
        body: str,
        content_type: str,
    ) -> None:
        """Ingest one network response.  Filters noise, scores, and stores."""
        try:
            if self._is_noise(url, content_type):
                return

            parsed = urlparse(url)
            path = parsed.path or "/"

            # --- dedup ---
            pattern_key = f"{method} {self._normalise_path(path)}"
            self._pattern_counts[pattern_key] = self._pattern_counts.get(pattern_key, 0) + 1
            if self._pattern_counts[pattern_key] > _DEDUP_THRESHOLD:
                # Replace the existing entry with the latest one
                self._endpoints = [
                    ep for ep in self._endpoints
                    if not (ep.method == method and self._normalise_path(urlparse(ep.url).path) == self._normalise_path(path))
                ]

            # --- parse JSON body keys ---
            response_keys: List[str] = []
            if content_type and "json" in content_type:
                response_keys = self._extract_json_keys(body)

            # --- detect auth ---
            has_auth = self._has_auth_header(headers)

            # --- score ---
            score = self._compute_security_score(
                method=method,
                status=status,
                has_auth=has_auth,
                response_keys=response_keys,
                content_type=content_type,
                path=path,
            )

            endpoint = APIEndpoint(
                url=url,
                method=method,
                status=status,
                content_type=content_type or "",
                has_auth=has_auth,
                response_keys=response_keys,
                security_score=score,
            )
            self._endpoints.append(endpoint)

        except Exception:
            logger.debug("spa_network_intelligence: failed to process %s %s", method, url, exc_info=True)

    def get_relevant_context(self) -> str:
        """Return a budget-aware text block for LLM injection.

        Format per line:
            [API] POST /api/users -> 200 {id, email, role} [AUTH: Bearer token]
        """
        if not self._endpoints:
            return ""

        # Sort by score descending so we keep the most relevant within budget
        ranked = sorted(self._endpoints, key=lambda ep: ep.security_score, reverse=True)

        lines: List[str] = []
        used = 0
        header = "=== SPA API Intelligence ===\n"
        used += len(header)

        for ep in ranked:
            parsed = urlparse(ep.url)
            path = parsed.path or "/"

            keys_str = ""
            if ep.response_keys:
                keys_str = " {" + ", ".join(ep.response_keys[:10]) + "}"

            auth_str = " [AUTH]" if ep.has_auth else ""

            line = f"[API] {ep.method} {path} -> {ep.status}{keys_str}{auth_str}\n"

            if used + len(line) > self._budget:
                break
            lines.append(line)
            used += len(line)

        if not lines:
            return ""
        return header + "".join(lines)

    def detect_framework(self) -> Optional[str]:
        """Guess the frontend framework from captured responses."""
        urls_and_bodies = [(ep.url, ep.content_type) for ep in self._endpoints]
        all_urls = " ".join(u for u, _ in urls_and_bodies).lower()

        # Check path patterns / known chunks
        if "/__next" in all_urls or "/_next/" in all_urls:
            return "react"  # Next.js is React-based
        if "chunk.js" in all_urls and "react" in all_urls:
            return "react"
        if "main.js" in all_urls and "angular" in all_urls:
            return "angular"
        if "/assets/index" in all_urls and ("vue" in all_urls or "vite" in all_urls):
            return "vue"

        # Header hints
        for ep in self._endpoints:
            ct = ep.content_type.lower() if ep.content_type else ""
            if "x-powered-by" in ct:
                if "next" in ct:
                    return "react"

        return None

    def get_api_endpoints(self) -> List[APIEndpoint]:
        """Return all discovered API endpoints (unfiltered, unsorted)."""
        return list(self._endpoints)

    def reset(self) -> None:
        """Clear all state for a new page navigation."""
        self._endpoints.clear()
        self._pattern_counts.clear()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_noise(url: str, content_type: str) -> bool:
        """Return True if the URL is analytics, CDN, font, or image."""
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()

        # Analytics domains
        for pattern in _ANALYTICS_PATTERNS:
            if pattern in host:
                return True

        # Static file extensions
        path_lower = parsed.path.lower()
        for ext in _STATIC_EXTENSIONS:
            if path_lower.endswith(ext):
                return True

        # Font / image content-types
        if content_type:
            ct = content_type.lower()
            if any(t in ct for t in ("font/", "image/", "video/", "audio/")):
                return True

        return False

    @staticmethod
    def _has_auth_header(headers: Dict[str, str]) -> bool:
        for name in headers:
            if name.lower() in _AUTH_HEADER_NAMES:
                return True
        return False

    @staticmethod
    def _extract_json_keys(body: str) -> List[str]:
        """Best-effort extraction of top-level JSON keys."""
        if not body:
            return []
        try:
            data = json.loads(body[:8192])  # cap parse size
            if isinstance(data, dict):
                return list(data.keys())[:20]
            if isinstance(data, list) and data and isinstance(data[0], dict):
                return list(data[0].keys())[:20]
        except (json.JSONDecodeError, TypeError, IndexError):
            pass
        return []

    @staticmethod
    def _normalise_path(path: str) -> str:
        """Collapse numeric/uuid path segments for dedup grouping.

        /api/users/42/profile  ->  /api/users/:id/profile
        /api/items/a1b2-c3d4   ->  /api/items/:id
        """
        segments = path.split("/")
        normalised = []
        for seg in segments:
            if re.fullmatch(r"\d+", seg):
                normalised.append(":id")
            elif re.fullmatch(r"[0-9a-f-]{8,}", seg, re.IGNORECASE):
                normalised.append(":id")
            else:
                normalised.append(seg)
        return "/".join(normalised)

    @staticmethod
    def _compute_security_score(
        method: str,
        status: int,
        has_auth: bool,
        response_keys: List[str],
        content_type: str,
        path: str,
    ) -> float:
        """Heuristic 0-1 score.  Higher = more security-relevant."""
        score = 0.0

        # Auth presence is a strong signal
        if has_auth:
            score += 0.30

        # Mutating methods are more interesting
        if method.upper() in ("POST", "PUT", "PATCH", "DELETE"):
            score += 0.15

        # Error responses leak info
        if 400 <= status < 500:
            score += 0.15
        elif status >= 500:
            score += 0.20

        # Sensitive keys in response
        sensitive_count = sum(
            1 for k in response_keys if _SENSITIVE_KEY_PATTERNS.search(k)
        )
        score += min(sensitive_count * 0.08, 0.30)

        # JSON API responses are more interesting than HTML
        if content_type and "json" in content_type.lower():
            score += 0.05

        # Path hints
        path_lower = path.lower()
        if any(seg in path_lower for seg in ("/admin", "/auth", "/login", "/token", "/user", "/account", "/internal")):
            score += 0.10

        return min(score, 1.0)
