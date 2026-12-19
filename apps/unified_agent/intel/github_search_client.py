"""GitHub code search client for OSINT reconnaissance.

Searches GitHub for leaked secrets, configuration files, and other
sensitive information related to a target domain. Rate-limited to
10 req/min (authenticated) or 5 req/min (unauthenticated).
"""

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

_CACHE_TTL_SECONDS = 3600


class GitHubSearchClient:
    """Client for searching GitHub code for target intelligence."""

    BASE_URL = "https://api.github.com"

    def __init__(self, token: Optional[str] = None) -> None:
        self.token = token or os.environ.get("GITHUB_TOKEN", "")
        self.enabled = True  # Works without token, just lower rate limit
        self._authenticated = bool(self.token)
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._last_request_time = 0.0
        self._session = requests.Session()
        headers = {"Accept": "application/vnd.github.v3+json"}
        if self._authenticated:
            headers["Authorization"] = f"token {self.token}"
        self._session.headers.update(headers)
        if not self._authenticated:
            logger.info("GitHubSearchClient: no GITHUB_TOKEN, using unauthenticated rate limit (5 req/min)")

    @property
    def _min_interval(self) -> float:
        """Minimum seconds between requests based on auth status."""
        return 6.0 if self._authenticated else 12.0  # 10/min or 5/min

    def _rate_limit(self) -> None:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_request_time
            if elapsed < self._min_interval:
                time.sleep(self._min_interval - elapsed)
            self._last_request_time = time.monotonic()

    def _cache_key(self, method: str, *args: Any) -> str:
        return f"gh:{method}:{'|'.join(str(a) for a in args)}"

    def _get_cached(self, key: str) -> Optional[Any]:
        entry = self._cache.get(key)
        if entry and (time.time() - entry["ts"]) < _CACHE_TTL_SECONDS:
            return entry["data"]
        if entry:
            del self._cache[key]
        return None

    def _set_cached(self, key: str, data: Any) -> None:
        self._cache[key] = {"data": data, "ts": time.time()}

    def _get(self, path: str, params: Optional[Dict] = None, timeout: int = 15) -> Any:
        self._rate_limit()
        url = f"{self.BASE_URL}{path}"
        try:
            resp = self._session.get(url, params=params or {}, timeout=timeout)
            # Check for rate limit headers
            remaining = resp.headers.get("X-RateLimit-Remaining")
            if remaining is not None and int(remaining) <= 1:
                reset_ts = int(resp.headers.get("X-RateLimit-Reset", 0))
                wait = max(0, reset_ts - time.time()) + 1
                if wait < 120:
                    logger.warning("GitHub rate limit nearly exhausted, sleeping %.0fs", wait)
                    time.sleep(wait)
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else 0
            if status == 403:
                logger.warning("GitHub rate limit exceeded or forbidden")
                # Respect Retry-After header if present
                retry_after = exc.response.headers.get("Retry-After")
                if retry_after:
                    wait = min(int(retry_after), 60)
                    time.sleep(wait)
            elif status == 401:
                logger.error("GitHub token invalid, falling back to unauthenticated")
                self._authenticated = False
                self._session.headers.pop("Authorization", None)
            elif status == 422:
                logger.debug("GitHub search query validation error")
            else:
                logger.warning("GitHub HTTP %s on %s", status, path)
            return {}
        except requests.exceptions.RequestException as exc:
            logger.warning("GitHub request failed: %s", exc)
            return {}

    def _extract_items(self, data: Any, limit: int) -> List[Dict]:
        if not data or "items" not in data:
            return []
        items = []
        for item in data["items"][:limit]:
            items.append({
                "name": item.get("name", ""),
                "path": item.get("path", ""),
                "repository": item.get("repository", {}).get("full_name", ""),
                "html_url": item.get("html_url", ""),
                "score": item.get("score", 0),
            })
        return items

    # -- Public methods --

    def search_code(self, query: str, limit: int = 30) -> List[Dict]:
        """Search GitHub code with an arbitrary query."""
        ck = self._cache_key("code", query, limit)
        cached = self._get_cached(ck)
        if cached is not None:
            return cached
        params = {"q": query, "per_page": min(limit, 100)}
        data = self._get("/search/code", params=params)
        results = self._extract_items(data, limit)
        if results:
            self._set_cached(ck, results)
        return results

    def search_secrets(self, domain: str) -> List[Dict]:
        """Search for potential leaked secrets associated with a domain."""
        secret_terms = ["password", "api_key", "secret", "token", "credentials"]
        query = f'"{domain}" ({" OR ".join(secret_terms)})'
        ck = self._cache_key("secrets", domain)
        cached = self._get_cached(ck)
        if cached is not None:
            return cached
        results = self.search_code(query, limit=30)
        if results:
            self._set_cached(ck, results)
        return results

    def search_config_files(self, domain: str) -> List[Dict]:
        """Search for configuration files mentioning the target domain."""
        query = f'"{domain}" filename:.env OR filename:config.json OR filename:.yml'
        ck = self._cache_key("configs", domain)
        cached = self._get_cached(ck)
        if cached is not None:
            return cached
        results = self.search_code(query, limit=30)
        if results:
            self._set_cached(ck, results)
        return results
