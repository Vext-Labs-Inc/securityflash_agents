"""Censys threat intelligence client.

Provides host search, host detail, and certificate search via the
Censys v2 API. Rate-limited to 0.4 req/sec (free tier) with
in-memory caching (1-hour TTL).
"""

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

_CACHE_TTL_SECONDS = 3600


class CensysIntelClient:
    """Client for querying the Censys v2 API."""

    BASE_URL = "https://search.censys.io/api"

    def __init__(
        self,
        api_id: Optional[str] = None,
        api_secret: Optional[str] = None,
    ) -> None:
        self.api_id = api_id or os.environ.get("CENSYS_API_ID", "")
        self.api_secret = api_secret or os.environ.get("CENSYS_API_SECRET", "")
        self.enabled = bool(self.api_id and self.api_secret)
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._last_request_time = 0.0
        self._session = requests.Session()
        if self.enabled:
            self._session.auth = (self.api_id, self.api_secret)
        self._session.headers.update({
            "Accept": "application/json",
            "Content-Type": "application/json",
        })
        if not self.enabled:
            logger.info("CensysIntelClient disabled: CENSYS_API_ID/SECRET not set")

    def _rate_limit(self) -> None:
        """Enforce max 0.4 requests per second (2.5s between requests)."""
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_request_time
            min_interval = 2.5  # 1 / 0.4
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
            self._last_request_time = time.monotonic()

    def _cache_key(self, method: str, *args: Any) -> str:
        return f"censys:{method}:{'|'.join(str(a) for a in args)}"

    def _get_cached(self, key: str) -> Optional[Any]:
        entry = self._cache.get(key)
        if entry and (time.time() - entry["ts"]) < _CACHE_TTL_SECONDS:
            return entry["data"]
        if entry:
            del self._cache[key]
        return None

    def _set_cached(self, key: str, data: Any) -> None:
        self._cache[key] = {"data": data, "ts": time.time()}

    def _request(
        self,
        method: str,
        path: str,
        json_body: Optional[Dict] = None,
        timeout: int = 20,
    ) -> Any:
        if not self.enabled:
            logger.debug("Censys request skipped: no credentials")
            return {}
        self._rate_limit()
        url = f"{self.BASE_URL}{path}"
        try:
            if method == "GET":
                resp = self._session.get(url, timeout=timeout)
            else:
                resp = self._session.post(url, json=json_body or {}, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else 0
            if status == 401:
                logger.error("Censys credentials invalid")
            elif status == 429:
                logger.warning("Censys rate limit hit, backing off 5s")
                time.sleep(5.0)
            else:
                logger.warning("Censys HTTP %s on %s %s", status, method, path)
            return {}
        except requests.exceptions.RequestException as exc:
            logger.warning("Censys request failed: %s", exc)
            return {}

    # -- Public methods --

    def search_hosts(self, query: str, limit: int = 25) -> List[Dict]:
        """Search for hosts matching a Censys query."""
        ck = self._cache_key("search_hosts", query, limit)
        cached = self._get_cached(ck)
        if cached is not None:
            return cached
        body = {"q": query, "per_page": min(limit, 100)}
        data = self._request("POST", "/v2/hosts/search", json_body=body)
        hits = data.get("result", {}).get("hits", [])[:limit] if data else []
        if hits:
            self._set_cached(ck, hits)
        return hits

    def get_host(self, ip: str) -> Dict:
        """Retrieve detailed information about a specific host."""
        ck = self._cache_key("get_host", ip)
        cached = self._get_cached(ck)
        if cached is not None:
            return cached
        data = self._request("GET", f"/v2/hosts/{ip}")
        result = data.get("result", {}) if data else {}
        if result:
            self._set_cached(ck, result)
        return result

    def search_certificates(self, query: str) -> List[Dict]:
        """Search for certificates matching a query."""
        ck = self._cache_key("search_certs", query)
        cached = self._get_cached(ck)
        if cached is not None:
            return cached
        body = {"q": query, "per_page": 25}
        data = self._request("POST", "/v2/certificates/search", json_body=body)
        hits = data.get("result", {}).get("hits", []) if data else []
        if hits:
            self._set_cached(ck, hits)
        return hits
