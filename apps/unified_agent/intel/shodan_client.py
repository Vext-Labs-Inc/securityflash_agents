"""Shodan threat intelligence client.

Provides host lookup, search, DNS resolution, and exploit search
via the Shodan API. Rate-limited to 1 req/sec (free tier) with
in-memory caching (1-hour TTL).
"""

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

_CACHE_TTL_SECONDS = 3600  # 1 hour


class ShodanIntelClient:
    """Client for querying the Shodan API."""

    BASE_URL = "https://api.shodan.io"
    EXPLOITS_URL = "https://exploits.shodan.io"

    def __init__(self, api_key: Optional[str] = None) -> None:
        self.api_key = api_key or os.environ.get("SHODAN_API_KEY", "")
        self.enabled = bool(self.api_key)
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._last_request_time = 0.0
        self._session = requests.Session()
        self._session.headers.update({"Accept": "application/json"})
        if not self.enabled:
            logger.info("ShodanIntelClient disabled: SHODAN_API_KEY not set")

    # -- Rate limiting --

    def _rate_limit(self) -> None:
        """Enforce max 1 request per second."""
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_request_time
            if elapsed < 1.0:
                time.sleep(1.0 - elapsed)
            self._last_request_time = time.monotonic()

    # -- Caching --

    def _cache_key(self, method: str, *args: Any) -> str:
        return f"{method}:{'|'.join(str(a) for a in args)}"

    def _get_cached(self, key: str) -> Optional[Any]:
        entry = self._cache.get(key)
        if entry and (time.time() - entry["ts"]) < _CACHE_TTL_SECONDS:
            return entry["data"]
        if entry:
            del self._cache[key]
        return None

    def _set_cached(self, key: str, data: Any) -> None:
        self._cache[key] = {"data": data, "ts": time.time()}

    # -- HTTP helper --

    def _get(self, url: str, params: Optional[Dict] = None, timeout: int = 15) -> Any:
        if not self.enabled:
            logger.debug("Shodan request skipped: no API key")
            return {}
        if params is None:
            params = {}
        params["key"] = self.api_key
        self._rate_limit()
        try:
            resp = self._session.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else 0
            if status == 401:
                logger.error("Shodan API key invalid or expired")
            elif status == 429:
                logger.warning("Shodan rate limit exceeded, backing off")
                time.sleep(2.0)
            else:
                logger.warning("Shodan HTTP error %s for %s", status, url)
            return {}
        except requests.exceptions.RequestException as exc:
            logger.warning("Shodan request failed: %s", exc)
            return {}

    # -- Public methods --

    def host_lookup(self, ip: str) -> Dict:
        """Look up all available information for an IP address."""
        ck = self._cache_key("host", ip)
        cached = self._get_cached(ck)
        if cached is not None:
            return cached
        data = self._get(f"{self.BASE_URL}/shodan/host/{ip}")
        if data:
            self._set_cached(ck, data)
        return data

    def search(self, query: str, limit: int = 10) -> List[Dict]:
        """Search Shodan for hosts matching a query string."""
        ck = self._cache_key("search", query, limit)
        cached = self._get_cached(ck)
        if cached is not None:
            return cached
        params = {"query": query, "page": 1}
        data = self._get(f"{self.BASE_URL}/shodan/host/search", params=params)
        matches = data.get("matches", [])[:limit] if data else []
        if matches:
            self._set_cached(ck, matches)
        return matches

    def dns_resolve(self, hostnames: List[str]) -> Dict:
        """Resolve hostnames to IP addresses."""
        if not hostnames:
            return {}
        ck = self._cache_key("dns_resolve", ",".join(sorted(hostnames)))
        cached = self._get_cached(ck)
        if cached is not None:
            return cached
        params = {"hostnames": ",".join(hostnames)}
        data = self._get(f"{self.BASE_URL}/dns/resolve", params=params)
        if data:
            self._set_cached(ck, data)
        return data

    def reverse_dns(self, ips: List[str]) -> Dict:
        """Reverse-resolve IPs to hostnames."""
        if not ips:
            return {}
        ck = self._cache_key("reverse_dns", ",".join(sorted(ips)))
        cached = self._get_cached(ck)
        if cached is not None:
            return cached
        params = {"ips": ",".join(ips)}
        data = self._get(f"{self.BASE_URL}/dns/reverse", params=params)
        if data:
            self._set_cached(ck, data)
        return data

    def exploits_search(self, query: str) -> List[Dict]:
        """Search the Shodan Exploits API for known exploits."""
        ck = self._cache_key("exploits", query)
        cached = self._get_cached(ck)
        if cached is not None:
            return cached
        params = {"query": query}
        data = self._get(f"{self.EXPLOITS_URL}/api/search", params=params)
        matches = data.get("matches", []) if data else []
        if matches:
            self._set_cached(ck, matches)
        return matches
