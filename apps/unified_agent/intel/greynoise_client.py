"""GreyNoise threat intelligence client.

Provides IP classification (benign, malicious, unknown) via the
GreyNoise Community API (v3). Rate-limited to respect free-tier
limits with in-memory caching (1-hour TTL).
"""

import logging
import os
import threading
import time
from typing import Any, Dict, Optional

import requests

logger = logging.getLogger(__name__)

_CACHE_TTL_SECONDS = 3600


class GreyNoiseClient:
    """Client for querying the GreyNoise Community API."""

    BASE_URL = "https://api.greynoise.io"

    def __init__(self, api_key: Optional[str] = None) -> None:
        self.api_key = api_key or os.environ.get("GREYNOISE_API_KEY", "")
        self.enabled = bool(self.api_key)
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._last_request_time = 0.0
        self._session = requests.Session()
        if self.enabled:
            self._session.headers.update({
                "key": self.api_key,
                "Accept": "application/json",
            })
        if not self.enabled:
            logger.info("GreyNoiseClient disabled: GREYNOISE_API_KEY not set")

    def _rate_limit(self) -> None:
        """Enforce max 1 request per second."""
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_request_time
            if elapsed < 1.0:
                time.sleep(1.0 - elapsed)
            self._last_request_time = time.monotonic()

    def _cache_key(self, method: str, *args: Any) -> str:
        return f"greynoise:{method}:{'|'.join(str(a) for a in args)}"

    def _get_cached(self, key: str) -> Optional[Any]:
        entry = self._cache.get(key)
        if entry and (time.time() - entry["ts"]) < _CACHE_TTL_SECONDS:
            return entry["data"]
        if entry:
            del self._cache[key]
        return None

    def _set_cached(self, key: str, data: Any) -> None:
        self._cache[key] = {"data": data, "ts": time.time()}

    def _get(self, path: str, timeout: int = 10) -> Dict:
        if not self.enabled:
            logger.debug("GreyNoise request skipped: no API key")
            return {}
        self._rate_limit()
        url = f"{self.BASE_URL}{path}"
        try:
            resp = self._session.get(url, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else 0
            if status == 401:
                logger.error("GreyNoise API key invalid")
            elif status == 404:
                # IP not found in GreyNoise dataset — normal for non-noisy IPs
                return {"ip": path.rsplit("/", 1)[-1], "noise": False, "classification": "unknown"}
            elif status == 429:
                logger.warning("GreyNoise rate limit exceeded")
                time.sleep(3.0)
            else:
                logger.warning("GreyNoise HTTP %s on %s", status, path)
            return {}
        except requests.exceptions.RequestException as exc:
            logger.warning("GreyNoise request failed: %s", exc)
            return {}

    # -- Public methods --

    def ip_context(self, ip: str) -> Dict:
        """Get full context for an IP address including classification and metadata."""
        ck = self._cache_key("ip_context", ip)
        cached = self._get_cached(ck)
        if cached is not None:
            return cached
        data = self._get(f"/v3/community/{ip}")
        if data:
            self._set_cached(ck, data)
        return data

    def quick_check(self, ip: str) -> Dict:
        """Quick check returning classification, name, and noise status."""
        ctx = self.ip_context(ip)
        return {
            "ip": ip,
            "classification": ctx.get("classification", "unknown"),
            "name": ctx.get("name", ""),
            "noise": ctx.get("noise", False),
            "riot": ctx.get("riot", False),
            "last_seen": ctx.get("last_seen", ""),
        }

    def is_benign(self, ip: str) -> bool:
        """Return True if the IP is classified as benign by GreyNoise."""
        ctx = self.ip_context(ip)
        return ctx.get("classification", "").lower() == "benign"

    def is_malicious(self, ip: str) -> bool:
        """Return True if the IP is classified as malicious by GreyNoise."""
        ctx = self.ip_context(ip)
        return ctx.get("classification", "").lower() == "malicious"
