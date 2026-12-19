"""SecurityTrails threat intelligence client.

Provides domain information, subdomain enumeration, DNS history,
WHOIS data, and associated domain discovery via the SecurityTrails API.
Rate-limited to 2 req/sec with in-memory caching (1-hour TTL).
"""

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

_CACHE_TTL_SECONDS = 3600


class SecurityTrailsClient:
    """Client for querying the SecurityTrails API."""

    BASE_URL = "https://api.securitytrails.com"

    def __init__(self, api_key: Optional[str] = None) -> None:
        self.api_key = api_key or os.environ.get("SECURITYTRAILS_API_KEY", "")
        self.enabled = bool(self.api_key)
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._last_request_time = 0.0
        self._session = requests.Session()
        if self.enabled:
            self._session.headers.update({
                "APIKEY": self.api_key,
                "Accept": "application/json",
            })
        if not self.enabled:
            logger.info("SecurityTrailsClient disabled: SECURITYTRAILS_API_KEY not set")

    def _rate_limit(self) -> None:
        """Enforce max 2 requests per second (0.5s interval)."""
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_request_time
            if elapsed < 0.5:
                time.sleep(0.5 - elapsed)
            self._last_request_time = time.monotonic()

    def _cache_key(self, method: str, *args: Any) -> str:
        return f"st:{method}:{'|'.join(str(a) for a in args)}"

    def _get_cached(self, key: str) -> Optional[Any]:
        entry = self._cache.get(key)
        if entry and (time.time() - entry["ts"]) < _CACHE_TTL_SECONDS:
            return entry["data"]
        if entry:
            del self._cache[key]
        return None

    def _set_cached(self, key: str, data: Any) -> None:
        self._cache[key] = {"data": data, "ts": time.time()}

    def _get(self, path: str, timeout: int = 15) -> Any:
        if not self.enabled:
            logger.debug("SecurityTrails request skipped: no API key")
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
                logger.error("SecurityTrails API key invalid")
            elif status == 429:
                logger.warning("SecurityTrails rate limit hit, backing off 5s")
                time.sleep(5.0)
            elif status == 404:
                logger.debug("SecurityTrails: domain not found at %s", path)
            else:
                logger.warning("SecurityTrails HTTP %s on %s", status, path)
            return {}
        except requests.exceptions.RequestException as exc:
            logger.warning("SecurityTrails request failed: %s", exc)
            return {}

    # -- Public methods --

    def domain_info(self, domain: str) -> Dict:
        """Get general information about a domain (DNS, Alexa rank, etc.)."""
        ck = self._cache_key("domain_info", domain)
        cached = self._get_cached(ck)
        if cached is not None:
            return cached
        data = self._get(f"/v1/domain/{domain}")
        if data:
            self._set_cached(ck, data)
        return data

    def subdomains(self, domain: str) -> List[str]:
        """Enumerate subdomains for a given domain."""
        ck = self._cache_key("subdomains", domain)
        cached = self._get_cached(ck)
        if cached is not None:
            return cached
        data = self._get(f"/v1/domain/{domain}/subdomains")
        subs = data.get("subdomains", []) if data else []
        result = [f"{s}.{domain}" for s in subs]
        if result:
            self._set_cached(ck, result)
        return result

    def dns_history(self, domain: str, record_type: str = "a") -> List[Dict]:
        """Get historical DNS records for a domain."""
        record_type = record_type.lower()
        ck = self._cache_key("dns_history", domain, record_type)
        cached = self._get_cached(ck)
        if cached is not None:
            return cached
        data = self._get(f"/v1/history/{domain}/dns/{record_type}")
        records = data.get("records", []) if data else []
        if records:
            self._set_cached(ck, records)
        return records

    def whois(self, domain: str) -> Dict:
        """Get WHOIS information for a domain."""
        ck = self._cache_key("whois", domain)
        cached = self._get_cached(ck)
        if cached is not None:
            return cached
        data = self._get(f"/v1/domain/{domain}/whois")
        if data:
            self._set_cached(ck, data)
        return data

    def associated_domains(self, domain: str) -> List[str]:
        """Find domains associated with the same registrant or infrastructure."""
        ck = self._cache_key("associated", domain)
        cached = self._get_cached(ck)
        if cached is not None:
            return cached
        data = self._get(f"/v1/domain/{domain}/associated")
        records = data.get("records", []) if data else []
        domains = [r.get("hostname", "") for r in records if r.get("hostname")]
        if domains:
            self._set_cached(ck, domains)
        return domains
