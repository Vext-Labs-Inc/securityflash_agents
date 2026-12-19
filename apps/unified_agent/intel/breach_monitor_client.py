"""VEXT Breach Monitor Client — breach exposure lookup.

Reports WHICH known breaches affect a domain or an address, with the breach
name, date, record count and the classes of data exposed (HaveIBeenPwned API,
HIBP_API_KEY). It never retrieves, stores or returns passwords or password
hashes, and nothing here feeds a password list or a login attack.

All HTTP calls use httpx with rate-limit handling and graceful degradation
when the API key is not configured.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

HIBP_API_KEY = os.environ.get("HIBP_API_KEY", "")

HIBP_BASE_URL = "https://haveibeenpwned.com/api/v3"

# Rate limit: HIBP = 10 req/min
HIBP_RATE_LIMIT_DELAY = 6.0     # seconds between HIBP calls


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class BreachExposure:
    """One known breach that affects a domain or an address (no credentials)."""
    email: str
    source: str = "hibp"
    breach_name: str = ""
    breach_date: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Breach Monitor Client
# ---------------------------------------------------------------------------


class BreachMonitorClient:
    """Looks up known breaches (names, dates, counts) for a target domain or address."""

    def __init__(self) -> None:
        self._http = httpx.AsyncClient(
            timeout=20,
            follow_redirects=True,
            headers={"User-Agent": "VEXT-ASM/1.0"},
        )
        self._hibp_enabled = bool(HIBP_API_KEY)
        self._last_hibp_call = 0.0

        if not self._hibp_enabled:
            logger.info("BreachMonitorClient: HIBP disabled (HIBP_API_KEY not set)")

    async def close(self) -> None:
        await self._http.aclose()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def check_domain(self, domain: str) -> List[BreachExposure]:
        """List the known breaches affecting a domain."""
        results: List[BreachExposure] = []

        tasks = []
        if self._hibp_enabled:
            tasks.append(self._hibp_domain_search(domain))

        gathered = await asyncio.gather(*tasks, return_exceptions=True)
        for r in gathered:
            if isinstance(r, Exception):
                logger.warning("[BreachMon] Source error: %s", r)
                continue
            results.extend(r)

        logger.info("[BreachMon] Domain %s: %d known breaches", domain, len(results))
        return results

    async def check_email(self, email: str) -> List[BreachExposure]:
        """List the known breaches that include a specific address (names only)."""
        results: List[BreachExposure] = []

        if self._hibp_enabled:
            try:
                breaches = await self._hibp_email_breaches(email)
                results.extend(breaches)
            except Exception as exc:
                logger.warning("[BreachMon] HIBP email check failed: %s", exc)

        return results

    # ------------------------------------------------------------------
    # HaveIBeenPwned
    # ------------------------------------------------------------------

    async def _hibp_rate_wait(self) -> None:
        elapsed = time.monotonic() - self._last_hibp_call
        if elapsed < HIBP_RATE_LIMIT_DELAY:
            await asyncio.sleep(HIBP_RATE_LIMIT_DELAY - elapsed)
        self._last_hibp_call = time.monotonic()

    async def _hibp_domain_search(self, domain: str) -> List[BreachExposure]:
        """Search HIBP for breaches affecting a domain."""
        await self._hibp_rate_wait()
        try:
            resp = await self._http.get(
                f"{HIBP_BASE_URL}/breaches",
                params={"domain": domain},
                headers={
                    "hibp-api-key": HIBP_API_KEY,
                    "Accept": "application/json",
                },
            )
            if resp.status_code == 429:
                retry_after = int(resp.headers.get("Retry-After", "10"))
                logger.warning("[HIBP] Rate limited, waiting %ds", retry_after)
                await asyncio.sleep(retry_after)
                return []
            if resp.status_code == 404:
                return []
            resp.raise_for_status()

            breaches = resp.json()
            results: List[BreachExposure] = []
            for b in breaches:
                results.append(BreachExposure(
                    email=f"*@{domain}",
                    source="hibp",
                    breach_name=b.get("Name", ""),
                    breach_date=b.get("BreachDate"),
                    metadata={
                        "title": b.get("Title"),
                        "pwn_count": b.get("PwnCount"),
                        "data_classes": b.get("DataClasses", []),
                        "is_verified": b.get("IsVerified"),
                    },
                ))
            return results
        except httpx.HTTPStatusError as exc:
            logger.warning("[HIBP] Domain search error %d: %s", exc.response.status_code, exc)
            return []
        except Exception as exc:
            logger.error("[HIBP] Domain search failed: %s", exc)
            return []

    async def _hibp_email_breaches(self, email: str) -> List[BreachExposure]:
        """Check if an email appears in HIBP breaches."""
        await self._hibp_rate_wait()
        try:
            resp = await self._http.get(
                f"{HIBP_BASE_URL}/breachedaccount/{email}",
                params={"truncateResponse": "false"},
                headers={
                    "hibp-api-key": HIBP_API_KEY,
                    "Accept": "application/json",
                },
            )
            if resp.status_code in (404, 429):
                if resp.status_code == 429:
                    retry_after = int(resp.headers.get("Retry-After", "10"))
                    await asyncio.sleep(retry_after)
                return []
            resp.raise_for_status()

            breaches = resp.json()
            return [
                BreachExposure(
                    email=email,
                    source="hibp",
                    breach_name=b.get("Name", ""),
                    breach_date=b.get("BreachDate"),
                    metadata={
                        "title": b.get("Title"),
                        "pwn_count": b.get("PwnCount"),
                        "data_classes": b.get("DataClasses", []),
                    },
                )
                for b in breaches
            ]
        except Exception as exc:
            logger.error("[HIBP] Email breach check failed: %s", exc)
            return []
