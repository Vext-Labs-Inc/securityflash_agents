"""
Cache Poisoner — Authorized web cache poisoning testing for bug bounty targets.

Tests for web cache poisoning vulnerabilities by:
1. Detecting cacheable responses (Age, X-Cache, CF-Cache-Status headers + timing)
2. Enumerating unkeyed headers that reflect in responses but aren't in the cache key
3. Identifying CDN provider from response headers
4. Attempting cache poisoning with unkeyed headers
5. Testing parameter cloaking via parsing differentials

All testing is authorized and scoped to the target's bug bounty program.
References: PortSwigger Web Cache Poisoning research, RFC 7234.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import httpx

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class CacheDetection:
    """Result of cache presence detection."""
    is_cached: bool = False
    cache_headers: Dict[str, str] = field(default_factory=dict)
    timing_cached_ms: float = 0.0
    timing_uncached_ms: float = 0.0
    cdn_provider: Optional[str] = None
    evidence: List[str] = field(default_factory=list)


@dataclass
class UnkeyedHeader:
    """A header that is not part of the cache key but reflects in responses."""
    header: str
    reflected_in: str  # "body", "header", or "status"
    canary_value: str
    evidence: str


@dataclass
class PoisonAttempt:
    """Result of a single cache poison attempt."""
    header: str
    value: str
    poisoned: bool = False
    cached_response_contains_value: bool = False
    cache_hit_on_clean: bool = False
    evidence: str = ""


@dataclass
class ParamCloakResult:
    """Result of parameter cloaking tests."""
    technique: str
    differential_detected: bool = False
    evidence: str = ""


@dataclass
class CachePoisonResult:
    """Consolidated result from all cache poisoning tests."""
    target: str
    cache_detected: bool = False
    cache_detection: Optional[CacheDetection] = None
    cdn_provider: Optional[str] = None
    unkeyed_headers: List[UnkeyedHeader] = field(default_factory=list)
    poison_attempts: List[PoisonAttempt] = field(default_factory=list)
    param_cloak_results: List[ParamCloakResult] = field(default_factory=list)
    is_vulnerable: bool = False
    severity: str = "none"
    duration_s: float = 0.0
    errors: List[str] = field(default_factory=list)

    def summarize(self) -> str:
        lines = [f"Cache Poison Test: {self.target}"]
        lines.append(f"  Cache detected: {self.cache_detected}")
        if self.cdn_provider:
            lines.append(f"  CDN: {self.cdn_provider}")
        lines.append(f"  Unkeyed headers: {len(self.unkeyed_headers)}")
        for uh in self.unkeyed_headers:
            lines.append(f"    - {uh.header} (reflects in {uh.reflected_in})")
        if self.poison_attempts:
            poisoned = [p for p in self.poison_attempts if p.poisoned]
            lines.append(f"  Successful poisons: {len(poisoned)}/{len(self.poison_attempts)}")
        if self.is_vulnerable:
            lines.append(f"  VULNERABLE — severity: {self.severity}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Headers commonly excluded from cache keys
UNKEYED_HEADER_CANDIDATES: List[str] = [
    "X-Forwarded-Host",
    "X-Forwarded-Scheme",
    "X-Forwarded-Proto",
    "X-Original-URL",
    "X-Rewrite-URL",
    "X-Host",
    "X-Forwarded-Server",
    "X-Forwarded-Port",
    "X-Forwarded-Prefix",
    "Fastly-FF",
    "CF-Connecting-IP",
    "True-Client-IP",
    "X-Custom-IP-Authorization",
    "X-Real-IP",
    "X-Client-IP",
    "Client-IP",
    "Forwarded",
    "X-WAP-Profile",
    "X-Arbitrary",
    "X-Request-Id",
    "Trailer",
]

# Cache indicator headers
CACHE_INDICATOR_HEADERS: List[str] = [
    "age",
    "x-cache",
    "x-cache-hits",
    "cf-cache-status",
    "x-varnish",
    "x-served-by",
    "x-cache-lookup",
    "x-fastly-request-id",
    "x-cdn",
    "x-amz-cf-id",
    "x-amz-cf-pop",
    "via",
    "x-proxy-cache",
    "x-drupal-cache",
    "x-rack-cache",
]

# CDN detection signatures
CDN_SIGNATURES: Dict[str, List[Tuple[str, str]]] = {
    "cloudflare": [
        ("server", "cloudflare"),
        ("cf-cache-status", ""),
        ("cf-ray", ""),
    ],
    "cloudfront": [
        ("x-amz-cf-id", ""),
        ("x-amz-cf-pop", ""),
        ("via", "cloudfront"),
    ],
    "fastly": [
        ("x-served-by", "cache-"),
        ("x-fastly-request-id", ""),
        ("via", "varnish"),
    ],
    "akamai": [
        ("x-akamai-transformed", ""),
        ("server", "akamai"),
        ("x-cache", "tcp_"),
    ],
    "varnish": [
        ("x-varnish", ""),
        ("via", "varnish"),
    ],
}


# ---------------------------------------------------------------------------
# CachePoisoner
# ---------------------------------------------------------------------------

class CachePoisoner:
    """
    Authorized web cache poisoning tester.

    Usage:
        poisoner = CachePoisoner(timeout=10.0)
        result = await poisoner.run_full_test("https://target.example.com/")
    """

    def __init__(
        self,
        timeout: float = 10.0,
        max_retries: int = 2,
        user_agent: str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    ):
        self._timeout = timeout
        self._max_retries = max_retries
        self._user_agent = user_agent

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run_full_test(self, url: str) -> CachePoisonResult:
        """Run the complete cache poisoning test suite against a URL."""
        t0 = time.monotonic()
        result = CachePoisonResult(target=url)

        async with httpx.AsyncClient(
            timeout=self._timeout,
            follow_redirects=True,
            verify=False,
            headers={"User-Agent": self._user_agent},
        ) as client:
            try:
                # Step 1: Detect caching
                detection = await self.detect_cache(url, client)
                result.cache_detection = detection
                result.cache_detected = detection.is_cached

                if not detection.is_cached:
                    logger.info("[CachePoisoner] No cache detected for %s", url)
                    result.duration_s = time.monotonic() - t0
                    return result

                # Step 2: Detect CDN
                cdn = await self.detect_cdn(url, client)
                result.cdn_provider = cdn
                detection.cdn_provider = cdn

                # Step 3: Enumerate unkeyed headers
                unkeyed = await self.enumerate_unkeyed_headers(url, client)
                result.unkeyed_headers = unkeyed

                # Step 4: Attempt poisoning with each unkeyed header
                for uh in unkeyed:
                    attempt = await self.poison_attempt(
                        url, uh.header, uh.canary_value, client,
                    )
                    result.poison_attempts.append(attempt)

                # Step 5: Test parameter cloaking
                cloak_results = await self.test_param_cloaking(url, client)
                result.param_cloak_results = cloak_results

                # Determine vulnerability
                poisoned = [p for p in result.poison_attempts if p.poisoned]
                if poisoned:
                    result.is_vulnerable = True
                    result.severity = "high"
                elif result.unkeyed_headers:
                    result.is_vulnerable = True
                    result.severity = "medium"

            except Exception as exc:
                logger.error("[CachePoisoner] error testing %s: %s", url, exc)
                result.errors.append(str(exc)[:512])

        result.duration_s = time.monotonic() - t0
        return result

    async def detect_cache(
        self, url: str, client: Optional[httpx.AsyncClient] = None,
    ) -> CacheDetection:
        """
        Detect whether responses from the URL are cached.

        Checks:
        - Cache-related response headers (Age, X-Cache, CF-Cache-Status, etc.)
        - Timing differential between first and subsequent requests
        """
        detection = CacheDetection()
        owns_client = client is None
        if owns_client:
            client = httpx.AsyncClient(
                timeout=self._timeout, follow_redirects=True, verify=False,
                headers={"User-Agent": self._user_agent},
            )

        try:
            # Bust cache with unique param to get uncached timing
            buster = hashlib.md5(str(time.time()).encode()).hexdigest()[:8]
            sep = "&" if "?" in url else "?"
            bust_url = f"{url}{sep}_cb={buster}"

            t0 = time.monotonic()
            resp_uncached = await client.get(bust_url)
            detection.timing_uncached_ms = (time.monotonic() - t0) * 1000

            # Now request the original URL twice (second should be cached)
            await client.get(url)
            await asyncio.sleep(0.1)

            t0 = time.monotonic()
            resp_cached = await client.get(url)
            detection.timing_cached_ms = (time.monotonic() - t0) * 1000

            # Check cache indicator headers
            for hdr in CACHE_INDICATOR_HEADERS:
                val = resp_cached.headers.get(hdr, "")
                if val:
                    detection.cache_headers[hdr] = val

            # Evaluate cache signals
            cache_status = resp_cached.headers.get("x-cache", "").lower()
            cf_status = resp_cached.headers.get("cf-cache-status", "").lower()
            age = resp_cached.headers.get("age", "")

            if "hit" in cache_status:
                detection.is_cached = True
                detection.evidence.append(f"X-Cache: {cache_status}")
            if cf_status in ("hit", "dynamic"):
                detection.is_cached = True
                detection.evidence.append(f"CF-Cache-Status: {cf_status}")
            if age and age.isdigit() and int(age) > 0:
                detection.is_cached = True
                detection.evidence.append(f"Age: {age}")
            if resp_cached.headers.get("x-varnish"):
                detection.is_cached = True
                detection.evidence.append("X-Varnish header present")

            # Timing heuristic: if cached is significantly faster, likely cached
            if (
                detection.timing_uncached_ms > 0
                and detection.timing_cached_ms > 0
                and detection.timing_cached_ms < detection.timing_uncached_ms * 0.5
            ):
                detection.evidence.append(
                    f"Timing differential: {detection.timing_uncached_ms:.0f}ms "
                    f"vs {detection.timing_cached_ms:.0f}ms"
                )
                if not detection.is_cached:
                    detection.is_cached = True

        except httpx.HTTPError as exc:
            logger.warning("[CachePoisoner] detect_cache HTTP error: %s", exc)
        finally:
            if owns_client:
                await client.aclose()

        return detection

    async def enumerate_unkeyed_headers(
        self, url: str, client: Optional[httpx.AsyncClient] = None,
    ) -> List[UnkeyedHeader]:
        """
        Test each candidate header with a unique canary value.

        If the canary appears in the response body, headers, or affects status
        code, the header is likely unkeyed and reflected.
        """
        unkeyed: List[UnkeyedHeader] = []
        owns_client = client is None
        if owns_client:
            client = httpx.AsyncClient(
                timeout=self._timeout, follow_redirects=True, verify=False,
                headers={"User-Agent": self._user_agent},
            )

        try:
            # Get baseline response
            baseline = await client.get(url)
            baseline_body = baseline.text
            baseline_headers = dict(baseline.headers)
            baseline_status = baseline.status_code

            for header in UNKEYED_HEADER_CANDIDATES:
                canary = f"vext-{hashlib.md5(header.encode()).hexdigest()[:12]}.example.com"
                try:
                    resp = await client.get(url, headers={header: canary})

                    # Check body reflection
                    if canary in resp.text and canary not in baseline_body:
                        unkeyed.append(UnkeyedHeader(
                            header=header,
                            reflected_in="body",
                            canary_value=canary,
                            evidence=f"Canary {canary!r} reflected in response body",
                        ))
                        continue

                    # Check header reflection
                    for resp_hdr, resp_val in resp.headers.items():
                        if canary in resp_val and canary not in baseline_headers.get(resp_hdr, ""):
                            unkeyed.append(UnkeyedHeader(
                                header=header,
                                reflected_in="header",
                                canary_value=canary,
                                evidence=f"Canary reflected in {resp_hdr}: {resp_val[:200]}",
                            ))
                            break

                    # Check status code change
                    if resp.status_code != baseline_status:
                        unkeyed.append(UnkeyedHeader(
                            header=header,
                            reflected_in="status",
                            canary_value=canary,
                            evidence=(
                                f"Status changed from {baseline_status} to {resp.status_code} "
                                f"with {header}: {canary}"
                            ),
                        ))

                except httpx.HTTPError:
                    continue
                except Exception as exc:
                    logger.debug("[CachePoisoner] error testing header %s: %s", header, exc)
                    continue

                # Small delay to avoid rate limiting
                await asyncio.sleep(0.05)

        finally:
            if owns_client:
                await client.aclose()

        logger.info(
            "[CachePoisoner] Found %d unkeyed headers for %s: %s",
            len(unkeyed), url, [u.header for u in unkeyed],
        )
        return unkeyed

    async def detect_cdn(
        self, url: str, client: Optional[httpx.AsyncClient] = None,
    ) -> Optional[str]:
        """Identify CDN provider from response headers."""
        owns_client = client is None
        if owns_client:
            client = httpx.AsyncClient(
                timeout=self._timeout, follow_redirects=True, verify=False,
                headers={"User-Agent": self._user_agent},
            )

        try:
            resp = await client.get(url)
            headers_lower = {k.lower(): v.lower() for k, v in resp.headers.items()}

            for cdn_name, signatures in CDN_SIGNATURES.items():
                for hdr, pattern in signatures:
                    val = headers_lower.get(hdr, "")
                    if val and (not pattern or pattern in val):
                        logger.info("[CachePoisoner] CDN detected: %s (via %s)", cdn_name, hdr)
                        return cdn_name

        except httpx.HTTPError as exc:
            logger.warning("[CachePoisoner] detect_cdn error: %s", exc)
        finally:
            if owns_client:
                await client.aclose()

        return None

    async def poison_attempt(
        self,
        url: str,
        header: str,
        value: str,
        client: Optional[httpx.AsyncClient] = None,
    ) -> PoisonAttempt:
        """
        Attempt to poison the cache with a specific header/value pair.

        1. Send request with the poisoned header to populate cache
        2. Send a clean request (no extra headers) to check if the cached
           response contains the poisoned value
        """
        attempt = PoisonAttempt(header=header, value=value)
        owns_client = client is None
        if owns_client:
            client = httpx.AsyncClient(
                timeout=self._timeout, follow_redirects=True, verify=False,
                headers={"User-Agent": self._user_agent},
            )

        try:
            # Use a unique cache buster so we get a fresh cache slot
            buster = hashlib.md5(f"{header}{value}{time.time()}".encode()).hexdigest()[:8]
            sep = "&" if "?" in url else "?"
            test_url = f"{url}{sep}_pcb={buster}"

            # Step 1: Poison — send request with malicious header
            poison_resp = await client.get(test_url, headers={header: value})

            # Step 2: Wait briefly for cache to store
            await asyncio.sleep(0.2)

            # Step 3: Clean request — check if cached response has our value
            clean_resp = await client.get(test_url)

            # Check if the poisoned value appears in the clean response
            if value in clean_resp.text:
                attempt.cached_response_contains_value = True
                attempt.poisoned = True
                attempt.evidence = (
                    f"Poisoned value {value!r} found in clean response body "
                    f"after injecting via {header}"
                )

            # Check cache hit on clean request
            cache_status = clean_resp.headers.get("x-cache", "").lower()
            cf_status = clean_resp.headers.get("cf-cache-status", "").lower()
            if "hit" in cache_status or cf_status == "hit":
                attempt.cache_hit_on_clean = True

            # Also check response headers for poisoned value
            for resp_hdr, resp_val in clean_resp.headers.items():
                if value in resp_val:
                    attempt.cached_response_contains_value = True
                    attempt.poisoned = True
                    attempt.evidence = (
                        f"Poisoned value {value!r} found in clean response header "
                        f"{resp_hdr} after injecting via {header}"
                    )
                    break

        except httpx.HTTPError as exc:
            attempt.evidence = f"HTTP error: {exc}"
        except Exception as exc:
            attempt.evidence = f"Error: {exc}"
        finally:
            if owns_client:
                await client.aclose()

        if attempt.poisoned:
            logger.warning(
                "[CachePoisoner] CACHE POISONED: %s via %s=%s",
                url, header, value,
            )

        return attempt

    async def test_param_cloaking(
        self, url: str, client: Optional[httpx.AsyncClient] = None,
    ) -> List[ParamCloakResult]:
        """
        Test for parameter parsing differentials that can be used for cache
        poisoning via param cloaking.

        Techniques:
        - Semicolon as parameter separator (Ruby on Rails, Java)
        - Duplicate parameters (first vs last wins)
        - URL-encoded separators (%26, %3b)
        """
        results: List[ParamCloakResult] = []
        owns_client = client is None
        if owns_client:
            client = httpx.AsyncClient(
                timeout=self._timeout, follow_redirects=True, verify=False,
                headers={"User-Agent": self._user_agent},
            )

        try:
            parsed = urlparse(url)
            base_params = parse_qs(parsed.query) if parsed.query else {}
            canary = f"vext-cloak-{hashlib.md5(str(time.time()).encode()).hexdigest()[:8]}"

            # Technique 1: Semicolon delimiter
            # Some backends treat ; as & but caches may not
            semi_url = f"{url}{'&' if '?' in url else '?'}cachebuster=1;utm_content={canary}"
            try:
                resp = await client.get(semi_url)
                reflected = canary in resp.text
                results.append(ParamCloakResult(
                    technique="semicolon_delimiter",
                    differential_detected=reflected,
                    evidence=(
                        f"Semicolon-delimited param reflected in body"
                        if reflected else "Not reflected"
                    ),
                ))
            except httpx.HTTPError:
                pass

            # Technique 2: Duplicate parameters
            # Cache keys first param, backend uses last
            dup_url = f"{url}{'&' if '?' in url else '?'}cb=normal&cb={canary}"
            try:
                resp = await client.get(dup_url)
                reflected = canary in resp.text
                results.append(ParamCloakResult(
                    technique="duplicate_params",
                    differential_detected=reflected,
                    evidence=(
                        f"Duplicate param with canary reflected"
                        if reflected else "Not reflected"
                    ),
                ))
            except httpx.HTTPError:
                pass

            # Technique 3: URL-encoded ampersand
            # %26 may be decoded by backend but treated as literal by cache
            enc_url = f"{url}{'&' if '?' in url else '?'}cb=normal%26utm_content={canary}"
            try:
                resp = await client.get(enc_url)
                reflected = canary in resp.text
                results.append(ParamCloakResult(
                    technique="encoded_ampersand",
                    differential_detected=reflected,
                    evidence=(
                        f"URL-encoded ampersand param reflected"
                        if reflected else "Not reflected"
                    ),
                ))
            except httpx.HTTPError:
                pass

            # Technique 4: Encoded semicolon
            enc_semi_url = f"{url}{'&' if '?' in url else '?'}cb=normal%3butm_content={canary}"
            try:
                resp = await client.get(enc_semi_url)
                reflected = canary in resp.text
                results.append(ParamCloakResult(
                    technique="encoded_semicolon",
                    differential_detected=reflected,
                    evidence=(
                        f"URL-encoded semicolon param reflected"
                        if reflected else "Not reflected"
                    ),
                ))
            except httpx.HTTPError:
                pass

        finally:
            if owns_client:
                await client.aclose()

        return results
