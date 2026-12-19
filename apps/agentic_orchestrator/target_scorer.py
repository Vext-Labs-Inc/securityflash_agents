"""Pre-flight target scoring for intelligent agent allocation.

Scores in-scope domains before launching attack agents to determine:
1. WAF presence and provider (→ rate limit profile selection)
2. Authentication requirements (→ auth agent prioritization)
3. Attack surface size (→ agent allocation)
4. Target accessibility (→ skip unreachable targets)
5. Technology stack (→ specialist agent routing)

Runs during RECON → PLANNING transition. Results stored in Redis
and used by swarm_manager for agent allocation decisions.
"""
import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False
    httpx = None


# WAF detection signatures (response header → provider)
WAF_SIGNATURES: Dict[str, List[Tuple[str, str]]] = {
    # header_name → [(value_pattern, waf_provider)]
    "cf-ray": [(".*", "cloudflare")],
    "server": [
        ("cloudflare", "cloudflare"),
        ("AkamaiGHost", "akamai"),
        ("sucuri", "sucuri"),
        ("imperva", "imperva"),
        ("BigIP", "f5"),
        ("awselb", "aws_waf"),
    ],
    "x-sucuri-id": [(".*", "sucuri")],
    "x-akamai-transformed": [(".*", "akamai")],
    "x-cdn": [
        ("Incapsula", "imperva"),
        ("Imperva", "imperva"),
    ],
    "x-iinfo": [(".*", "imperva")],  # Incapsula/Imperva
    "x-amz-cf-id": [(".*", "cloudfront")],
    "x-amz-cf-pop": [(".*", "cloudfront")],
}

# Technology detection from response headers
TECH_SIGNATURES: Dict[str, List[Tuple[str, str]]] = {
    "x-powered-by": [
        ("Express", "nodejs"),
        ("PHP", "php"),
        ("ASP.NET", "aspnet"),
        ("Django", "django"),
        ("Flask", "flask"),
        ("Next.js", "nextjs"),
        ("Nuxt", "nuxtjs"),
    ],
    "server": [
        ("nginx", "nginx"),
        ("Apache", "apache"),
        ("IIS", "iis"),
        ("gunicorn", "python"),
        ("Kestrel", "aspnet"),
    ],
    "x-aspnet-version": [(".*", "aspnet")],
    "x-drupal-cache": [(".*", "drupal")],
    "x-generator": [
        ("WordPress", "wordpress"),
        ("Drupal", "drupal"),
        ("Joomla", "joomla"),
    ],
}


@dataclass
class TargetScore:
    """Scoring result for a single in-scope domain."""
    domain: str
    url: str = ""

    # Reachability
    reachable: bool = False
    status_code: int = 0
    redirect_url: Optional[str] = None

    # WAF detection
    waf_detected: bool = False
    waf_provider: Optional[str] = None

    # Auth detection
    auth_required: bool = False
    has_login_form: bool = False
    has_registration: bool = False

    # Attack surface indicators
    endpoint_count_estimate: int = 0
    has_sitemap: bool = False
    has_robots: bool = False
    has_api: bool = False
    has_graphql: bool = False

    # Technology
    technology_stack: List[str] = field(default_factory=list)

    # Mobile API indicators
    mobile_api_hints: List[str] = field(default_factory=list)

    # Computed scores (0-100, higher = more testable)
    accessibility_score: int = 0   # Can we reach and test it?
    attack_surface_score: int = 0  # How many things to test?
    priority_score: int = 0        # Combined overall priority

    # Recommended strategy
    recommended_rate_profile: str = "active"
    recommended_approach: str = "standard"  # "api_first", "authenticated_web", "direct_scan", "stealth"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


async def score_targets(
    domains: List[str],
    timeout: int = 10,
    concurrent: int = 5,
) -> List[TargetScore]:
    """Score all in-scope domains for intelligent agent allocation.

    Performs lightweight HTTP probes to determine:
    - Reachability
    - WAF presence
    - Technology stack
    - Auth requirements
    - Attack surface indicators

    Args:
        domains: List of domain names to score
        timeout: HTTP request timeout in seconds
        concurrent: Max concurrent probes

    Returns:
        List of TargetScore objects sorted by priority_score (descending)
    """
    if not HTTPX_AVAILABLE:
        logger.warning("httpx not available — returning default scores")
        return [TargetScore(domain=d, priority_score=50) for d in domains]

    semaphore = asyncio.Semaphore(concurrent)
    tasks = [_score_single_target(d, semaphore, timeout) for d in domains]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    scores = []
    for domain, result in zip(domains, results):
        if isinstance(result, Exception):
            logger.warning("Scoring failed for %s: %s", domain, result)
            scores.append(TargetScore(domain=domain, priority_score=10))
        else:
            scores.append(result)

    # Sort by priority (highest first)
    scores.sort(key=lambda s: s.priority_score, reverse=True)
    return scores


async def _score_single_target(domain: str, semaphore: asyncio.Semaphore, timeout: int) -> TargetScore:
    """Score a single domain."""
    async with semaphore:
        score = TargetScore(domain=domain)

        # Determine URL (try HTTPS first)
        for scheme in ["https", "http"]:
            url = f"{scheme}://{domain}"
            try:
                async with httpx.AsyncClient(
                    timeout=timeout,
                    follow_redirects=True,
                    verify=False,
                ) as client:
                    resp = await client.get(url)
                    score.url = url
                    score.reachable = True
                    score.status_code = resp.status_code

                    # Check for redirect
                    if resp.history:
                        score.redirect_url = str(resp.url)

                    # Detect WAF
                    _detect_waf(score, resp.headers)

                    # Detect technology
                    _detect_technology(score, resp.headers)

                    # Check response body for auth/surface indicators
                    body = resp.text[:10000] if resp.text else ""
                    _analyze_body(score, body)

                    # Check sitemap/robots (non-blocking, best-effort)
                    await _check_meta_files(client, url, score)

                    break  # Success, don't try HTTP
            except Exception as e:
                logger.debug("Probe failed for %s://%s: %s", scheme, domain, e)
                continue

        # Compute scores
        _compute_scores(score)

        logger.info(
            "Scored %s: reachable=%s, waf=%s, auth=%s, surface=%d, priority=%d, approach=%s",
            domain, score.reachable, score.waf_provider, score.auth_required,
            score.attack_surface_score, score.priority_score, score.recommended_approach,
        )

        return score


def _detect_waf(score: TargetScore, headers: Any) -> None:
    """Detect WAF/CDN from response headers."""
    headers_dict = dict(headers) if headers else {}
    for header_name, signatures in WAF_SIGNATURES.items():
        value = headers_dict.get(header_name, "")
        if not value:
            # Try case-insensitive
            for k, v in headers_dict.items():
                if k.lower() == header_name.lower():
                    value = v
                    break
        if value:
            for pattern, provider in signatures:
                if re.search(pattern, value, re.IGNORECASE):
                    score.waf_detected = True
                    score.waf_provider = provider
                    return


def _detect_technology(score: TargetScore, headers: Any) -> None:
    """Detect technology stack from response headers."""
    headers_dict = dict(headers) if headers else {}
    for header_name, signatures in TECH_SIGNATURES.items():
        value = ""
        for k, v in headers_dict.items():
            if k.lower() == header_name.lower():
                value = v
                break
        if value:
            for pattern, tech in signatures:
                if re.search(pattern, value, re.IGNORECASE):
                    if tech not in score.technology_stack:
                        score.technology_stack.append(tech)


def _analyze_body(score: TargetScore, body: str) -> None:
    """Analyze response body for auth and surface indicators."""
    body_lower = body.lower()

    # Auth detection
    if any(indicator in body_lower for indicator in [
        'type="password"', "login", "sign in", "log in",
        "authentication required", "please log in"
    ]):
        score.has_login_form = True

    if any(indicator in body_lower for indicator in [
        "sign up", "register", "create account", "create an account"
    ]):
        score.has_registration = True

    # Auth required (blocking)
    if score.status_code in (401, 403) or (
        score.status_code == 200 and score.has_login_form and
        "dashboard" not in body_lower and "welcome" not in body_lower
    ):
        score.auth_required = True

    # API indicators
    if any(indicator in body_lower for indicator in [
        "/api/", "graphql", "swagger", "openapi", "api-docs"
    ]):
        score.has_api = True

    if "graphql" in body_lower:
        score.has_graphql = True

    # Mobile API hints
    if any(indicator in body_lower for indicator in [
        "play.google.com", "apps.apple.com", "mobile app",
        "download our app", "get the app"
    ]):
        score.mobile_api_hints.append("mobile_app_referenced")

    # Rough endpoint estimation from links
    links = re.findall(r'href=["\']([^"\']+)["\']', body)
    internal_links = [l for l in links if not l.startswith("http") or score.domain in l]
    score.endpoint_count_estimate = len(set(internal_links))


async def _check_meta_files(client: Any, base_url: str, score: TargetScore) -> None:
    """Check for sitemap.xml and robots.txt."""
    try:
        resp = await client.get(f"{base_url}/robots.txt", timeout=5)
        if resp.status_code == 200 and "user-agent" in resp.text.lower():
            score.has_robots = True
            # Count disallowed paths as surface indicators
            disallows = re.findall(r'Disallow:\s*(.+)', resp.text)
            score.endpoint_count_estimate += len(disallows)
    except Exception:
        pass

    try:
        resp = await client.get(f"{base_url}/sitemap.xml", timeout=5)
        if resp.status_code == 200 and "<urlset" in resp.text.lower():
            score.has_sitemap = True
            urls = re.findall(r'<loc>(.*?)</loc>', resp.text)
            score.endpoint_count_estimate += len(urls)
    except Exception:
        pass


def _compute_scores(score: TargetScore) -> None:
    """Compute accessibility, attack surface, and priority scores."""
    from apps.agentic_orchestrator.rate_limiter import DistributedRateLimiter

    # Accessibility score (0-100)
    access = 0
    if score.reachable:
        access += 40
    if score.status_code in (200, 301, 302):
        access += 20
    if not score.waf_detected:
        access += 20
    elif score.waf_provider == "cloudflare":
        access += 5  # Cloudflare is aggressive but not impossible
    else:
        access += 10  # Other WAFs are somewhat more permissive
    if not score.auth_required:
        access += 20
    elif score.has_registration:
        access += 10  # Can register, so partial access
    score.accessibility_score = min(100, access)

    # Attack surface score (0-100)
    surface = 0
    surface += min(40, score.endpoint_count_estimate * 2)  # More endpoints = more surface
    if score.has_api:
        surface += 20
    if score.has_graphql:
        surface += 15
    if score.has_sitemap:
        surface += 10
    if score.has_robots:
        surface += 5
    if score.has_login_form:
        surface += 10
    if score.mobile_api_hints:
        surface += 15
    score.attack_surface_score = min(100, surface)

    # Priority score = weighted combination
    score.priority_score = int(score.accessibility_score * 0.6 + score.attack_surface_score * 0.4)

    # Recommended rate profile based on WAF
    score.recommended_rate_profile = DistributedRateLimiter.WAF_PROFILE_MAP.get(
        score.waf_provider, "active"
    )

    # Recommended approach
    if score.has_api or score.mobile_api_hints:
        score.recommended_approach = "api_first"
    elif score.auth_required and score.has_registration:
        score.recommended_approach = "authenticated_web"
    elif score.waf_detected and score.waf_provider == "cloudflare":
        score.recommended_approach = "stealth"
    elif not score.waf_detected:
        score.recommended_approach = "direct_scan"
    else:
        score.recommended_approach = "standard"


def store_scores_to_redis(
    redis_client: Any,
    run_id: str,
    scores: List[TargetScore],
    ttl: int = 3600 * 6,
) -> None:
    """Store target scores in Redis for agent consumption."""
    if not redis_client:
        return
    try:
        data = json.dumps([s.to_dict() for s in scores], default=str)
        redis_client.set(f"target_scores:{run_id}", data, ex=ttl)
        logger.info("Stored %d target scores for run %s", len(scores), run_id)
    except Exception as e:
        logger.error("Failed to store target scores: %s", e)


def load_scores_from_redis(
    redis_client: Any,
    run_id: str,
) -> List[TargetScore]:
    """Load target scores from Redis."""
    if not redis_client:
        return []
    try:
        data = redis_client.get(f"target_scores:{run_id}")
        if data:
            items = json.loads(data)
            return [TargetScore(**{k: v for k, v in item.items() if k in TargetScore.__dataclass_fields__})
                    for item in items]
        return []
    except Exception as e:
        logger.error("Failed to load target scores: %s", e)
        return []
