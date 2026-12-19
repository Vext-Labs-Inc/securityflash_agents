"""
Web Researcher — Search the web for vulnerability intelligence on unknown targets.

Used when target fingerprinting fails (not a known CTF app).
Searches DuckDuckGo HTML for vuln writeups, exploit walkthroughs, and endpoint lists.
"""
import html
import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional

logger = logging.getLogger(__name__)

# Circuit breaker: after consecutive failures, stop trying for this session
_consecutive_failures = 0
_search_disabled = False
_FAILURE_THRESHOLD = 2


@dataclass
class ResearchResult:
    """Parsed search results about a target's vulnerabilities."""
    query: str
    snippets: List[str] = field(default_factory=list)
    urls: List[str] = field(default_factory=list)
    extracted_endpoints: List[str] = field(default_factory=list)
    extracted_vulns: List[str] = field(default_factory=list)
    extracted_params: List[str] = field(default_factory=list)
    raw_text: str = ""


async def search_target_vulns(target_name: str, vuln_type: str = None, max_results: int = 5) -> ResearchResult:
    """Search DuckDuckGo HTML for known vulnerabilities on a target.

    Args:
        target_name: Hostname or app name (e.g., "juice-shop", "testphp.vulnweb.com")
        vuln_type: Optional vuln focus (e.g., "xss", "sqli")
        max_results: Max search result snippets to return
    """
    global _consecutive_failures, _search_disabled
    import httpx

    query = f"{target_name} vulnerability"
    if vuln_type:
        query += f" {vuln_type}"
    query += " exploit walkthrough endpoint"

    result = ResearchResult(query=query)

    # Circuit breaker: skip if search has been disabled
    if _search_disabled:
        result.raw_text = "SEARCH_UNAVAILABLE"
        return result

    try:
        url = f"https://html.duckduckgo.com/html/?q={query}"
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
            resp = await client.get(url, headers={
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            })

        # Reset failure counter on success
        _consecutive_failures = 0

        if resp.status_code != 200:
            logger.warning("DuckDuckGo search returned %d for query: %s", resp.status_code, query)
            return result

        body = resp.text

        # Extract result snippets
        snippet_matches = re.findall(
            r'class="result__snippet"[^>]*>(.*?)</(?:a|span)',
            body, re.DOTALL
        )
        for s in snippet_matches[:max_results]:
            clean = _clean_html(s)
            if clean and len(clean) > 20:
                result.snippets.append(clean[:300])

        # Extract result URLs
        url_matches = re.findall(
            r'class="result__url"[^>]*href="([^"]*)"',
            body
        )
        result.urls = [u for u in url_matches[:max_results] if u.startswith("http")]

        # Also try result__a links (the actual result titles link)
        title_url_matches = re.findall(
            r'class="result__a"[^>]*href="([^"]*)"',
            body
        )
        for u in title_url_matches[:max_results]:
            if u.startswith("http") and u not in result.urls:
                result.urls.append(u)

        # Combine all text for extraction
        all_text = " ".join(result.snippets)
        result.raw_text = all_text

        # Extract endpoints from snippets
        endpoints = re.findall(r'(/[a-zA-Z0-9_/.?=&%-]+)', all_text)
        result.extracted_endpoints = list(set(e for e in endpoints if len(e) > 2 and len(e) < 100))[:30]

        # Extract vulnerability types mentioned
        vuln_patterns = [
            r'(SQL\s*injection|SQLi)',
            r'(XSS|cross[- ]site\s*scripting)',
            r'(IDOR|insecure\s*direct\s*object)',
            r'(CSRF|cross[- ]site\s*request)',
            r'(SSRF|server[- ]side\s*request)',
            r'(RCE|remote\s*code\s*execution)',
            r'(LFI|local\s*file\s*inclusion)',
            r'(RFI|remote\s*file\s*inclusion)',
            r'(XXE|XML\s*external\s*entity)',
            r'(SSTI|server[- ]side\s*template)',
            r'(command\s*injection)',
            r'(path\s*traversal|directory\s*traversal)',
            r'(authentication\s*bypass|auth\s*bypass)',
            r'(privilege\s*escalation)',
            r'(open\s*redirect)',
            r'(file\s*upload)',
            r'(deserialization)',
            r'(JWT|token\s*manipulation)',
        ]
        found_vulns = set()
        for pattern in vuln_patterns:
            matches = re.findall(pattern, all_text, re.IGNORECASE)
            found_vulns.update(m.strip() for m in matches)
        result.extracted_vulns = list(found_vulns)

        # Extract parameter names from URL patterns in snippets
        param_matches = re.findall(r'[?&]([a-zA-Z_][a-zA-Z0-9_]*)=', all_text)
        result.extracted_params = list(set(param_matches))[:20]

        logger.info(
            "Web research for '%s': %d snippets, %d endpoints, %d vulns, %d params",
            query, len(result.snippets), len(result.extracted_endpoints),
            len(result.extracted_vulns), len(result.extracted_params),
        )

    except Exception as e:
        _consecutive_failures += 1
        if _consecutive_failures >= _FAILURE_THRESHOLD:
            _search_disabled = True
            logger.info("Web research disabled — DuckDuckGo unreachable from this pod (%s)", type(e).__name__)
        else:
            logger.warning("Web research failed for '%s': %s(%s)", query, type(e).__name__, e)
        result.raw_text = "SEARCH_UNAVAILABLE"

    return result


async def research_target(target_name: str, focus_areas: List[str] = None) -> List[ResearchResult]:
    """Run multiple targeted searches for a target.

    Args:
        target_name: Hostname or app name
        focus_areas: Optional list of specific vuln types to research
    """
    if not focus_areas:
        focus_areas = [None, "xss", "sql injection"]  # General + top 2 vulns

    results = []
    for focus in focus_areas[:3]:  # Max 3 searches to avoid rate limiting
        result = await search_target_vulns(target_name, vuln_type=focus)
        if result.snippets:
            results.append(result)

    return results


def format_research_for_prompt(results: List[ResearchResult], max_chars: int = 2000) -> str:
    """Format research results as compact text for LLM prompt injection."""
    if not results:
        return ""

    # Skip if all results are search-unavailable
    if all(r.raw_text == "SEARCH_UNAVAILABLE" for r in results):
        return ""

    lines = ["## WEB RESEARCH RESULTS (use this intel to guide your testing!)"]
    char_count = len(lines[0])

    for r in results:
        if char_count > max_chars:
            break
        if r.raw_text == "SEARCH_UNAVAILABLE":
            continue

        header = f"\n### Query: {r.query}"
        lines.append(header)
        char_count += len(header)

        if r.extracted_vulns:
            vuln_line = f"Vuln types found: {', '.join(r.extracted_vulns[:8])}"
            lines.append(vuln_line)
            char_count += len(vuln_line)

        if r.extracted_endpoints:
            ep_line = f"Endpoints mentioned: {', '.join(r.extracted_endpoints[:10])}"
            lines.append(ep_line)
            char_count += len(ep_line)

        if r.extracted_params:
            param_line = f"Parameters: {', '.join(r.extracted_params[:10])}"
            lines.append(param_line)
            char_count += len(param_line)

        # Add top snippets
        for i, snippet in enumerate(r.snippets[:2]):
            if char_count > max_chars:
                break
            s_line = f"  Snippet {i+1}: {snippet[:200]}"
            lines.append(s_line)
            char_count += len(s_line)

    return "\n".join(lines)


def _clean_html(text: str) -> str:
    """Strip HTML tags and decode entities."""
    text = re.sub(r'<[^>]+>', '', text)
    text = html.unescape(text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ── v45: Mobile API Discovery + WAF Subdomain Mapping ──────

@dataclass
class MobileApiIntel:
    """Mobile API intelligence for a target."""
    app_store_urls: List[str] = field(default_factory=list)
    play_store_urls: List[str] = field(default_factory=list)
    api_endpoints: List[str] = field(default_factory=list)
    api_subdomains: List[str] = field(default_factory=list)
    is_mobile_first: bool = False


@dataclass
class SubdomainWafInfo:
    """WAF info for a subdomain."""
    subdomain: str = ""
    reachable: bool = False
    waf_detected: bool = False
    waf_provider: Optional[str] = None
    status_code: int = 0


async def discover_mobile_apis(target_name: str, domain: str) -> MobileApiIntel:
    """Discover mobile API endpoints for a target.

    Strategy:
    1. Search for mobile app store links
    2. Check common API subdomain patterns (api.{domain}, m.{domain}, etc.)
    3. Search for API documentation
    """
    import httpx

    intel = MobileApiIntel()

    # 1. Search for mobile app links
    try:
        query = f'"{target_name}" site:play.google.com OR site:apps.apple.com'
        url = f"https://html.duckduckgo.com/html/?q={query}"
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            resp = await client.get(url, headers={
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Chrome/120.0.0.0 Safari/537.36",
            })
            if resp.status_code == 200:
                body = resp.text
                # Extract Play Store links
                play_links = re.findall(r'(https?://play\.google\.com/store/apps/details\?id=[^\s"&]+)', body)
                intel.play_store_urls = list(set(play_links))[:3]
                # Extract App Store links
                apple_links = re.findall(r'(https?://apps\.apple\.com/[^\s"&]+)', body)
                intel.app_store_urls = list(set(apple_links))[:3]
                if intel.play_store_urls or intel.app_store_urls:
                    intel.is_mobile_first = True
    except Exception as e:
        logger.debug("Mobile app search failed for %s: %s", target_name, e)

    # 2. Check common API subdomain patterns
    api_prefixes = ["api", "api-v2", "api-v1", "mobile-api", "m", "app", "gateway", "graphql"]
    async with httpx.AsyncClient(timeout=8.0, verify=False, follow_redirects=True) as client:
        for prefix in api_prefixes:
            subdomain = f"{prefix}.{domain}"
            for scheme in ["https", "http"]:
                try:
                    resp = await client.head(f"{scheme}://{subdomain}", timeout=5)
                    if resp.status_code < 500:
                        intel.api_subdomains.append(subdomain)
                        intel.api_endpoints.append(f"{scheme}://{subdomain}")
                        break
                except Exception:
                    continue

    if intel.api_subdomains:
        logger.info("Discovered %d API subdomains for %s: %s",
                    len(intel.api_subdomains), domain, intel.api_subdomains)

    return intel


async def check_subdomain_waf(subdomains: List[str]) -> List[SubdomainWafInfo]:
    """Check which subdomains are behind WAF and which are not.

    Quick HTTP probe of each subdomain, check response headers for WAF signatures.
    Returns sorted: non-WAF subdomains first (easier targets).
    """
    import httpx

    results = []
    async with httpx.AsyncClient(timeout=8.0, verify=False, follow_redirects=True) as client:
        for subdomain in subdomains[:30]:  # Cap at 30
            info = SubdomainWafInfo(subdomain=subdomain)
            for scheme in ["https", "http"]:
                try:
                    resp = await client.head(f"{scheme}://{subdomain}", timeout=5)
                    info.reachable = True
                    info.status_code = resp.status_code
                    headers = dict(resp.headers)
                    # Check WAF signatures
                    if headers.get("cf-ray") or "cloudflare" in headers.get("server", "").lower():
                        info.waf_detected = True
                        info.waf_provider = "cloudflare"
                    elif "akamai" in headers.get("server", "").lower() or headers.get("x-akamai-transformed"):
                        info.waf_detected = True
                        info.waf_provider = "akamai"
                    elif headers.get("x-sucuri-id"):
                        info.waf_detected = True
                        info.waf_provider = "sucuri"
                    elif headers.get("x-cdn", "").lower() in ("incapsula", "imperva") or headers.get("x-iinfo"):
                        info.waf_detected = True
                        info.waf_provider = "imperva"
                    elif headers.get("x-amz-cf-id") or headers.get("x-amz-cf-pop"):
                        info.waf_detected = True
                        info.waf_provider = "cloudfront"
                    break
                except Exception:
                    continue
            results.append(info)

    # Sort: non-WAF first, then by status code
    results.sort(key=lambda r: (r.waf_detected, not r.reachable, r.status_code))
    return results


@dataclass
class RepoInfo:
    """Discovered source code repository."""
    url: str = ""
    name: str = ""
    default_branch: str = "main"
    is_public: bool = True
    size_mb: float = 0.0
    language: str = ""


async def discover_source_repos(target_name: str, domain: str) -> List[RepoInfo]:
    """Search for public source code repos related to a target.

    Strategy:
    1. Search GitHub for the target/organization name
    2. Check for exposed .git on the target
    """
    import httpx

    repos = []

    # 1. Search GitHub
    try:
        query = f'site:github.com "{target_name}" OR "{domain.split(".")[0]}"'
        url = f"https://html.duckduckgo.com/html/?q={query}"
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            resp = await client.get(url, headers={
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Chrome/120.0.0.0 Safari/537.36",
            })
            if resp.status_code == 200:
                # Extract GitHub repo URLs
                gh_urls = re.findall(r'https://github\.com/([a-zA-Z0-9_-]+/[a-zA-Z0-9_.-]+)', resp.text)
                seen = set()
                for gh_path in gh_urls[:10]:
                    if gh_path not in seen:
                        seen.add(gh_path)
                        repos.append(RepoInfo(
                            url=f"https://github.com/{gh_path}",
                            name=gh_path.split("/")[-1],
                        ))
    except Exception as e:
        logger.debug("GitHub search failed for %s: %s", target_name, e)

    # 2. Check for exposed .git on target
    try:
        async with httpx.AsyncClient(timeout=5.0, verify=False) as client:
            resp = await client.get(f"https://{domain}/.git/HEAD", timeout=5)
            if resp.status_code == 200 and "ref:" in resp.text:
                repos.append(RepoInfo(
                    url=f"https://{domain}/.git",
                    name=f"{domain}-exposed-git",
                    is_public=True,
                ))
                logger.warning("EXPOSED .git found on %s — high-priority SAST target!", domain)
    except Exception:
        pass

    return repos[:5]  # Cap at 5 repos
