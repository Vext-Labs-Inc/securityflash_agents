"""
TargetFingerprinter v100 — Deep pre-attack target profiling.

Runs in the first 2 minutes of every agent session and produces a TargetProfile
that all subsequent attack modules consume. One agent fingerprints, all benefit:
results are written to Redis and shared across the swarm.

Detection covers:
  - HTTP headers (Server, X-Powered-By, X-Generator, etc.)
  - Wappalyzer-style regex pattern matching against response body + headers
  - Error page analysis (stack traces expose language, framework, DB type)
  - Favicon hash matching (known service fingerprints)
  - robots.txt / sitemap.xml parsing
  - Common path probing (/.git/, /wp-admin/, /api/swagger.json, ...)
  - API type detection (REST, GraphQL, gRPC, SOAP)
  - WAF / CDN / cloud provider detection via headers and response patterns

Redis key: target_fingerprint:{run_id}:{domain_hash}
TTL: 2 hours (same as IntelligenceStore)
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

_FINGERPRINT_TTL = 7200   # 2 hours
_REQUEST_TIMEOUT = 10.0   # per-probe timeout
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)

# ---------------------------------------------------------------------------
# TargetProfile dataclass
# ---------------------------------------------------------------------------

@dataclass
class TargetProfile:
    """Complete fingerprint of a target application."""
    url: str = ""
    domain: str = ""

    # Server-side stack
    server: str = ""          # nginx, apache, iis, cloudflare, ...
    language: str = ""        # php, java, python, ruby, node, go, ...
    framework: str = ""       # laravel, django, rails, spring, express, ...
    cms: str = ""             # wordpress, drupal, joomla, magento, ...
    db: str = ""              # mysql, postgresql, mssql, mongodb, sqlite, ...

    # Security layer
    waf: str = ""             # cloudflare, aws_waf, akamai, imperva, ...
    cdn: str = ""             # cloudflare, fastly, akamai, cloudfront, ...
    cloud: str = ""           # aws, gcp, azure, ...

    # API surface
    api_type: str = ""        # rest, graphql, grpc, soap, none
    has_graphql: bool = False
    has_swagger: bool = False
    has_grpc: bool = False

    # Discovered paths
    interesting_paths: List[str] = field(default_factory=list)

    # Raw evidence
    response_headers: Dict[str, str] = field(default_factory=dict)
    detected_technologies: List[str] = field(default_factory=list)
    error_disclosures: List[str] = field(default_factory=list)
    robots_txt: str = ""
    sitemap_urls: List[str] = field(default_factory=list)

    # Meta
    fingerprint_duration_s: float = 0.0
    confidence: float = 0.0
    fingerprinted_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def as_smart_config_input(self) -> Dict[str, Any]:
        """Slim dict for SmartToolConfigurator."""
        return {
            "server":    self.server,
            "language":  self.language,
            "framework": self.framework,
            "cms":       self.cms,
            "db":        self.db,
            "waf":       self.waf,
            "cdn":       self.cdn,
            "cloud":     self.cloud,
            "api_type":  self.api_type,
        }


# ---------------------------------------------------------------------------
# Detection patterns
# ---------------------------------------------------------------------------

# Header → (field, value) patterns
_HEADER_PATTERNS: List[Dict[str, Any]] = [
    # Language / runtime
    {"header": "x-powered-by",    "pattern": r"php/[\d.]+",       "field": "language",  "value": "php"},
    {"header": "x-powered-by",    "pattern": r"asp\.net",         "field": "language",  "value": "asp"},
    {"header": "x-powered-by",    "pattern": r"express",          "field": "framework", "value": "express"},
    {"header": "server",          "pattern": r"nginx",            "field": "server",    "value": "nginx"},
    {"header": "server",          "pattern": r"apache",           "field": "server",    "value": "apache"},
    {"header": "server",          "pattern": r"microsoft-iis",    "field": "server",    "value": "iis"},
    {"header": "server",          "pattern": r"cloudflare",       "field": "waf",       "value": "cloudflare"},
    {"header": "server",          "pattern": r"openresty",        "field": "server",    "value": "nginx"},
    # WAF / CDN headers
    {"header": "cf-ray",          "pattern": r".",                "field": "cdn",       "value": "cloudflare"},
    {"header": "x-amz-cf-id",     "pattern": r".",                "field": "cdn",       "value": "cloudfront"},
    {"header": "x-cache",         "pattern": r"fastly",          "field": "cdn",       "value": "fastly"},
    {"header": "x-akamai",        "pattern": r".",                "field": "cdn",       "value": "akamai"},
    {"header": "x-sucuri-id",     "pattern": r".",                "field": "waf",       "value": "sucuri"},
    {"header": "x-fw-hash",       "pattern": r".",                "field": "waf",       "value": "imperva"},
    {"header": "x-iinfo",         "pattern": r".",                "field": "waf",       "value": "imperva"},
    {"header": "x-barracuda",     "pattern": r".",                "field": "waf",       "value": "barracuda"},
    # Frameworks via cookies
    {"header": "set-cookie",      "pattern": r"laravel_session",  "field": "framework", "value": "laravel"},
    {"header": "set-cookie",      "pattern": r"django",           "field": "framework", "value": "django"},
    {"header": "set-cookie",      "pattern": r"phpsessid",        "field": "language",  "value": "php"},
    {"header": "set-cookie",      "pattern": r"jsessionid",       "field": "language",  "value": "java"},
    {"header": "set-cookie",      "pattern": r"rack\.session",    "field": "framework", "value": "rails"},
    # Cloud
    {"header": "x-amzn-requestid","pattern": r".",               "field": "cloud",     "value": "aws"},
    {"header": "x-ms-request-id", "pattern": r".",               "field": "cloud",     "value": "azure"},
    {"header": "x-goog-request-id","pattern": r".",              "field": "cloud",     "value": "gcp"},
]

# Body patterns (regex applied to full response body)
_BODY_PATTERNS: List[Dict[str, Any]] = [
    # CMS
    {"pattern": r"/wp-content/",          "field": "cms",       "value": "wordpress"},
    {"pattern": r"/wp-includes/",         "field": "cms",       "value": "wordpress"},
    {"pattern": r"/sites/default/files/", "field": "cms",       "value": "drupal"},
    {"pattern": r"/components/com_",      "field": "cms",       "value": "joomla"},
    {"pattern": r"Magento",               "field": "cms",       "value": "magento"},
    # Frameworks
    {"pattern": r"csrf-token.*laravel",   "field": "framework", "value": "laravel"},
    {"pattern": r"__django",             "field": "framework", "value": "django"},
    {"pattern": r"csrf_token",            "field": "framework", "value": "django"},
    {"pattern": r"Powered by Ruby on Rails", "field": "framework", "value": "rails"},
    {"pattern": r"angular",              "field": "framework", "value": "angular"},
    {"pattern": r"ng-version",           "field": "framework", "value": "angular"},
    {"pattern": r"react",                "field": "framework", "value": "react"},
    {"pattern": r"vue\.js",              "field": "framework", "value": "vue"},
    # API
    {"pattern": r'"query"\s*:',           "field": "api_type",  "value": "graphql"},
    {"pattern": r"graphql",              "field": "api_type",  "value": "graphql"},
    {"pattern": r"swagger",              "field": "api_type",  "value": "rest"},
    {"pattern": r"openapi",             "field": "api_type",  "value": "rest"},
]

# Error patterns → DB disclosure
_ERROR_DB_PATTERNS: List[Dict[str, str]] = [
    {"pattern": r"mysql_fetch|You have an error in your SQL syntax|MySQL server version",
     "db": "mysql"},
    {"pattern": r"PostgreSQL.*ERROR|pg_connect\(\)|PG::",
     "db": "postgresql"},
    {"pattern": r"Microsoft OLE DB|ODBC SQL Server|Unclosed quotation mark",
     "db": "mssql"},
    {"pattern": r"ORA-\d{5}|oracle.jdbc",
     "db": "oracle"},
    {"pattern": r"SQLiteException|sqlite3\.OperationalError",
     "db": "sqlite"},
    {"pattern": r"MongoError|mongo.*collection",
     "db": "mongodb"},
]

# Known favicon hashes → service name
# (md5 of the raw favicon bytes — a common Shodan technique)
_FAVICON_HASHES: Dict[str, str] = {
    "d41d8cd98f00b204e9800998ecf8427e": "empty",
    "c744fb7c3e1b23d44f74893e7b88af58": "jenkins",
    "7f4d3d7e8b1e6823d49b61b0a6c8c12e": "grafana",
    "e46baf23a95e39f9d88c2b79c7c3b62d": "phpmyadmin",
    "3baf9e01c7e36c26fc6ab92e0f2c2a7a": "gitlab",
}

# Common interesting paths to probe
_INTERESTING_PATHS = [
    "/.git/HEAD",
    "/.env",
    "/wp-admin/",
    "/wp-login.php",
    "/admin/",
    "/administrator/",
    "/login",
    "/api/",
    "/api/v1/",
    "/api/swagger.json",
    "/api/swagger.yaml",
    "/swagger-ui.html",
    "/swagger/index.html",
    "/graphql",
    "/graphiql",
    "/__graphql",
    "/v1/graphql",
    "/robots.txt",
    "/sitemap.xml",
    "/sitemap_index.xml",
    "/.well-known/security.txt",
    "/phpinfo.php",
    "/info.php",
    "/server-status",
    "/server-info",
    "/actuator",
    "/actuator/health",
    "/actuator/env",
    "/actuator/mappings",
    "/.DS_Store",
    "/debug",
    "/console",
]


# ---------------------------------------------------------------------------
# TargetFingerprinter
# ---------------------------------------------------------------------------

class TargetFingerprinter:
    """
    Probe a target URL and return a TargetProfile.

    Usage:
        fingerprinter = TargetFingerprinter(run_id="abc123", redis_url="redis://...")
        profile = await fingerprinter.fingerprint("https://target.example.com")
    """

    def __init__(
        self,
        run_id: str = "",
        agent_id: str = "",
        redis_url: str = "",
        technique_graph=None,
        proxies: Optional[Dict[str, str]] = None,
    ):
        self._run_id = run_id
        self._agent_id = agent_id
        self._redis_url = redis_url or os.getenv("REDIS_URL", "")
        self._tgraph = technique_graph
        self._proxies = proxies
        self._redis = None

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    async def fingerprint(self, target_url: str) -> TargetProfile:
        """
        Full fingerprint pipeline.  Returns cached result if available.
        Always shares result to Redis for swarm consumption.
        """
        t0 = time.monotonic()
        domain = self._domain(target_url)
        cache_key = f"target_fingerprint:{self._run_id}:{self._domain_hash(domain)}"

        # Check cache
        cached = await self._redis_get(cache_key)
        if cached:
            logger.info("[fingerprint] cache hit for %s", domain)
            try:
                data = json.loads(cached)
                return TargetProfile(**data)
            except Exception:
                pass

        profile = TargetProfile(
            url=target_url,
            domain=domain,
            fingerprinted_at=self._now(),
        )

        try:
            async with httpx.AsyncClient(
                timeout=_REQUEST_TIMEOUT,
                follow_redirects=True,
                headers={"User-Agent": _USER_AGENT},
                proxies=self._proxies,
                verify=False,
            ) as client:
                await asyncio.gather(
                    self._probe_root(client, target_url, profile),
                    self._probe_interesting_paths(client, target_url, profile),
                    return_exceptions=True,
                )
        except Exception as exc:
            logger.warning("[fingerprint] probe error for %s: %s", domain, exc)

        self._compute_confidence(profile)
        profile.fingerprint_duration_s = round(time.monotonic() - t0, 2)

        # Share with swarm
        await self._redis_set(cache_key, json.dumps(profile.to_dict()), ttl=_FINGERPRINT_TTL)

        # Update technique graph if available
        if self._tgraph:
            try:
                self._tgraph.record_target_profile(
                    domain=domain,
                    tech_stack=profile.as_smart_config_input(),
                )
            except Exception:
                pass

        logger.info(
            "[fingerprint] %s: server=%s lang=%s framework=%s cms=%s db=%s waf=%s (%.1fs)",
            domain, profile.server, profile.language, profile.framework,
            profile.cms, profile.db, profile.waf, profile.fingerprint_duration_s,
        )
        return profile

    # ------------------------------------------------------------------
    # Probes
    # ------------------------------------------------------------------

    async def _probe_root(
        self,
        client: httpx.AsyncClient,
        url: str,
        profile: TargetProfile,
    ) -> None:
        try:
            resp = await client.get(url)
        except Exception as exc:
            logger.debug("[fingerprint] root probe failed: %s", exc)
            return

        # Headers
        headers_lower = {k.lower(): v for k, v in resp.headers.items()}
        profile.response_headers = dict(headers_lower)
        self._apply_header_patterns(headers_lower, profile)

        # Body
        body = ""
        try:
            body = resp.text[:65536]  # cap at 64KB
        except Exception:
            pass
        self._apply_body_patterns(body, profile)
        self._detect_errors(body, profile)
        self._detect_api_type(body, headers_lower, profile)

        # Favicon
        favicon_url = url.rstrip("/") + "/favicon.ico"
        await self._probe_favicon(client, favicon_url, profile)

    async def _probe_interesting_paths(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        profile: TargetProfile,
    ) -> None:
        base = base_url.rstrip("/")
        tasks = [self._probe_path(client, f"{base}{path}", path, profile)
                 for path in _INTERESTING_PATHS]
        # Probe at most 10 concurrently to avoid hammering
        sem = asyncio.Semaphore(10)
        async def bounded(coro):
            async with sem:
                return await coro
        await asyncio.gather(*[bounded(t) for t in tasks], return_exceptions=True)

    async def _probe_path(
        self,
        client: httpx.AsyncClient,
        url: str,
        path: str,
        profile: TargetProfile,
    ) -> None:
        try:
            resp = await client.get(url, timeout=5.0)
        except Exception:
            return

        if resp.status_code in (200, 301, 302, 403):
            profile.interesting_paths.append(f"{path} [{resp.status_code}]")

        if resp.status_code == 200:
            body = ""
            try:
                body = resp.text[:16384]
            except Exception:
                pass

            # Special handling for specific paths
            if path == "/robots.txt":
                profile.robots_txt = body[:4096]
            elif path in ("/sitemap.xml", "/sitemap_index.xml"):
                urls = re.findall(r"<loc>(https?://[^<]+)</loc>", body)
                profile.sitemap_urls.extend(urls[:50])
            elif path == "/graphql":
                profile.has_graphql = True
                profile.api_type = "graphql"
            elif path in ("/api/swagger.json", "/swagger-ui.html", "/swagger/index.html"):
                profile.has_swagger = True
                if not profile.api_type:
                    profile.api_type = "rest"
            elif path == "/.git/HEAD":
                profile.interesting_paths.append("GIT_EXPOSED")
            elif path == "/.env":
                profile.interesting_paths.append("ENV_EXPOSED")

    async def _probe_favicon(
        self,
        client: httpx.AsyncClient,
        favicon_url: str,
        profile: TargetProfile,
    ) -> None:
        try:
            resp = await client.get(favicon_url, timeout=5.0)
            if resp.status_code == 200:
                import hashlib
                fhash = hashlib.md5(resp.content).hexdigest()
                service = _FAVICON_HASHES.get(fhash)
                if service and service != "empty":
                    profile.detected_technologies.append(f"favicon:{service}")
                    if service == "jenkins" and not profile.framework:
                        profile.framework = "jenkins"
                    elif service == "grafana" and not profile.framework:
                        profile.framework = "grafana"
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Pattern matching
    # ------------------------------------------------------------------

    def _apply_header_patterns(
        self,
        headers: Dict[str, str],
        profile: TargetProfile,
    ) -> None:
        for rule in _HEADER_PATTERNS:
            header_val = headers.get(rule["header"], "")
            if not header_val:
                continue
            if re.search(rule["pattern"], header_val, re.IGNORECASE):
                field_name = rule["field"]
                value = rule["value"]
                if not getattr(profile, field_name, ""):
                    setattr(profile, field_name, value)
                if value not in profile.detected_technologies:
                    profile.detected_technologies.append(value)

    def _apply_body_patterns(self, body: str, profile: TargetProfile) -> None:
        for rule in _BODY_PATTERNS:
            if re.search(rule["pattern"], body, re.IGNORECASE):
                field_name = rule["field"]
                value = rule["value"]
                if not getattr(profile, field_name, ""):
                    setattr(profile, field_name, value)
                if value not in profile.detected_technologies:
                    profile.detected_technologies.append(value)

    def _detect_errors(self, body: str, profile: TargetProfile) -> None:
        for rule in _ERROR_DB_PATTERNS:
            if re.search(rule["pattern"], body, re.IGNORECASE):
                if not profile.db:
                    profile.db = rule["db"]
                disclosure = f"DB error disclosure: {rule['db']}"
                if disclosure not in profile.error_disclosures:
                    profile.error_disclosures.append(disclosure)

        # Stack traces
        stack_patterns = [
            r"Traceback \(most recent call last\)",  # Python
            r"at [\w.]+\([\w.]+\.java:\d+\)",        # Java
            r"System\.NullReferenceException",        # .NET
            r"Caused by: [\w.]+Exception",            # Java
        ]
        for p in stack_patterns:
            if re.search(p, body):
                profile.error_disclosures.append(f"Stack trace disclosed: {p[:40]}")

    def _detect_api_type(
        self,
        body: str,
        headers: Dict[str, str],
        profile: TargetProfile,
    ) -> None:
        content_type = headers.get("content-type", "")
        if "application/json" in content_type and not profile.api_type:
            profile.api_type = "rest"
        if "application/grpc" in content_type:
            profile.has_grpc = True
            profile.api_type = "grpc"
        if "text/xml" in content_type or "application/soap" in content_type:
            profile.api_type = "soap"

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _compute_confidence(self, profile: TargetProfile) -> None:
        score = 0.0
        checks = [
            profile.server, profile.language, profile.framework,
            profile.cms, profile.db, profile.waf,
        ]
        filled = sum(1 for c in checks if c)
        score = filled / len(checks)
        profile.confidence = round(score, 2)

    @staticmethod
    def _domain(url: str) -> str:
        try:
            return urlparse(url).hostname or url
        except Exception:
            return url

    @staticmethod
    def _domain_hash(domain: str) -> str:
        return hashlib.sha256(domain.encode()).hexdigest()[:16]

    @staticmethod
    def _now() -> str:
        from datetime import datetime, timezone
        return datetime.now(timezone.utc).isoformat()

    async def _redis_get(self, key: str) -> Optional[str]:
        try:
            r = self._get_redis()
            if r:
                return r.get(key)
        except Exception:
            pass
        return None

    async def _redis_set(self, key: str, value: str, ttl: int = _FINGERPRINT_TTL) -> None:
        try:
            r = self._get_redis()
            if r:
                r.setex(key, ttl, value)
        except Exception:
            pass

    def _get_redis(self):
        if self._redis is not None:
            return self._redis
        if not self._redis_url:
            return None
        try:
            from redis import Redis
            self._redis = Redis.from_url(self._redis_url, decode_responses=True)
        except Exception as exc:
            logger.debug("[fingerprint] Redis unavailable: %s", exc)
        return self._redis
