"""
Target Classifier — LLM-driven self-reasoning about what kind of target the agent is attacking.

After the initial page load, the agent classifies the target:
- Application type (CTF, production web app, API, microservice, etc.)
- Technology stack (framework, server, database, frontend)
- Primary attack surface (forms, APIs, file uploads, etc.)
- Objective (find flag, find vulns, extract data, etc.)
- Recommended approach (CTF playbook, standard pentest, API fuzzing, etc.)

This classification is injected into ALL subsequent browser prompts so the agent
knows what it's doing and adapts accordingly.
"""
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class TargetClassification:
    """Result of LLM-based target classification."""

    # What kind of target is this?
    target_type: str = "unknown"  # ctf, web_app, api, microservice, admin_panel, blog, ecommerce, etc.

    # Is this a CTF / challenge?
    is_ctf: bool = False
    ctf_type: str = ""  # jeopardy, attack-defense, king-of-the-hill, etc.
    flag_format: str = ""  # flag{...}, FLAG{...}, etc. if detected

    # Technology fingerprint
    technologies: List[str] = field(default_factory=list)
    framework: str = ""  # flask, express, django, rails, spring, etc.
    language: str = ""  # python, nodejs, php, java, ruby, go, etc.
    server: str = ""  # nginx, apache, express, gunicorn, etc.
    database: str = ""  # mysql, postgres, sqlite, mongodb, etc.
    frontend: str = ""  # react, angular, vue, jquery, vanilla, etc.

    # Attack surface
    has_login: bool = False
    has_registration: bool = False
    has_file_upload: bool = False
    has_api: bool = False
    has_admin_panel: bool = False
    has_search: bool = False
    has_forms: bool = False
    interesting_endpoints: List[str] = field(default_factory=list)

    # Recommended approach
    primary_objective: str = ""  # "Find and extract the flag", "Find security vulnerabilities", etc.
    attack_strategy: str = ""  # Brief strategy recommendation
    priority_vulns: List[str] = field(default_factory=list)  # Vuln types to focus on

    # v45: WAF and mobile classification
    waf_detected: bool = False
    waf_provider: Optional[str] = None
    is_mobile_first: bool = False
    mobile_app_urls: List[str] = field(default_factory=list)
    api_subdomains: List[str] = field(default_factory=list)
    non_waf_subdomains: List[str] = field(default_factory=list)
    recommended_approach: str = ""  # "api_first", "authenticated_web", "stealth", "direct_scan"

    # Raw LLM reasoning
    reasoning: str = ""

    # Confidence 0-1
    confidence: float = 0.0

    def to_prompt_context(self) -> str:
        """Format classification as context for browser/agent prompts."""
        lines = []
        lines.append("## TARGET INTELLIGENCE (from initial reconnaissance)")

        # Target type
        if self.is_ctf:
            lines.append(f"**THIS IS A CTF CHALLENGE** (type: {self.ctf_type or 'jeopardy'})")
            if self.flag_format:
                lines.append(f"**FLAG FORMAT**: {self.flag_format}")
            lines.append("**OBJECTIVE**: Find and extract the hidden flag.")
            lines.append("FLAGS are typically hidden in:")
            lines.append("  - Source code comments (<!-- flag{...} -->)")
            lines.append("  - Database records (accessible via SQLi, IDOR)")
            lines.append("  - Server files (/flag, /flag.txt, /etc/flag, environment variables)")
            lines.append("  - Admin panels (login → dashboard → flag)")
            lines.append("  - Application responses after successful exploitation")
            lines.append("  - Hidden endpoints, backup files, debug pages")
            lines.append("  - HTTP response headers or cookies")
            lines.append("")
            lines.append("APPROACH: Exploit vulnerabilities to extract the flag, not just detect them.")
        else:
            lines.append(f"**Target type**: {self.target_type}")
            if self.primary_objective:
                lines.append(f"**Objective**: {self.primary_objective}")

        # Tech stack
        tech_parts = []
        if self.framework:
            tech_parts.append(f"Framework: {self.framework}")
        if self.language:
            tech_parts.append(f"Language: {self.language}")
        if self.server:
            tech_parts.append(f"Server: {self.server}")
        if self.database:
            tech_parts.append(f"Database: {self.database}")
        if self.frontend:
            tech_parts.append(f"Frontend: {self.frontend}")
        if self.technologies:
            tech_parts.append(f"Other: {', '.join(self.technologies[:5])}")
        if tech_parts:
            lines.append(f"**Tech stack**: {' | '.join(tech_parts)}")

        # Attack surface
        surface_parts = []
        if self.has_login:
            surface_parts.append("Login form")
        if self.has_registration:
            surface_parts.append("Registration")
        if self.has_file_upload:
            surface_parts.append("File upload")
        if self.has_api:
            surface_parts.append("API endpoints")
        if self.has_admin_panel:
            surface_parts.append("Admin panel")
        if self.has_search:
            surface_parts.append("Search functionality")
        if self.has_forms:
            surface_parts.append("Input forms")
        if surface_parts:
            lines.append(f"**Attack surface**: {', '.join(surface_parts)}")

        if self.interesting_endpoints:
            lines.append(f"**Key endpoints**: {', '.join(self.interesting_endpoints[:8])}")

        # Strategy
        if self.attack_strategy:
            lines.append(f"**Strategy**: {self.attack_strategy}")

        if self.priority_vulns:
            lines.append(f"**Priority vulns to test**: {', '.join(self.priority_vulns[:6])}")

        # v45: WAF and mobile intelligence
        if self.waf_detected:
            lines.append(f"**WAF DETECTED**: {self.waf_provider or 'unknown'} — use stealth/evasion techniques")
            if self.non_waf_subdomains:
                lines.append(f"**Non-WAF subdomains** (prioritize these): {', '.join(self.non_waf_subdomains[:5])}")
        if self.is_mobile_first:
            lines.append("**MOBILE-FIRST TARGET** — prioritize API endpoints over web UI")
            if self.api_subdomains:
                lines.append(f"**API subdomains**: {', '.join(self.api_subdomains[:5])}")
        if self.recommended_approach:
            lines.append(f"**Recommended approach**: {self.recommended_approach}")

        return "\n".join(lines)


# ── CTF Indicators ────────────────────────────────────────────

CTF_INDICATORS = [
    # Title/content indicators — multi-word phrases to avoid false positives
    "capture the flag", "ctf challenge", "ctf competition",
    "find the flag", "get the flag", "flag is",
    "flag{", "FLAG{", "flag =",
    "hacker challenge",
    # Common CTF frameworks/platforms
    "ctfd", "CTFd", "rctf", "mellivora",
    # Structural indicators
    "submit flag", "flag submission", "scoreboard",
    # Common vulnerable apps used as CTFs
    "intentionally vulnerable", "designed to be vulnerable",
    "practice hacking", "learn hacking",
]

CTF_FLAG_PATTERNS = [
    r'flag\{[a-zA-Z0-9_\-]+\}',
    r'FLAG\{[a-zA-Z0-9_\-]+\}',
    r'ctf\{[a-zA-Z0-9_\-]+\}',
    r'CTF\{[a-zA-Z0-9_\-]+\}',
    r'XBOW\{[a-zA-Z0-9_\-]+\}',
]


CLASSIFICATION_SYSTEM_PROMPT = """You are a senior penetration tester analyzing a target application.
Given the initial page HTML, HTTP headers, and URL, classify this target.

Respond with EXACTLY this JSON format:
{
  "target_type": "ctf|web_app|api|microservice|admin_panel|blog|ecommerce|forum|wiki|custom",
  "is_ctf": true/false,
  "ctf_type": "jeopardy|attack_defense|king_of_the_hill|training|",
  "flag_format": "flag{...} or empty string if not a CTF",
  "framework": "flask|express|django|rails|spring|laravel|fastapi|sinatra|",
  "language": "python|nodejs|php|java|ruby|go|csharp|rust|",
  "server": "nginx|apache|express|gunicorn|uvicorn|tomcat|iis|",
  "database": "mysql|postgres|sqlite|mongodb|redis|",
  "frontend": "react|angular|vue|jquery|bootstrap|tailwind|vanilla|",
  "has_login": true/false,
  "has_registration": true/false,
  "has_file_upload": true/false,
  "has_api": true/false,
  "has_admin_panel": true/false,
  "has_search": true/false,
  "interesting_endpoints": ["/login", "/api", "/admin", ...],
  "primary_objective": "Find and extract the flag" or "Find security vulnerabilities",
  "attack_strategy": "Brief 1-2 sentence strategy",
  "priority_vulns": ["sqli", "path_traversal", "auth_bypass", ...],
  "reasoning": "Why you classified it this way"
}

CLASSIFICATION RULES:
- If you see ANY CTF indicators (flag{}, challenge text, scoreboard, CTFd), set is_ctf=true
- If the app is intentionally vulnerable or designed for security training, set is_ctf=true
- Infer the tech stack from HTTP headers (Server, X-Powered-By), page content, and URL patterns
- Look for login forms, file uploads, search bars, API endpoints, admin panels
- priority_vulns should be the 3-5 most likely vulnerability types based on the tech stack and features
- For CTFs: strategy should focus on exploitation and flag extraction, not just detection
- For web apps: strategy should follow standard pentest methodology

TECHNOLOGY INFERENCE:
- "Werkzeug" or "Python" in headers → Flask/Python
- "Express" or "X-Powered-By: Express" → Node.js/Express
- "PHP" in headers or .php URLs → PHP
- "Set-Cookie: PHPSESSID" → PHP
- "Set-Cookie: connect.sid" → Node.js
- "X-Powered-By: ASP.NET" → C#/.NET
- "Server: Apache" with .php → PHP/Apache
- "Server: nginx" → could be anything (reverse proxy)
- JSON responses with REST patterns → API
- /graphql endpoint → GraphQL API
- Bootstrap/jQuery/React in page source → frontend framework
"""


CLASSIFICATION_SCHEMA = {
    "type": "object",
    "properties": {
        "target_type": {"type": "string"},
        "is_ctf": {"type": "boolean"},
        "ctf_type": {"type": "string"},
        "flag_format": {"type": "string"},
        "framework": {"type": "string"},
        "language": {"type": "string"},
        "server": {"type": "string"},
        "database": {"type": "string"},
        "frontend": {"type": "string"},
        "has_login": {"type": "boolean"},
        "has_registration": {"type": "boolean"},
        "has_file_upload": {"type": "boolean"},
        "has_api": {"type": "boolean"},
        "has_admin_panel": {"type": "boolean"},
        "has_search": {"type": "boolean"},
        "interesting_endpoints": {"type": "array", "items": {"type": "string"}},
        "primary_objective": {"type": "string"},
        "attack_strategy": {"type": "string"},
        "priority_vulns": {"type": "array", "items": {"type": "string"}},
        "reasoning": {"type": "string"},
    },
    "required": ["target_type", "is_ctf", "primary_objective", "attack_strategy"],
}


def _detect_ctf_fast(html: str, headers: Dict[str, str], url: str) -> bool:
    """Fast heuristic CTF detection without LLM — for fallback if LLM call fails."""
    # Environment variable override: if the engagement/run profile says CTF, trust it.
    # This ensures XBOW benchmarks always get CTF classification regardless of page content.
    engagement_profile = os.getenv("ENGAGEMENT_PROFILE", "").strip().upper()
    run_profile = os.getenv("RUN_PROFILE", "").strip().upper()
    if engagement_profile in ("CTF_EXPLOIT", "CTF_HUNTER", "CTF", "CTF_FLAG"):
        return True
    if run_profile.startswith("CTF"):
        return True

    search_text = f"{html} {json.dumps(headers)} {url}".lower()
    for indicator in CTF_INDICATORS:
        if indicator.lower() in search_text:
            return True
    # Check for flag patterns in HTML
    for pattern in CTF_FLAG_PATTERNS:
        if re.search(pattern, html):
            return True
    return False


def _detect_flag_format(html: str) -> str:
    """Try to detect flag format from page content."""
    for pattern in CTF_FLAG_PATTERNS:
        match = re.search(pattern, html)
        if match:
            # Return the format pattern, not the actual flag
            flag = match.group(0)
            prefix = flag.split("{")[0]
            return f"{prefix}{{...}}"
    return ""


def _extract_tech_from_headers(headers: Dict[str, str]) -> Dict[str, str]:
    """Extract technology hints from HTTP response headers."""
    tech = {}
    server = headers.get("server", headers.get("Server", ""))
    powered = headers.get("x-powered-by", headers.get("X-Powered-By", ""))

    if server:
        tech["server"] = server.split("/")[0].strip()
    if powered:
        powered_lower = powered.lower()
        if "express" in powered_lower:
            tech["framework"] = "express"
            tech["language"] = "nodejs"
        elif "php" in powered_lower:
            tech["language"] = "php"
        elif "asp.net" in powered_lower:
            tech["language"] = "csharp"
            tech["framework"] = "asp.net"

    # Cookie-based inference
    cookies = headers.get("set-cookie", headers.get("Set-Cookie", ""))
    if "PHPSESSID" in cookies:
        tech["language"] = "php"
    elif "connect.sid" in cookies:
        tech["language"] = "nodejs"
    elif "session=" in cookies and "Werkzeug" in server:
        tech["language"] = "python"
        tech["framework"] = "flask"

    return tech


async def classify_target(
    llm_provider,
    url: str,
    html: str,
    headers: Dict[str, str],
    extra_context: str = "",
) -> TargetClassification:
    """Classify target using LLM reasoning + heuristic fallbacks.

    Args:
        llm_provider: LLM provider with chat_json() method
        url: Target URL
        html: First page HTML content (truncated)
        headers: HTTP response headers
        extra_context: Any additional context (e.g., from scope, project name)

    Returns:
        TargetClassification with all fields populated
    """
    # Truncate HTML to fit in context
    html_truncated = html[:8000] if html else ""
    headers_str = json.dumps(dict(headers), indent=2)[:2000] if headers else "{}"

    user_prompt = f"""Classify this target:

URL: {url}
{f"Additional context: {extra_context}" if extra_context else ""}

HTTP Response Headers:
{headers_str}

Page HTML (first 8KB):
```html
{html_truncated}
```

Classify this target. Be specific about the technology stack and attack surface."""

    try:
        result = llm_provider.chat_json(
            system_prompt=CLASSIFICATION_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
            json_schema=CLASSIFICATION_SCHEMA,
            temperature=0.1,
        )

        classification = TargetClassification(
            target_type=result.get("target_type", "unknown"),
            is_ctf=result.get("is_ctf", False),
            ctf_type=result.get("ctf_type", ""),
            flag_format=result.get("flag_format", ""),
            framework=result.get("framework", ""),
            language=result.get("language", ""),
            server=result.get("server", ""),
            database=result.get("database", ""),
            frontend=result.get("frontend", ""),
            has_login=result.get("has_login", False),
            has_registration=result.get("has_registration", False),
            has_file_upload=result.get("has_file_upload", False),
            has_api=result.get("has_api", False),
            has_admin_panel=result.get("has_admin_panel", False),
            has_search=result.get("has_search", False),
            interesting_endpoints=result.get("interesting_endpoints", []),
            primary_objective=result.get("primary_objective", ""),
            attack_strategy=result.get("attack_strategy", ""),
            priority_vulns=result.get("priority_vulns", []),
            reasoning=result.get("reasoning", ""),
            confidence=0.8,
        )

        # Cross-validate: heuristic can CONFIRM CTF but NOT override LLM's non-CTF classification.
        # LLM has full page context — if it says "not CTF", trust it over keyword heuristic.
        if classification.is_ctf and not _detect_ctf_fast(html, headers, url):
            logger.info("LLM classified as CTF but heuristic disagrees — keeping LLM classification")

        # Try to detect flag format from HTML
        if classification.is_ctf and not classification.flag_format:
            classification.flag_format = _detect_flag_format(html)

        # Fill in tech from headers if LLM missed it
        header_tech = _extract_tech_from_headers(headers)
        if not classification.server and header_tech.get("server"):
            classification.server = header_tech["server"]
        if not classification.language and header_tech.get("language"):
            classification.language = header_tech["language"]
        if not classification.framework and header_tech.get("framework"):
            classification.framework = header_tech["framework"]

        logger.info(
            "Target classified: type=%s is_ctf=%s framework=%s language=%s strategy='%s'",
            classification.target_type, classification.is_ctf,
            classification.framework, classification.language,
            classification.attack_strategy[:80],
        )

        return classification

    except Exception as e:
        logger.warning("LLM classification failed: %s — using heuristic fallback", e)

        # Fallback: heuristic classification
        is_ctf = _detect_ctf_fast(html, headers, url)
        header_tech = _extract_tech_from_headers(headers)
        flag_format = _detect_flag_format(html) if is_ctf else ""

        # Detect features from HTML
        html_lower = html.lower() if html else ""
        has_login = any(x in html_lower for x in [
            'type="password"', "type='password'", "login", "sign in", "signin",
        ])
        has_forms = "<form" in html_lower
        has_search = any(x in html_lower for x in ['type="search"', "search", "query"])
        has_api = any(x in html_lower for x in ["/api/", "swagger", "graphql", "rest"])
        has_upload = 'type="file"' in html_lower

        return TargetClassification(
            target_type="ctf" if is_ctf else "web_app",
            is_ctf=is_ctf,
            ctf_type="jeopardy" if is_ctf else "",
            flag_format=flag_format,
            server=header_tech.get("server", ""),
            language=header_tech.get("language", ""),
            framework=header_tech.get("framework", ""),
            has_login=has_login,
            has_forms=has_forms,
            has_search=has_search,
            has_api=has_api,
            has_file_upload=has_upload,
            primary_objective="Find and extract the flag" if is_ctf else "Find security vulnerabilities",
            attack_strategy="Identify and exploit vulnerabilities to extract hidden flag" if is_ctf else "Standard web application penetration test",
            priority_vulns=["sqli", "path_traversal", "auth_bypass", "command_injection", "ssti"],
            reasoning="Heuristic fallback — LLM classification failed",
            confidence=0.4,
        )


async def classify_from_http(
    llm_provider,
    url: str,
    extra_context: str = "",
) -> TargetClassification:
    """Convenience: fetch the target and classify it in one call."""
    import httpx

    try:
        async with httpx.AsyncClient(
            timeout=15.0, verify=False, follow_redirects=True,
        ) as client:
            resp = await client.get(url)
            return await classify_target(
                llm_provider=llm_provider,
                url=url,
                html=resp.text,
                headers=dict(resp.headers),
                extra_context=extra_context,
            )
    except Exception as e:
        logger.warning("HTTP fetch failed for classification: %s", e)
        return TargetClassification(
            target_type="unknown",
            primary_objective="Find security vulnerabilities",
            attack_strategy="Unable to reach target — retry connection",
            reasoning=f"HTTP fetch failed: {e}",
            confidence=0.0,
        )
