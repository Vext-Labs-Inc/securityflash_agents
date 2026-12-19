"""
Tool contract registry for agentic orchestration.

Defines deterministic input/output schemas and runner mappings.
"""
from dataclasses import dataclass
from typing import Any, Dict, Callable, List, Tuple, Optional


@dataclass
class ToolContract:
    name: str
    runner: str
    version: str
    description: str
    input_schema: Dict[str, Any]
    output_schema: Dict[str, Any]
    timeout_sec: int
    allowlist_fields: List[str]
    build_runner_input: Callable[[Dict[str, Any]], Dict[str, Any]]

    def validate_input(self, payload: Dict[str, Any]) -> Tuple[bool, str]:
        required = self.input_schema.get("required", [])
        properties = self.input_schema.get("properties", {})

        for key in required:
            if key not in payload:
                return False, f"Missing required field: {key}"

        for key, spec in properties.items():
            if key not in payload:
                continue
            expected = spec.get("type")
            if not _validate_type(payload[key], expected):
                return False, f"Invalid type for {key}: expected {expected}"

        return True, "ok"


def _validate_type(value: Any, expected: Optional[str]) -> bool:
    if expected is None:
        return True
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int)
    if expected == "number":
        return isinstance(value, (int, float))
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return True


def _build_subfinder_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    target = payload.get("target")
    return {
        "tool": "subfinder",
        "arguments": {"domain": target},
        "target": target,
    }


def _build_amass_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    target = payload.get("target")
    return {
        "tool": "amass",
        "arguments": {"domain": target},
        "target": target,
    }


def _build_httpx_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    target = payload.get("target")
    timeout = payload.get("timeout", 30)
    return {
        "tool": "httpx",
        "arguments": {"url": target, "timeout": timeout},
        "target": target,
    }


def _build_nmap_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    target = payload.get("target")
    return {
        "tool": "nmap",
        "arguments": {"target": target, "ports": payload.get("ports")},
        "target": target,
    }


def _build_nuclei_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    target = payload.get("target")
    return {
        "tool": "nuclei",
        "arguments": {
            "target": target,
            "severity": payload.get("severity", "low,medium,high,critical"),
            "templates": payload.get("templates", []),
        },
        "target": target,
    }


def _build_sqlmap_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    target = payload.get("target")
    result = {
        "tool": "sqlmap",
        "arguments": {
            "url": target,
            "level": payload.get("level", 1),
            "risk": payload.get("risk", 1),
        },
        "target": target,
    }
    # Pass through exploitation params for CTF flag extraction
    if payload.get("extra_flags"):
        result["arguments"]["extra_flags"] = payload["extra_flags"]
    if payload.get("exploitation_mode"):
        result["arguments"]["exploitation_mode"] = payload["exploitation_mode"]
    return result


def _build_nikto_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    target = payload.get("target")
    return {
        "tool": "nikto",
        "arguments": {"target": target, "port": payload.get("port")},
        "target": target,
    }


def _build_wpscan_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    target = payload.get("target")
    return {
        "tool": "wpscan",
        "arguments": {
            "target": target,
            "enumerate": payload.get("enumerate", "vp,vt,u"),
        },
        "target": target,
    }


def _build_sslyze_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    target = payload.get("target")
    return {
        "tool": "sslyze",
        "arguments": {"target": target},
        "target": target,
    }


def _build_testssl_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    target = payload.get("target")
    return {
        "tool": "testssl",
        "arguments": {"target": target},
        "target": target,
    }


def _build_hakrawler_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    target = payload.get("target")
    return {
        "tool": "hakrawler",
        "arguments": {"target": target, "depth": payload.get("depth", 2)},
        "target": target,
    }


def _build_gau_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    target = payload.get("target")
    return {
        "tool": "gau",
        "arguments": {"target": target},
        "target": target,
    }


def _build_gospider_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    target = payload.get("target")
    return {
        "tool": "gospider",
        "arguments": {"target": target, "depth": payload.get("depth", 2)},
        "target": target,
    }


def _build_waybackurls_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    target = payload.get("target")
    return {
        "tool": "waybackurls",
        "arguments": {"target": target},
        "target": target,
    }


def _build_paramspider_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    target = payload.get("target")
    return {
        "tool": "paramspider",
        "arguments": {"target": target},
        "target": target,
    }


def _build_arjun_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    target = payload.get("target")
    return {
        "tool": "arjun",
        "arguments": {"target": target, "method": payload.get("method", "GET")},
        "target": target,
    }


def _build_masscan_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    target = payload.get("target")
    return {
        "tool": "masscan",
        "arguments": {
            "target": target,
            "ports": payload.get("ports", "80,443,8080,8443"),
            "rate": payload.get("rate", 1000),
        },
        "target": target,
    }


def _build_naabu_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    target = payload.get("target")
    return {
        "tool": "naabu",
        "arguments": {"target": target, "ports": payload.get("ports", "top-100")},
        "target": target,
    }


def _build_gobuster_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    target = payload.get("target")
    return {
        "tool": "gobuster",
        "arguments": {
            "target": target,
            "mode": payload.get("mode", "dir"),
            "wordlist": payload.get("wordlist", "/usr/share/wordlists/dirb/common.txt"),
            "extensions": payload.get("extensions", "php,html,js,txt"),
        },
        "target": target,
    }


def _build_dirsearch_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    target = payload.get("target")
    return {
        "tool": "dirsearch",
        "arguments": {
            "target": target,
            "extensions": payload.get("extensions", "php,html,js,txt"),
        },
        "target": target,
    }


def _build_dnsx_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    target = payload.get("target")
    return {
        "tool": "dnsx",
        "arguments": {"target": target, "record_types": payload.get("record_types", ["A", "AAAA", "CNAME", "MX"])},
        "target": target,
    }


def _build_katana_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    target = payload.get("target")
    return {
        "tool": "katana",
        "arguments": {"target": target, "depth": payload.get("depth", 2)},
        "target": target,
    }


def _build_ffuf_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    target = payload.get("target")
    return {
        "tool": "ffuf",
        "arguments": {
            "target": target,
            "wordlist": payload.get("wordlist", "/usr/share/wordlists/dirb/common.txt"),
        },
        "target": target,
    }


# =============================================================================
# TOOL CONTRACTS
# Organized by tier:
#   TIER A - Auto-Approve: Safe reconnaissance, no exploitation potential
#   TIER B - Reviewer Approval: Active scanning, limited risk
#   TIER C - Senior Approval: Exploitation testing, higher risk
# =============================================================================

TOOL_CONTRACTS: Dict[str, ToolContract] = {
    "httpx": ToolContract(
        name="httpx",
        runner="httpx",
        version="1.3.8",
        description="Probe HTTP endpoints on allowlisted targets.",
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string"},
                "timeout": {"type": "integer"},
            },
        },
        output_schema={
            "type": "object",
            "properties": {
                "status_code": {"type": "integer"},
                "content_length": {"type": "integer"},
            },
        },
        timeout_sec=60,
        allowlist_fields=["target"],
        build_runner_input=_build_httpx_input,
    ),
    "nuclei": ToolContract(
        name="nuclei",
        runner="nuclei",
        version="3.0.0",
        description="Safe vulnerability scanning using allowlisted templates.",
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string"},
                "severity": {"type": "string"},
                "templates": {"type": "array"},
            },
        },
        output_schema={
            "type": "object",
            "properties": {
                "findings": {"type": "array"},
            },
        },
        timeout_sec=300,
        allowlist_fields=["target"],
        build_runner_input=_build_nuclei_input,
    ),
    "sqlmap": ToolContract(
        name="sqlmap",
        runner="sqlmap",
        version="1.7.12",
        description="SQL injection testing in safe mode (signals required).",
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string"},
                "level": {"type": "integer"},
                "risk": {"type": "integer"},
            },
        },
        output_schema={
            "type": "object",
            "properties": {
                "vulnerable": {"type": "boolean"},
                "injection_points": {"type": "array"},
            },
        },
        timeout_sec=600,
        allowlist_fields=["target"],
        build_runner_input=_build_sqlmap_input,
    ),
    "nikto": ToolContract(
        name="nikto",
        runner="nikto",
        version="2.5.0",
        description="Web server misconfiguration checks.",
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string"},
                "port": {"type": "integer"},
            },
        },
        output_schema={
            "type": "object",
            "properties": {
                "findings": {"type": "array"},
            },
        },
        timeout_sec=300,
        allowlist_fields=["target"],
        build_runner_input=_build_nikto_input,
    ),
    "wpscan": ToolContract(
        name="wpscan",
        runner="wpscan",
        version="3.8.24",
        description="WordPress security scanning in safe mode.",
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string"},
                "enumerate": {"type": "string"},
            },
        },
        output_schema={
            "type": "object",
            "properties": {
                "findings": {"type": "array"},
            },
        },
        timeout_sec=300,
        allowlist_fields=["target"],
        build_runner_input=_build_wpscan_input,
    ),
    "amass": ToolContract(
        name="amass",
        runner="amass",
        version="4.2.0",
        description="Subdomain enumeration using amass.",
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string"},
            },
        },
        output_schema={
            "type": "object",
            "properties": {
                "subdomains": {"type": "array"},
                "count": {"type": "integer"},
            },
        },
        timeout_sec=180,
        allowlist_fields=["target"],
        build_runner_input=_build_amass_input,
    ),
    "gospider": ToolContract(
        name="gospider",
        runner="gospider",
        version="1.1.6",
        description="Crawl and extract endpoints (including JavaScript).",
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string"},
                "depth": {"type": "integer"},
            },
        },
        output_schema={
            "type": "object",
            "properties": {
                "urls": {"type": "array"},
            },
        },
        timeout_sec=300,
        allowlist_fields=["target"],
        build_runner_input=_build_gospider_input,
    ),
    "hakrawler": ToolContract(
        name="hakrawler",
        runner="hakrawler",
        version="2.0.0",
        description="Discover endpoints by crawling.",
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string"},
                "depth": {"type": "integer"},
            },
        },
        output_schema={
            "type": "object",
            "properties": {
                "urls": {"type": "array"},
            },
        },
        timeout_sec=180,
        allowlist_fields=["target"],
        build_runner_input=_build_hakrawler_input,
    ),
    "gau": ToolContract(
        name="gau",
        runner="gau",
        version="2.1.2",
        description="Fetch URLs from web archives.",
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string"},
            },
        },
        output_schema={
            "type": "object",
            "properties": {
                "urls": {"type": "array"},
            },
        },
        timeout_sec=120,
        allowlist_fields=["target"],
        build_runner_input=_build_gau_input,
    ),
    "waybackurls": ToolContract(
        name="waybackurls",
        runner="waybackurls",
        version="1.0.0",
        description="Fetch URLs from the Wayback Machine.",
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string"},
            },
        },
        output_schema={
            "type": "object",
            "properties": {
                "urls": {"type": "array"},
            },
        },
        timeout_sec=120,
        allowlist_fields=["target"],
        build_runner_input=_build_waybackurls_input,
    ),
    "paramspider": ToolContract(
        name="paramspider",
        runner="paramspider",
        version="1.0.0",
        description="Discover parameterized URLs for a target.",
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string"},
            },
        },
        output_schema={
            "type": "object",
            "properties": {
                "parameters": {"type": "array"},
            },
        },
        timeout_sec=180,
        allowlist_fields=["target"],
        build_runner_input=_build_paramspider_input,
    ),
    "arjun": ToolContract(
        name="arjun",
        runner="arjun",
        version="2.2.0",
        description="Discover parameters for endpoints safely.",
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string"},
                "method": {"type": "string"},
            },
        },
        output_schema={
            "type": "object",
            "properties": {
                "parameters": {"type": "array"},
            },
        },
        timeout_sec=180,
        allowlist_fields=["target"],
        build_runner_input=_build_arjun_input,
    ),
    "masscan": ToolContract(
        name="masscan",
        runner="masscan",
        version="1.3.2",
        description="Fast port scanning with safe rate limits.",
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string"},
                "ports": {"type": "string"},
                "rate": {"type": "integer"},
            },
        },
        output_schema={
            "type": "object",
            "properties": {
                "open_ports": {"type": "array"},
            },
        },
        timeout_sec=180,
        allowlist_fields=["target"],
        build_runner_input=_build_masscan_input,
    ),
    "testssl": ToolContract(
        name="testssl",
        runner="testssl",
        version="3.0.8",
        description="Comprehensive SSL/TLS testing with testssl.sh.",
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string"},
            },
        },
        output_schema={
            "type": "object",
            "properties": {
                "findings": {"type": "array"},
            },
        },
        timeout_sec=300,
        allowlist_fields=["target"],
        build_runner_input=_build_testssl_input,
    ),
    "sslyze": ToolContract(
        name="sslyze",
        runner="sslyze",
        version="5.0.6",
        description="Analyze SSL/TLS configuration.",
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string"},
            },
        },
        output_schema={
            "type": "object",
            "properties": {
                "certificate": {"type": "object"},
                "protocols": {"type": "array"},
                "vulnerabilities": {"type": "array"},
            },
        },
        timeout_sec=120,
        allowlist_fields=["target"],
        build_runner_input=_build_sslyze_input,
    ),
    "browser_agent": ToolContract(
        name="browser_agent",
        runner="browser_agent",
        version="1.0.0",
        description="Evidence-first browser agent for mapping and capture.",
        input_schema={
            "type": "object",
            "required": ["start_url", "goal"],
            "properties": {
                "start_url": {"type": "string"},
                "goal": {"type": "string"},
                "max_iterations": {"type": "integer"},
            },
        },
        output_schema={
            "type": "object",
            "properties": {
                "findings": {"type": "array"},
                "screenshots_count": {"type": "integer"},
                "iterations": {"type": "integer"},
            },
        },
        timeout_sec=600,
        allowlist_fields=["start_url"],
        build_runner_input=lambda inp: inp,
    ),
}



def get_tool_contract(tool_name: str) -> Optional[ToolContract]:
    return TOOL_CONTRACTS.get(tool_name)


def extract_allowlist(scope: Any) -> List[str]:
    if not scope:
        return []

    # Parse JSON string if needed
    if isinstance(scope, str):
        try:
            import json
            scope = json.loads(scope)
        except (json.JSONDecodeError, TypeError):
            return []

    if not isinstance(scope, dict):
        return []

    # Handle multiple scope formats - check various keys
    targets = (
        scope.get("targets") or
        scope.get("allowed_domains") or
        scope.get("domains") or  # Direct domains list (common format)
        []
    )

    # Handle nested allowlist format: {'allowlist': {'domains': [...]}}
    allowlist_data = scope.get("allowlist")
    if allowlist_data:
        if isinstance(allowlist_data, dict):
            # Extract from nested domains list
            targets = allowlist_data.get("domains") or allowlist_data.get("targets") or []
        elif isinstance(allowlist_data, list):
            targets = allowlist_data

    allowlist: List[str] = []
    for target in targets:
        if isinstance(target, dict):
            value = target.get("value") or target.get("host") or target.get("domain")
            if value:
                allowlist.append(str(value))
        elif isinstance(target, str):
            allowlist.append(target)

    # Convert wildcards to base domains for tool targeting
    # e.g., "*.example.com" -> "example.com" so recon tools can enumerate subdomains
    processed: List[str] = []
    seen: set = set()
    for target in allowlist:
        # Strip wildcard prefix
        if target.startswith("*."):
            base_domain = target[2:]  # Remove "*."
        else:
            base_domain = target

        # Normalize: remove protocol if present
        if base_domain.startswith("http://"):
            base_domain = base_domain[7:]
        elif base_domain.startswith("https://"):
            base_domain = base_domain[8:]

        # Remove trailing slash
        base_domain = base_domain.rstrip("/")

        # Deduplicate
        if base_domain and base_domain not in seen:
            processed.append(base_domain)
            seen.add(base_domain)

    return processed


def prioritize_targets(targets: List[str], primary_target: Optional[str] = None) -> List[str]:
    """
    Prioritize targets for scanning order.

    Priority order:
    1. Primary target (main domain, e.g., example.com)
    2. www variant of primary target
    3. Login/auth pages (/login, /signin, /auth)
    4. App/API subdomains (app., api., portal.)
    5. Regular subdomains
    6. Infrastructure last (cpanel, mail, webmail, autodiscover, mx, ns)

    Args:
        targets: List of target URLs/domains
        primary_target: Optional primary target to prioritize (if known)

    Returns:
        Prioritized list of targets
    """
    if not targets:
        return []

    # Infer primary target if not provided
    if not primary_target:
        # Find the shortest domain (likely the main target)
        domains = [_normalize_target(t) for t in targets]
        domains = [d for d in domains if d]  # Filter empty
        if domains:
            # The root domain is usually the shortest
            primary_target = min(domains, key=lambda d: len(d.split(".")))

    # Infrastructure keywords to deprioritize
    infra_keywords = [
        "cpanel", "mail", "webmail", "autodiscover", "mx", "ns",
        "ftp", "smtp", "imap", "pop", "dns", "relay", "gateway",
        "admin", "whm", "plesk"
    ]

    # High-value keywords to prioritize
    high_value_keywords = ["app", "api", "portal", "dashboard", "admin", "staging", "dev"]

    def get_priority(target: str) -> tuple:
        """Return priority tuple (lower = higher priority)."""
        t_lower = target.lower()
        normalized = _normalize_target(target)

        # Priority 0: Primary target exact match
        if primary_target and (normalized == primary_target or normalized == f"www.{primary_target}"):
            return (0, len(target))

        # Priority 1: Login/auth pages
        if any(kw in t_lower for kw in ["/login", "/signin", "/auth", "/register", "/account"]):
            return (1, len(target))

        # Priority 2: App/API subdomains
        if any(normalized.startswith(f"{kw}.") for kw in high_value_keywords):
            return (2, len(target))

        # Priority 3: Regular subdomains
        is_infra = any(kw in normalized for kw in infra_keywords)
        if not is_infra:
            return (3, len(target))

        # Priority 4: Infrastructure (lowest priority)
        return (4, len(target))

    # Sort by priority
    return sorted(targets, key=get_priority)


def _normalize_target(target: str) -> str:
    """Extract hostname from a target string (URL, domain, or IP)."""
    if not target:
        return ""
    target = target.strip()
    # Strip scheme
    if target.startswith("http://"):
        target = target[len("http://"):]
    if target.startswith("https://"):
        target = target[len("https://"):]
    # Strip path, query, fragment — keep only hostname(:port)
    target = target.split("/")[0].split("#")[0].split("?")[0]
    # Strip port
    if ":" in target:
        target = target.split(":")[0]
    return target.lower()


def is_target_allowed(target: str, allowlist: List[str]) -> bool:
    if not target:
        return False
    normalized_target = _normalize_target(target)
    for allowed in allowlist:
        allowed_value = _normalize_target(allowed)
        if allowed_value.startswith("*."):
            suffix = allowed_value[2:]
            if normalized_target == suffix or normalized_target.endswith("." + suffix):
                return True
        if normalized_target == allowed_value:
            return True
        if normalized_target.endswith("." + allowed_value):
            return True
    return False


def validate_scope_for_tool(contract: ToolContract, payload: Dict[str, Any], scope: Dict[str, Any]) -> Tuple[bool, str]:
    allowlist = extract_allowlist(scope)
    if not allowlist:
        return False, "No allowlisted targets configured"

    for field in contract.allowlist_fields:
        target = payload.get(field)
        if not target:
            return False, f"Missing allowlisted field: {field}"
        if not is_target_allowed(str(target), allowlist):
            return False, f"Target out of allowlist: {target}"

    return True, "ok"
