"""
Tool Registry for SecurityFlash Worker

Defines available tools, their specifications, and safety controls.
NeuroSploit-like structure with explicit tool specs and runners.
"""
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass
from enum import Enum


class ApprovalTier(str, Enum):
    """Approval tier for tool usage."""
    A = "A"  # Auto-approve (safe reconnaissance)
    B = "B"  # Requires reviewer approval
    C = "C"  # Requires senior approval


@dataclass
class ToolSpec:
    """Tool specification with safety controls."""
    name: str
    version: str
    tier: ApprovalTier
    description: str
    allowed_args: List[str]  # Allowed argument patterns (flags)
    max_runtime_sec: int
    output_cap_kb: int
    image_tag: str
    requires_scope_validation: bool = True
    manual_only: bool = False  # Phase 2/3: If True, worker MUST refuse execution
    evidence_required: Optional[List[str]] = None  # Required evidence types for validation
    risk_notes: Optional[str] = None  # Safety warnings for high-risk tools


# Tool Registry - SAFE RECON ONLY
TOOL_REGISTRY: Dict[str, ToolSpec] = {
    "httpx": ToolSpec(
        name="httpx",
        version="1.3.8",
        tier=ApprovalTier.A,
        description="HTTP probe for active hosts (ProjectDiscovery httpx)",
        allowed_args=["-method", "--method", "-m", "-timeout", "-follow-redirects", "-silent", "-status-code", "-title", "-no-color"],
        max_runtime_sec=60,
        output_cap_kb=100,
        image_tag="securityflash-tool-httpx:local",
        requires_scope_validation=True
    ),
    "nmap": ToolSpec(
        name="nmap",
        version="7.94",
        tier=ApprovalTier.A,
        description="Network scanner (safe flags only, greppable output to /work)",
        allowed_args=["-sV", "-O", "-p", "-A", "-Pn", "-oG", "--open", "-T4", "-T3", "-T2", "-T1", "-T0"],
        max_runtime_sec=300,  # 5 minutes max
        output_cap_kb=500,
        image_tag="securityflash-tool-nmap:local",
        requires_scope_validation=True
    ),
    "subfinder": ToolSpec(
        name="subfinder",
        version="2.6.0",
        tier=ApprovalTier.A,
        description="Subdomain enumeration tool",
        allowed_args=["-timeout", "-silent"],
        max_runtime_sec=120,
        output_cap_kb=200,
        image_tag="securityflash-tool-subfinder:local",
        requires_scope_validation=True
    ),
    "dnsx": ToolSpec(
        name="dnsx",
        version="1.1.0",
        tier=ApprovalTier.A,
        description="DNS resolution and enumeration",
        allowed_args=["-r", "-timeout", "-silent"],
        max_runtime_sec=60,
        output_cap_kb=100,
        image_tag="securityflash-tool-dnsx:local",
        requires_scope_validation=True
    ),
    "katana": ToolSpec(
        name="katana",
        version="1.1.0",
        tier=ApprovalTier.A,
        description="Web crawler for URL discovery",
        allowed_args=["-d", "-depth", "-timeout", "-silent"],
        max_runtime_sec=180,
        output_cap_kb=500,
        image_tag="securityflash-tool-katana:local",
        requires_scope_validation=True
    ),
    "ffuf": ToolSpec(
        name="ffuf",
        version="2.1.0",
        tier=ApprovalTier.A,
        description="Fast web fuzzer (safe recon-only mode)",
        allowed_args=["-w", "-mc", "-fc", "-fs", "-t", "-timeout"],
        max_runtime_sec=180,
        output_cap_kb=500,
        image_tag="securityflash-tool-ffuf:local",
        requires_scope_validation=True
    ),
    "neurosploit": ToolSpec(
        name="neurosploit",
        version="2.0.0",
        tier=ApprovalTier.B,
        description="NeuroSploit AI-powered penetration testing framework (full scan)",
        allowed_args=["--recon", "--target", "--scan", "--quick-scan", "-r", "--agent-role", "--llm-profile"],
        max_runtime_sec=600,
        output_cap_kb=1000,
        image_tag="securityflash-tool-neurosploit:local",
        requires_scope_validation=True,
        manual_only=False,
        risk_notes="AI-powered framework - requires careful review of generated actions"
    ),
    "neurosploit_recon": ToolSpec(
        name="neurosploit_recon",
        version="2.0.0",
        tier=ApprovalTier.A,
        description="NeuroSploit full reconnaissance (OSINT, subdomains, DNS)",
        allowed_args=["--recon", "--target", "recon_type"],
        max_runtime_sec=600,
        output_cap_kb=1000,
        image_tag="securityflash-tool-neurosploit:local",
        requires_scope_validation=True
    ),
    "neurosploit_osint": ToolSpec(
        name="neurosploit_osint",
        version="2.0.0",
        tier=ApprovalTier.A,
        description="NeuroSploit OSINT Collector - IP resolution, tech detection, email patterns",
        allowed_args=["--target"],
        max_runtime_sec=300,
        output_cap_kb=500,
        image_tag="securityflash-tool-neurosploit:local",
        requires_scope_validation=True
    ),
    "neurosploit_subdomain": ToolSpec(
        name="neurosploit_subdomain",
        version="2.0.0",
        tier=ApprovalTier.A,
        description="NeuroSploit Subdomain Finder - CT logs and DNS brute-force",
        allowed_args=["--target"],
        max_runtime_sec=300,
        output_cap_kb=500,
        image_tag="securityflash-tool-neurosploit:local",
        requires_scope_validation=True
    ),
    "neurosploit_dns": ToolSpec(
        name="neurosploit_dns",
        version="2.0.0",
        tier=ApprovalTier.A,
        description="NeuroSploit DNS Enumerator - A, AAAA, MX, NS, TXT, CNAME records",
        allowed_args=["--target"],
        max_runtime_sec=180,
        output_cap_kb=300,
        image_tag="securityflash-tool-neurosploit:local",
        requires_scope_validation=True
    ),
    "sqlmap": ToolSpec(
        name="sqlmap",
        version="1.8",
        tier=ApprovalTier.B,
        description="SQL injection detection and exploitation tool",
        allowed_args=["-u", "--url", "--data", "--cookie", "--level", "--risk", "--technique", "-p", "-D", "-T", "-C", "--dump", "--batch", "--threads", "--random-agent"],
        max_runtime_sec=600,
        output_cap_kb=1000,
        image_tag="securityflash-tool-sqlmap:local",
        requires_scope_validation=True,
        risk_notes="SQL injection testing - can trigger WAFs and IDSs"
    ),
    "nikto": ToolSpec(
        name="nikto",
        version="2.5.0",
        tier=ApprovalTier.B,
        description="Web vulnerability scanner for server misconfigurations",
        allowed_args=["-host", "-h", "-port", "-p", "-ssl", "-Tuning", "-T", "-Format", "-F", "-maxtime", "-useragent"],
        max_runtime_sec=900,
        output_cap_kb=1000,
        image_tag="securityflash-tool-nikto:local",
        requires_scope_validation=True,
        risk_notes="Active web scanning - generates significant traffic"
    ),
    "wpscan": ToolSpec(
        name="wpscan",
        version="3.8.25",
        tier=ApprovalTier.B,
        description="WordPress security scanner",
        allowed_args=["--url", "-u", "--enumerate", "-e", "--detection-mode", "--api-token", "--format", "-f", "--random-user-agent"],
        max_runtime_sec=600,
        output_cap_kb=1000,
        image_tag="securityflash-tool-wpscan:local",
        requires_scope_validation=True,
        risk_notes="WordPress enumeration - may trigger WAF"
    ),
    "sslyze": ToolSpec(
        name="sslyze",
        version="5.2.0",
        tier=ApprovalTier.A,
        description="SSL/TLS security scanner",
        allowed_args=["--regular", "--certinfo", "--tlsv1_3", "--tlsv1_2", "--heartbleed", "--robot", "--json_out"],
        max_runtime_sec=300,
        output_cap_kb=500,
        image_tag="securityflash-tool-sslyze:local",
        requires_scope_validation=True
    ),
    "nuclei": ToolSpec(
        name="nuclei",
        version="3.1.0",
        tier=ApprovalTier.B,
        description="Template-based vulnerability scanner (5000+ templates)",
        allowed_args=["-u", "-target", "-t", "-templates", "-tags", "-severity", "-rate-limit", "-rl", "-json", "-jsonl", "-silent", "-no-interactsh"],
        max_runtime_sec=600,
        output_cap_kb=1000,
        image_tag="securityflash-tool-nuclei:local",
        requires_scope_validation=True,
        risk_notes="Template-based scanning - safe mode recommended"
    ),
    "masscan": ToolSpec(
        name="masscan",
        version="1.3.2",
        tier=ApprovalTier.B,
        description="Ultra-fast port scanner (asynchronous TCP/UDP scanning)",
        allowed_args=["-p", "--ports", "--rate", "--max-rate", "--exclude-ports", "--banners", "-oL", "-oJ", "-oX"],
        max_runtime_sec=600,
        output_cap_kb=2000,
        image_tag="securityflash-tool-masscan:local",
        requires_scope_validation=True,
        risk_notes="High-speed scanning - can generate significant network traffic"
    ),
    "amass": ToolSpec(
        name="amass",
        version="4.2.0",
        tier=ApprovalTier.A,
        description="OWASP Amass - Attack surface mapping and asset discovery",
        allowed_args=["intel", "enum", "-d", "-active", "-passive", "-brute", "-max-dns-queries", "-json", "-o", "-silent"],
        max_runtime_sec=1200,
        output_cap_kb=2000,
        image_tag="securityflash-tool-amass:local",
        requires_scope_validation=True
    ),
    "testssl": ToolSpec(
        name="testssl",
        version="3.0.8",
        tier=ApprovalTier.A,
        description="Comprehensive SSL/TLS testing (protocols, ciphers, vulnerabilities)",
        allowed_args=["-e", "-E", "-s", "-p", "-P", "-S", "-U", "-H", "-I", "-T", "--json", "--jsonfile", "--severity", "--fast"],
        max_runtime_sec=600,
        output_cap_kb=1000,
        image_tag="securityflash-tool-testssl:local",
        requires_scope_validation=True
    ),
    "hakrawler": ToolSpec(
        name="hakrawler",
        version="1.0",
        tier=ApprovalTier.A,
        description="Fast web crawler for endpoint and asset discovery",
        allowed_args=["-d", "-depth", "-s", "-subs", "-u", "-url", "-t", "-timeout", "-plain", "-json", "-js", "-wayback"],
        max_runtime_sec=300,
        output_cap_kb=1000,
        image_tag="securityflash-tool-hakrawler:local",
        requires_scope_validation=True
    ),
    "gau": ToolSpec(
        name="gau",
        version="2.2.1",
        tier=ApprovalTier.A,
        description="GetAllUrls - Fetch known URLs from Wayback Machine, Common Crawl, OTX, URLScan",
        allowed_args=["--providers", "--subs", "--threads", "--timeout", "--json", "--o", "--output", "--fc", "--mc", "--retries"],
        max_runtime_sec=300,
        output_cap_kb=2000,
        image_tag="securityflash-tool-gau:local",
        requires_scope_validation=True
    ),
    "gospider": ToolSpec(
        name="gospider",
        version="1.1.6",
        tier=ApprovalTier.A,
        description="Fast Go-based web spider for URLs, subdomains, and JavaScript files",
        allowed_args=["-s", "--site", "-d", "--depth", "-c", "--concurrent", "-t", "--timeout", "--subs", "--json", "--js", "-a", "--user-agent"],
        max_runtime_sec=300,
        output_cap_kb=1000,
        image_tag="securityflash-tool-gospider:local",
        requires_scope_validation=True
    ),
    "waybackurls": ToolSpec(
        name="waybackurls",
        version="0.1.0",
        tier=ApprovalTier.A,
        description="Fetch all URLs for a domain from Wayback Machine",
        allowed_args=["--get-versions", "--no-subs", "--dates"],
        max_runtime_sec=300,
        output_cap_kb=2000,
        image_tag="securityflash-tool-waybackurls:local",
        requires_scope_validation=True
    ),
    "arjun": ToolSpec(
        name="arjun",
        version="2.2.3",
        tier=ApprovalTier.B,
        description="HTTP parameter discovery tool (brute-force and passive)",
        allowed_args=["-u", "--url", "-oJ", "-m", "--methods", "-d", "--delay", "-t", "--threads", "-w", "--wordlist", "--passive"],
        max_runtime_sec=600,
        output_cap_kb=500,
        image_tag="securityflash-tool-arjun:local",
        requires_scope_validation=True,
        risk_notes="Parameter brute-forcing can trigger WAFs"
    ),
    "paramspider": ToolSpec(
        name="paramspider",
        version="1.0.0",
        tier=ApprovalTier.A,
        description="Parameter mining from web archives (passive OSINT)",
        allowed_args=["-d", "--domain", "-l", "--level", "-e", "--exclude", "-o", "--output", "-s", "--subs"],
        max_runtime_sec=300,
        output_cap_kb=1000,
        image_tag="securityflash-tool-paramspider:local",
        requires_scope_validation=True
    ),
}

TOOL_ARGUMENT_RULES: Dict[str, Tuple[set[str], set[str]]] = {
    "httpx": (
        {"-method", "--method", "-m", "-timeout", "-follow-redirects", "-silent", "-status-code", "-title", "-no-color"},
        {"-method", "--method", "-m", "-timeout"},
    ),
    "nmap": (
        {"-sV", "-O", "-p", "-A", "-Pn", "-oG", "--open", "-T4", "-T3", "-T2", "-T1", "-T0"},
        {"-p", "-oG"},
    ),
    "subfinder": (
        {"-timeout", "-silent"},
        {"-timeout"},
    ),
    "dnsx": (
        {"-r", "-timeout", "-silent"},
        {"-r", "-timeout"},
    ),
    "katana": (
        {"-d", "-depth", "-timeout", "-silent"},
        {"-d", "-depth", "-timeout"},
    ),
    "ffuf": (
        {"-w", "-mc", "-fc", "-fs", "-t", "-timeout"},
        {"-w", "-mc", "-fc", "-fs", "-t", "-timeout"},
    ),
    "neurosploit": ({"--recon", "--target", "--scan", "--quick-scan", "-r", "--agent-role", "--llm-profile"}, {"--target", "-r", "--agent-role", "--llm-profile"}),
    "neurosploit_recon": ({"--recon", "--target", "recon_type"}, {"--target"}),
    "neurosploit_osint": ({"--target"}, {"--target"}),
    "neurosploit_subdomain": ({"--target"}, {"--target"}),
    "neurosploit_dns": ({"--target"}, {"--target"}),
    "sqlmap": (
        {"-u", "--url", "--data", "--cookie", "--level", "--risk", "--technique", "-p", "-D", "-T", "-C", "--dump", "--batch", "--threads", "--random-agent"},
        {"-u", "--url", "--data", "--cookie", "--level", "--risk", "--technique", "-p", "-D", "-T", "-C", "--threads"},
    ),
    "nikto": (
        {"-host", "-h", "-port", "-p", "-ssl", "-Tuning", "-T", "-Format", "-F", "-maxtime", "-useragent"},
        {"-host", "-h", "-port", "-p", "-Tuning", "-T", "-Format", "-F", "-maxtime", "-useragent"},
    ),
    "wpscan": (
        {"--url", "-u", "--enumerate", "-e", "--detection-mode", "--api-token", "--format", "-f", "--random-user-agent"},
        {"--url", "-u", "--enumerate", "-e", "--detection-mode", "--api-token", "--format", "-f"},
    ),
    "sslyze": (
        {"--regular", "--certinfo", "--tlsv1_3", "--tlsv1_2", "--heartbleed", "--robot", "--json_out"},
        {"--json_out"},
    ),
    "nuclei": (
        {"-u", "-target", "-t", "-templates", "-tags", "-severity", "-rate-limit", "-rl", "-json", "-jsonl", "-silent", "-no-interactsh"},
        {"-u", "-target", "-t", "-templates", "-tags", "-severity", "-rate-limit", "-rl"},
    ),
    "masscan": (
        {"-p", "--ports", "--rate", "--max-rate", "--exclude-ports", "--banners", "-oL", "-oJ", "-oX"},
        {"-p", "--ports", "--rate", "--max-rate", "--exclude-ports"},
    ),
    "amass": (
        {"intel", "enum", "-d", "-active", "-passive", "-brute", "-max-dns-queries", "-json", "-o", "-silent"},
        {"-d", "-max-dns-queries", "-o"},
    ),
    "testssl": (
        {"-e", "-E", "-s", "-p", "-P", "-S", "-U", "-H", "-I", "-T", "--json", "--jsonfile", "--severity", "--fast"},
        {"--jsonfile", "--severity"},
    ),
    "hakrawler": (
        {"-d", "-depth", "-s", "-subs", "-u", "-url", "-t", "-timeout", "-plain", "-json", "-js", "-wayback"},
        {"-d", "-depth", "-u", "-url", "-t", "-timeout"},
    ),
    "gau": (
        {"--providers", "--subs", "--threads", "--timeout", "--json", "--o", "--output", "--fc", "--mc", "--retries"},
        {"--providers", "--threads", "--timeout", "--o", "--output"},
    ),
    "gospider": (
        {"-s", "--site", "-d", "--depth", "-c", "--concurrent", "-t", "--timeout", "--subs", "--json", "--js", "-a", "--user-agent"},
        {"-s", "--site", "-d", "--depth", "-c", "--concurrent", "-t", "--timeout"},
    ),
    "waybackurls": (
        {"--get-versions", "--no-subs", "--dates"},
        {},
    ),
    "arjun": (
        {"-u", "--url", "-oJ", "-m", "--methods", "-d", "--delay", "-t", "--threads", "-w", "--wordlist", "--passive"},
        {"-u", "--url", "-m", "--methods", "-t", "--threads"},
    ),
    "paramspider": (
        {"-d", "--domain", "-l", "--level", "-e", "--exclude", "-o", "--output", "-s", "--subs"},
        {"-d", "--domain", "-l", "--level"},
    ),
}


def get_tool_spec(tool_name: str) -> Optional[ToolSpec]:
    """Get tool specification by name."""
    return TOOL_REGISTRY.get(tool_name)


def is_tool_allowed(tool_name: str, allow_manual_only: bool = False) -> bool:
    """Check if tool is in the allowlist."""
    spec = TOOL_REGISTRY.get(tool_name)
    if not spec:
        return False
    if spec.manual_only and not allow_manual_only:
        return False
    return True


def get_allowed_tools(allow_manual_only: bool = False) -> List[str]:
    """Get list of all allowed tool names."""
    return [
        name for name, spec in TOOL_REGISTRY.items()
        if allow_manual_only or not spec.manual_only
    ]


def validate_tool_arguments(tool_name: str, arguments: List[str]) -> Tuple[bool, str]:
    """Validate CLI arguments against tool allowlist rules."""
    rules = TOOL_ARGUMENT_RULES.get(tool_name)
    if not rules:
        return False, f"No argument rules defined for tool {tool_name}"
    allowed_flags, flags_with_values = rules
    idx = 0
    while idx < len(arguments):
        arg = arguments[idx]
        if arg.startswith("-"):
            flag = arg.split("=", 1)[0]
            if flag not in allowed_flags:
                return False, f"Flag {flag} not allowed for tool {tool_name}"
            if flag in flags_with_values:
                if "=" in arg:
                    idx += 1
                    continue
                if idx + 1 >= len(arguments):
                    return False, f"Flag {flag} requires a value"
                idx += 2
                continue
        idx += 1
    return True, "Arguments allowed"
