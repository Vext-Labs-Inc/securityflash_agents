"""
Tool chain definitions for OperatorAgent.

Each chain is an ordered list of ChainSteps. Output from one step
can feed into the next via the chain_context dict keyed by output_key.

Chain execution rules:
- Steps run in order, feeding output forward
- If a required step fails (optional=False), the chain aborts
- Optional steps are skipped on failure without aborting
- Each step produces a StepResult with timing, status, and artifacts

HEAVY TOOLS (nuclei, gobuster, kiterunner) run as separate standalone
tasks in their own pods — they are NOT in any chain. This prevents
long-running tools from crashing operator pods or blocking the chain.

STANDALONE_COMMANDS lists command_ids that should be dispatched as
individual SCAN_WEB tasks alongside the chain.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from apps.agentic_orchestrator.phase_config import PentestPhase


@dataclass
class ChainStep:
    """Single step in a tool chain."""
    cmd: str                          # command_id (e.g., "dns.subdomain_enum")
    output_key: str                   # Key to store results in chain_context
    input_from: Optional[str] = None  # Key in chain_context to read input from
    optional: bool = False            # If True, skip on failure instead of aborting
    extra_params: Dict[str, Any] = field(default_factory=dict)  # Merged into input_params


@dataclass
class StepResult:
    """Result from executing a single chain step."""
    cmd: str
    success: bool
    status: str                       # SUCCESS, ERROR, BLOCKED, TIMEOUT, SKIPPED
    stdout: str = ""
    stderr: str = ""
    exit_code: int = -1
    execution_time_sec: float = 0.0
    artifacts: List[Dict[str, Any]] = field(default_factory=list)
    error_message: Optional[str] = None
    parsed_output: Any = None         # Structured data extracted for chain piping
    parsed_findings: Optional[List[Dict[str, Any]]] = None  # Tool-parsed vulnerability findings


# ---------------------------------------------------------------------------
# Chain definitions — ONLY fast tools (<5min each)
# ---------------------------------------------------------------------------

RECON_CHAIN: List[ChainStep] = [
    ChainStep(cmd="dns.subdomain_enum", output_key="subdomains"),
    ChainStep(cmd="dns.resolve", input_from="subdomains", output_key="resolved_hosts"),
    ChainStep(cmd="network.fast_scan", input_from="resolved_hosts", output_key="open_ports", optional=True),
    ChainStep(cmd="web.crawl", output_key="urls"),
    ChainStep(cmd="web.js_endpoints", output_key="js_endpoints", optional=True),
    ChainStep(cmd="secret.trufflehog", output_key="secrets", optional=True),
]

ENUM_CHAIN: List[ChainStep] = [
    # gobuster and kiterunner removed — they run as standalone tasks in own pods
    ChainStep(cmd="web.param_discovery", output_key="params", optional=True),
    ChainStep(cmd="api.endpoint_probe", output_key="api_endpoints"),
]

SCAN_CHAIN: List[ChainStep] = [
    # nuclei removed — runs as standalone task in own pod (11k+ templates, 20-60min)
    ChainStep(cmd="vuln.xss", output_key="xss_findings", optional=True),
    ChainStep(cmd="vuln.crlf", output_key="crlf_findings", optional=True),
    ChainStep(cmd="vuln.sqli", output_key="sqli_findings", optional=True),
    ChainStep(cmd="vuln.cmdi", output_key="cmdi_findings", optional=True),
    ChainStep(cmd="ssl.analyze", output_key="ssl_issues", optional=True),
    ChainStep(cmd="ssl.test", output_key="ssl_test", optional=True),
    ChainStep(cmd="sast.semgrep", output_key="sast_findings", optional=True),
    ChainStep(cmd="supply_chain.trivy", output_key="trivy_findings", optional=True),
    ChainStep(cmd="secret.js_secrets", output_key="js_secrets", optional=True),
]

# ---------------------------------------------------------------------------
# Standalone heavy tools — dispatched as separate SCAN_WEB tasks per phase
# These run in their own agent pods with unlimited time, no chain overhead.
# ---------------------------------------------------------------------------

PHASE_STANDALONE_COMMANDS: Dict[PentestPhase, List[str]] = {
    PentestPhase.ENUMERATION: [
        "web.directory_brute",  # gobuster: 15-20min
        "api.route_brute",      # kiterunner: 5-15min
    ],
    PentestPhase.AUTOMATED_SCANNING: [
        "web.dast_scan",        # nuclei: 20-60min with all 11k+ templates
        "vuln.xss",             # dalfox: XSS scanning (HIGH/CRITICAL)
        "vuln.crlf",            # crlfuzz: CRLF injection (MEDIUM/HIGH)
        "vuln.sqli",            # sqlmap: SQL injection (CRITICAL)
        "vuln.cmdi",            # commix: command injection (CRITICAL)
    ],
}

# ---------------------------------------------------------------------------
# Named chain registry
# ---------------------------------------------------------------------------

CHAINS: Dict[str, List[ChainStep]] = {
    "RECON_CHAIN": RECON_CHAIN,
    "ENUM_CHAIN": ENUM_CHAIN,
    "SCAN_CHAIN": SCAN_CHAIN,
}

# ---------------------------------------------------------------------------
# Phase → chain mapping
# ---------------------------------------------------------------------------

PHASE_CHAIN_MAP: Dict[PentestPhase, List[str]] = {
    PentestPhase.PASSIVE_RECON: ["RECON_CHAIN"],
    PentestPhase.ENUMERATION: ["ENUM_CHAIN"],
    PentestPhase.AUTOMATED_SCANNING: ["SCAN_CHAIN"],
}
