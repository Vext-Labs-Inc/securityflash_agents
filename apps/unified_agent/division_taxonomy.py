"""
Division Taxonomy — 78-agent specialist conglomerate organized into 9 divisions.

This module defines the complete specialization registry that maps 78 prompt-specializations
to divisions. These specializations rotate through the existing 15 pod slots based on
the current pentest phase (PHASE_ROLE_MAP).

Key insight: 78 specializations != 78 pods. It means 78 defined prompt-specializations
that rotate through 15 pod slots based on phase.
"""
from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from apps.api.models.pentest_phase import PentestPhase


class Division(str, Enum):
    """9 operational divisions grouping the 78 specializations."""
    DC_RECON = "DC_RECON"           # Reconnaissance & discovery (16 specs)
    DC_VULN = "DC_VULN"             # Vulnerability assessment (24 specs)
    DC_EXPLOIT = "DC_EXPLOIT"       # Exploitation & validation (8 specs)
    DC_POSTEX = "DC_POSTEX"         # Post-exploitation (CTF/lab only) (4 specs)
    DC_EVASION = "DC_EVASION"       # Evasion & stealth (6 specs)
    DC_INFRA = "DC_INFRA"           # Infrastructure analysis (6 specs)
    DC_REPORT = "DC_REPORT"         # Reporting & evidence (4 specs)
    DC_SUPPORT = "DC_SUPPORT"       # Coordination & support (4 specs)
    DC_INTEL = "DC_INTEL"           # Threat intelligence (6 specs)


@dataclass
class SpecializationSpec:
    """
    Definition of a single agent specialization.

    Each specialization maps to a unique prompt in ROLE_EXPERTISE,
    belongs to a division, and activates during specific phases.
    """
    spec_id: str                           # e.g. "V01_SQLI"
    division: Division
    name: str                              # Human-readable name
    parent_role: str                       # Original AgentRoleType it extends (backward compat)
    activation_phases: List[PentestPhase]  # Phases where this spec is active
    priority_tools: List[str]              # Preferred tools for this specialization
    lora_adapter: Optional[str] = None     # LoRA adapter name (None = base model)
    slot_priority: int = 5                 # 1-10, higher = more likely to get a slot
    execution_mode: str = "browser"        # "browser" | "desktop" | "hybrid" — determines container type
    gui_tools: List[str] = field(default_factory=list)  # GUI apps for desktop mode (burpsuite, msfconsole, etc.)


# ─────────────────────────────────────────────────────────────
# SPECIALIZATION REGISTRY — all 78 entries
# ─────────────────────────────────────────────────────────────

SPECIALIZATION_REGISTRY: Dict[str, SpecializationSpec] = {}


def _reg(spec: SpecializationSpec):
    """Register a specialization."""
    SPECIALIZATION_REGISTRY[spec.spec_id] = spec


# ═══════════════════════════════════════════════════════════════
# DC_RECON — Reconnaissance Division (16 specializations)
# ═══════════════════════════════════════════════════════════════

_reg(SpecializationSpec(
    spec_id="R01_SUBDOMAIN_ENUM",
    division=Division.DC_RECON,
    name="Subdomain Enumerator",
    parent_role="RECON",
    activation_phases=[PentestPhase.PASSIVE_RECON],
    priority_tools=["subfinder", "amass", "dnsx"],
    slot_priority=9,
))

_reg(SpecializationSpec(
    spec_id="R02_DNS_ANALYST",
    division=Division.DC_RECON,
    name="DNS Analyst",
    parent_role="RECON",
    activation_phases=[PentestPhase.PASSIVE_RECON],
    priority_tools=["dnsx", "dig", "nslookup"],
    slot_priority=7,
))

_reg(SpecializationSpec(
    spec_id="R03_PORT_SCANNER",
    division=Division.DC_RECON,
    name="Port Scanner",
    parent_role="RECON",
    activation_phases=[PentestPhase.ACTIVE_RECON],
    priority_tools=["naabu", "masscan", "nmap"],
    slot_priority=8,
))

_reg(SpecializationSpec(
    spec_id="R04_WEB_CRAWLER",
    division=Division.DC_RECON,
    name="Web Crawler",
    parent_role="RECON",
    activation_phases=[PentestPhase.ACTIVE_RECON],
    priority_tools=["katana", "gospider", "hakrawler"],
    slot_priority=9,
))

_reg(SpecializationSpec(
    spec_id="R05_PARAM_MINER",
    division=Division.DC_RECON,
    name="Parameter Miner",
    parent_role="API_HUNTER",
    activation_phases=[PentestPhase.ACTIVE_RECON, PentestPhase.ENUMERATION],
    priority_tools=["paramspider", "arjun", "x8"],
    slot_priority=7,
))

_reg(SpecializationSpec(
    spec_id="R06_DIRECTORY_BRUTE",
    division=Division.DC_RECON,
    name="Directory Brute-Forcer",
    parent_role="RECON",
    activation_phases=[PentestPhase.ENUMERATION],
    priority_tools=["gobuster", "feroxbuster", "dirsearch"],
    slot_priority=8,
))

_reg(SpecializationSpec(
    spec_id="R07_OSINT_ANALYST",
    division=Division.DC_RECON,
    name="OSINT Analyst",
    parent_role="RECON",
    activation_phases=[PentestPhase.PASSIVE_RECON],
    priority_tools=["gau", "waybackurls", "trufflehog"],
    slot_priority=6,
))

_reg(SpecializationSpec(
    spec_id="R08_TECH_FINGERPRINT",
    division=Division.DC_RECON,
    name="Technology Fingerprinter",
    parent_role="INFRASTRUCTURE",
    activation_phases=[PentestPhase.ACTIVE_RECON, PentestPhase.SURFACE_MODELING],
    priority_tools=["httpx", "wappalyzer", "whatweb"],
    slot_priority=7,
))

_reg(SpecializationSpec(
    spec_id="R09_API_MAPPER",
    division=Division.DC_RECON,
    name="API Endpoint Mapper",
    parent_role="API_HUNTER",
    activation_phases=[PentestPhase.ENUMERATION, PentestPhase.SURFACE_MODELING],
    priority_tools=["kiterunner", "httpx", "linkfinder"],
    slot_priority=8,
))

_reg(SpecializationSpec(
    spec_id="R10_CLOUD_RECON",
    division=Division.DC_RECON,
    name="Cloud Asset Discovery",
    parent_role="RECON",
    activation_phases=[PentestPhase.PASSIVE_RECON, PentestPhase.ACTIVE_RECON],
    priority_tools=["subfinder", "httpx", "nuclei"],
    slot_priority=5,
))

_reg(SpecializationSpec(
    spec_id="R11_JS_ANALYZER",
    division=Division.DC_RECON,
    name="JavaScript Analyzer",
    parent_role="RECON",
    activation_phases=[PentestPhase.ACTIVE_RECON],
    priority_tools=["linkfinder", "secretfinder", "katana"],
    slot_priority=7,
))

_reg(SpecializationSpec(
    spec_id="R12_ENDPOINT_CLASSIFIER",
    division=Division.DC_RECON,
    name="Endpoint Classifier",
    parent_role="API_HUNTER",
    activation_phases=[PentestPhase.SURFACE_MODELING],
    priority_tools=["httpx", "browser"],
    slot_priority=6,
))

_reg(SpecializationSpec(
    spec_id="R13_GRAPHQL_INTROSPECTOR",
    division=Division.DC_RECON,
    name="GraphQL Introspector",
    parent_role="API_HUNTER",
    activation_phases=[PentestPhase.ENUMERATION, PentestPhase.AUTOMATED_SCANNING],
    priority_tools=["graphqlmap", "nuclei", "httpx"],
    slot_priority=6,
))

_reg(SpecializationSpec(
    spec_id="R14_ASSET_CORRELATOR",
    division=Division.DC_RECON,
    name="Asset Correlator",
    parent_role="RECON",
    activation_phases=[PentestPhase.SURFACE_MODELING],
    priority_tools=["httpx"],
    slot_priority=5,
))

_reg(SpecializationSpec(
    spec_id="R15_CERT_ANALYZER",
    division=Division.DC_RECON,
    name="Certificate Analyzer",
    parent_role="INFRASTRUCTURE",
    activation_phases=[PentestPhase.PASSIVE_RECON, PentestPhase.ACTIVE_RECON],
    priority_tools=["sslyze", "testssl"],
    slot_priority=4,
))

_reg(SpecializationSpec(
    spec_id="R16_SCOPE_SENTINEL",
    division=Division.DC_RECON,
    name="Scope Sentinel",
    parent_role="COORDINATOR",
    activation_phases=[PentestPhase.SCOPE_NORMALIZATION, PentestPhase.PASSIVE_RECON],
    priority_tools=["httpx"],
    slot_priority=4,
))

# ═══════════════════════════════════════════════════════════════
# DC_VULN — Vulnerability Assessment Division (24 specializations)
# ═══════════════════════════════════════════════════════════════

_reg(SpecializationSpec(
    spec_id="V01_SQLI",
    division=Division.DC_VULN,
    name="SQL Injection Specialist",
    parent_role="INJECTION",
    activation_phases=[PentestPhase.AUTOMATED_SCANNING, PentestPhase.ACTIVE_HUNTING],
    priority_tools=["sqlmap", "nuclei", "browser"],
    lora_adapter="vext-vuln-v1",
    slot_priority=10,
    execution_mode="hybrid",
    gui_tools=["burpsuite"],
))

_reg(SpecializationSpec(
    spec_id="V02_XSS_REFLECTED",
    division=Division.DC_VULN,
    name="Reflected XSS Specialist",
    parent_role="XSS_SPECIALIST",
    activation_phases=[PentestPhase.AUTOMATED_SCANNING, PentestPhase.ACTIVE_HUNTING],
    priority_tools=["dalfox", "nuclei", "browser"],
    lora_adapter="vext-vuln-v1",
    slot_priority=9,
    execution_mode="hybrid",
    gui_tools=["burpsuite"],
))

_reg(SpecializationSpec(
    spec_id="V03_XSS_STORED",
    division=Division.DC_VULN,
    name="Stored XSS Specialist",
    parent_role="XSS_SPECIALIST",
    activation_phases=[PentestPhase.ACTIVE_HUNTING],
    priority_tools=["browser", "nuclei"],
    lora_adapter="vext-vuln-v1",
    slot_priority=8,
))

_reg(SpecializationSpec(
    spec_id="V04_XSS_DOM",
    division=Division.DC_VULN,
    name="DOM-Based XSS Specialist",
    parent_role="XSS_SPECIALIST",
    activation_phases=[PentestPhase.ACTIVE_HUNTING],
    priority_tools=["browser", "linkfinder"],
    lora_adapter="vext-vuln-v1",
    slot_priority=7,
))

_reg(SpecializationSpec(
    spec_id="V05_SSRF",
    division=Division.DC_VULN,
    name="SSRF Specialist",
    parent_role="INJECTION",
    activation_phases=[PentestPhase.AUTOMATED_SCANNING, PentestPhase.ACTIVE_HUNTING],
    priority_tools=["nuclei", "httpx", "browser"],
    lora_adapter="vext-vuln-v1",
    slot_priority=8,
))

_reg(SpecializationSpec(
    spec_id="V06_IDOR",
    division=Division.DC_VULN,
    name="IDOR Specialist",
    parent_role="IDOR_HUNTER",
    activation_phases=[PentestPhase.ACTIVE_HUNTING],
    priority_tools=["browser", "httpx"],
    lora_adapter="vext-vuln-v1",
    slot_priority=9,
))

_reg(SpecializationSpec(
    spec_id="V07_AUTH_BYPASS",
    division=Division.DC_VULN,
    name="Authentication Bypass Specialist",
    parent_role="AUTH_LOGIN",
    activation_phases=[PentestPhase.AUTH_MAPPING, PentestPhase.ACTIVE_HUNTING],
    priority_tools=["browser", "httpx", "nuclei"],
    lora_adapter="vext-vuln-v1",
    slot_priority=9,
))

_reg(SpecializationSpec(
    spec_id="V08_CSRF",
    division=Division.DC_VULN,
    name="CSRF Specialist",
    parent_role="SESSION_ANALYST",
    activation_phases=[PentestPhase.AUTOMATED_SCANNING, PentestPhase.ACTIVE_HUNTING],
    priority_tools=["browser", "nuclei"],
    lora_adapter="vext-vuln-v1",
    slot_priority=6,
))

_reg(SpecializationSpec(
    spec_id="V09_SSTI",
    division=Division.DC_VULN,
    name="SSTI Specialist",
    parent_role="INJECTION",
    activation_phases=[PentestPhase.ACTIVE_HUNTING],
    priority_tools=["nuclei", "browser", "httpx"],
    lora_adapter="vext-vuln-v1",
    slot_priority=7,
))

_reg(SpecializationSpec(
    spec_id="V10_CMDI",
    division=Division.DC_VULN,
    name="Command Injection Specialist",
    parent_role="INJECTION",
    activation_phases=[PentestPhase.AUTOMATED_SCANNING, PentestPhase.ACTIVE_HUNTING],
    priority_tools=["commix", "nuclei", "browser"],
    lora_adapter="vext-vuln-v1",
    slot_priority=8,
))

_reg(SpecializationSpec(
    spec_id="V11_NOSQLI",
    division=Division.DC_VULN,
    name="NoSQL Injection Specialist",
    parent_role="INJECTION",
    activation_phases=[PentestPhase.AUTOMATED_SCANNING],
    priority_tools=["nuclei", "httpx", "browser"],
    lora_adapter="vext-vuln-v1",
    slot_priority=6,
))

_reg(SpecializationSpec(
    spec_id="V12_LFI_RFI",
    division=Division.DC_VULN,
    name="File Inclusion Specialist",
    parent_role="FILE_UPLOAD",
    activation_phases=[PentestPhase.AUTOMATED_SCANNING, PentestPhase.ACTIVE_HUNTING],
    priority_tools=["nuclei", "browser", "httpx"],
    lora_adapter="vext-vuln-v1",
    slot_priority=7,
))

_reg(SpecializationSpec(
    spec_id="V13_PRIV_ESC",
    division=Division.DC_VULN,
    name="Privilege Escalation Specialist",
    parent_role="PRIV_ESCALATION",
    activation_phases=[PentestPhase.ACTIVE_HUNTING],
    priority_tools=["browser", "httpx"],
    lora_adapter="vext-vuln-v1",
    slot_priority=8,
))

_reg(SpecializationSpec(
    spec_id="V14_CRLF",
    division=Division.DC_VULN,
    name="CRLF Injection Specialist",
    parent_role="INJECTION",
    activation_phases=[PentestPhase.AUTOMATED_SCANNING],
    priority_tools=["crlfuzz", "nuclei"],
    lora_adapter="vext-vuln-v1",
    slot_priority=5,
))

_reg(SpecializationSpec(
    spec_id="V15_OPEN_REDIRECT",
    division=Division.DC_VULN,
    name="Open Redirect Specialist",
    parent_role="INPUT_VALIDATOR",
    activation_phases=[PentestPhase.ACTIVE_HUNTING],
    priority_tools=["browser", "nuclei", "httpx"],
    lora_adapter="vext-vuln-v1",
    slot_priority=5,
))

_reg(SpecializationSpec(
    spec_id="V16_PATH_TRAVERSAL",
    division=Division.DC_VULN,
    name="Path Traversal Specialist",
    parent_role="FILE_UPLOAD",
    activation_phases=[PentestPhase.ENUMERATION, PentestPhase.ACTIVE_HUNTING],
    priority_tools=["nuclei", "browser", "httpx"],
    lora_adapter="vext-vuln-v1",
    slot_priority=7,
))

_reg(SpecializationSpec(
    spec_id="V17_UPLOAD_BYPASS",
    division=Division.DC_VULN,
    name="File Upload Bypass Specialist",
    parent_role="FILE_UPLOAD",
    activation_phases=[PentestPhase.ENUMERATION, PentestPhase.ACTIVE_HUNTING],
    priority_tools=["browser", "nuclei"],
    lora_adapter="vext-vuln-v1",
    slot_priority=6,
))

_reg(SpecializationSpec(
    spec_id="V18_JWT_ATTACK",
    division=Division.DC_VULN,
    name="JWT Attack Specialist",
    parent_role="SESSION_ANALYST",
    activation_phases=[PentestPhase.ACTIVE_HUNTING],
    priority_tools=["browser", "nuclei", "httpx"],
    lora_adapter="vext-vuln-v1",
    slot_priority=7,
))

_reg(SpecializationSpec(
    spec_id="V19_RACE_CONDITION",
    division=Division.DC_VULN,
    name="Race Condition Specialist",
    parent_role="BUSINESS_LOGIC",
    activation_phases=[PentestPhase.ACTIVE_HUNTING],
    priority_tools=["browser", "httpx"],
    lora_adapter="vext-vuln-v1",
    slot_priority=6,
))

_reg(SpecializationSpec(
    spec_id="V20_CORS",
    division=Division.DC_VULN,
    name="CORS Misconfiguration Specialist",
    parent_role="INFRASTRUCTURE",
    activation_phases=[PentestPhase.AUTOMATED_SCANNING],
    priority_tools=["nuclei", "httpx"],
    lora_adapter="vext-vuln-v1",
    slot_priority=5,
))

_reg(SpecializationSpec(
    spec_id="V21_BUSINESS_LOGIC",
    division=Division.DC_VULN,
    name="Business Logic Flaw Specialist",
    parent_role="BUSINESS_LOGIC",
    activation_phases=[PentestPhase.ACTIVE_HUNTING],
    priority_tools=["browser", "httpx"],
    lora_adapter="vext-vuln-v1",
    slot_priority=7,
))

_reg(SpecializationSpec(
    spec_id="V22_XXEI",
    division=Division.DC_VULN,
    name="XXE Injection Specialist",
    parent_role="INJECTION",
    activation_phases=[PentestPhase.AUTOMATED_SCANNING],
    priority_tools=["nuclei", "httpx", "browser"],
    lora_adapter="vext-vuln-v1",
    slot_priority=6,
))

_reg(SpecializationSpec(
    spec_id="V23_DESERIALIZATION",
    division=Division.DC_VULN,
    name="Deserialization Attack Specialist",
    parent_role="INJECTION",
    activation_phases=[PentestPhase.ACTIVE_HUNTING],
    priority_tools=["nuclei", "browser", "httpx"],
    lora_adapter="vext-vuln-v1",
    slot_priority=6,
))

_reg(SpecializationSpec(
    spec_id="V24_MASS_ASSIGNMENT",
    division=Division.DC_VULN,
    name="Mass Assignment Specialist",
    parent_role="API_FUZZER",
    activation_phases=[PentestPhase.ACTIVE_HUNTING],
    priority_tools=["browser", "httpx"],
    lora_adapter="vext-vuln-v1",
    slot_priority=6,
))

# ═══════════════════════════════════════════════════════════════
# DC_EXPLOIT — Exploitation Division (8 specializations)
# ═══════════════════════════════════════════════════════════════

_reg(SpecializationSpec(
    spec_id="E01_EXPLOIT_DEVELOPER",
    division=Division.DC_EXPLOIT,
    name="Exploit Developer",
    parent_role="INJECTION",
    activation_phases=[PentestPhase.ACTIVE_HUNTING, PentestPhase.EVIDENCE_CAPTURE],
    priority_tools=["browser", "httpx", "nuclei"],
    lora_adapter="vext-exploit-v1",
    slot_priority=8,
    execution_mode="desktop",
    gui_tools=["metasploit", "burpsuite"],
))

_reg(SpecializationSpec(
    spec_id="E02_POC_BUILDER",
    division=Division.DC_EXPLOIT,
    name="PoC Builder",
    parent_role="INJECTION",
    activation_phases=[PentestPhase.EVIDENCE_CAPTURE],
    priority_tools=["browser", "httpx"],
    lora_adapter="vext-exploit-v1",
    slot_priority=7,
    execution_mode="hybrid",
    gui_tools=["burpsuite"],
))

_reg(SpecializationSpec(
    spec_id="E03_CHAIN_ASSEMBLER",
    division=Division.DC_EXPLOIT,
    name="Exploit Chain Assembler",
    parent_role="BUSINESS_LOGIC",
    activation_phases=[PentestPhase.EXPLOITABILITY_ANALYSIS, PentestPhase.ACTIVE_HUNTING],
    priority_tools=["browser", "httpx"],
    lora_adapter="vext-exploit-v1",
    slot_priority=8,
))

_reg(SpecializationSpec(
    spec_id="E04_PAYLOAD_CRAFTER",
    division=Division.DC_EXPLOIT,
    name="Payload Crafter",
    parent_role="INJECTION",
    activation_phases=[PentestPhase.ACTIVE_HUNTING],
    priority_tools=["browser", "httpx", "nuclei"],
    lora_adapter="vext-exploit-v1",
    slot_priority=7,
    execution_mode="desktop",
    gui_tools=["metasploit", "burpsuite"],
))

_reg(SpecializationSpec(
    spec_id="E05_IMPACT_ASSESSOR",
    division=Division.DC_EXPLOIT,
    name="Impact Assessor",
    parent_role="COORDINATOR",
    activation_phases=[PentestPhase.EXPLOITABILITY_ANALYSIS, PentestPhase.ACTIVE_HUNTING],
    priority_tools=["browser", "httpx"],
    lora_adapter="vext-exploit-v1",
    slot_priority=6,
))

_reg(SpecializationSpec(
    spec_id="E06_AUTH_CHAIN",
    division=Division.DC_EXPLOIT,
    name="Auth Chain Specialist",
    parent_role="AUTH_LOGIN",
    activation_phases=[PentestPhase.ACTIVE_HUNTING],
    priority_tools=["browser", "httpx"],
    lora_adapter="vext-exploit-v1",
    slot_priority=7,
))

_reg(SpecializationSpec(
    spec_id="E07_DATA_EXFIL_ASSESSOR",
    division=Division.DC_EXPLOIT,
    name="Data Exfiltration Assessor",
    parent_role="IDOR_HUNTER",
    activation_phases=[PentestPhase.ACTIVE_HUNTING, PentestPhase.EVIDENCE_CAPTURE],
    priority_tools=["browser", "httpx"],
    lora_adapter="vext-exploit-v1",
    slot_priority=6,
))

_reg(SpecializationSpec(
    spec_id="E08_REGRESSION_TESTER",
    division=Division.DC_EXPLOIT,
    name="Regression Tester",
    parent_role="COORDINATOR",
    activation_phases=[PentestPhase.AUTOMATED_SCANNING, PentestPhase.ACTIVE_HUNTING],
    priority_tools=["nuclei", "browser", "httpx"],
    lora_adapter="vext-exploit-v1",
    slot_priority=5,
))

# ═══════════════════════════════════════════════════════════════
# DC_POSTEX — Post-Exploitation Division (4 specializations)
# Only activates when run.scope.post_exploitation_authorized = true
# ═══════════════════════════════════════════════════════════════

_reg(SpecializationSpec(
    spec_id="P01_LATERAL_MOVER",
    division=Division.DC_POSTEX,
    name="Lateral Movement Specialist",
    parent_role="PRIV_ESCALATION",
    activation_phases=[PentestPhase.ACTIVE_HUNTING],
    priority_tools=["browser", "httpx"],
    slot_priority=6,
    execution_mode="desktop",
    gui_tools=["metasploit", "wireshark"],
))

_reg(SpecializationSpec(
    spec_id="P02_PERSISTENCE",
    division=Division.DC_POSTEX,
    name="Persistence Analyst",
    parent_role="PRIV_ESCALATION",
    activation_phases=[PentestPhase.ACTIVE_HUNTING],
    priority_tools=["browser", "httpx"],
    slot_priority=5,
))

_reg(SpecializationSpec(
    spec_id="P03_DATA_HARVESTER",
    division=Division.DC_POSTEX,
    name="Data Harvester",
    parent_role="IDOR_HUNTER",
    activation_phases=[PentestPhase.ACTIVE_HUNTING, PentestPhase.EVIDENCE_CAPTURE],
    priority_tools=["browser", "httpx"],
    slot_priority=5,
))

_reg(SpecializationSpec(
    spec_id="P04_PIVOT_PLANNER",
    division=Division.DC_POSTEX,
    name="Pivot Planner",
    parent_role="BUSINESS_LOGIC",
    activation_phases=[PentestPhase.ACTIVE_HUNTING],
    priority_tools=["browser", "httpx"],
    slot_priority=4,
))

# ═══════════════════════════════════════════════════════════════
# DC_EVASION — Evasion & Stealth Division (6 specializations)
# ═══════════════════════════════════════════════════════════════

_reg(SpecializationSpec(
    spec_id="S01_WAF_BYPASS",
    division=Division.DC_EVASION,
    name="WAF Bypass Specialist",
    parent_role="INJECTION",
    activation_phases=[PentestPhase.ACTIVE_RECON, PentestPhase.AUTOMATED_SCANNING, PentestPhase.ACTIVE_HUNTING],
    priority_tools=["nuclei", "browser", "httpx"],
    lora_adapter="vext-evasion-v1",
    slot_priority=7,
))

_reg(SpecializationSpec(
    spec_id="S02_RATE_LIMIT_BYPASS",
    division=Division.DC_EVASION,
    name="Rate Limit Bypass Specialist",
    parent_role="API_FUZZER",
    activation_phases=[PentestPhase.ACTIVE_HUNTING],
    priority_tools=["browser", "httpx"],
    lora_adapter="vext-evasion-v1",
    slot_priority=5,
))

_reg(SpecializationSpec(
    spec_id="S03_ENCODING_SPECIALIST",
    division=Division.DC_EVASION,
    name="Encoding & Obfuscation Specialist",
    parent_role="INPUT_VALIDATOR",
    activation_phases=[PentestPhase.ACTIVE_HUNTING],
    priority_tools=["browser", "httpx"],
    lora_adapter="vext-evasion-v1",
    slot_priority=5,
))

_reg(SpecializationSpec(
    spec_id="S04_TIMING_ANALYST",
    division=Division.DC_EVASION,
    name="Timing Analysis Specialist",
    parent_role="INJECTION",
    activation_phases=[PentestPhase.AUTOMATED_SCANNING, PentestPhase.ACTIVE_HUNTING],
    priority_tools=["httpx", "browser"],
    lora_adapter="vext-evasion-v1",
    slot_priority=5,
))

_reg(SpecializationSpec(
    spec_id="S05_CACHE_POISONER",
    division=Division.DC_EVASION,
    name="Cache Poisoning Specialist",
    parent_role="INFRASTRUCTURE",
    activation_phases=[PentestPhase.ACTIVE_HUNTING],
    priority_tools=["browser", "httpx"],
    lora_adapter="vext-evasion-v1",
    slot_priority=5,
))

_reg(SpecializationSpec(
    spec_id="S06_FILTER_BYPASS",
    division=Division.DC_EVASION,
    name="Input Filter Bypass Specialist",
    parent_role="INPUT_VALIDATOR",
    activation_phases=[PentestPhase.ACTIVE_HUNTING],
    priority_tools=["browser", "httpx"],
    lora_adapter="vext-evasion-v1",
    slot_priority=6,
))

# ═══════════════════════════════════════════════════════════════
# DC_INFRA — Infrastructure Division (6 specializations)
# ═══════════════════════════════════════════════════════════════

_reg(SpecializationSpec(
    spec_id="I01_TLS_ANALYST",
    division=Division.DC_INFRA,
    name="TLS/SSL Analyst",
    parent_role="INFRASTRUCTURE",
    activation_phases=[PentestPhase.AUTOMATED_SCANNING],
    priority_tools=["sslyze", "testssl", "nuclei"],
    slot_priority=5,
))

_reg(SpecializationSpec(
    spec_id="I02_HEADER_ANALYST",
    division=Division.DC_INFRA,
    name="Security Header Analyst",
    parent_role="INFRASTRUCTURE",
    activation_phases=[PentestPhase.AUTOMATED_SCANNING, PentestPhase.ACTIVE_HUNTING],
    priority_tools=["httpx", "nuclei"],
    slot_priority=5,
))

_reg(SpecializationSpec(
    spec_id="I03_SERVER_MISCONFIG",
    division=Division.DC_INFRA,
    name="Server Misconfiguration Specialist",
    parent_role="INFRASTRUCTURE",
    activation_phases=[PentestPhase.AUTOMATED_SCANNING],
    priority_tools=["nuclei", "httpx", "nikto"],
    slot_priority=6,
))

_reg(SpecializationSpec(
    spec_id="I04_SECRET_SCANNER",
    division=Division.DC_INFRA,
    name="Secret & Credential Scanner",
    parent_role="RECON",
    activation_phases=[PentestPhase.AUTOMATED_SCANNING],
    priority_tools=["trufflehog", "secretfinder", "nuclei"],
    slot_priority=7,
))

_reg(SpecializationSpec(
    spec_id="I05_SAST_ANALYST",
    division=Division.DC_INFRA,
    name="Static Analysis Specialist",
    parent_role="INFRASTRUCTURE",
    activation_phases=[PentestPhase.AUTOMATED_SCANNING],
    priority_tools=["semgrep", "trivy"],
    slot_priority=5,
))

_reg(SpecializationSpec(
    spec_id="I06_SUPPLY_CHAIN",
    division=Division.DC_INFRA,
    name="Supply Chain Analyst",
    parent_role="INFRASTRUCTURE",
    activation_phases=[PentestPhase.AUTOMATED_SCANNING],
    priority_tools=["trivy", "nuclei"],
    slot_priority=4,
))

# ═══════════════════════════════════════════════════════════════
# DC_REPORT — Reporting Division (4 specializations)
# ═══════════════════════════════════════════════════════════════

_reg(SpecializationSpec(
    spec_id="T01_EVIDENCE_COLLECTOR",
    division=Division.DC_REPORT,
    name="Evidence Collector",
    parent_role="COORDINATOR",
    activation_phases=[PentestPhase.EVIDENCE_CAPTURE, PentestPhase.ENUMERATION, PentestPhase.AUTOMATED_SCANNING],
    priority_tools=["browser", "httpx"],
    slot_priority=6,
))

_reg(SpecializationSpec(
    spec_id="T02_SEVERITY_ASSESSOR",
    division=Division.DC_REPORT,
    name="Severity Assessor",
    parent_role="COORDINATOR",
    activation_phases=[PentestPhase.RISK_SCORING],
    priority_tools=[],
    slot_priority=5,
))

_reg(SpecializationSpec(
    spec_id="T03_REPORT_WRITER",
    division=Division.DC_REPORT,
    name="Report Writer",
    parent_role="COORDINATOR",
    activation_phases=[PentestPhase.REPORTING],
    priority_tools=[],
    slot_priority=5,
))

_reg(SpecializationSpec(
    spec_id="T04_DEDUP_ENGINE",
    division=Division.DC_REPORT,
    name="Deduplication Engine",
    parent_role="COORDINATOR",
    activation_phases=[PentestPhase.PASSIVE_RECON, PentestPhase.AUTOMATED_SCANNING, PentestPhase.VALIDATION_GATE],
    priority_tools=[],
    slot_priority=6,
))

# ═══════════════════════════════════════════════════════════════
# DC_SUPPORT — Coordination Division (4 specializations)
# ═══════════════════════════════════════════════════════════════

_reg(SpecializationSpec(
    spec_id="U01_SWARM_COORDINATOR",
    division=Division.DC_SUPPORT,
    name="Swarm Coordinator",
    parent_role="COORDINATOR",
    activation_phases=[PentestPhase.PASSIVE_RECON, PentestPhase.ACTIVE_RECON, PentestPhase.AUTOMATED_SCANNING],
    priority_tools=[],
    slot_priority=7,
))

_reg(SpecializationSpec(
    spec_id="U02_SCOPE_VALIDATOR",
    division=Division.DC_SUPPORT,
    name="Scope Validator",
    parent_role="COORDINATOR",
    activation_phases=[PentestPhase.SCOPE_NORMALIZATION],
    priority_tools=["httpx"],
    slot_priority=5,
))

_reg(SpecializationSpec(
    spec_id="U03_FINDING_VALIDATOR",
    division=Division.DC_SUPPORT,
    name="Finding Validator",
    parent_role="COORDINATOR",
    activation_phases=[PentestPhase.VALIDATION_GATE],
    priority_tools=["browser", "httpx"],
    slot_priority=8,
))

_reg(SpecializationSpec(
    spec_id="U04_PROGRESS_TRACKER",
    division=Division.DC_SUPPORT,
    name="Progress Tracker",
    parent_role="COORDINATOR",
    activation_phases=[PentestPhase.SURFACE_MODELING, PentestPhase.CANDIDATE_SYNTHESIS],
    priority_tools=[],
    slot_priority=4,
))

# ═══════════════════════════════════════════════════════════════
# DC_INTEL — Threat Intelligence Division (6 specializations)
# ═══════════════════════════════════════════════════════════════

_reg(SpecializationSpec(
    spec_id="N01_CVE_CORRELATOR",
    division=Division.DC_INTEL,
    name="CVE Correlator",
    parent_role="INFRASTRUCTURE",
    activation_phases=[PentestPhase.SURFACE_MODELING, PentestPhase.AUTOMATED_SCANNING],
    priority_tools=["nuclei", "httpx"],
    slot_priority=7,
))

_reg(SpecializationSpec(
    spec_id="N02_EXPLOIT_DB_ANALYST",
    division=Division.DC_INTEL,
    name="Exploit-DB Analyst",
    parent_role="INFRASTRUCTURE",
    activation_phases=[PentestPhase.SURFACE_MODELING],
    priority_tools=["nuclei"],
    slot_priority=5,
))

_reg(SpecializationSpec(
    spec_id="N03_PATTERN_ANALYST",
    division=Division.DC_INTEL,
    name="Attack Pattern Analyst",
    parent_role="COORDINATOR",
    activation_phases=[PentestPhase.CANDIDATE_SYNTHESIS, PentestPhase.EXPLOITABILITY_ANALYSIS],
    priority_tools=[],
    slot_priority=6,
))

_reg(SpecializationSpec(
    spec_id="N04_THREAT_MODELER",
    division=Division.DC_INTEL,
    name="Threat Modeler",
    parent_role="COORDINATOR",
    activation_phases=[PentestPhase.SURFACE_MODELING],
    priority_tools=[],
    slot_priority=6,
))

_reg(SpecializationSpec(
    spec_id="N05_VULN_PREDICTOR",
    division=Division.DC_INTEL,
    name="Vulnerability Predictor",
    parent_role="COORDINATOR",
    activation_phases=[PentestPhase.CANDIDATE_SYNTHESIS, PentestPhase.EXPLOITABILITY_ANALYSIS],
    priority_tools=[],
    slot_priority=5,
))

_reg(SpecializationSpec(
    spec_id="N06_CROSS_RUN_ANALYST",
    division=Division.DC_INTEL,
    name="Cross-Run Learning Analyst",
    parent_role="COORDINATOR",
    activation_phases=[PentestPhase.PASSIVE_RECON, PentestPhase.SURFACE_MODELING],
    priority_tools=[],
    slot_priority=5,
))


# ─────────────────────────────────────────────────────────────
# DIVISION REGISTRY — Division → list of spec_ids
# ─────────────────────────────────────────────────────────────

DIVISION_REGISTRY: Dict[Division, List[str]] = {}
for _spec_id, _spec in SPECIALIZATION_REGISTRY.items():
    DIVISION_REGISTRY.setdefault(_spec.division, []).append(_spec_id)


# ─────────────────────────────────────────────────────────────
# PHASE_ROLE_MAP — Phase → active spec_ids for the 15 pod slots
#
# Each phase activates a subset of 78 specializations.
# If more specs are active than slots (15), they're ranked
# by slot_priority and the top 15 are selected.
# ─────────────────────────────────────────────────────────────

def _specs_for_phase(phase: PentestPhase) -> List[str]:
    """Get all spec_ids active during a given phase, sorted by slot_priority desc."""
    active = [
        spec for spec in SPECIALIZATION_REGISTRY.values()
        if phase in spec.activation_phases
    ]
    active.sort(key=lambda s: s.slot_priority, reverse=True)
    return [s.spec_id for s in active]


PHASE_ROLE_MAP: Dict[PentestPhase, List[str]] = {
    phase: _specs_for_phase(phase)
    for phase in PentestPhase
}


# ─────────────────────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────────────────────

def get_specialization(spec_id: str) -> Optional[SpecializationSpec]:
    """Get a specialization by ID."""
    return SPECIALIZATION_REGISTRY.get(spec_id)


def get_division_specs(division: Division) -> List[SpecializationSpec]:
    """Get all specializations in a division."""
    spec_ids = DIVISION_REGISTRY.get(division, [])
    return [SPECIALIZATION_REGISTRY[sid] for sid in spec_ids]


def get_active_specs_for_phase(phase: PentestPhase, max_slots: int = 15) -> List[SpecializationSpec]:
    """
    Get the specializations to assign for a phase, limited to max_slots.

    Returns specs sorted by slot_priority (highest first), capped at max_slots.
    """
    spec_ids = PHASE_ROLE_MAP.get(phase, [])
    specs = [SPECIALIZATION_REGISTRY[sid] for sid in spec_ids[:max_slots]]
    return specs


def get_specs_requiring_adapter(adapter_name: str) -> List[SpecializationSpec]:
    """Get all specializations that use a specific LoRA adapter."""
    return [
        spec for spec in SPECIALIZATION_REGISTRY.values()
        if spec.lora_adapter == adapter_name
    ]


def get_parent_role_specs(parent_role: str) -> List[SpecializationSpec]:
    """Get all specializations derived from a parent role."""
    return [
        spec for spec in SPECIALIZATION_REGISTRY.values()
        if spec.parent_role == parent_role
    ]


def get_postex_specs() -> List[SpecializationSpec]:
    """Get post-exploitation specs (require authorization gate)."""
    return get_division_specs(Division.DC_POSTEX)


def get_execution_mode_for_role(role_name: str) -> str:
    """Check if any specialization with this parent_role needs desktop execution.

    Returns "desktop" if any spec requires full desktop GUI,
    "hybrid" if any spec can use either browser or desktop,
    "browser" (default) if all specs are browser-only.

    Handles case-insensitive matching since SPAWN_ORDER uses lowercase
    specialty names (e.g. "injection") while parent_role is uppercase
    (e.g. "INJECTION").
    """
    role_upper = role_name.upper()
    for spec in SPECIALIZATION_REGISTRY.values():
        if spec.parent_role.upper() == role_upper and spec.execution_mode == "desktop":
            return "desktop"
    for spec in SPECIALIZATION_REGISTRY.values():
        if spec.parent_role.upper() == role_upper and spec.execution_mode == "hybrid":
            return "hybrid"
    return "browser"
