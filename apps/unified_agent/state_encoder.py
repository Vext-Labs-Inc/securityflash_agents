"""
Shared state encoder for Brain v4.

This module mirrors ml/rl/state_encoder.py's RawState + encode_state() so that
the AGI loop at inference time produces the exact same 270-dim feature vector
that was used during training.

The canonical definitions (RawState, encode_state, RAW_STATE_DIM, etc.) live
in ml/rl/state_encoder.py.  At training time the mega_data_pipeline imports
that directly.  At inference time inside agent containers ml/ is NOT on
sys.path, so we duplicate the constants and encoding logic here.

**If you change feature ordering in ml/rl/state_encoder.py you MUST update
this file to match.**
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# ── Action Space (must match ml/rl/state_encoder.py) ───────────────────────

CLI_TOOLS = [
    "dns.subdomain_enum", "dns.dns_resolve", "web.port_scan",
    "web.crawl", "web.dir_bruteforce", "web.param_discovery",
    "web.tech_fingerprint", "web.http_probe", "web.link_finder",
    "web.api_discover", "web.dast_scan", "web.secret_scan",
    "vuln.sqli", "vuln.xss", "vuln.crlf", "vuln.command_injection",
    "vuln.ssrf", "vuln.lfi", "vuln.ssti",
    "ssl.audit", "ssl.test",
    "cms.wordpress_scan",
    "code.sast", "code.dependency_scan",
    "recon.google_dork", "recon.whois", "recon.asn_lookup",
    "recon.wayback", "recon.js_analysis",
    "auth.brute_force", "auth.default_creds",
    "network.service_enum", "network.smb_enum", "network.snmp_enum",
]

BROWSER_SUBTYPES = [
    "navigate", "fill_form", "click_element", "upload_file",
    "check_source", "screenshot", "javascript_eval", "intercept_request",
]

SHELL_CATEGORIES = [
    "file_read", "env_inspect", "process_list", "network_probe", "flag_search",
]

OTHER_ACTIONS = ["wait", "analyze", "research"]

ACTION_VOCAB = CLI_TOOLS + BROWSER_SUBTYPES + SHELL_CATEGORIES + OTHER_ACTIONS
ACTION_TO_IDX = {a: i for i, a in enumerate(ACTION_VOCAB)}
NUM_ACTIONS = len(ACTION_VOCAB)

ACTION_TYPE_VOCAB = ["cli_tool", "browser", "shell", "wait", "analyze", "research"]
ACTION_TYPE_TO_IDX = {t: i for i, t in enumerate(ACTION_TYPE_VOCAB)}
NUM_ACTION_TYPES = len(ACTION_TYPE_VOCAB)

# ── Failure Classes ─────────────────────────────────────────────────────────

FAILURE_CLASSES = [
    "WAF_BLOCK", "RATE_LIMIT", "SANITIZATION", "AUTH_BARRIER",
    "HARDENING", "INCORRECT_ASSUMPTION", "TOOL_ERROR", "TIMEOUT", "UNKNOWN",
]
FAILURE_TO_IDX = {f: i for i, f in enumerate(FAILURE_CLASSES)}
NUM_FAILURE_CLASSES = len(FAILURE_CLASSES)

# ── Phases ──────────────────────────────────────────────────────────────────

PHASES = [
    "PASSIVE_RECON", "ACTIVE_RECON", "ENUMERATION", "VULNERABILITY_SCANNING",
    "WEB_APPLICATION_TESTING", "AUTHENTICATION_TESTING", "AUTHORIZATION_TESTING",
    "SESSION_MANAGEMENT", "INPUT_VALIDATION", "BUSINESS_LOGIC",
    "API_TESTING", "CRYPTOGRAPHY", "VALIDATION_GATE",
    "POST_EXPLOITATION", "REPORTING",
]
PHASE_TO_IDX = {p: i for i, p in enumerate(PHASES)}
NUM_PHASES = len(PHASES)

# ── Specialties ─────────────────────────────────────────────────────────────

SPECIALTIES = [
    "RECON", "ASSET_INVENTORY", "SUBDOMAIN_ENUM", "PORT_SCAN",
    "TECH_FINGERPRINT", "CRAWL", "DIR_BRUTEFORCE", "PARAM_DISCOVERY",
    "SQLI", "XSS", "COMMAND_INJECTION", "SSRF", "LFI", "SSTI",
    "CRLF", "AUTH_BYPASS", "IDOR", "CSRF", "JWT",
    "GRAPHQL", "API_ABUSE", "UPLOAD", "DESERIALIZATION",
    "PRIVILEGE_ESCALATION", "BUSINESS_LOGIC", "CRYPTO",
    "SAST_ANALYST", "SECRET_SCAN", "COORDINATOR", "GENERALIST",
]
SPECIALTY_TO_IDX = {s: i for i, s in enumerate(SPECIALTIES)}
NUM_SPECIALTIES = len(SPECIALTIES)

# ── WAF / Tech Stack ───────────────────────────────────────────────────────

WAF_VENDORS = ["cloudflare", "akamai", "aws_waf", "modsecurity", "imperva", "none"]
WAF_TO_IDX = {w: i for i, w in enumerate(WAF_VENDORS)}
NUM_WAF_VENDORS = len(WAF_VENDORS)

TECH_STACKS = [
    "php", "python", "java", "nodejs", "ruby", "dotnet", "go", "rust",
    "react", "angular", "vue", "jquery", "wordpress", "drupal", "joomla",
    "nginx", "apache", "iis", "tomcat", "express",
    "mysql", "postgresql", "mongodb", "redis", "sqlite",
    "aws", "azure", "gcp", "docker", "kubernetes",
]
TECH_TO_IDX = {t: i for i, t in enumerate(TECH_STACKS)}
NUM_TECH_STACKS = len(TECH_STACKS)

# ── Dimension constants (must match ml/rl/state_encoder.py) ─────────────────

DIM_TARGET_CONTEXT = NUM_TECH_STACKS + NUM_WAF_VENDORS + 4 + 1   # 41
DIM_PHASE_CONTEXT = NUM_PHASES + NUM_SPECIALTIES                  # 45
DIM_ACTION_HISTORY = 10 * 3 + NUM_ACTIONS                        # 79
DIM_ENDPOINT_CONTEXT = 6 + NUM_FAILURE_CLASSES + 1                # 16
DIM_DISCOVERY_STATE = 8
DIM_CROSS_RUN = 5 + 10                                           # 15
DIM_RESPONSE_EMBEDDING = 64
DIM_ANOMALY = 1

RAW_STATE_DIM = (
    DIM_TARGET_CONTEXT + DIM_PHASE_CONTEXT + DIM_ACTION_HISTORY +
    DIM_ENDPOINT_CONTEXT + DIM_DISCOVERY_STATE + DIM_CROSS_RUN +
    DIM_RESPONSE_EMBEDDING + DIM_ANOMALY
)


# ── RawState dataclass ──────────────────────────────────────────────────────

@dataclass
class RawState:
    """Raw state representation — same schema as ml/rl/state_encoder.RawState."""
    # Target context
    tech_stack: List[str] = field(default_factory=list)
    waf_detected: bool = False
    waf_vendor: str = "none"
    http_code_dist: Dict[str, int] = field(default_factory=dict)

    # Phase context
    current_phase: str = "PASSIVE_RECON"
    specialty: str = "GENERALIST"

    # Action history
    recent_actions: List[Dict[str, Any]] = field(default_factory=list)
    tool_success_counts: Dict[str, Tuple[int, int]] = field(default_factory=dict)

    # Endpoint context
    current_endpoint: Optional[str] = None
    endpoint_action_count: int = 0
    endpoint_failure_classes: Dict[str, int] = field(default_factory=dict)
    endpoint_success_count: int = 0
    endpoint_has_params: bool = False
    endpoint_has_forms: bool = False
    endpoint_depth: int = 0

    # Discovery state
    total_findings: int = 0
    validated_findings: int = 0
    false_positives: int = 0
    finding_rate: float = 0.0
    time_since_last_finding_sec: float = 0.0
    unique_domains: int = 0
    unique_params: int = 0
    queue_depth: int = 0

    # Cross-run learnings
    past_finding_count: int = 0
    past_bypass_count: int = 0
    hardened_endpoint_count: int = 0
    past_false_positive_count: int = 0
    technique_effectiveness: Dict[str, float] = field(default_factory=dict)

    # Response embedding (Layer 11, 64-dim)
    response_embedding: List[float] = field(default_factory=lambda: [0.0] * 64)

    # Anomaly score (Layer 16)
    anomaly_score: float = 0.0


# ── encode_state ────────────────────────────────────────────────────────────

def encode_state(raw: RawState) -> List[float]:
    """
    Encode a RawState into a fixed-dimension list of floats.

    Returns:
        List of RAW_STATE_DIM floats — identical ordering to
        ml/rl/state_encoder.encode_state().
    """
    parts: List[float] = []

    # ── Target Context ──────────────────────────────────────────────────
    # Tech stack: multi-hot (NUM_TECH_STACKS)
    tech_vec = [0.0] * NUM_TECH_STACKS
    for tech in raw.tech_stack:
        t = tech.lower()
        if t in TECH_TO_IDX:
            tech_vec[TECH_TO_IDX[t]] = 1.0
    parts.extend(tech_vec)

    # WAF vendor: one-hot (NUM_WAF_VENDORS)
    waf_vec = [0.0] * NUM_WAF_VENDORS
    waf_key = raw.waf_vendor.lower() if raw.waf_vendor else "none"
    if waf_key in WAF_TO_IDX:
        waf_vec[WAF_TO_IDX[waf_key]] = 1.0
    else:
        waf_vec[WAF_TO_IDX["none"]] = 1.0
    parts.extend(waf_vec)

    # HTTP code distribution: 4 values (2xx, 3xx, 4xx, 5xx)
    total_codes = sum(raw.http_code_dist.values()) or 1
    parts.append(raw.http_code_dist.get("2xx", 0) / total_codes)
    parts.append(raw.http_code_dist.get("3xx", 0) / total_codes)
    parts.append(raw.http_code_dist.get("4xx", 0) / total_codes)
    parts.append(raw.http_code_dist.get("5xx", 0) / total_codes)

    # WAF detected binary: 1 value
    parts.append(1.0 if raw.waf_detected else 0.0)

    # ── Phase Context ───────────────────────────────────────────────────
    # Phase one-hot (NUM_PHASES)
    phase_vec = [0.0] * NUM_PHASES
    phase_key = raw.current_phase.upper()
    if phase_key in PHASE_TO_IDX:
        phase_vec[PHASE_TO_IDX[phase_key]] = 1.0
    parts.extend(phase_vec)

    # Specialty one-hot (NUM_SPECIALTIES)
    spec_vec = [0.0] * NUM_SPECIALTIES
    spec_key = raw.specialty.upper()
    if spec_key in SPECIALTY_TO_IDX:
        spec_vec[SPECIALTY_TO_IDX[spec_key]] = 1.0
    parts.extend(spec_vec)

    # ── Action History ──────────────────────────────────────────────────
    # Last 10 actions: each (type_norm, tool_norm, success) = 30 values
    action_hist = [0.0] * (10 * 3)
    for i, action in enumerate(raw.recent_actions[-10:]):
        base = i * 3
        action_type = action.get("action_type", "cli_tool")
        if action_type in ACTION_TYPE_TO_IDX:
            action_hist[base] = (
                ACTION_TYPE_TO_IDX[action_type] / max(NUM_ACTION_TYPES - 1, 1)
            )
        tool_id = action.get("command_id", "")
        if tool_id in ACTION_TO_IDX:
            action_hist[base + 1] = (
                ACTION_TO_IDX[tool_id] / max(NUM_ACTIONS - 1, 1)
            )
        action_hist[base + 2] = 1.0 if action.get("success", False) else 0.0
    parts.extend(action_hist)

    # Per-tool success rates (NUM_ACTIONS)
    tool_rates = [0.0] * NUM_ACTIONS
    for tool, (successes, total) in raw.tool_success_counts.items():
        if tool in ACTION_TO_IDX and total > 0:
            tool_rates[ACTION_TO_IDX[tool]] = successes / total
    parts.extend(tool_rates)

    # ── Endpoint Context ────────────────────────────────────────────────
    # 6 scalar features
    parts.append(min(raw.endpoint_action_count / 20.0, 1.0))
    parts.append(1.0 if raw.endpoint_has_params else 0.0)
    parts.append(1.0 if raw.endpoint_has_forms else 0.0)
    parts.append(min(raw.endpoint_depth / 10.0, 1.0))
    parts.append(min(raw.endpoint_success_count / 10.0, 1.0))
    parts.append(1.0 if raw.endpoint_action_count > 0 else 0.0)

    # Failure class histogram (NUM_FAILURE_CLASSES)
    fail_vec = [0.0] * NUM_FAILURE_CLASSES
    total_fails = sum(raw.endpoint_failure_classes.values()) or 1
    for fc, count in raw.endpoint_failure_classes.items():
        fc_upper = fc.upper()
        if fc_upper in FAILURE_TO_IDX:
            fail_vec[FAILURE_TO_IDX[fc_upper]] = count / total_fails
    parts.extend(fail_vec)

    # Endpoint success count (normalized): 1 value
    parts.append(min(raw.endpoint_success_count / 10.0, 1.0))

    # ── Discovery State ─────────────────────────────────────────────────
    parts.append(min(raw.total_findings / 50.0, 1.0))
    parts.append(min(raw.validated_findings / 20.0, 1.0))
    parts.append(min(raw.false_positives / 20.0, 1.0))
    parts.append(min(raw.finding_rate, 1.0))
    parts.append(min(math.log1p(raw.time_since_last_finding_sec) / 10.0, 1.0))
    parts.append(min(raw.unique_domains / 50.0, 1.0))
    parts.append(min(raw.unique_params / 100.0, 1.0))
    parts.append(min(raw.queue_depth / 200.0, 1.0))

    # ── Cross-Run Context ───────────────────────────────────────────────
    parts.append(min(raw.past_finding_count / 100.0, 1.0))
    parts.append(min(raw.past_bypass_count / 50.0, 1.0))
    parts.append(min(raw.hardened_endpoint_count / 30.0, 1.0))
    parts.append(min(raw.past_false_positive_count / 50.0, 1.0))
    parts.append(min(len(raw.technique_effectiveness) / 20.0, 1.0))

    # Top-10 technique effectiveness scores (sorted desc)
    sorted_tech = sorted(
        raw.technique_effectiveness.items(),
        key=lambda x: x[1],
        reverse=True,
    )[:10]
    tech_eff = [0.0] * 10
    for i, (_, rate) in enumerate(sorted_tech):
        tech_eff[i] = rate
    parts.extend(tech_eff)

    # ── Response Embedding (64-dim) ─────────────────────────────────────
    emb = list(raw.response_embedding[:64])
    if len(emb) < 64:
        emb.extend([0.0] * (64 - len(emb)))
    parts.extend(emb)

    # ── Anomaly Score (1-dim) ───────────────────────────────────────────
    parts.append(min(raw.anomaly_score, 10.0) / 10.0)

    assert len(parts) == RAW_STATE_DIM, (
        f"encode_state produced {len(parts)} dims, expected {RAW_STATE_DIM}"
    )
    return parts
