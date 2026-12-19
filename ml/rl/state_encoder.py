"""
VEXT Brain - State Encoder

Converts raw pentesting telemetry into fixed-dimension feature vectors
for the Decision Transformer policy network.

State dimensions (~270 raw features → 256-dim encoded):
  - Target context:    ~40 dims (tech stack, WAF, HTTP codes)
  - Phase context:     ~20 dims (phase one-hot, specialty one-hot)
  - Action history:    ~80 dims (last 10 actions, per-tool success rates)
  - Endpoint context:  ~30 dims (prior attempts, failure classes)
  - Discovery state:   ~15 dims (findings, finding rate, queue depth)
  - Cross-run context: ~20 dims (past bypasses, hardened patterns)
  - Response embedding: 64 dims (Layer 11 contrastive encoder)
  - Anomaly score:      1 dim  (Layer 16 normalizing flow)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple


# ── Action Space ─────────────────────────────────────────────────────────────

# CLI tools aligned with COMMAND_TO_RUNNER in unified_agent_entrypoint.py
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

SHELL_CATEGORIES = ["file_read", "env_inspect", "process_list", "network_probe", "flag_search"]

OTHER_ACTIONS = ["wait", "analyze", "research"]

# Full action vocabulary
ACTION_VOCAB = CLI_TOOLS + BROWSER_SUBTYPES + SHELL_CATEGORIES + OTHER_ACTIONS
ACTION_TO_IDX = {a: i for i, a in enumerate(ACTION_VOCAB)}
NUM_ACTIONS = len(ACTION_VOCAB)

# Action type grouping
ACTION_TYPE_VOCAB = ["cli_tool", "browser", "shell", "wait", "analyze", "research"]
ACTION_TYPE_TO_IDX = {t: i for i, t in enumerate(ACTION_TYPE_VOCAB)}
NUM_ACTION_TYPES = len(ACTION_TYPE_VOCAB)

# ── Failure Classes ──────────────────────────────────────────────────────────

FAILURE_CLASSES = [
    "WAF_BLOCK", "RATE_LIMIT", "SANITIZATION", "AUTH_BARRIER",
    "HARDENING", "INCORRECT_ASSUMPTION", "TOOL_ERROR", "TIMEOUT", "UNKNOWN",
]
FAILURE_TO_IDX = {f: i for i, f in enumerate(FAILURE_CLASSES)}
NUM_FAILURE_CLASSES = len(FAILURE_CLASSES)

# ── Phases ───────────────────────────────────────────────────────────────────

PHASES = [
    "PASSIVE_RECON", "ACTIVE_RECON", "ENUMERATION", "VULNERABILITY_SCANNING",
    "WEB_APPLICATION_TESTING", "AUTHENTICATION_TESTING", "AUTHORIZATION_TESTING",
    "SESSION_MANAGEMENT", "INPUT_VALIDATION", "BUSINESS_LOGIC",
    "API_TESTING", "CRYPTOGRAPHY", "VALIDATION_GATE",
    "POST_EXPLOITATION", "REPORTING",
]
PHASE_TO_IDX = {p: i for i, p in enumerate(PHASES)}
NUM_PHASES = len(PHASES)

# ── Specialties (top 30) ────────────────────────────────────────────────────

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

# ── WAF Vendors ──────────────────────────────────────────────────────────────

WAF_VENDORS = ["cloudflare", "akamai", "aws_waf", "modsecurity", "imperva", "none"]
WAF_TO_IDX = {w: i for i, w in enumerate(WAF_VENDORS)}
NUM_WAF_VENDORS = len(WAF_VENDORS)

# ── Tech Stack (top 30) ─────────────────────────────────────────────────────

TECH_STACKS = [
    "php", "python", "java", "nodejs", "ruby", "dotnet", "go", "rust",
    "react", "angular", "vue", "jquery", "wordpress", "drupal", "joomla",
    "nginx", "apache", "iis", "tomcat", "express",
    "mysql", "postgresql", "mongodb", "redis", "sqlite",
    "aws", "azure", "gcp", "docker", "kubernetes",
]
TECH_TO_IDX = {t: i for i, t in enumerate(TECH_STACKS)}
NUM_TECH_STACKS = len(TECH_STACKS)


# ── Dimension Constants ──────────────────────────────────────────────────────

DIM_TARGET_CONTEXT = NUM_TECH_STACKS + NUM_WAF_VENDORS + 4 + 1  # tech + waf + http_dist + waf_detected
DIM_PHASE_CONTEXT = NUM_PHASES + NUM_SPECIALTIES
DIM_ACTION_HISTORY = 10 * 3 + NUM_ACTIONS  # last 10 actions (type+tool+success) + per-tool success rates
DIM_ENDPOINT_CONTEXT = 6 + NUM_FAILURE_CLASSES + 1  # endpoint features + failure hist + success count
DIM_DISCOVERY_STATE = 8
DIM_CROSS_RUN = 5 + 10  # aggregate stats + top-10 technique effectiveness
DIM_RESPONSE_EMBEDDING = 64  # contrastive encoder output (Layer 11) + anomaly score (Layer 16)
DIM_ANOMALY = 1  # anomaly score from normalizing flow (Layer 16)

RAW_STATE_DIM = (
    DIM_TARGET_CONTEXT + DIM_PHASE_CONTEXT + DIM_ACTION_HISTORY +
    DIM_ENDPOINT_CONTEXT + DIM_DISCOVERY_STATE + DIM_CROSS_RUN +
    DIM_RESPONSE_EMBEDDING + DIM_ANOMALY
)

ENCODED_STATE_DIM = 256  # Output dimension after linear projection


@dataclass
class RawState:
    """Raw state representation extracted from telemetry data."""
    # Target context
    tech_stack: List[str] = field(default_factory=list)
    waf_detected: bool = False
    waf_vendor: str = "none"
    http_code_dist: Dict[str, int] = field(default_factory=dict)  # {2xx: N, 3xx: N, ...}

    # Phase context
    current_phase: str = "PASSIVE_RECON"
    specialty: str = "GENERALIST"

    # Action history
    recent_actions: List[Dict[str, Any]] = field(default_factory=list)  # last 10
    tool_success_counts: Dict[str, Tuple[int, int]] = field(default_factory=dict)  # tool -> (success, total)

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
    finding_rate: float = 0.0  # findings per 100 actions
    time_since_last_finding_sec: float = 0.0
    unique_domains: int = 0
    unique_params: int = 0
    queue_depth: int = 0

    # Cross-run learnings
    past_finding_count: int = 0
    past_bypass_count: int = 0
    hardened_endpoint_count: int = 0
    past_false_positive_count: int = 0
    technique_effectiveness: Dict[str, float] = field(default_factory=dict)  # tool -> historical success rate

    # Response embedding (Layer 11 contrastive encoder output)
    response_embedding: List[float] = field(default_factory=lambda: [0.0] * 64)

    # Anomaly score (Layer 16 normalizing flow output)
    anomaly_score: float = 0.0


def encode_state(raw: RawState) -> np.ndarray:
    """
    Encode a RawState into a fixed-dimension numpy vector.

    Returns:
        np.ndarray of shape (RAW_STATE_DIM,) with float32 values.
    """
    parts = []

    # ── Target Context ───────────────────────────────────────────────────
    # Tech stack: multi-hot encoding
    tech_vec = np.zeros(NUM_TECH_STACKS, dtype=np.float32)
    for tech in raw.tech_stack:
        tech_lower = tech.lower()
        if tech_lower in TECH_TO_IDX:
            tech_vec[TECH_TO_IDX[tech_lower]] = 1.0
    parts.append(tech_vec)

    # WAF vendor: one-hot
    waf_vec = np.zeros(NUM_WAF_VENDORS, dtype=np.float32)
    waf_key = raw.waf_vendor.lower() if raw.waf_vendor else "none"
    if waf_key in WAF_TO_IDX:
        waf_vec[WAF_TO_IDX[waf_key]] = 1.0
    else:
        waf_vec[WAF_TO_IDX["none"]] = 1.0
    parts.append(waf_vec)

    # HTTP code distribution (normalized): 2xx, 3xx, 4xx, 5xx
    total_codes = sum(raw.http_code_dist.values()) or 1
    http_vec = np.array([
        raw.http_code_dist.get("2xx", 0) / total_codes,
        raw.http_code_dist.get("3xx", 0) / total_codes,
        raw.http_code_dist.get("4xx", 0) / total_codes,
        raw.http_code_dist.get("5xx", 0) / total_codes,
    ], dtype=np.float32)
    parts.append(http_vec)

    # WAF detected binary
    parts.append(np.array([1.0 if raw.waf_detected else 0.0], dtype=np.float32))

    # ── Phase Context ────────────────────────────────────────────────────
    # Phase one-hot
    phase_vec = np.zeros(NUM_PHASES, dtype=np.float32)
    phase_key = raw.current_phase.upper()
    if phase_key in PHASE_TO_IDX:
        phase_vec[PHASE_TO_IDX[phase_key]] = 1.0
    parts.append(phase_vec)

    # Specialty one-hot
    spec_vec = np.zeros(NUM_SPECIALTIES, dtype=np.float32)
    spec_key = raw.specialty.upper()
    if spec_key in SPECIALTY_TO_IDX:
        spec_vec[SPECIALTY_TO_IDX[spec_key]] = 1.0
    parts.append(spec_vec)

    # ── Action History ───────────────────────────────────────────────────
    # Last 10 actions: each encoded as (action_type_idx/NUM_TYPES, tool_idx/NUM_ACTIONS, success)
    action_hist = np.zeros(10 * 3, dtype=np.float32)
    for i, action in enumerate(raw.recent_actions[-10:]):
        base = i * 3
        action_type = action.get("action_type", "cli_tool")
        if action_type in ACTION_TYPE_TO_IDX:
            action_hist[base] = ACTION_TYPE_TO_IDX[action_type] / max(NUM_ACTION_TYPES - 1, 1)

        tool_id = action.get("command_id", "")
        if tool_id in ACTION_TO_IDX:
            action_hist[base + 1] = ACTION_TO_IDX[tool_id] / max(NUM_ACTIONS - 1, 1)

        action_hist[base + 2] = 1.0 if action.get("success", False) else 0.0
    parts.append(action_hist)

    # Per-tool success rates
    tool_rates = np.zeros(NUM_ACTIONS, dtype=np.float32)
    for tool, (successes, total) in raw.tool_success_counts.items():
        if tool in ACTION_TO_IDX and total > 0:
            tool_rates[ACTION_TO_IDX[tool]] = successes / total
    parts.append(tool_rates)

    # ── Endpoint Context ─────────────────────────────────────────────────
    endpoint_vec = np.array([
        min(raw.endpoint_action_count / 20.0, 1.0),  # normalized
        1.0 if raw.endpoint_has_params else 0.0,
        1.0 if raw.endpoint_has_forms else 0.0,
        min(raw.endpoint_depth / 10.0, 1.0),  # normalized
        min(raw.endpoint_success_count / 10.0, 1.0),
        1.0 if raw.endpoint_action_count > 0 else 0.0,  # has been visited
    ], dtype=np.float32)
    parts.append(endpoint_vec)

    # Failure class histogram for current endpoint
    fail_vec = np.zeros(NUM_FAILURE_CLASSES, dtype=np.float32)
    total_fails = sum(raw.endpoint_failure_classes.values()) or 1
    for fc, count in raw.endpoint_failure_classes.items():
        fc_upper = fc.upper()
        if fc_upper in FAILURE_TO_IDX:
            fail_vec[FAILURE_TO_IDX[fc_upper]] = count / total_fails
    parts.append(fail_vec)

    # Endpoint success count (normalized)
    parts.append(np.array([min(raw.endpoint_success_count / 10.0, 1.0)], dtype=np.float32))

    # ── Discovery State ──────────────────────────────────────────────────
    discovery_vec = np.array([
        min(raw.total_findings / 50.0, 1.0),
        min(raw.validated_findings / 20.0, 1.0),
        min(raw.false_positives / 20.0, 1.0),
        min(raw.finding_rate, 1.0),
        min(np.log1p(raw.time_since_last_finding_sec) / 10.0, 1.0),
        min(raw.unique_domains / 50.0, 1.0),
        min(raw.unique_params / 100.0, 1.0),
        min(raw.queue_depth / 200.0, 1.0),
    ], dtype=np.float32)
    parts.append(discovery_vec)

    # ── Cross-Run Context ────────────────────────────────────────────────
    cross_run_vec = np.array([
        min(raw.past_finding_count / 100.0, 1.0),
        min(raw.past_bypass_count / 50.0, 1.0),
        min(raw.hardened_endpoint_count / 30.0, 1.0),
        min(raw.past_false_positive_count / 50.0, 1.0),
        min(len(raw.technique_effectiveness) / 20.0, 1.0),
    ], dtype=np.float32)
    parts.append(cross_run_vec)

    # Top-10 technique effectiveness scores (sorted by success rate)
    sorted_tech = sorted(
        raw.technique_effectiveness.items(),
        key=lambda x: x[1],
        reverse=True,
    )[:10]
    tech_eff_vec = np.zeros(10, dtype=np.float32)
    for i, (_, rate) in enumerate(sorted_tech):
        tech_eff_vec[i] = rate
    parts.append(tech_eff_vec)

    # ── Response Embedding (Layer 11, 64-dim) ──────────────────────────
    resp_emb = np.array(raw.response_embedding[:64], dtype=np.float32)
    if len(resp_emb) < 64:
        resp_emb = np.pad(resp_emb, (0, 64 - len(resp_emb)))
    parts.append(resp_emb)

    # ── Anomaly Score (Layer 16, 1-dim) ────────────────────────────────
    parts.append(np.array([min(raw.anomaly_score, 10.0) / 10.0], dtype=np.float32))

    return np.concatenate(parts)


def encode_action(action_type: str, command_id: str) -> Tuple[int, int]:
    """
    Encode an action into (action_type_idx, tool_idx) integers.

    Args:
        action_type: One of ACTION_TYPE_VOCAB
        command_id: Tool command ID or browser subtype

    Returns:
        (action_type_idx, tool_idx) tuple
    """
    type_idx = ACTION_TYPE_TO_IDX.get(action_type, 0)

    # Map action to flat vocabulary
    tool_idx = ACTION_TO_IDX.get(command_id, 0)

    # For browser actions, try matching subtype
    if action_type == "browser" and command_id not in ACTION_TO_IDX:
        for subtype in BROWSER_SUBTYPES:
            if subtype in (command_id or "").lower():
                tool_idx = ACTION_TO_IDX[subtype]
                break

    return type_idx, tool_idx


def decode_action(action_type_idx: int, tool_idx: int) -> Tuple[str, str]:
    """
    Decode action indices back to (action_type, command_id) strings.

    Args:
        action_type_idx: Index into ACTION_TYPE_VOCAB
        tool_idx: Index into ACTION_VOCAB

    Returns:
        (action_type, command_id) tuple
    """
    action_type = ACTION_TYPE_VOCAB[min(action_type_idx, NUM_ACTION_TYPES - 1)]
    command_id = ACTION_VOCAB[min(tool_idx, NUM_ACTIONS - 1)]
    return action_type, command_id
