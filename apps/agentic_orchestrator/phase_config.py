"""
Phase configuration for SwarmManager 15-phase lifecycle.

Maps pentest phases to their task sets, completion criteria,
and phase ordering. Pure Python constants — safe to import anywhere
(no ORM model imports that trigger mapper conflicts).
"""
from typing import Dict, List, Optional, Set, Tuple

# Import pure Python enum and constants (no ORM)
from apps.api.models.pentest_phase import (
    PentestPhase,
    PHASE_TRANSITIONS,
    REQUIRED_PHASES,
    OPTIONAL_PHASES,
    get_phase_number,
    get_phase_display_name,
)


# Phase ordering for iteration (16 phases in sequence — SAST phase is optional)
PHASE_ORDER: List[PentestPhase] = [
    PentestPhase.INTAKE_AUTHORIZATION,       # 01
    PentestPhase.SCOPE_NORMALIZATION,        # 02
    PentestPhase.PASSIVE_RECON,              # 03
    PentestPhase.ACTIVE_RECON,               # 04
    PentestPhase.ENUMERATION,                # 05
    PentestPhase.AUTH_MAPPING,               # 06
    PentestPhase.SURFACE_MODELING,           # 07
    PentestPhase.AUTOMATED_SCANNING,         # 08
    PentestPhase.CANDIDATE_SYNTHESIS,        # 09
    PentestPhase.EXPLOITABILITY_ANALYSIS,    # 10
    PentestPhase.ACTIVE_HUNTING,             # 11
    PentestPhase.EVIDENCE_CAPTURE,           # 12
    PentestPhase.VALIDATION_GATE,            # 13
    PentestPhase.RISK_SCORING,               # 14
    PentestPhase.REPORTING,                  # 15
]

# Phases that auto-advance (validation/setup only, no agent tasks needed)
AUTO_ADVANCE_PHASES: Set[PentestPhase] = {
    PentestPhase.INTAKE_AUTHORIZATION,   # 01 — run has authorization by definition
    PentestPhase.SCOPE_NORMALIZATION,    # 02 — scope already set at run creation
    PentestPhase.EVIDENCE_CAPTURE,       # 12 — evidence captured during scanning phases
}

# Phases that call API services (scoring, gate, finalization)
API_SERVICE_PHASES: Set[PentestPhase] = {
    PentestPhase.RISK_SCORING,   # 14 — calls risk_scoring_service.run_phase_14()
    PentestPhase.REPORTING,      # 15 — calls run_completion_service.complete_run()
}

# Phases that use LLM reasoning (SwarmManager calls Strategist internally)
LLM_REASONING_PHASES: Set[PentestPhase] = {
    PentestPhase.SURFACE_MODELING,           # 07 — LLM synthesizes attack surface model
    PentestPhase.CANDIDATE_SYNTHESIS,        # 09 — LLM creates candidate findings from scan results
    PentestPhase.EXPLOITABILITY_ANALYSIS,    # 10 — LLM assesses exploitability of candidates
}

# Phase -> command_ids mapping (which CLI tasks to create per phase)
PHASE_TASK_MAP: Dict[PentestPhase, List[str]] = {
    PentestPhase.PASSIVE_RECON: [
        "dns.subdomain_enum",
        "dns.resolve",
        "secret.trufflehog",
    ],
    PentestPhase.ACTIVE_RECON: [
        "web.crawl",
        "network.port_scan",
        "network.fast_scan",
        "web.js_endpoints",
        "secret.js_secrets",
    ],
    PentestPhase.ENUMERATION: [
        "web.directory_brute",
        "web.param_discovery",
        "api.endpoint_probe",
        "api.route_brute",
    ],
    PentestPhase.AUTH_MAPPING: [
        "browser.auth_test",
    ],
    PentestPhase.AUTOMATED_SCANNING: [
        "web.dast_scan",
        "ssl.analyze",
        "ssl.test",
        "vuln.xss",
        "vuln.crlf",
        "vuln.sqli",            # sqlmap: SQL injection (proactive)
        "vuln.cmdi",            # commix: command injection (proactive)
        "sast.semgrep",
        "supply_chain.trivy",
        # Conditional follow-ups (created by reactive pipeline):
        # "vuln.wordpress" — if WordPress detected
        # "vuln.jwt" — if JWT tokens found
        # "api.fuzz" — if API endpoints found
    ],
    PentestPhase.ACTIVE_HUNTING: [
        # BROWSE_OPERATOR tasks (command_id=None, task_type=BROWSE_OPERATOR)
    ],
}

# Phase completion criteria
# "no_tasks_required" — phase completes immediately (auto-advance)
# "all_tasks_terminal" — all tasks with this phase must be SUCCESS/FAILED/etc.
# "api_service_done" — phase completes after calling an API service
# "llm_reasoning_done" — phase completes after LLM reasoning run
PHASE_COMPLETION_CRITERIA: Dict[PentestPhase, str] = {
    PentestPhase.INTAKE_AUTHORIZATION: "no_tasks_required",
    PentestPhase.SCOPE_NORMALIZATION: "no_tasks_required",
    PentestPhase.PASSIVE_RECON: "all_tasks_terminal",
    PentestPhase.ACTIVE_RECON: "all_tasks_terminal",
    PentestPhase.ENUMERATION: "all_tasks_terminal",
    PentestPhase.AUTH_MAPPING: "all_tasks_terminal",
    PentestPhase.SURFACE_MODELING: "llm_reasoning_done",
    PentestPhase.AUTOMATED_SCANNING: "all_tasks_terminal",
    PentestPhase.CANDIDATE_SYNTHESIS: "llm_reasoning_done",
    PentestPhase.EXPLOITABILITY_ANALYSIS: "llm_reasoning_done",
    PentestPhase.ACTIVE_HUNTING: "all_tasks_terminal",
    PentestPhase.EVIDENCE_CAPTURE: "no_tasks_required",
    PentestPhase.VALIDATION_GATE: "all_tasks_terminal",
    PentestPhase.RISK_SCORING: "api_service_done",
    PentestPhase.REPORTING: "api_service_done",
}

# Phase → operator chain mapping
# Phases in this map use OPERATOR_CHAIN tasks (one per domain)
# instead of individual per-tool tasks. Phases NOT in this map
# fall back to PHASE_TASK_MAP per-tool dispatch.
PHASE_CHAIN_MAP: Dict[PentestPhase, List[str]] = {
    PentestPhase.PASSIVE_RECON: ["RECON_CHAIN"],
    PentestPhase.ENUMERATION: ["ENUM_CHAIN"],
    PentestPhase.AUTOMATED_SCANNING: ["SCAN_CHAIN"],
}

# Heavy tools dispatched as standalone SCAN_WEB tasks alongside chains.
# These run in their own pods with unlimited time — too heavy for chains.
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

# Priority assignments per phase (higher = dispatched first)
PHASE_PRIORITIES: Dict[PentestPhase, int] = {
    PentestPhase.PASSIVE_RECON: 10,
    PentestPhase.ACTIVE_RECON: 9,
    PentestPhase.ENUMERATION: 8,
    PentestPhase.AUTH_MAPPING: 7,
    PentestPhase.AUTOMATED_SCANNING: 9,
    PentestPhase.ACTIVE_HUNTING: 7,
    PentestPhase.VALIDATION_GATE: 10,
}

# Time-based phase progression for autonomous mode (minutes from run start).
# Agents self-direct, so these are observability markers + triggers for
# validation sweep (Phase 13) and finalization (Phase 15).
AUTONOMOUS_PHASE_TIMELINE: Dict[PentestPhase, int] = {
    PentestPhase.INTAKE_AUTHORIZATION: 0,
    PentestPhase.SCOPE_NORMALIZATION: 0,
    PentestPhase.PASSIVE_RECON: 2,
    PentestPhase.ACTIVE_RECON: 3,
    PentestPhase.ENUMERATION: 6,
    PentestPhase.AUTH_MAPPING: 8,
    PentestPhase.SURFACE_MODELING: 9,
    PentestPhase.AUTOMATED_SCANNING: 15,
    PentestPhase.CANDIDATE_SYNTHESIS: 16,
    PentestPhase.EXPLOITABILITY_ANALYSIS: 17,
    PentestPhase.ACTIVE_HUNTING: 25,
    PentestPhase.EVIDENCE_CAPTURE: 26,
    PentestPhase.VALIDATION_GATE: 30,
    PentestPhase.RISK_SCORING: 32,
    PentestPhase.REPORTING: 33,
}

DEFAULT_AUTONOMOUS_DURATION_MINUTES = 35


# ── Execution Graph Templates ────────────────────────────────────────────────
# When VEXT_EXECUTION_GRAPH_ENABLED=true, the orchestrator uses these template
# definitions instead of PHASE_CHAIN_MAP. Each profile defines a DAG structure
# that the GraphPlanner materializes per-domain.

GRAPH_TEMPLATE_CONFIGS: Dict[str, Dict] = {
    "default": {
        # Recon → Enum → Scan pipeline (matches PHASE_CHAIN_MAP exactly)
        "stages": [
            {"id": "recon", "chain": "RECON_CHAIN", "task_type": "OPERATOR_CHAIN", "deps": []},
            {"id": "enum", "chain": "ENUM_CHAIN", "task_type": "OPERATOR_CHAIN", "deps": ["recon"]},
            {"id": "dir_brute", "command": "web.directory_brute", "task_type": "SCAN_WEB", "deps": ["recon"]},
            {"id": "route_brute", "command": "api.route_brute", "task_type": "SCAN_WEB", "deps": ["recon"]},
            {"id": "scan", "chain": "SCAN_CHAIN", "task_type": "OPERATOR_CHAIN", "deps": ["enum"]},
            {"id": "dast", "command": "web.dast_scan", "task_type": "SCAN_WEB", "deps": ["enum"]},
            {"id": "xss", "command": "vuln.xss", "task_type": "SCAN_WEB", "deps": ["enum"]},
            {"id": "crlf", "command": "vuln.crlf", "task_type": "SCAN_WEB", "deps": ["enum"]},
            {"id": "sqli", "command": "vuln.sqli", "task_type": "SCAN_WEB", "deps": ["enum"]},
            {"id": "cmdi", "command": "vuln.cmdi", "task_type": "SCAN_WEB", "deps": ["enum"]},
            {"id": "hunt", "command": None, "task_type": "BROWSE_OPERATOR",
             "deps": ["scan"], "fan_out_from": "scan", "max_parallel": 5},
        ],
    },
    "stealth": {
        # Slower, lower-profile: recon only, then targeted enum, then selective scan
        "stages": [
            {"id": "recon", "chain": "RECON_CHAIN", "task_type": "OPERATOR_CHAIN", "deps": []},
            {"id": "enum", "chain": "ENUM_CHAIN", "task_type": "OPERATOR_CHAIN", "deps": ["recon"]},
            {"id": "scan", "chain": "SCAN_CHAIN", "task_type": "OPERATOR_CHAIN", "deps": ["enum"]},
        ],
    },
    "fast": {
        # Parallel recon + enum, then scan everything at once
        "stages": [
            {"id": "recon", "chain": "RECON_CHAIN", "task_type": "OPERATOR_CHAIN", "deps": []},
            {"id": "enum", "chain": "ENUM_CHAIN", "task_type": "OPERATOR_CHAIN", "deps": []},
            {"id": "scan", "chain": "SCAN_CHAIN", "task_type": "OPERATOR_CHAIN", "deps": ["recon", "enum"]},
            {"id": "dast", "command": "web.dast_scan", "task_type": "SCAN_WEB", "deps": ["recon"]},
            {"id": "xss", "command": "vuln.xss", "task_type": "SCAN_WEB", "deps": ["recon"]},
            {"id": "sqli", "command": "vuln.sqli", "task_type": "SCAN_WEB", "deps": ["recon"]},
        ],
    },
}


# Re-export PHASE_ROLE_MAP from division taxonomy for convenience.
# Maps each phase to the active specialization IDs for the 15 pod slots.
try:
    from apps.unified_agent.division_taxonomy import PHASE_ROLE_MAP  # noqa: F401
except ImportError:
    PHASE_ROLE_MAP: Dict[PentestPhase, List[str]] = {}  # type: ignore[no-redef]


def get_next_phase(current: PentestPhase) -> Optional[PentestPhase]:
    """Get the next phase in the sequence (first allowed transition)."""
    allowed = PHASE_TRANSITIONS.get(current, [])
    return allowed[0] if allowed else None


def get_phase_index(phase: PentestPhase) -> int:
    """Get the index of a phase in PHASE_ORDER."""
    return PHASE_ORDER.index(phase)
