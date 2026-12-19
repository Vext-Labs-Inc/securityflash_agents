"""
Agent Role Definitions for Specialized Security Testing Swarm.

Each role defines:
- Role ID and name
- Primary security testing domain
- Priority tools for the role
- Task types the role specializes in
- Knowledge domains for persistent memory
"""
from enum import Enum
from dataclasses import dataclass, field
from typing import List, Dict, Set, Optional, Any


class AgentRoleType(str, Enum):
    """
    Agent roles for security testing.

    Original 15 base roles (backward-compatible) plus 78 specialization IDs
    from the division taxonomy. Agent pods receive a SPECIALIZATION_ID env var
    that maps to one of these values. If absent, falls back to the 15 base roles.
    """

    # ─── Original 15 base roles ─────────────────────────────────
    AUTH_LOGIN = "AUTH_LOGIN"
    AUTH_SESSION = "AUTH_SESSION"
    API_HUNTER = "API_HUNTER"
    API_FUZZER = "API_FUZZER"
    INPUT_VALIDATOR = "INPUT_VALIDATOR"
    FILE_UPLOAD = "FILE_UPLOAD"
    IDOR_HUNTER = "IDOR_HUNTER"
    PRIV_ESCALATION = "PRIV_ESCALATION"
    BUSINESS_LOGIC = "BUSINESS_LOGIC"
    RECON = "RECON"
    INFRASTRUCTURE = "INFRASTRUCTURE"
    XSS_SPECIALIST = "XSS_SPECIALIST"
    INJECTION = "INJECTION"
    SESSION_ANALYST = "SESSION_ANALYST"
    COORDINATOR = "COORDINATOR"

    # ─── DC_RECON — Reconnaissance Division (16) ────────────────
    R01_SUBDOMAIN_ENUM = "R01_SUBDOMAIN_ENUM"
    R02_DNS_ANALYST = "R02_DNS_ANALYST"
    R03_PORT_SCANNER = "R03_PORT_SCANNER"
    R04_WEB_CRAWLER = "R04_WEB_CRAWLER"
    R05_PARAM_MINER = "R05_PARAM_MINER"
    R06_DIRECTORY_BRUTE = "R06_DIRECTORY_BRUTE"
    R07_OSINT_ANALYST = "R07_OSINT_ANALYST"
    R08_TECH_FINGERPRINT = "R08_TECH_FINGERPRINT"
    R09_API_MAPPER = "R09_API_MAPPER"
    R10_CLOUD_RECON = "R10_CLOUD_RECON"
    R11_JS_ANALYZER = "R11_JS_ANALYZER"
    R12_ENDPOINT_CLASSIFIER = "R12_ENDPOINT_CLASSIFIER"
    R13_GRAPHQL_INTROSPECTOR = "R13_GRAPHQL_INTROSPECTOR"
    R14_ASSET_CORRELATOR = "R14_ASSET_CORRELATOR"
    R15_CERT_ANALYZER = "R15_CERT_ANALYZER"
    R16_SCOPE_SENTINEL = "R16_SCOPE_SENTINEL"

    # ─── DC_VULN — Vulnerability Assessment Division (24) ───────
    V01_SQLI = "V01_SQLI"
    V02_XSS_REFLECTED = "V02_XSS_REFLECTED"
    V03_XSS_STORED = "V03_XSS_STORED"
    V04_XSS_DOM = "V04_XSS_DOM"
    V05_SSRF = "V05_SSRF"
    V06_IDOR = "V06_IDOR"
    V07_AUTH_BYPASS = "V07_AUTH_BYPASS"
    V08_CSRF = "V08_CSRF"
    V09_SSTI = "V09_SSTI"
    V10_CMDI = "V10_CMDI"
    V11_NOSQLI = "V11_NOSQLI"
    V12_LFI_RFI = "V12_LFI_RFI"
    V13_PRIV_ESC = "V13_PRIV_ESC"
    V14_CRLF = "V14_CRLF"
    V15_OPEN_REDIRECT = "V15_OPEN_REDIRECT"
    V16_PATH_TRAVERSAL = "V16_PATH_TRAVERSAL"
    V17_UPLOAD_BYPASS = "V17_UPLOAD_BYPASS"
    V18_JWT_ATTACK = "V18_JWT_ATTACK"
    V19_RACE_CONDITION = "V19_RACE_CONDITION"
    V20_CORS = "V20_CORS"
    V21_BUSINESS_LOGIC = "V21_BUSINESS_LOGIC"
    V22_XXEI = "V22_XXEI"
    V23_DESERIALIZATION = "V23_DESERIALIZATION"
    V24_MASS_ASSIGNMENT = "V24_MASS_ASSIGNMENT"

    # ─── DC_EXPLOIT — Exploitation Division (8) ─────────────────
    E01_EXPLOIT_DEVELOPER = "E01_EXPLOIT_DEVELOPER"
    E02_POC_BUILDER = "E02_POC_BUILDER"
    E03_CHAIN_ASSEMBLER = "E03_CHAIN_ASSEMBLER"
    E04_PAYLOAD_CRAFTER = "E04_PAYLOAD_CRAFTER"
    E05_IMPACT_ASSESSOR = "E05_IMPACT_ASSESSOR"
    E06_AUTH_CHAIN = "E06_AUTH_CHAIN"
    E07_DATA_EXFIL_ASSESSOR = "E07_DATA_EXFIL_ASSESSOR"
    E08_REGRESSION_TESTER = "E08_REGRESSION_TESTER"

    # ─── DC_POSTEX — Post-Exploitation Division (4) ─────────────
    P01_LATERAL_MOVER = "P01_LATERAL_MOVER"
    P02_PERSISTENCE = "P02_PERSISTENCE"
    P03_DATA_HARVESTER = "P03_DATA_HARVESTER"
    P04_PIVOT_PLANNER = "P04_PIVOT_PLANNER"

    # ─── DC_EVASION — Evasion & Stealth Division (6) ────────────
    S01_WAF_BYPASS = "S01_WAF_BYPASS"
    S02_RATE_LIMIT_BYPASS = "S02_RATE_LIMIT_BYPASS"
    S03_ENCODING_SPECIALIST = "S03_ENCODING_SPECIALIST"
    S04_TIMING_ANALYST = "S04_TIMING_ANALYST"
    S05_CACHE_POISONER = "S05_CACHE_POISONER"
    S06_FILTER_BYPASS = "S06_FILTER_BYPASS"

    # ─── DC_INFRA — Infrastructure Division (6) ─────────────────
    I01_TLS_ANALYST = "I01_TLS_ANALYST"
    I02_HEADER_ANALYST = "I02_HEADER_ANALYST"
    I03_SERVER_MISCONFIG = "I03_SERVER_MISCONFIG"
    I04_SECRET_SCANNER = "I04_SECRET_SCANNER"
    I05_SAST_ANALYST = "I05_SAST_ANALYST"
    I06_SUPPLY_CHAIN = "I06_SUPPLY_CHAIN"

    # ─── DC_REPORT — Reporting Division (4) ─────────────────────
    T01_EVIDENCE_COLLECTOR = "T01_EVIDENCE_COLLECTOR"
    T02_SEVERITY_ASSESSOR = "T02_SEVERITY_ASSESSOR"
    T03_REPORT_WRITER = "T03_REPORT_WRITER"
    T04_DEDUP_ENGINE = "T04_DEDUP_ENGINE"

    # ─── DC_SUPPORT — Coordination Division (4) ─────────────────
    U01_SWARM_COORDINATOR = "U01_SWARM_COORDINATOR"
    U02_SCOPE_VALIDATOR = "U02_SCOPE_VALIDATOR"
    U03_FINDING_VALIDATOR = "U03_FINDING_VALIDATOR"
    U04_PROGRESS_TRACKER = "U04_PROGRESS_TRACKER"

    # ─── DC_INTEL — Threat Intelligence Division (6) ────────────
    N01_CVE_CORRELATOR = "N01_CVE_CORRELATOR"
    N02_EXPLOIT_DB_ANALYST = "N02_EXPLOIT_DB_ANALYST"
    N03_PATTERN_ANALYST = "N03_PATTERN_ANALYST"
    N04_THREAT_MODELER = "N04_THREAT_MODELER"
    N05_VULN_PREDICTOR = "N05_VULN_PREDICTOR"
    N06_CROSS_RUN_ANALYST = "N06_CROSS_RUN_ANALYST"


@dataclass
class AgentRoleSpec:
    """Specification for a specialized agent role."""
    role_type: AgentRoleType
    name: str
    description: str
    agent_number: int  # 1-15

    # Tool priorities (ordered by preference)
    priority_tools: List[str]

    # Task types this role can claim
    claimable_task_types: Set[str]

    # Vulnerability types this role specializes in
    vulnerability_focus: List[str]

    # Knowledge domains for persistent memory
    knowledge_domains: List[str]

    # Discovery types this role produces
    produces_discoveries: List[str] = field(default_factory=list)

    # Discovery types this role consumes from other agents
    consumes_discoveries: List[str] = field(default_factory=list)

    # Whether this role can spawn child tasks
    can_spawn_tasks: bool = True

    # Minimum confidence threshold for findings
    finding_confidence_threshold: float = 0.5

    # Role-specific configuration
    config: Dict[str, Any] = field(default_factory=dict)


# Registry of all agent roles
AGENT_ROLE_REGISTRY: Dict[AgentRoleType, AgentRoleSpec] = {
    AgentRoleType.AUTH_LOGIN: AgentRoleSpec(
        role_type=AgentRoleType.AUTH_LOGIN,
        name="Auth Login Specialist",
        description="Expert in login flows and password reset (no credential guessing).",
        agent_number=1,
        priority_tools=["browser", "httpx", "nuclei"],
        claimable_task_types={"AUTH_TEST", "CRAWL_ENDPOINTS", "FUZZ_PARAMS", "LOGIN_TEST"},
        vulnerability_focus=[
            "weak_auth", "password_policy", "username_enumeration", "auth_bypass"
        ],
        knowledge_domains=["login_forms", "auth_endpoints", "password_reset_flows"],
        produces_discoveries=["auth_endpoint", "login_form", "password_reset_flow"],
        consumes_discoveries=["endpoint", "form"],
        config={"check_lockout": True, "observe_login_responses": True}
    ),

    AgentRoleType.AUTH_SESSION: AgentRoleSpec(
        role_type=AgentRoleType.AUTH_SESSION,
        name="Session & MFA Specialist",
        description="Expert in session management, MFA flows, and token handling",
        agent_number=2,
        priority_tools=["browser", "httpx", "nuclei"],
        claimable_task_types={"AUTH_TEST", "SESSION_TEST", "CRAWL_ENDPOINTS", "MFA_TEST"},
        vulnerability_focus=[
            "session_fixation", "weak_session", "mfa_flow",
            "session_timeout", "concurrent_sessions"
        ],
        knowledge_domains=["session_cookies", "mfa_implementations", "token_patterns", "session_config"],
        produces_discoveries=["session_cookie", "mfa_endpoint", "session_config"],
        consumes_discoveries=["auth_endpoint", "login_form"],
        config={"track_session_cookies": True, "test_session_expiry": True, "assess_mfa_signals": True}
    ),

    AgentRoleType.API_HUNTER: AgentRoleSpec(
        role_type=AgentRoleType.API_HUNTER,
        name="API Hunter",
        description="Maps every endpoint, builds comprehensive API graph",
        agent_number=3,
        priority_tools=["gospider", "hakrawler", "gau", "waybackurls", "httpx", "paramspider"],
        claimable_task_types={"CRAWL_ENDPOINTS", "ENUMERATE_HTTP", "DISCOVER_TARGETS", "API_DISCOVERY"},
        vulnerability_focus=[
            "api_exposure", "undocumented_endpoints", "api_versioning",
            "graphql_introspection", "swagger_exposure"
        ],
        knowledge_domains=["api_endpoints", "api_schemas", "endpoint_parameters", "api_versions"],
        produces_discoveries=["endpoint", "api_endpoint", "parameter", "api_schema"],
        consumes_discoveries=["subdomain", "technology"],
        config={"build_api_graph": True, "discover_hidden_params": True, "deep_crawl": True}
    ),

    AgentRoleType.API_FUZZER: AgentRoleSpec(
        role_type=AgentRoleType.API_FUZZER,
        name="API Fuzzer",
        description="Deep fuzzes each endpoint discovered by API Hunter",
        agent_number=4,
        priority_tools=["paramspider", "arjun", "nuclei", "sqlmap", "httpx"],
        claimable_task_types={"FUZZ_PARAMS", "API_FUZZ", "INJECTION_TEST", "PARAM_TEST"},
        vulnerability_focus=[
            "parameter_tampering", "mass_assignment", "api_injection",
            "rate_limit_bypass", "method_tampering"
        ],
        knowledge_domains=["api_parameters", "fuzz_results", "parameter_types", "injection_points"],
        produces_discoveries=["vulnerable_param", "injection_point", "fuzz_finding"],
        consumes_discoveries=["api_endpoint", "endpoint", "parameter"],
        config={"fuzz_all_params": True, "test_method_tampering": True, "boundary_testing": True}
    ),

    AgentRoleType.INPUT_VALIDATOR: AgentRoleSpec(
        role_type=AgentRoleType.INPUT_VALIDATOR,
        name="Input Validator",
        description="Tests every form and parameter exhaustively",
        agent_number=5,
        priority_tools=["browser", "paramspider", "arjun"],
        claimable_task_types={"FUZZ_PARAMS", "FORM_TEST", "CRAWL_ENDPOINTS", "INPUT_TEST"},
        vulnerability_focus=[
            "input_validation", "type_juggling", "format_string",
            "boundary_violation", "encoding_bypass"
        ],
        knowledge_domains=["form_fields", "input_types", "validation_patterns", "client_validation"],
        produces_discoveries=["form", "input_field", "validation_bypass"],
        consumes_discoveries=["endpoint", "form"],
        config={"test_all_inputs": True, "boundary_testing": True, "encoding_tests": True}
    ),

    AgentRoleType.FILE_UPLOAD: AgentRoleSpec(
        role_type=AgentRoleType.FILE_UPLOAD,
        name="File Upload Specialist",
        description="All upload vectors, content type bypasses, path traversal",
        agent_number=6,
        priority_tools=["browser", "nuclei", "httpx"],
        claimable_task_types={"UPLOAD_TEST", "FILE_INCLUSION", "CRAWL_ENDPOINTS", "PATH_TRAVERSAL"},
        vulnerability_focus=[
            "file_upload", "unrestricted_upload", "path_traversal",
            "content_type_bypass", "extension_bypass", "webshell_upload"
        ],
        knowledge_domains=["upload_endpoints", "allowed_extensions", "storage_paths", "upload_config"],
        produces_discoveries=["upload_endpoint", "allowed_extension", "upload_bypass"],
        consumes_discoveries=["endpoint", "form"],
        config={"test_extension_bypass": True, "test_content_type_bypass": True, "test_path_traversal": True}
    ),

    AgentRoleType.IDOR_HUNTER: AgentRoleSpec(
        role_type=AgentRoleType.IDOR_HUNTER,
        name="IDOR Hunter",
        description="Enumerates every object reference for unauthorized access",
        agent_number=7,
        priority_tools=["browser", "httpx", "paramspider"],
        claimable_task_types={"IDOR_TEST", "ACCESS_CONTROL", "CRAWL_ENDPOINTS", "AUTHZ_TEST"},
        vulnerability_focus=[
            "idor", "broken_object_level_auth", "uuid_enumeration",
            "horizontal_access", "object_reference"
        ],
        knowledge_domains=["object_ids", "user_references", "resource_patterns", "id_formats"],
        produces_discoveries=["object_id", "idor_vector", "user_reference"],
        consumes_discoveries=["endpoint", "api_endpoint", "parameter"],
        config={"enumerate_ids": True, "test_uuid_prediction": True, "test_negative_ids": True}
    ),

    AgentRoleType.PRIV_ESCALATION: AgentRoleSpec(
        role_type=AgentRoleType.PRIV_ESCALATION,
        name="Privilege Escalation Expert",
        description="Horizontal and vertical privilege escalation testing",
        agent_number=8,
        priority_tools=["browser", "httpx", "nuclei"],
        claimable_task_types={"PRIV_ESCALATION", "ACCESS_CONTROL", "AUTH_TEST", "ROLE_TEST"},
        vulnerability_focus=[
            "privilege_escalation", "horizontal_priv_esc", "vertical_priv_esc",
            "role_bypass", "admin_access", "function_level_access"
        ],
        knowledge_domains=["user_roles", "permission_levels", "admin_functions", "role_hierarchy"],
        produces_discoveries=["admin_endpoint", "role_bypass", "privilege_vector"],
        consumes_discoveries=["endpoint", "auth_endpoint", "user_reference"],
        config={"test_role_escalation": True, "test_function_access": True, "test_admin_access": True}
    ),

    AgentRoleType.BUSINESS_LOGIC: AgentRoleSpec(
        role_type=AgentRoleType.BUSINESS_LOGIC,
        name="Business Logic Analyst",
        description="Understands app workflows, finds logic flaws",
        agent_number=9,
        priority_tools=["browser", "httpx"],
        claimable_task_types={"BUSINESS_LOGIC", "WORKFLOW_TEST", "CRAWL_ENDPOINTS", "RACE_CONDITION"},
        vulnerability_focus=[
            "business_logic", "race_condition", "workflow_bypass",
            "price_manipulation", "coupon_abuse", "state_manipulation"
        ],
        knowledge_domains=["workflows", "business_rules", "state_machines", "transaction_flows"],
        produces_discoveries=["workflow", "business_rule", "race_condition_vector"],
        consumes_discoveries=["endpoint", "form", "api_endpoint"],
        config={"map_workflows": True, "test_race_conditions": True, "test_step_skipping": True}
    ),

    AgentRoleType.RECON: AgentRoleSpec(
        role_type=AgentRoleType.RECON,
        name="Recon Specialist",
        description="Subdomains, exposed files, git leaks, backups",
        agent_number=10,
        priority_tools=["amass", "gospider", "gau", "waybackurls", "httpx", "masscan"],
        claimable_task_types={"DISCOVER_TARGETS", "ENUMERATE_HTTP", "RECON", "SUBDOMAIN_ENUM"},
        vulnerability_focus=[
            "information_disclosure", "exposed_files", "git_exposure",
            "backup_files", "source_code_leak", "sensitive_file"
        ],
        knowledge_domains=["subdomains", "exposed_paths", "technology_stack", "dns_records"],
        produces_discoveries=["subdomain", "exposed_file", "technology", "backup_file", "git_leak"],
        consumes_discoveries=[],  # First in chain, produces for others
        config={"deep_recon": True, "check_common_paths": True, "check_git": True, "check_backups": True}
    ),

    AgentRoleType.INFRASTRUCTURE: AgentRoleSpec(
        role_type=AgentRoleType.INFRASTRUCTURE,
        name="Infrastructure Analyst",
        description="Misconfigurations, headers, CORS, CSP issues",
        agent_number=11,
        priority_tools=["httpx", "sslyze", "testssl", "nikto", "nuclei"],
        claimable_task_types={"INFRASTRUCTURE", "ENUMERATE_HTTP", "SECURITY_HEADERS", "TLS_TEST"},
        vulnerability_focus=[
            "security_misconfiguration", "cors_misconfiguration", "csp_bypass",
            "header_injection", "tls_weakness", "server_misconfiguration"
        ],
        knowledge_domains=["security_headers", "cors_policies", "server_configs", "tls_config"],
        produces_discoveries=["security_header", "cors_config", "server_config", "tls_issue"],
        consumes_discoveries=["subdomain", "endpoint"],
        config={"check_all_headers": True, "test_cors": True, "test_tls": True, "test_csp": True}
    ),

    AgentRoleType.XSS_SPECIALIST: AgentRoleSpec(
        role_type=AgentRoleType.XSS_SPECIALIST,
        name="XSS Specialist",
        description="Stored, reflected, DOM-based XSS across all sinks",
        agent_number=12,
        priority_tools=["browser", "nuclei", "httpx", "paramspider"],
        claimable_task_types={"XSS_TEST", "INJECTION_TEST", "FUZZ_PARAMS", "DOM_TEST"},
        vulnerability_focus=[
            "xss_reflected", "xss_stored", "xss_dom",
            "template_injection", "html_injection", "script_injection"
        ],
        knowledge_domains=["xss_sinks", "reflection_points", "dom_sources", "xss_contexts"],
        produces_discoveries=["xss_sink", "reflection_point", "dom_source", "xss_vector"],
        consumes_discoveries=["endpoint", "parameter", "form", "input_field"],
        config={"test_all_contexts": True, "capture_reflection_context": True, "test_dom": True, "test_stored": True}
    ),

    AgentRoleType.INJECTION: AgentRoleSpec(
        role_type=AgentRoleType.INJECTION,
        name="Injection Specialist",
        description="SQLi, NoSQLi, command injection, LDAP injection",
        agent_number=13,
        priority_tools=["sqlmap", "nuclei", "httpx", "browser"],
        claimable_task_types={"INJECTION_TEST", "FUZZ_PARAMS", "DATABASE_TEST", "COMMAND_INJECTION"},
        vulnerability_focus=[
            "sqli", "nosqli", "command_injection", "ldap_injection",
            "xpath_injection", "ssti", "expression_injection"
        ],
        knowledge_domains=["injectable_params", "database_types", "injection_points", "backend_tech"],
        produces_discoveries=["injection_point", "database_type", "injection_vector"],
        consumes_discoveries=["endpoint", "parameter", "api_endpoint", "form"],
        config={"test_blind_injection": True, "time_based_detection": True, "test_oob": True}
    ),

    AgentRoleType.SESSION_ANALYST: AgentRoleSpec(
        role_type=AgentRoleType.SESSION_ANALYST,
        name="Session & Token Analyst",
        description="JWT analysis, cookie security, CSRF testing",
        agent_number=14,
        priority_tools=["browser", "httpx", "nuclei"],
        claimable_task_types={"SESSION_TEST", "CSRF_TEST", "TOKEN_ANALYSIS", "JWT_TEST"},
        vulnerability_focus=[
            "csrf", "jwt_vulnerabilities", "insecure_cookies",
            "token_leakage", "token_prediction", "jwt_none_algorithm"
        ],
        knowledge_domains=["jwt_tokens", "cookie_attributes", "csrf_tokens", "token_entropy"],
        produces_discoveries=["jwt_token", "cookie_config", "csrf_vector", "token_weakness"],
        consumes_discoveries=["auth_endpoint", "session_cookie", "form"],
        config={"analyze_jwt": True, "test_csrf": True, "test_token_entropy": True}
    ),

    AgentRoleType.COORDINATOR: AgentRoleSpec(
        role_type=AgentRoleType.COORDINATOR,
        name="Swarm Coordinator",
        description="Validates findings, deduplicates, orchestrates swarm",
        agent_number=15,
        priority_tools=["browser", "httpx"],
        claimable_task_types={"VALIDATE", "COORDINATE", "ANALYZE_EVIDENCE", "DEDUPLICATE"},
        vulnerability_focus=[],  # Validates all types
        knowledge_domains=["all_findings", "duplicate_patterns", "false_positives", "validation_results"],
        produces_discoveries=["validated_finding", "duplicate_finding"],
        consumes_discoveries=["all"],  # Consumes all discovery types
        can_spawn_tasks=True,
        finding_confidence_threshold=0.3,  # Lower threshold since it validates
        config={"validate_findings": True, "deduplicate": True, "coordinate_swarm": True}
    ),
}


def get_role_spec(role_type: AgentRoleType) -> AgentRoleSpec:
    """Get specification for a role type."""
    return AGENT_ROLE_REGISTRY.get(role_type)


def get_role_by_number(agent_number: int) -> Optional[AgentRoleType]:
    """Get role type by agent number (1-15)."""
    for role_type, spec in AGENT_ROLE_REGISTRY.items():
        if spec.agent_number == agent_number:
            return role_type
    return None


def get_roles_for_task_type(task_type: str) -> List[AgentRoleType]:
    """Get roles that can handle a task type."""
    matching = []
    for role_type, spec in AGENT_ROLE_REGISTRY.items():
        if task_type in spec.claimable_task_types:
            matching.append(role_type)
    return matching


def get_roles_for_discovery_type(discovery_type: str) -> List[AgentRoleType]:
    """Get roles that consume a specific discovery type."""
    matching = []
    for role_type, spec in AGENT_ROLE_REGISTRY.items():
        if "all" in spec.consumes_discoveries or discovery_type in spec.consumes_discoveries:
            matching.append(role_type)
    return matching


def assign_roles_for_program(num_agents: int = 15) -> List[AgentRoleType]:
    """
    Assign roles for a program's agent swarm.

    Default: 15 agents with one per specialty.
    Can scale up by adding more of high-value roles.
    """
    # Base assignment: one of each role in order
    base_roles = [
        AgentRoleType.AUTH_LOGIN,
        AgentRoleType.AUTH_SESSION,
        AgentRoleType.API_HUNTER,
        AgentRoleType.API_FUZZER,
        AgentRoleType.INPUT_VALIDATOR,
        AgentRoleType.FILE_UPLOAD,
        AgentRoleType.IDOR_HUNTER,
        AgentRoleType.PRIV_ESCALATION,
        AgentRoleType.BUSINESS_LOGIC,
        AgentRoleType.RECON,
        AgentRoleType.INFRASTRUCTURE,
        AgentRoleType.XSS_SPECIALIST,
        AgentRoleType.INJECTION,
        AgentRoleType.SESSION_ANALYST,
        AgentRoleType.COORDINATOR,
    ]

    if num_agents <= 15:
        return base_roles[:num_agents]

    # If more agents requested, duplicate high-value roles
    extra_roles = []
    priority_roles = [
        AgentRoleType.API_HUNTER,      # More endpoint discovery
        AgentRoleType.INJECTION,       # More injection testing
        AgentRoleType.XSS_SPECIALIST,  # More XSS testing
        AgentRoleType.IDOR_HUNTER,     # More IDOR testing
        AgentRoleType.API_FUZZER,      # More API fuzzing
        AgentRoleType.AUTH_LOGIN,      # More auth testing
    ]

    while len(base_roles) + len(extra_roles) < num_agents:
        for role in priority_roles:
            if len(base_roles) + len(extra_roles) >= num_agents:
                break
            extra_roles.append(role)

    return base_roles + extra_roles


def get_all_roles() -> List[AgentRoleType]:
    """Get all role types in order."""
    return list(AgentRoleType)


def get_role_display_name(role_type: AgentRoleType) -> str:
    """Get human-readable name for a role."""
    spec = get_role_spec(role_type)
    return spec.name if spec else role_type.value


# ─────────────────────────────────────────────────────────────
# Specialization-aware functions (Phase 1 conglomerate support)
# ─────────────────────────────────────────────────────────────

# The original 15 base role values for backward-compat checks
BASE_ROLE_VALUES = {
    "AUTH_LOGIN", "AUTH_SESSION", "API_HUNTER", "API_FUZZER",
    "INPUT_VALIDATOR", "FILE_UPLOAD", "IDOR_HUNTER", "PRIV_ESCALATION",
    "BUSINESS_LOGIC", "RECON", "INFRASTRUCTURE", "XSS_SPECIALIST",
    "INJECTION", "SESSION_ANALYST", "COORDINATOR",
}


def is_base_role(role_type: AgentRoleType) -> bool:
    """Check if a role is one of the original 15 base roles."""
    return role_type.value in BASE_ROLE_VALUES


def is_specialization(role_type: AgentRoleType) -> bool:
    """Check if a role is a specialization (not one of the original 15)."""
    return role_type.value not in BASE_ROLE_VALUES


def get_specialization_for_phase(phase_name: str, max_slots: int = 15) -> List[AgentRoleType]:
    """
    Get specialization roles active during a phase.

    Imports from division_taxonomy to avoid circular deps at module level.
    Falls back to base roles if taxonomy not available.
    """
    try:
        from apps.unified_agent.division_taxonomy import get_active_specs_for_phase
        from apps.api.models.pentest_phase import PentestPhase

        phase = PentestPhase(phase_name)
        specs = get_active_specs_for_phase(phase, max_slots)
        roles = []
        for spec in specs:
            try:
                roles.append(AgentRoleType(spec.spec_id))
            except ValueError:
                pass
        return roles if roles else assign_roles_for_program(max_slots)
    except Exception:
        return assign_roles_for_program(max_slots)


def resolve_role_for_specialization(spec_id: str) -> AgentRoleType:
    """
    Resolve a specialization ID to its AgentRoleType enum member.

    Falls back to the parent base role if the spec_id is not in the enum.
    """
    try:
        return AgentRoleType(spec_id)
    except ValueError:
        pass
    # Try to find the parent role via taxonomy
    try:
        from apps.unified_agent.division_taxonomy import get_specialization
        spec = get_specialization(spec_id)
        if spec:
            return AgentRoleType(spec.parent_role)
    except Exception:
        pass
    return AgentRoleType.COORDINATOR  # ultimate fallback
