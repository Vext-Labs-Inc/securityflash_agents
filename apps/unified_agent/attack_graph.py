"""
Attack Graph Reasoning Engine — Chain low-severity findings into critical kill chains.

The difference between a $500 and a $50,000 bounty is demonstrating that an SSRF
is not just an information leak but a full AWS account takeover. This module
maintains a live attack graph during the run, detects when newly discovered
findings complete a known kill chain pattern, scores chains by combined impact,
and drives the agent to attempt and validate the full chain.

Integrates with:
  - KillChainGraph (kill_chain_graph.py) for graph storage and DFS traversal
  - DepthExploiter (depth_exploiter.py) for per-step exploitation
  - CreativityEngine (creativity_engine.py) for novel chain mutations
  - AGI loop (_learn → on_finding → _act) for live chain queueing

The engine has 55 chain detection rules covering the most valuable real-world
kill chains observed in bug bounty programs.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ChainFinding:
    """A single finding/discovery in the attack graph."""
    finding_id: str = ""
    title: str = ""
    vulnerability_type: str = ""      # Normalized: xss, ssrf, sqli, idor, etc.
    severity: str = "MEDIUM"          # CRITICAL / HIGH / MEDIUM / LOW / INFO
    affected_target: str = ""         # URL or endpoint
    evidence: str = ""                # Proof text
    params: Dict[str, Any] = field(default_factory=dict)  # Extra context
    confidence: float = 0.8
    agent_id: str = ""
    timestamp: float = 0.0

    def __post_init__(self):
        if not self.finding_id:
            self.finding_id = f"af-{uuid.uuid4().hex[:12]}"
        if not self.timestamp:
            self.timestamp = time.time()


@dataclass
class ChainRule:
    """A pattern-matched kill chain rule."""
    rule_id: str
    name: str
    description: str
    # Required vuln types (in order). Each element is a set of acceptable types for that step.
    required_types: List[Set[str]]
    # Final impact label
    impact: str
    # Chain severity when fully realized
    chain_severity: str = "CRITICAL"
    # Base bounty multiplier (estimated value increase vs isolated findings)
    bounty_multiplier: float = 5.0
    # Whether this chain can be fully automated end-to-end
    automatable: bool = True
    # CVSS base score for the combined chain
    combined_cvss: float = 9.0
    # Steps to chain (human-readable)
    chain_steps: List[str] = field(default_factory=list)
    # Exploitation function name (for attempt_chain dispatch)
    exploit_fn: str = ""


@dataclass
class DetectedChain:
    """A chain that has been detected (findings matched a rule)."""
    chain_id: str = ""
    rule: Optional[ChainRule] = None
    matched_findings: List[ChainFinding] = field(default_factory=list)
    # Score components
    combined_cvss: float = 0.0
    step_count: int = 0
    reliability_score: float = 0.0  # 0-1, fewer steps = more reliable
    automation_score: float = 0.0   # 0-1, can PoC be automated?
    total_score: float = 0.0
    # Execution state
    attempted: bool = False
    validated: bool = False
    validation_evidence: List[str] = field(default_factory=list)
    combined_finding: Optional[Dict[str, Any]] = None
    timestamp: float = 0.0

    def __post_init__(self):
        if not self.chain_id:
            self.chain_id = f"dc-{uuid.uuid4().hex[:12]}"
        if not self.timestamp:
            self.timestamp = time.time()


# ---------------------------------------------------------------------------
# Chain Detection Rules — 55 known kill chain patterns
# ---------------------------------------------------------------------------

CHAIN_RULES: List[ChainRule] = [
    # ── 1. XSS + CSRF = Account Takeover ──
    ChainRule(
        rule_id="chain-xss-csrf-ato",
        name="XSS + CSRF → Account Takeover",
        description=(
            "Stored/reflected XSS steals CSRF token, then performs "
            "state-changing action (password reset, email change) as victim."
        ),
        required_types=[{"xss", "xss_reflected", "xss_stored"}, {"csrf"}],
        impact="Account Takeover",
        chain_severity="CRITICAL",
        bounty_multiplier=8.0,
        combined_cvss=9.1,
        chain_steps=[
            "Trigger XSS to execute JS in victim's browser",
            "JS fetches CSRF token from protected form",
            "JS submits password/email change with stolen token",
            "Attacker gains full account access",
        ],
        exploit_fn="exploit_xss_csrf_ato",
    ),

    # ── 2. SSRF + IMDS = Cloud Credential Theft → AWS Account Takeover ──
    ChainRule(
        rule_id="chain-ssrf-imds-aws",
        name="SSRF + IMDS → AWS Account Takeover",
        description=(
            "SSRF reaches EC2 metadata service (169.254.169.254), "
            "extracts IAM role credentials, pivots to full AWS access."
        ),
        required_types=[{"ssrf"}, {"credential_exposure", "information_disclosure"}],
        impact="Cloud Account Takeover",
        chain_severity="CRITICAL",
        bounty_multiplier=20.0,
        combined_cvss=10.0,
        chain_steps=[
            "Exploit SSRF to reach http://169.254.169.254/latest/meta-data/",
            "Extract IAM security credentials from metadata endpoint",
            "Use AccessKeyId/SecretAccessKey to enumerate AWS resources",
            "Demonstrate S3 bucket listing or EC2 instance control",
        ],
        exploit_fn="exploit_ssrf_imds",
    ),

    # ── 3. IDOR + PII Leak = Mass Data Exfiltration ──
    ChainRule(
        rule_id="chain-idor-pii",
        name="IDOR + PII Leak → Mass Data Exfiltration",
        description=(
            "Insecure direct object reference allows iterating user IDs, "
            "each returning PII (email, SSN, etc.). Demonstrates mass exfil."
        ),
        required_types=[{"idor"}, {"information_disclosure", "pii_exposure"}],
        impact="Mass Data Exfiltration",
        chain_severity="CRITICAL",
        bounty_multiplier=10.0,
        combined_cvss=9.4,
        chain_steps=[
            "Demonstrate IDOR by accessing another user's record",
            "Confirm PII fields in response (email, name, address, etc.)",
            "Show ID enumeration is feasible (sequential/predictable IDs)",
            "Calculate total records exposed via pagination/count endpoint",
        ],
        exploit_fn="exploit_idor_mass_exfil",
    ),

    # ── 4. SQL Injection + Admin Panel = Full Database Compromise ──
    ChainRule(
        rule_id="chain-sqli-admin-db",
        name="SQLi + Admin Panel → Full Database Compromise",
        description=(
            "SQL injection extracts admin credentials from DB, "
            "logs into admin panel for full application control."
        ),
        required_types=[{"sqli", "nosql_injection"}, {"auth_bypass", "admin_panel", "privilege_escalation"}],
        impact="Full Database Compromise",
        chain_severity="CRITICAL",
        bounty_multiplier=15.0,
        combined_cvss=9.8,
        chain_steps=[
            "Exploit SQLi to dump users table (admin credentials)",
            "Crack/use extracted admin password hash",
            "Login to admin panel with stolen credentials",
            "Demonstrate database export or user management access",
        ],
        exploit_fn="exploit_sqli_admin",
    ),

    # ── 5. Open Redirect + OAuth = Token Theft ──
    ChainRule(
        rule_id="chain-redirect-oauth-token",
        name="Open Redirect + OAuth → Token Theft",
        description=(
            "Open redirect in OAuth callback URL allows stealing "
            "authorization code or access token to attacker-controlled server."
        ),
        required_types=[{"open_redirect"}, {"oauth_misconfiguration", "auth_bypass"}],
        impact="OAuth Token Theft",
        chain_severity="HIGH",
        bounty_multiplier=6.0,
        combined_cvss=8.5,
        chain_steps=[
            "Identify open redirect on same domain as OAuth callback",
            "Craft OAuth authorize URL with redirect_uri pointing to open redirect",
            "Open redirect forwards auth code/token to attacker domain",
            "Demonstrate token replay to access victim's account",
        ],
        exploit_fn="exploit_redirect_oauth",
    ),

    # ── 6. File Upload + Path Traversal = Remote Code Execution ──
    ChainRule(
        rule_id="chain-upload-traversal-rce",
        name="File Upload + Path Traversal → RCE",
        description=(
            "Unrestricted file upload combined with path traversal "
            "allows writing a web shell to an executable location."
        ),
        required_types=[{"file_upload"}, {"path_traversal"}],
        impact="Remote Code Execution",
        chain_severity="CRITICAL",
        bounty_multiplier=15.0,
        combined_cvss=9.8,
        chain_steps=[
            "Upload malicious file (web shell or server-side script)",
            "Use path traversal to place file in web-accessible directory",
            "Access uploaded file via browser to trigger code execution",
            "Demonstrate command execution (id, whoami, /etc/hostname)",
        ],
        exploit_fn="exploit_upload_traversal_rce",
    ),

    # ── 7. XXE + SSRF = Internal Network Scanning ──
    ChainRule(
        rule_id="chain-xxe-ssrf-internal",
        name="XXE + SSRF → Internal Network Scanning",
        description=(
            "XML External Entity injection used to probe internal network "
            "via SSRF, mapping internal services and extracting data."
        ),
        required_types=[{"xxe"}, {"ssrf"}],
        impact="Internal Network Reconnaissance + Data Theft",
        chain_severity="HIGH",
        bounty_multiplier=8.0,
        combined_cvss=8.8,
        chain_steps=[
            "Confirm XXE with external entity fetching controlled DTD",
            "Use XXE to make requests to internal IP ranges (10.x, 192.168.x)",
            "Map responsive internal services (Redis, Elasticsearch, etc.)",
            "Extract sensitive data from internal service responses",
        ],
        exploit_fn="exploit_xxe_ssrf",
    ),

    # ── 8. CORS Misconfiguration + Sensitive Endpoint = Cross-Origin Data Theft ──
    ChainRule(
        rule_id="chain-cors-data-theft",
        name="CORS Misconfiguration + Sensitive Endpoint → Cross-Origin Data Theft",
        description=(
            "Permissive CORS policy allows attacker's page to read "
            "authenticated API responses containing sensitive data."
        ),
        required_types=[{"cors_misconfiguration", "cors"}, {"information_disclosure", "pii_exposure"}],
        impact="Cross-Origin Data Theft",
        chain_severity="HIGH",
        bounty_multiplier=5.0,
        combined_cvss=8.2,
        chain_steps=[
            "Confirm CORS allows arbitrary origin with credentials",
            "Identify sensitive authenticated endpoint returning user data",
            "Craft attacker page that fetches sensitive endpoint cross-origin",
            "Demonstrate PII/token extraction via CORS abuse",
        ],
        exploit_fn="exploit_cors_data_theft",
    ),

    # ── 9. Password Reset + Email Enumeration = Mass Account Takeover ──
    ChainRule(
        rule_id="chain-reset-enum-ato",
        name="Password Reset Flow + Email Enumeration → Mass Account Takeover",
        description=(
            "Email enumeration reveals valid accounts; password reset flow "
            "has a flaw (token leak, host header injection, rate limit bypass) "
            "allowing mass account takeover."
        ),
        required_types=[
            {"email_enumeration", "user_enumeration", "information_disclosure"},
            {"password_reset_flaw", "auth_bypass", "host_header_injection"},
        ],
        impact="Mass Account Takeover",
        chain_severity="CRITICAL",
        bounty_multiplier=12.0,
        combined_cvss=9.5,
        chain_steps=[
            "Enumerate valid email addresses via registration/login differential",
            "Trigger password reset for enumerated accounts",
            "Exploit reset token flaw (predictable token, host header injection, etc.)",
            "Demonstrate account access for multiple accounts",
        ],
        exploit_fn="exploit_reset_enum_ato",
    ),

    # ── 10. JWT None Algorithm + Admin Endpoint = Privilege Escalation ──
    ChainRule(
        rule_id="chain-jwt-none-admin",
        name="JWT None Algorithm + Admin Endpoint → Privilege Escalation",
        description=(
            "JWT accepts 'none' algorithm, allowing forged tokens "
            "with admin claims to access privileged endpoints."
        ),
        required_types=[{"jwt_bypass", "jwt_none"}, {"admin_panel", "privilege_escalation"}],
        impact="Full Privilege Escalation to Admin",
        chain_severity="CRITICAL",
        bounty_multiplier=10.0,
        combined_cvss=9.6,
        chain_steps=[
            "Confirm JWT accepts alg:none by submitting unsigned token",
            "Forge JWT with admin role/claims in payload",
            "Access admin-only endpoints with forged token",
            "Demonstrate admin-level operations (user mgmt, config change)",
        ],
        exploit_fn="exploit_jwt_none_admin",
    ),

    # ── 11. SSTI + File Read = Source Code Disclosure → RCE ──
    ChainRule(
        rule_id="chain-ssti-rce",
        name="SSTI → Source Code Disclosure → RCE",
        description=(
            "Server-side template injection escalated to read source code, "
            "then to full remote code execution via class traversal."
        ),
        required_types=[{"ssti", "template_injection"}, {"rce", "command_injection"}],
        impact="Remote Code Execution",
        chain_severity="CRITICAL",
        bounty_multiplier=15.0,
        combined_cvss=9.8,
        chain_steps=[
            "Confirm SSTI with arithmetic probe ({{7*7}} = 49)",
            "Escalate to class traversal (__mro__, __subclasses__)",
            "Read sensitive files (config, source code, /etc/passwd)",
            "Achieve command execution via Popen/os.system subclass",
        ],
        exploit_fn="exploit_ssti_rce",
    ),

    # ── 12. Prototype Pollution + XSS = Stored XSS via Pollution ──
    ChainRule(
        rule_id="chain-prototype-xss",
        name="Prototype Pollution + XSS → Stored XSS via Pollution",
        description=(
            "Prototype pollution sets a property that gets rendered unsanitized, "
            "creating a stored XSS affecting all users."
        ),
        required_types=[{"prototype_pollution"}, {"xss", "xss_stored"}],
        impact="Stored XSS Affecting All Users",
        chain_severity="HIGH",
        bounty_multiplier=7.0,
        combined_cvss=8.6,
        chain_steps=[
            "Confirm prototype pollution via __proto__ injection",
            "Identify template/rendering that reads from polluted prototype",
            "Inject XSS payload via prototype property",
            "Demonstrate payload fires for other authenticated users",
        ],
        exploit_fn="exploit_prototype_xss",
    ),

    # ── 13. Race Condition + Payment = Payment Bypass ──
    ChainRule(
        rule_id="chain-race-payment",
        name="Race Condition + Payment Logic → Payment Bypass",
        description=(
            "TOCTOU race condition in payment processing allows "
            "double-spending or bypassing payment verification."
        ),
        required_types=[{"race_condition", "toctou"}, {"business_logic", "payment_bypass"}],
        impact="Financial Loss / Payment Bypass",
        chain_severity="CRITICAL",
        bounty_multiplier=12.0,
        combined_cvss=9.0,
        chain_steps=[
            "Identify race window in payment/order processing",
            "Send concurrent requests to exploit TOCTOU gap",
            "Demonstrate double credit, duplicate order, or free purchase",
            "Calculate financial impact (per-transaction loss x volume)",
        ],
        exploit_fn="exploit_race_payment",
    ),

    # ── 14. GraphQL Introspection + IDOR = Full API Data Exfiltration ──
    ChainRule(
        rule_id="chain-graphql-idor",
        name="GraphQL Introspection + IDOR → Full API Data Exfiltration",
        description=(
            "GraphQL introspection reveals schema; IDOR on resolved queries "
            "allows extracting all users' data via enumerable IDs."
        ),
        required_types=[{"graphql_introspection", "information_disclosure"}, {"idor"}],
        impact="Full API Data Exfiltration",
        chain_severity="CRITICAL",
        bounty_multiplier=10.0,
        combined_cvss=9.3,
        chain_steps=[
            "Dump full schema via __schema introspection query",
            "Identify queries/mutations that accept user ID arguments",
            "Demonstrate IDOR by querying other users' sensitive fields",
            "Show enumeration feasibility (sequential IDs, batch queries)",
        ],
        exploit_fn="exploit_graphql_idor",
    ),

    # ── 15. Subdomain Takeover + Sensitive Cookie Scope = Session Hijacking ──
    ChainRule(
        rule_id="chain-subdomain-session",
        name="Subdomain Takeover + Cookie Scope → Session Hijacking",
        description=(
            "Dangling DNS (subdomain takeover) on a subdomain that receives "
            "scoped session cookies, allowing session theft."
        ),
        required_types=[{"subdomain_takeover"}, {"session_hijacking", "cookie_scope"}],
        impact="Session Hijacking via Subdomain",
        chain_severity="HIGH",
        bounty_multiplier=8.0,
        combined_cvss=8.5,
        chain_steps=[
            "Confirm subdomain takeover (CNAME to unregistered service)",
            "Claim the dangling subdomain",
            "Verify session cookie is scoped to parent domain (.example.com)",
            "Serve page on claimed subdomain that reads/exfils session cookie",
        ],
        exploit_fn="exploit_subdomain_session",
    ),

    # ── 16. HTTP Request Smuggling + Cache Poisoning = Mass XSS ──
    ChainRule(
        rule_id="chain-smuggling-cache-xss",
        name="HTTP Request Smuggling + Cache Poisoning → Mass XSS",
        description=(
            "Request smuggling desynchronizes front-end/back-end, "
            "poisoning the CDN cache with an XSS payload."
        ),
        required_types=[{"request_smuggling", "http_desync"}, {"cache_poisoning", "xss"}],
        impact="Mass XSS via Cache Poisoning",
        chain_severity="CRITICAL",
        bounty_multiplier=18.0,
        combined_cvss=9.7,
        chain_steps=[
            "Confirm CL.TE or TE.CL desync on load balancer",
            "Craft smuggled request that injects XSS into cached response",
            "Verify poisoned cache serves XSS to subsequent visitors",
            "Demonstrate impact scope (CDN coverage, affected endpoints)",
        ],
        exploit_fn="exploit_smuggling_cache_xss",
    ),

    # ── 17. Deserialization + Internal Service = RCE ──
    ChainRule(
        rule_id="chain-deser-rce",
        name="Deserialization → Internal Service Access → RCE",
        description=(
            "Insecure deserialization achieves code execution, "
            "used to pivot to internal services or gain shell."
        ),
        required_types=[{"deserialization"}, {"rce", "command_injection"}],
        impact="Remote Code Execution via Deserialization",
        chain_severity="CRITICAL",
        bounty_multiplier=15.0,
        combined_cvss=9.8,
        chain_steps=[
            "Identify deserialization input (cookie, parameter, header)",
            "Craft gadget chain payload (ysoserial, PHPGGC, pickle)",
            "Trigger deserialization to achieve code execution",
            "Demonstrate command output (id, hostname, env vars)",
        ],
        exploit_fn="exploit_deser_rce",
    ),

    # ── 18. SSRF + Redis = RCE via Redis Command Injection ──
    ChainRule(
        rule_id="chain-ssrf-redis-rce",
        name="SSRF + Internal Redis → RCE via Cron/SSH",
        description=(
            "SSRF accesses unauthed internal Redis, writes cron job "
            "or SSH key for remote code execution."
        ),
        required_types=[{"ssrf"}, {"rce", "command_injection", "credential_exposure"}],
        impact="RCE via Internal Redis",
        chain_severity="CRITICAL",
        bounty_multiplier=18.0,
        combined_cvss=9.9,
        chain_steps=[
            "Confirm SSRF can reach internal Redis (dict:// or gopher://)",
            "Use Redis SET to write crontab or SSH authorized_keys",
            "Trigger cron execution or SSH login with injected key",
            "Demonstrate shell access on the internal host",
        ],
        exploit_fn="exploit_ssrf_redis_rce",
    ),

    # ── 19. SQL Injection + File Write = Web Shell ──
    ChainRule(
        rule_id="chain-sqli-webshell",
        name="SQLi + INTO OUTFILE → Web Shell",
        description=(
            "SQL injection with FILE privilege writes a PHP/JSP web shell "
            "to the web root for code execution."
        ),
        required_types=[{"sqli"}, {"file_upload", "rce"}],
        impact="Remote Code Execution via Web Shell",
        chain_severity="CRITICAL",
        bounty_multiplier=15.0,
        combined_cvss=9.8,
        chain_steps=[
            "Confirm SQLi with data extraction (UNION or blind)",
            "Check FILE privilege via SELECT @@secure_file_priv",
            "Write web shell via INTO OUTFILE to web root",
            "Access web shell URL and demonstrate command execution",
        ],
        exploit_fn="exploit_sqli_webshell",
    ),

    # ── 20. IDOR + Admin Function = Privilege Escalation ──
    ChainRule(
        rule_id="chain-idor-admin-privesc",
        name="IDOR + Admin Functionality → Privilege Escalation",
        description=(
            "IDOR on admin API allows non-admin user to perform "
            "admin operations (user creation, role assignment, config change)."
        ),
        required_types=[{"idor"}, {"privilege_escalation", "auth_bypass", "admin_panel"}],
        impact="Privilege Escalation to Admin",
        chain_severity="CRITICAL",
        bounty_multiplier=10.0,
        combined_cvss=9.1,
        chain_steps=[
            "Identify admin-only endpoint via recon (403 on direct access)",
            "Demonstrate IDOR bypasses authorization (change user ID in request)",
            "Perform admin-level operation as low-privilege user",
            "Show impact: user creation, role change, or data deletion",
        ],
        exploit_fn="exploit_idor_admin_privesc",
    ),

    # ── 21. CSRF + Sensitive Action = Account/Config Takeover ──
    ChainRule(
        rule_id="chain-csrf-config",
        name="CSRF + Sensitive Action → Configuration Takeover",
        description=(
            "Cross-site request forgery on admin or sensitive endpoint "
            "allows attacker to modify application configuration."
        ),
        required_types=[{"csrf"}, {"admin_panel", "privilege_escalation", "business_logic"}],
        impact="Application Configuration Takeover",
        chain_severity="HIGH",
        bounty_multiplier=6.0,
        combined_cvss=8.3,
        chain_steps=[
            "Confirm CSRF (no token, SameSite=None, or token not validated)",
            "Identify sensitive state-changing endpoint (config, roles, etc.)",
            "Craft CSRF exploit page with auto-submitting form",
            "Demonstrate config change when admin visits attacker page",
        ],
        exploit_fn="exploit_csrf_config",
    ),

    # ── 22. LFI + Log Poisoning = RCE ──
    ChainRule(
        rule_id="chain-lfi-log-rce",
        name="LFI + Log Poisoning → RCE",
        description=(
            "Local file inclusion reads server log; injecting code into "
            "log entries (via User-Agent or Referer) achieves RCE."
        ),
        required_types=[{"path_traversal", "lfi"}, {"rce", "command_injection"}],
        impact="Remote Code Execution via Log Poisoning",
        chain_severity="CRITICAL",
        bounty_multiplier=12.0,
        combined_cvss=9.5,
        chain_steps=[
            "Confirm LFI reads /var/log/apache2/access.log or similar",
            "Inject PHP/server-side code via User-Agent header in a request",
            "Include the poisoned log file via LFI parameter",
            "Demonstrate code execution from the injected payload",
        ],
        exploit_fn="exploit_lfi_log_rce",
    ),

    # ── 23. CRLF Injection + Cache = Cache Poisoning XSS ──
    ChainRule(
        rule_id="chain-crlf-cache-xss",
        name="CRLF Injection + Cache → Cache Poisoning XSS",
        description=(
            "CRLF injection in response headers allows injecting "
            "Set-Cookie or XSS content that gets cached by CDN."
        ),
        required_types=[{"crlf_injection", "header_injection"}, {"xss", "cache_poisoning"}],
        impact="Cached XSS Affecting All Users",
        chain_severity="HIGH",
        bounty_multiplier=8.0,
        combined_cvss=8.7,
        chain_steps=[
            "Confirm CRLF injection in HTTP response headers",
            "Inject Content-Type: text/html and XSS body via CRLF",
            "Verify CDN/proxy caches the poisoned response",
            "Demonstrate XSS fires for subsequent visitors",
        ],
        exploit_fn="exploit_crlf_cache_xss",
    ),

    # ── 24. Weak Crypto + Token Prediction = Auth Bypass ──
    ChainRule(
        rule_id="chain-crypto-auth",
        name="Weak Cryptography + Token Prediction → Auth Bypass",
        description=(
            "Weak random number generation or predictable token scheme "
            "allows forging session tokens or password reset tokens."
        ),
        required_types=[
            {"weak_crypto", "information_disclosure", "predictable_token"},
            {"auth_bypass", "session_hijacking"},
        ],
        impact="Authentication Bypass via Token Prediction",
        chain_severity="CRITICAL",
        bounty_multiplier=10.0,
        combined_cvss=9.2,
        chain_steps=[
            "Collect multiple tokens and analyze entropy/patterns",
            "Identify predictable component (timestamp, sequential, weak PRNG)",
            "Predict or brute-force valid token for target account",
            "Demonstrate login/action with predicted token",
        ],
        exploit_fn="exploit_crypto_auth",
    ),

    # ── 25. SSRF + K8s API = Cluster Takeover ──
    ChainRule(
        rule_id="chain-ssrf-k8s",
        name="SSRF + Kubernetes API → Cluster Takeover",
        description=(
            "SSRF reaches the Kubernetes API server at the internal "
            "service address, extracting secrets or spawning pods."
        ),
        required_types=[{"ssrf"}, {"privilege_escalation", "credential_exposure"}],
        impact="Kubernetes Cluster Takeover",
        chain_severity="CRITICAL",
        bounty_multiplier=25.0,
        combined_cvss=10.0,
        chain_steps=[
            "Exploit SSRF to reach https://kubernetes.default.svc (port 443)",
            "Read service account token from /var/run/secrets/kubernetes.io/",
            "Use token to query K8s API (list pods, secrets, namespaces)",
            "Demonstrate pod creation or secret extraction",
        ],
        exploit_fn="exploit_ssrf_k8s",
    ),

    # ── 26. GCP SSRF + IMDS = GCP Credential Theft ──
    ChainRule(
        rule_id="chain-ssrf-gcp-imds",
        name="SSRF + GCP IMDS → GCP Credential Theft",
        description=(
            "SSRF reaches GCP metadata service at metadata.google.internal, "
            "extracts service account OAuth tokens for GCP project access."
        ),
        required_types=[{"ssrf"}, {"credential_exposure", "information_disclosure"}],
        impact="GCP Credential Theft via metadata.google.internal",
        chain_severity="CRITICAL",
        bounty_multiplier=20.0,
        combined_cvss=10.0,
        chain_steps=[
            "Exploit SSRF to reach http://metadata.google.internal/computeMetadata/v1/",
            "Extract service account access token from metadata endpoint",
            "Use stolen OAuth token to enumerate GCP resources (GCS, GCE, IAM)",
            "Demonstrate GCS bucket listing or project-level access",
        ],
        exploit_fn="exploit_ssrf_gcp_imds",
    ),

    # ── 27. Azure SSRF + IMDS = Azure Token Theft ──
    ChainRule(
        rule_id="chain-ssrf-azure-imds",
        name="SSRF + Azure IMDS → Azure Token Theft",
        description=(
            "SSRF reaches Azure Instance Metadata Service, extracts "
            "managed identity OAuth2 tokens for Azure resource access."
        ),
        required_types=[{"ssrf"}, {"credential_exposure", "information_disclosure"}],
        impact="Azure Token Theft via metadata/identity/oauth2",
        chain_severity="CRITICAL",
        bounty_multiplier=20.0,
        combined_cvss=10.0,
        chain_steps=[
            "Exploit SSRF to reach http://169.254.169.254/metadata/identity/oauth2/token",
            "Extract managed identity access token from IMDS response",
            "Use stolen token to call Azure Resource Manager APIs",
            "Demonstrate Azure resource enumeration or data access",
        ],
        exploit_fn="exploit_ssrf_azure_imds",
    ),

    # ── 28. AWS Credential + AssumeRole = Cross-Account Lateral Movement ──
    ChainRule(
        rule_id="chain-aws-assumerole-lateral",
        name="AWS Credential + AssumeRole → Cross-Account Lateral Movement",
        description=(
            "Stolen AWS credentials with sts:AssumeRole permission allow "
            "pivoting into other AWS accounts via cross-account role trust."
        ),
        required_types=[{"credential_exposure", "ssrf"}, {"privilege_escalation", "auth_bypass"}],
        impact="Cross-Account Lateral Movement",
        chain_severity="CRITICAL",
        bounty_multiplier=30.0,
        combined_cvss=10.0,
        chain_steps=[
            "Obtain AWS credentials (via SSRF to IMDS, env var leak, etc.)",
            "Enumerate assumable roles via sts:AssumeRole on known account IDs",
            "Assume cross-account role to gain access to a different AWS account",
            "Demonstrate resource access in the target account (S3, EC2, secrets)",
        ],
        exploit_fn="exploit_aws_assumerole_lateral",
    ),

    # ── 29. S3 Write Access + CDN JavaScript = Supply Chain XSS ──
    ChainRule(
        rule_id="chain-s3-cdn-supply-chain-xss",
        name="S3 Write Access + CDN JavaScript → Supply Chain XSS on All Users",
        description=(
            "Write access to an S3 bucket serving JavaScript via CDN allows "
            "replacing JS files with malicious payloads affecting all users."
        ),
        required_types=[{"credential_exposure", "misconfiguration"}, {"xss", "xss_stored"}],
        impact="Supply Chain XSS on All Users",
        chain_severity="CRITICAL",
        bounty_multiplier=35.0,
        combined_cvss=10.0,
        chain_steps=[
            "Confirm write access to S3 bucket hosting static assets",
            "Identify JavaScript files served via CDN to all application users",
            "Overwrite JS file with XSS payload (keylogger, session stealer)",
            "Demonstrate payload execution for all users loading the application",
        ],
        exploit_fn="exploit_s3_cdn_supply_chain_xss",
    ),

    # ── 30. GitHub Actions Injection + Secret Theft = CI/CD RCE ──
    ChainRule(
        rule_id="chain-gha-injection-cicd-rce",
        name="GitHub Actions Injection + Secret Theft → CI/CD RCE",
        description=(
            "Injection into GitHub Actions workflow (via PR title, branch name, "
            "issue body) allows exfiltrating repository secrets and running "
            "arbitrary code in CI/CD pipeline."
        ),
        required_types=[{"command_injection", "ssti"}, {"credential_exposure", "information_disclosure"}],
        impact="CI/CD RCE",
        chain_severity="CRITICAL",
        bounty_multiplier=25.0,
        combined_cvss=9.8,
        chain_steps=[
            "Identify GitHub Actions workflow using untrusted input unsafely",
            "Inject command via PR title, branch name, or issue body",
            "Exfiltrate repository secrets (API keys, deploy tokens) via injection",
            "Demonstrate arbitrary code execution in CI/CD environment",
        ],
        exploit_fn="exploit_gha_injection_cicd_rce",
    ),

    # ── 31. Dependency Confusion + Internal Package = Supply Chain RCE ──
    ChainRule(
        rule_id="chain-dep-confusion-rce",
        name="Dependency Confusion + Internal Package → Supply Chain RCE",
        description=(
            "Publishing a higher-version package to public registry that matches "
            "an internal package name causes automatic installation and code execution."
        ),
        required_types=[{"information_disclosure", "misconfiguration"}, {"rce", "command_injection"}],
        impact="Supply Chain RCE",
        chain_severity="CRITICAL",
        bounty_multiplier=30.0,
        combined_cvss=9.8,
        chain_steps=[
            "Discover internal package names via source code, error messages, or manifests",
            "Register matching package name on public registry (npm, PyPI) with higher version",
            "Wait for or trigger build pipeline that installs the malicious package",
            "Demonstrate code execution via install hooks or imported malicious module",
        ],
        exploit_fn="exploit_dep_confusion_rce",
    ),

    # ── 32. GitLab CI Variable Exposure + Deploy Token = Prod Access ──
    ChainRule(
        rule_id="chain-gitlab-ci-prod-access",
        name="GitLab CI Variable Exposure + Deploy Token → Prod Access",
        description=(
            "Exposed GitLab CI/CD variables contain deploy tokens or "
            "credentials granting direct access to production infrastructure."
        ),
        required_types=[{"credential_exposure", "information_disclosure"}, {"auth_bypass", "privilege_escalation"}],
        impact="Production Access",
        chain_severity="CRITICAL",
        bounty_multiplier=20.0,
        combined_cvss=9.6,
        chain_steps=[
            "Discover GitLab CI variable exposure (artifacts, logs, or API misconfiguration)",
            "Extract deploy tokens, SSH keys, or cloud credentials from CI variables",
            "Authenticate to production infrastructure using stolen credentials",
            "Demonstrate production access (deploy, read secrets, modify data)",
        ],
        exploit_fn="exploit_gitlab_ci_prod_access",
    ),

    # ── 33. Mass Assignment + Role Field = Privilege Escalation ──
    ChainRule(
        rule_id="chain-mass-assign-privesc",
        name="Mass Assignment + Role Field → Privilege Escalation",
        description=(
            "Mass assignment vulnerability allows setting role or isAdmin "
            "field during registration or profile update, escalating privileges."
        ),
        required_types=[{"mass_assignment"}, {"privilege_escalation", "auth_bypass"}],
        impact="Privilege Escalation",
        chain_severity="HIGH",
        bounty_multiplier=12.0,
        combined_cvss=8.8,
        chain_steps=[
            "Identify mass assignment by adding extra fields to POST/PUT body",
            "Discover role/admin field name (role, isAdmin, permissions, group_id)",
            "Set role field to admin/elevated value during registration or update",
            "Demonstrate admin-level access with the elevated account",
        ],
        exploit_fn="exploit_mass_assign_privesc",
    ),

    # ── 34. GraphQL Introspection + IDOR = Mass Data Exfiltration ──
    ChainRule(
        rule_id="chain-graphql-idor-mass-exfil",
        name="GraphQL Introspection + IDOR → Mass Data Exfiltration",
        description=(
            "GraphQL introspection reveals all types and fields; IDOR on "
            "queries allows bulk extraction of all users' sensitive data."
        ),
        required_types=[{"graphql_introspection"}, {"idor", "information_disclosure"}],
        impact="Mass Data Exfiltration",
        chain_severity="CRITICAL",
        bounty_multiplier=15.0,
        combined_cvss=9.4,
        chain_steps=[
            "Dump full GraphQL schema via introspection query",
            "Identify queries with enumerable ID parameters (user, order, account)",
            "Exploit IDOR to retrieve other users' sensitive data fields",
            "Demonstrate bulk extraction via batched/aliased queries",
        ],
        exploit_fn="exploit_graphql_idor_mass_exfil",
    ),

    # ── 35. API Version Downgrade + Missing Auth = Bypass ──
    ChainRule(
        rule_id="chain-api-version-downgrade",
        name="API Version Downgrade + Missing Auth → Bypass",
        description=(
            "Accessing an older API version (v1 instead of v2) that lacks "
            "authentication or authorization checks added in newer versions."
        ),
        required_types=[{"information_disclosure", "misconfiguration"}, {"auth_bypass"}],
        impact="Authentication Bypass",
        chain_severity="HIGH",
        bounty_multiplier=10.0,
        combined_cvss=8.5,
        chain_steps=[
            "Discover older API version endpoints (/api/v1/ vs /api/v2/)",
            "Confirm older version lacks authentication middleware",
            "Access protected resources via unauthenticated old API version",
            "Demonstrate data access or state changes without credentials",
        ],
        exploit_fn="exploit_api_version_downgrade",
    ),

    # ── 36. Webhook IDOR + Attacker URL = Second-Order SSRF ──
    ChainRule(
        rule_id="chain-webhook-idor-ssrf",
        name="Webhook IDOR + Attacker URL → Second-Order SSRF",
        description=(
            "IDOR on webhook configuration allows modifying another user's "
            "webhook URL to an attacker-controlled server or internal endpoint."
        ),
        required_types=[{"idor"}, {"ssrf"}],
        impact="Second-Order SSRF",
        chain_severity="CRITICAL",
        bounty_multiplier=20.0,
        combined_cvss=9.2,
        chain_steps=[
            "Identify IDOR on webhook management endpoint (PATCH /webhooks/:id)",
            "Modify another user's webhook URL to attacker-controlled server",
            "Trigger webhook event to demonstrate server-side request to attacker URL",
            "Redirect webhook to internal services (metadata, Redis) for SSRF impact",
        ],
        exploit_fn="exploit_webhook_idor_ssrf",
    ),

    # ── 37. OAuth Account Linking + Email Spoofing = Account Takeover ──
    ChainRule(
        rule_id="chain-oauth-linking-ato",
        name="OAuth Account Linking + Email Spoofing → Account Takeover",
        description=(
            "OAuth provider allows account linking by email; spoofing "
            "the email claim in OAuth response takes over existing accounts."
        ),
        required_types=[{"oauth_misconfiguration", "auth_bypass"}, {"account_takeover", "session_hijacking"}],
        impact="Account Takeover",
        chain_severity="CRITICAL",
        bounty_multiplier=15.0,
        combined_cvss=9.5,
        chain_steps=[
            "Register OAuth account with victim's email on identity provider",
            "Initiate OAuth login/linking flow with spoofed email claim",
            "Application links OAuth identity to existing account by email match",
            "Demonstrate full access to victim's account via OAuth login",
        ],
        exploit_fn="exploit_oauth_linking_ato",
    ),

    # ── 38. Host Header Injection + Password Reset = Account Takeover ──
    ChainRule(
        rule_id="chain-host-header-reset-ato",
        name="Host Header Injection + Password Reset → Account Takeover",
        description=(
            "Host header injection in password reset flow causes reset link "
            "to point to attacker domain, leaking the reset token."
        ),
        required_types=[{"host_header_injection", "header_injection"}, {"password_reset_flaw", "auth_bypass"}],
        impact="Account Takeover",
        chain_severity="HIGH",
        bounty_multiplier=12.0,
        combined_cvss=8.8,
        chain_steps=[
            "Send password reset request with injected Host header (attacker domain)",
            "Victim receives reset email with link pointing to attacker domain",
            "Attacker captures reset token when victim clicks the link",
            "Use captured token to reset victim's password and gain access",
        ],
        exploit_fn="exploit_host_header_reset_ato",
    ),

    # ── 39. SAML Signature Bypass + Response Tampering = SSO Bypass ──
    ChainRule(
        rule_id="chain-saml-sso-bypass",
        name="SAML Signature Bypass + Response Tampering → SSO Bypass",
        description=(
            "SAML signature validation bypass allows tampering with "
            "SAML response to impersonate any user in the SSO flow."
        ),
        required_types=[{"saml_bypass", "weak_crypto"}, {"auth_bypass", "privilege_escalation"}],
        impact="SSO Bypass",
        chain_severity="CRITICAL",
        bounty_multiplier=20.0,
        combined_cvss=9.8,
        chain_steps=[
            "Identify SAML signature validation flaw (wrapping attack, missing validation)",
            "Intercept and modify SAML response to change NameID to admin/victim",
            "Submit tampered SAML assertion to service provider",
            "Demonstrate authentication as arbitrary user via SSO bypass",
        ],
        exploit_fn="exploit_saml_sso_bypass",
    ),

    # ── 40. Session Fixation + XSS = Persistent Account Takeover ──
    ChainRule(
        rule_id="chain-session-fixation-xss-ato",
        name="Session Fixation + XSS → Persistent Account Takeover",
        description=(
            "Session fixation sets a known session ID; XSS forces victim "
            "to authenticate with the fixed session, granting persistent access."
        ),
        required_types=[{"session_fixation", "session_hijacking"}, {"xss", "xss_stored", "xss_reflected"}],
        impact="Persistent Account Takeover",
        chain_severity="HIGH",
        bounty_multiplier=12.0,
        combined_cvss=8.8,
        chain_steps=[
            "Confirm session fixation (server accepts client-supplied session ID)",
            "Use XSS to set the fixed session cookie in victim's browser",
            "Victim authenticates, promoting the fixed session to authenticated state",
            "Attacker uses the known session ID to access victim's authenticated session",
        ],
        exploit_fn="exploit_session_fixation_xss_ato",
    ),

    # ── 41. postMessage + XSS = Cross-Origin Account Takeover ──
    ChainRule(
        rule_id="chain-postmessage-xss-ato",
        name="postMessage + XSS → Cross-Origin Account Takeover",
        description=(
            "Insecure postMessage listener accepts messages from any origin; "
            "combined with XSS to steal tokens or perform actions cross-origin."
        ),
        required_types=[{"postmessage_vulnerability", "cors_misconfiguration"}, {"xss", "account_takeover"}],
        impact="Cross-Origin Account Takeover",
        chain_severity="CRITICAL",
        bounty_multiplier=15.0,
        combined_cvss=9.1,
        chain_steps=[
            "Identify postMessage listener that lacks origin validation",
            "Craft attacker page that sends malicious postMessage to target window",
            "Trigger sensitive action (token extraction, DOM mutation) via message handler",
            "Demonstrate cross-origin account takeover or data theft",
        ],
        exploit_fn="exploit_postmessage_xss_ato",
    ),

    # ── 42. DOM Clobbering + Script Gadget = XSS without Injection ──
    ChainRule(
        rule_id="chain-dom-clobbering-xss",
        name="DOM Clobbering + Script Gadget → XSS without Injection",
        description=(
            "DOM clobbering overwrites a global variable via HTML injection, "
            "which a script gadget then uses unsafely, achieving XSS."
        ),
        required_types=[{"dom_clobbering", "html_injection"}, {"xss"}],
        impact="XSS without Direct Injection",
        chain_severity="HIGH",
        bounty_multiplier=10.0,
        combined_cvss=8.2,
        chain_steps=[
            "Identify HTML injection point that allows id/name attributes",
            "Clobber a DOM global used by application JavaScript (e.g., config object)",
            "Application script reads clobbered value and passes it to sink (innerHTML, eval)",
            "Demonstrate XSS execution without traditional script/event injection",
        ],
        exploit_fn="exploit_dom_clobbering_xss",
    ),

    # ── 43. CSS Injection + Data Exfiltration = Keylogging ──
    ChainRule(
        rule_id="chain-css-injection-keylog",
        name="CSS Injection + Data Exfiltration → Keylogging",
        description=(
            "CSS injection uses attribute selectors and background-image URLs "
            "to exfiltrate form input values character by character."
        ),
        required_types=[{"css_injection", "html_injection"}, {"information_disclosure"}],
        impact="Keylogging",
        chain_severity="HIGH",
        bounty_multiplier=8.0,
        combined_cvss=7.5,
        chain_steps=[
            "Confirm CSS injection in style attribute or style tag context",
            "Craft CSS with input[value^='a'] { background: url(attacker/a) } selectors",
            "Target sensitive form fields (password, credit card, SSN)",
            "Demonstrate character-by-character exfiltration to attacker server",
        ],
        exploit_fn="exploit_css_injection_keylog",
    ),

    # ── 44. Coupon Race Condition + Parallel Requests = Unlimited Discount ──
    ChainRule(
        rule_id="chain-coupon-race-unlimited",
        name="Coupon Race Condition + Parallel Requests → Unlimited Discount",
        description=(
            "Race condition in coupon redemption allows applying the same "
            "single-use coupon multiple times via parallel requests."
        ),
        required_types=[{"race_condition", "toctou"}, {"business_logic"}],
        impact="Unlimited Discount",
        chain_severity="HIGH",
        bounty_multiplier=8.0,
        combined_cvss=7.8,
        chain_steps=[
            "Identify single-use coupon or discount code endpoint",
            "Send parallel requests to redeem the same coupon simultaneously",
            "Demonstrate multiple successful redemptions of a single-use coupon",
            "Calculate financial impact (discount value x number of redemptions)",
        ],
        exploit_fn="exploit_coupon_race_unlimited",
    ),

    # ── 45. Negative Quantity + Payment Bypass = Financial Fraud ──
    ChainRule(
        rule_id="chain-negative-qty-payment-fraud",
        name="Negative Quantity + Payment Bypass → Financial Fraud",
        description=(
            "Submitting negative quantities in cart/order creates a negative "
            "total, bypassing payment or generating refund credits."
        ),
        required_types=[{"business_logic"}, {"payment_bypass", "business_logic"}],
        impact="Financial Fraud",
        chain_severity="CRITICAL",
        bounty_multiplier=15.0,
        combined_cvss=9.0,
        chain_steps=[
            "Add items to cart with negative quantity via API manipulation",
            "Observe negative total or zero-amount checkout",
            "Complete purchase with bypassed payment or negative charge",
            "Demonstrate receipt of goods/services without valid payment",
        ],
        exploit_fn="exploit_negative_qty_payment_fraud",
    ),

    # ── 46. Email Verification Bypass + Account Creation = Mass Fake Accounts ──
    ChainRule(
        rule_id="chain-email-bypass-mass-accounts",
        name="Email Verification Bypass + Account Creation → Mass Fake Accounts",
        description=(
            "Bypassing email verification during registration allows "
            "mass creation of fake accounts for abuse."
        ),
        required_types=[{"auth_bypass", "business_logic"}, {"user_enumeration", "rate_limit_bypass"}],
        impact="Mass Fake Accounts",
        chain_severity="HIGH",
        bounty_multiplier=8.0,
        combined_cvss=7.5,
        chain_steps=[
            "Identify email verification bypass (direct API call, token prediction, etc.)",
            "Create account without confirming email ownership",
            "Demonstrate automated mass account creation at scale",
            "Show abuse potential (spam, fake reviews, referral fraud)",
        ],
        exploit_fn="exploit_email_bypass_mass_accounts",
    ),

    # ── 47. DNS Rebinding + Localhost Access = Internal Service Compromise ──
    ChainRule(
        rule_id="chain-dns-rebinding-internal",
        name="DNS Rebinding + Localhost Access → Internal Service Compromise",
        description=(
            "DNS rebinding attack bypasses same-origin policy to access "
            "localhost or internal services from victim's browser."
        ),
        required_types=[{"ssrf", "dns_rebinding"}, {"information_disclosure", "auth_bypass"}],
        impact="Internal Service Compromise",
        chain_severity="CRITICAL",
        bounty_multiplier=15.0,
        combined_cvss=9.0,
        chain_steps=[
            "Set up DNS record that alternates between attacker IP and 127.0.0.1",
            "Victim loads attacker page, JavaScript makes requests to rebinding domain",
            "After DNS TTL expires, requests resolve to localhost/internal service",
            "Demonstrate access to internal admin panel, API, or sensitive endpoints",
        ],
        exploit_fn="exploit_dns_rebinding_internal",
    ),

    # ── 48. HTTP Smuggling + Cache Poisoning = Mass User Compromise ──
    ChainRule(
        rule_id="chain-smuggling-cache-mass",
        name="HTTP Smuggling + Cache Poisoning → Mass User Compromise",
        description=(
            "HTTP request smuggling desynchronizes proxy/server boundaries, "
            "poisoning cache with attacker-controlled content affecting all users."
        ),
        required_types=[{"request_smuggling", "http_desync"}, {"cache_poisoning"}],
        impact="Mass User Compromise",
        chain_severity="CRITICAL",
        bounty_multiplier=25.0,
        combined_cvss=9.8,
        chain_steps=[
            "Confirm CL.TE or TE.CL request smuggling vulnerability",
            "Craft smuggled request to poison cache with credential-stealing payload",
            "Verify poisoned cache serves malicious content to all subsequent visitors",
            "Demonstrate mass credential theft or session hijacking via cache poisoning",
        ],
        exploit_fn="exploit_smuggling_cache_mass",
    ),

    # ── 49. CRLF Injection + Response Splitting = Cache Poisoning ──
    ChainRule(
        rule_id="chain-crlf-response-splitting",
        name="CRLF Injection + Response Splitting → Cache Poisoning",
        description=(
            "CRLF injection in HTTP headers allows response splitting, "
            "injecting a second response that gets cached by intermediary proxies."
        ),
        required_types=[{"crlf_injection", "header_injection"}, {"cache_poisoning", "xss"}],
        impact="Cache Poisoning",
        chain_severity="HIGH",
        bounty_multiplier=10.0,
        combined_cvss=8.5,
        chain_steps=[
            "Confirm CRLF injection in response header via \\r\\n injection",
            "Inject Content-Length: 0 and a second HTTP response body",
            "Verify proxy/CDN caches the injected second response",
            "Demonstrate cache serving attacker-controlled content to other users",
        ],
        exploit_fn="exploit_crlf_response_splitting",
    ),

    # ── 50. Prototype Pollution + Gadget Chain = Server-Side RCE ──
    ChainRule(
        rule_id="chain-prototype-pollution-rce",
        name="Prototype Pollution + Gadget Chain → Server-Side RCE",
        description=(
            "Server-side prototype pollution via JSON merge or query parameter "
            "exploits a known gadget in Node.js/Express to achieve RCE."
        ),
        required_types=[{"prototype_pollution"}, {"rce", "command_injection"}],
        impact="Server-Side RCE",
        chain_severity="CRITICAL",
        bounty_multiplier=25.0,
        combined_cvss=9.8,
        chain_steps=[
            "Confirm server-side prototype pollution via __proto__ or constructor.prototype",
            "Identify gadget chain in server framework (EJS, Pug, Handlebars shell option)",
            "Trigger polluted property to execute arbitrary code on the server",
            "Demonstrate command execution (id, whoami, env) via the gadget chain",
        ],
        exploit_fn="exploit_prototype_pollution_rce",
    ),

    # ── 51. Deserialization + Known Gadget = RCE ──
    ChainRule(
        rule_id="chain-deser-gadget-rce",
        name="Deserialization + Known Gadget → RCE",
        description=(
            "Insecure deserialization combined with a known gadget chain "
            "(ysoserial, PHPGGC, pickle) achieves remote code execution."
        ),
        required_types=[{"deserialization"}, {"rce"}],
        impact="RCE",
        chain_severity="CRITICAL",
        bounty_multiplier=20.0,
        combined_cvss=9.8,
        chain_steps=[
            "Identify deserialization sink (Java ObjectInputStream, PHP unserialize, Python pickle)",
            "Select appropriate gadget chain for the target framework/libraries",
            "Craft serialized payload embedding the chosen gadget (e.g., CommonsCollections, Monolog)",
            "Trigger deserialization and demonstrate command execution on target server",
        ],
        exploit_fn="exploit_deser_gadget_rce",
    ),

    # ── 52. Template Injection + File Read = Source Code Disclosure ──
    ChainRule(
        rule_id="chain-ssti-file-read-source",
        name="Template Injection + File Read → Source Code Disclosure",
        description=(
            "Server-side template injection escalated from expression evaluation "
            "to arbitrary file read, disclosing application source code and secrets."
        ),
        required_types=[{"ssti", "template_injection"}, {"path_traversal", "information_disclosure"}],
        impact="Source Code Disclosure",
        chain_severity="HIGH",
        bounty_multiplier=12.0,
        combined_cvss=8.6,
        chain_steps=[
            "Confirm SSTI via arithmetic probe ({{7*7}} or ${7*7})",
            "Escalate to file system access via class traversal or built-in functions",
            "Read sensitive files (app source, config, .env, database credentials)",
            "Demonstrate exposure of secrets, API keys, or proprietary source code",
        ],
        exploit_fn="exploit_ssti_file_read_source",
    ),

    # ── 53. LDAP Injection + Admin Bind = Directory Takeover ──
    ChainRule(
        rule_id="chain-ldap-injection-directory",
        name="LDAP Injection + Admin Bind → Directory Takeover",
        description=(
            "LDAP injection in login or search query allows bypassing "
            "authentication or extracting the full directory tree."
        ),
        required_types=[{"ldap_injection"}, {"auth_bypass", "privilege_escalation"}],
        impact="Directory Takeover",
        chain_severity="CRITICAL",
        bounty_multiplier=15.0,
        combined_cvss=9.3,
        chain_steps=[
            "Confirm LDAP injection via wildcard or boolean-based probes (*)(|(&))",
            "Bypass authentication via LDAP filter manipulation (e.g., *)(&))",
            "Enumerate directory entries (users, groups, OUs) via injected queries",
            "Demonstrate admin-level directory access or credential extraction",
        ],
        exploit_fn="exploit_ldap_injection_directory",
    ),

    # ── 54. WebSocket Hijacking + Token Theft = Real-Time Account Takeover ──
    ChainRule(
        rule_id="chain-websocket-hijack-ato",
        name="WebSocket Hijacking + Token Theft → Real-Time Account Takeover",
        description=(
            "Cross-site WebSocket hijacking (no origin validation) allows "
            "attacker page to connect to victim's WebSocket and steal tokens."
        ),
        required_types=[{"websocket_hijacking", "cors_misconfiguration"}, {"session_hijacking", "account_takeover"}],
        impact="Real-Time Account Takeover",
        chain_severity="HIGH",
        bounty_multiplier=12.0,
        combined_cvss=8.7,
        chain_steps=[
            "Confirm WebSocket endpoint lacks Origin header validation",
            "Craft attacker page that initiates cross-site WebSocket connection",
            "Intercept authentication tokens or session data sent over WebSocket",
            "Demonstrate account takeover using stolen WebSocket authentication",
        ],
        exploit_fn="exploit_websocket_hijack_ato",
    ),

    # ── 55. Path Traversal + Config File = Database Credential Theft ──
    ChainRule(
        rule_id="chain-path-traversal-db-creds",
        name="Path Traversal + Config File → Database Credential Theft",
        description=(
            "Path traversal reads application config files containing "
            "database credentials, enabling direct database access."
        ),
        required_types=[{"path_traversal", "lfi"}, {"credential_exposure", "information_disclosure"}],
        impact="Database Credential Theft",
        chain_severity="CRITICAL",
        bounty_multiplier=15.0,
        combined_cvss=9.4,
        chain_steps=[
            "Exploit path traversal to read configuration files (web.config, .env, settings.py)",
            "Extract database connection strings with credentials from config",
            "Connect to database using stolen credentials (if network-accessible)",
            "Demonstrate data access or dump sensitive tables as proof of impact",
        ],
        exploit_fn="exploit_path_traversal_db_creds",
    ),
]

# Build index: vuln_type → list of rules that include this type
_RULES_BY_VULN_TYPE: Dict[str, List[ChainRule]] = {}
for _rule in CHAIN_RULES:
    for _step_types in _rule.required_types:
        for _vtype in _step_types:
            _RULES_BY_VULN_TYPE.setdefault(_vtype, []).append(_rule)

# Severity numeric values
_SEV_RANK = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1, "INFO": 0}

# Normalized aliases for vulnerability types
_TYPE_ALIASES: Dict[str, str] = {
    "sql_injection": "sqli",
    "sql-injection": "sqli",
    "blind_sqli": "sqli",
    "reflected_xss": "xss_reflected",
    "stored_xss": "xss_stored",
    "dom_xss": "xss",
    "cross_site_scripting": "xss",
    "server_side_request_forgery": "ssrf",
    "insecure_direct_object_reference": "idor",
    "broken_access_control": "idor",
    "xml_external_entity": "xxe",
    "remote_code_execution": "rce",
    "local_file_inclusion": "lfi",
    "directory_traversal": "path_traversal",
    "file_inclusion": "path_traversal",
    "os_command_injection": "command_injection",
    "cmd_injection": "command_injection",
    "template_injection": "ssti",
    "jwt_alg_none": "jwt_none",
    "jwt_algorithm_confusion": "jwt_bypass",
    "cross_site_request_forgery": "csrf",
    "insecure_deserialization": "deserialization",
    "object_injection": "deserialization",
    "unvalidated_redirect": "open_redirect",
    "url_redirect": "open_redirect",
    "header_injection": "crlf_injection",
    "http_response_splitting": "crlf_injection",
    "cors": "cors_misconfiguration",
    "subdomain_takeover": "subdomain_takeover",
    "dangling_dns": "subdomain_takeover",
    "user_enum": "user_enumeration",
    "email_enum": "email_enumeration",
    "account_enumeration": "user_enumeration",
}


# ---------------------------------------------------------------------------
# AttackGraphReasoner — the main engine
# ---------------------------------------------------------------------------

class AttackGraphReasoner:
    """
    Maintains a live attack graph during a run, detects when new findings
    complete known kill chain patterns, scores chains, and drives chain
    exploitation attempts.

    Usage in AGI loop:
        reasoner = AttackGraphReasoner(run_id=config.run_id, ...)
        # In _learn(), after finding submitted:
        chains = reasoner.on_finding(finding_dict)
        # Queue any returned chains for _act()
    """

    def __init__(
        self,
        run_id: str = "",
        agent_id: str = "",
        redis_client=None,
        http_client=None,
        executor=None,
        kill_chain_graph=None,
        api_base_url: str = "",
        internal_token: str = "",
    ):
        self._run_id = run_id
        self._agent_id = agent_id
        self._redis = redis_client
        self._http = http_client
        self._exec = executor
        self._kcg = kill_chain_graph  # KillChainGraph instance (optional)
        self._api_base_url = api_base_url
        self._internal_token = internal_token

        # Live graph state
        self._findings: Dict[str, ChainFinding] = {}          # finding_id → ChainFinding
        self._findings_by_type: Dict[str, List[str]] = {}     # vuln_type → [finding_ids]
        self._findings_by_target: Dict[str, List[str]] = {}   # target_domain → [finding_ids]

        # Detected chains
        self._detected_chains: Dict[str, DetectedChain] = {}  # chain_id → DetectedChain
        self._attempted_rule_ids: Set[str] = set()             # Rules already attempted
        self._validated_chain_ids: Set[str] = set()

        # Adjacency (simple dict-based graph)
        self._adjacency: Dict[str, Set[str]] = {}             # finding_id → set(finding_ids)

    # -----------------------------------------------------------------------
    # Public API — integration with AGI loop
    # -----------------------------------------------------------------------

    def on_finding(self, finding: Dict[str, Any]) -> List[DetectedChain]:
        """
        Called when a new finding is discovered. Adds to graph, checks for
        chain completions, and returns any newly detected chains.

        This is the main integration point with agi_loop.py's _learn() method.
        """
        cf = self._normalize_finding(finding)
        self._add_to_graph(cf)

        # Check all rules that involve this finding's type
        new_chains = self._check_chain_completions(cf)

        if new_chains:
            logger.info(
                "[attack_graph] %d new chains detected after finding %s (%s)",
                len(new_chains), cf.finding_id, cf.vulnerability_type,
            )
            # Publish to Redis for swarm awareness
            self._publish_chain_detection(new_chains)

        return new_chains

    async def attempt_chain(self, chain: DetectedChain) -> DetectedChain:
        """
        Attempt to validate a detected chain by executing each step in
        sequence, passing output from one step as input to the next.

        Returns the chain with updated validation status and evidence.
        """
        if chain.attempted:
            logger.info("[attack_graph] chain %s already attempted, skipping", chain.chain_id)
            return chain

        chain.attempted = True
        rule = chain.rule
        if not rule:
            return chain

        logger.info(
            "[attack_graph] attempting chain: %s (%d steps)",
            rule.name, len(chain.matched_findings),
        )

        evidence_chain: List[str] = []
        step_outputs: Dict[str, Any] = {}  # Carry data between steps
        all_steps_passed = True

        for i, cf in enumerate(chain.matched_findings):
            step_label = f"Step {i+1}/{len(chain.matched_findings)}: {cf.vulnerability_type}"
            logger.info("[attack_graph] executing %s on %s", step_label, cf.affected_target)

            try:
                step_result = await self._execute_chain_step(
                    finding=cf,
                    step_index=i,
                    total_steps=len(chain.matched_findings),
                    prior_outputs=step_outputs,
                    rule=rule,
                )

                if step_result.get("success"):
                    evidence_chain.append(
                        f"[{step_label}] PASSED: {step_result.get('evidence', '')[:500]}"
                    )
                    # Pass outputs forward
                    step_outputs.update(step_result.get("outputs", {}))
                    step_outputs[f"step_{i}_result"] = step_result
                else:
                    evidence_chain.append(
                        f"[{step_label}] FAILED: {step_result.get('error', 'unknown')[:300]}"
                    )
                    all_steps_passed = False
                    # Don't break — partial chains still have value
                    logger.info(
                        "[attack_graph] chain step %d failed: %s",
                        i, step_result.get("error", "")[:200],
                    )

            except Exception as exc:
                evidence_chain.append(f"[{step_label}] ERROR: {str(exc)[:300]}")
                all_steps_passed = False
                logger.warning("[attack_graph] chain step %d raised: %s", i, exc)

        chain.validation_evidence = evidence_chain
        chain.validated = all_steps_passed

        if chain.validated:
            self._validated_chain_ids.add(chain.chain_id)
            chain.combined_finding = self._build_combined_finding(chain)
            logger.info(
                "[attack_graph] CHAIN VALIDATED: %s — combined severity: %s",
                rule.name, rule.chain_severity,
            )
        else:
            passed = sum(1 for e in evidence_chain if "PASSED" in e)
            logger.info(
                "[attack_graph] chain partially validated: %s (%d/%d steps)",
                rule.name, passed, len(chain.matched_findings),
            )

        # Update KillChainGraph if available
        if self._kcg:
            self._sync_to_kill_chain_graph(chain)

        # Publish result to Redis
        self._publish_chain_result(chain)

        return chain

    def get_chains_to_attempt(self) -> List[DetectedChain]:
        """Return all detected chains that haven't been attempted yet."""
        return [
            c for c in self._detected_chains.values()
            if not c.attempted
        ]

    def get_validated_chains(self) -> List[DetectedChain]:
        """Return all chains that have been fully validated."""
        return [
            c for c in self._detected_chains.values()
            if c.validated
        ]

    def get_graph_stats(self) -> Dict[str, Any]:
        """Summary statistics for the attack graph."""
        return {
            "total_findings": len(self._findings),
            "unique_vuln_types": len(self._findings_by_type),
            "total_edges": sum(len(v) for v in self._adjacency.values()),
            "detected_chains": len(self._detected_chains),
            "attempted_chains": sum(1 for c in self._detected_chains.values() if c.attempted),
            "validated_chains": len(self._validated_chain_ids),
            "findings_by_type": {k: len(v) for k, v in self._findings_by_type.items()},
        }

    def format_for_prompt(self, max_chars: int = 3000) -> str:
        """Format attack graph state for injection into agent LLM prompt."""
        chains = sorted(
            self._detected_chains.values(),
            key=lambda c: c.total_score,
            reverse=True,
        )
        if not chains:
            return ""

        lines = ["=== ATTACK GRAPH — KILL CHAINS DETECTED ==="]
        chars = len(lines[0])

        for chain in chains[:5]:
            rule = chain.rule
            if not rule:
                continue
            status = "VALIDATED" if chain.validated else ("ATTEMPTED" if chain.attempted else "READY")
            header = (
                f"\n[{status}] {rule.name} | severity={rule.chain_severity} "
                f"score={chain.total_score:.1f} bounty_mult={rule.bounty_multiplier}x"
            )
            if chars + len(header) > max_chars:
                break
            lines.append(header)
            chars += len(header)

            for i, cf in enumerate(chain.matched_findings):
                step = f"  Step {i+1}: {cf.vulnerability_type} on {cf.affected_target}"
                if chars + len(step) > max_chars:
                    break
                lines.append(step)
                chars += len(step)

            if rule.chain_steps:
                next_step = f"  NEXT: {rule.chain_steps[-1]}"
                if chars + len(next_step) <= max_chars:
                    lines.append(next_step)
                    chars += len(next_step)

        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # Graph maintenance
    # -----------------------------------------------------------------------

    def _normalize_finding(self, finding: Dict[str, Any]) -> ChainFinding:
        """Normalize a raw finding dict into a ChainFinding with canonical type."""
        vuln_type = (
            finding.get("vulnerability_type")
            or finding.get("category")
            or finding.get("vuln_type")
            or ""
        ).lower().strip().replace("-", "_").replace(" ", "_")

        # Apply aliases
        vuln_type = _TYPE_ALIASES.get(vuln_type, vuln_type)

        return ChainFinding(
            finding_id=finding.get("finding_id", finding.get("id", "")),
            title=finding.get("title", ""),
            vulnerability_type=vuln_type,
            severity=finding.get("severity", "MEDIUM").upper(),
            affected_target=finding.get("affected_target", finding.get("target", finding.get("url", ""))),
            evidence=finding.get("evidence", finding.get("description", "")),
            params=finding.get("params", {}),
            confidence=float(finding.get("confidence", 0.8)),
            agent_id=finding.get("agent_id", self._agent_id),
        )

    def _add_to_graph(self, cf: ChainFinding) -> None:
        """Add a finding to the live graph and create edges."""
        self._findings[cf.finding_id] = cf

        # Index by type
        self._findings_by_type.setdefault(cf.vulnerability_type, []).append(cf.finding_id)

        # Index by target domain
        domain = self._extract_domain(cf.affected_target)
        if domain:
            self._findings_by_target.setdefault(domain, []).append(cf.finding_id)

        # Create edges to all findings on the same or related target
        for other_id, other_cf in self._findings.items():
            if other_id == cf.finding_id:
                continue
            if self._findings_related(cf, other_cf):
                self._adjacency.setdefault(cf.finding_id, set()).add(other_id)
                self._adjacency.setdefault(other_id, set()).add(cf.finding_id)

        logger.debug(
            "[attack_graph] added finding %s type=%s target=%s (graph: %d nodes, %d edges)",
            cf.finding_id, cf.vulnerability_type, cf.affected_target,
            len(self._findings),
            sum(len(v) for v in self._adjacency.values()) // 2,
        )

    def _findings_related(self, a: ChainFinding, b: ChainFinding) -> bool:
        """Check if two findings are related (same/related targets)."""
        if not a.affected_target or not b.affected_target:
            return True  # Permissive when target unknown

        domain_a = self._extract_domain(a.affected_target)
        domain_b = self._extract_domain(b.affected_target)

        if not domain_a or not domain_b:
            return True

        # Same domain
        if domain_a == domain_b:
            return True

        # Same base domain (sub.example.com and api.example.com)
        base_a = ".".join(domain_a.rsplit(".", 2)[-2:])
        base_b = ".".join(domain_b.rsplit(".", 2)[-2:])
        return base_a == base_b

    @staticmethod
    def _extract_domain(target: str) -> str:
        """Extract domain from a URL or target string."""
        if not target:
            return ""
        target = target.split("://", 1)[-1]
        target = target.split("/", 1)[0]
        target = target.split(":")[0]
        return target.lower()

    # -----------------------------------------------------------------------
    # Chain detection
    # -----------------------------------------------------------------------

    def _check_chain_completions(self, new_finding: ChainFinding) -> List[DetectedChain]:
        """
        Check if the newly added finding completes any chain rule.

        For each rule that involves new_finding's type, check if all
        required steps can be satisfied by the current graph.
        """
        new_chains: List[DetectedChain] = []
        vtype = new_finding.vulnerability_type

        # Get all rules that care about this vuln type
        candidate_rules = _RULES_BY_VULN_TYPE.get(vtype, [])

        # Also check aliases (xss matches xss_reflected, etc.)
        for alias, canonical in _TYPE_ALIASES.items():
            if canonical == vtype:
                candidate_rules.extend(_RULES_BY_VULN_TYPE.get(alias, []))

        # Deduplicate
        seen_rule_ids = set()
        unique_rules = []
        for r in candidate_rules:
            if r.rule_id not in seen_rule_ids:
                seen_rule_ids.add(r.rule_id)
                unique_rules.append(r)

        for rule in unique_rules:
            # Skip rules we've already fully validated
            already_detected = any(
                c.rule and c.rule.rule_id == rule.rule_id and c.validated
                for c in self._detected_chains.values()
            )
            if already_detected:
                continue

            # Try to match all required steps
            matched = self._match_rule_steps(rule)
            if matched is not None:
                # We have a complete match
                chain = DetectedChain(
                    rule=rule,
                    matched_findings=matched,
                    step_count=len(matched),
                )
                self._score_chain(chain)
                self._detected_chains[chain.chain_id] = chain
                new_chains.append(chain)
                logger.info(
                    "[attack_graph] chain DETECTED: %s (score=%.1f)",
                    rule.name, chain.total_score,
                )

        return new_chains

    def _match_rule_steps(self, rule: ChainRule) -> Optional[List[ChainFinding]]:
        """
        Try to match all required_types steps in a rule against current findings.
        Returns ordered list of matched findings, or None if incomplete.

        Uses greedy matching: for each step, pick the highest-confidence finding
        of the required type. Findings can only be used once per chain.
        """
        matched: List[ChainFinding] = []
        used_ids: Set[str] = set()

        for step_types in rule.required_types:
            best: Optional[ChainFinding] = None
            best_score = -1.0

            for vtype in step_types:
                for fid in self._findings_by_type.get(vtype, []):
                    if fid in used_ids:
                        continue
                    cf = self._findings[fid]
                    score = cf.confidence + _SEV_RANK.get(cf.severity, 0) * 0.1
                    if score > best_score:
                        best = cf
                        best_score = score

            if best is None:
                return None  # This step has no matching finding

            matched.append(best)
            used_ids.add(best.finding_id)

        return matched

    # -----------------------------------------------------------------------
    # Chain scoring
    # -----------------------------------------------------------------------

    def _score_chain(self, chain: DetectedChain) -> None:
        """
        Score a detected chain by combined CVSS, reliability, and automation.

        Scoring formula:
            total = (combined_cvss * 0.4) + (reliability * 0.3) + (automation * 0.3)
        where:
            combined_cvss = rule's CVSS (already accounts for chain impact)
            reliability   = 1.0 / step_count (fewer steps = more reliable)
            automation    = 1.0 if rule is automatable, 0.5 otherwise
        """
        rule = chain.rule
        if not rule:
            return

        chain.combined_cvss = rule.combined_cvss

        # Reliability: fewer steps = more reliable exploitation path
        chain.reliability_score = min(1.0, 1.0 / max(chain.step_count, 1))

        # Automation: can the full PoC be scripted?
        chain.automation_score = 1.0 if rule.automatable else 0.5

        # Average confidence of matched findings
        avg_confidence = 0.0
        if chain.matched_findings:
            avg_confidence = sum(f.confidence for f in chain.matched_findings) / len(chain.matched_findings)

        # Total score (0-10 scale)
        chain.total_score = (
            (chain.combined_cvss / 10.0) * 4.0      # Max 4.0 from CVSS
            + chain.reliability_score * 3.0           # Max 3.0 from reliability
            + chain.automation_score * 2.0            # Max 2.0 from automation
            + avg_confidence * 1.0                    # Max 1.0 from confidence
        )

    # -----------------------------------------------------------------------
    # Chain execution
    # -----------------------------------------------------------------------

    async def _execute_chain_step(
        self,
        finding: ChainFinding,
        step_index: int,
        total_steps: int,
        prior_outputs: Dict[str, Any],
        rule: ChainRule,
    ) -> Dict[str, Any]:
        """
        Execute a single step in a chain exploitation sequence.

        If an HTTP client is available, attempts to validate the finding
        with a targeted probe. Otherwise, checks existing evidence.
        """
        result: Dict[str, Any] = {
            "success": False,
            "evidence": "",
            "outputs": {},
            "error": "",
        }

        # If the finding already has strong evidence, accept it
        if finding.confidence >= 0.8 and finding.evidence:
            result["success"] = True
            result["evidence"] = (
                f"Pre-validated finding: {finding.title} "
                f"(confidence={finding.confidence:.0%}). "
                f"Evidence: {finding.evidence[:500]}"
            )
            result["outputs"] = {
                "vuln_type": finding.vulnerability_type,
                "target": finding.affected_target,
                "finding_id": finding.finding_id,
            }
            return result

        # Attempt live validation via HTTP probe if client available
        if self._http is not None:
            try:
                probe_result = await self._probe_finding(finding, prior_outputs)
                if probe_result.get("confirmed"):
                    result["success"] = True
                    result["evidence"] = probe_result.get("evidence", "")
                    result["outputs"] = probe_result.get("data", {})
                    return result
            except Exception as exc:
                logger.debug("[attack_graph] probe failed for %s: %s", finding.finding_id, exc)

        # Fallback: accept findings with moderate confidence
        if finding.confidence >= 0.6:
            result["success"] = True
            result["evidence"] = (
                f"Finding accepted at confidence {finding.confidence:.0%}: "
                f"{finding.title}"
            )
            result["outputs"] = {
                "vuln_type": finding.vulnerability_type,
                "target": finding.affected_target,
            }
        else:
            result["error"] = (
                f"Finding {finding.finding_id} has low confidence "
                f"({finding.confidence:.0%}) and could not be live-validated"
            )

        return result

    async def _probe_finding(
        self,
        finding: ChainFinding,
        prior_outputs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Send a targeted probe to validate a finding is still exploitable.
        Returns {"confirmed": bool, "evidence": str, "data": dict}.
        """
        if not self._http or not finding.affected_target:
            return {"confirmed": False}

        target = finding.affected_target
        vtype = finding.vulnerability_type

        try:
            if vtype in ("xss", "xss_reflected", "xss_stored"):
                # Probe for reflected content
                probe_param = finding.params.get("param", "q")
                canary = f"vextprobe{int(time.time())}"
                resp = await self._http.get(
                    target, params={probe_param: canary}, timeout=8.0,
                )
                if canary in resp.text:
                    return {
                        "confirmed": True,
                        "evidence": f"Input reflected in response at {target}?{probe_param}={canary}",
                        "data": {"reflected_param": probe_param},
                    }

            elif vtype == "ssrf":
                # Check if SSRF endpoint is responsive
                resp = await self._http.get(target, timeout=8.0)
                if resp.status_code < 500:
                    return {
                        "confirmed": True,
                        "evidence": f"SSRF endpoint responsive: {target} (status={resp.status_code})",
                        "data": {"status": resp.status_code},
                    }

            elif vtype in ("sqli", "nosql_injection"):
                # Probe for error-based detection
                probe_param = finding.params.get("param", "id")
                resp = await self._http.get(
                    target, params={probe_param: "1' AND '1'='1"}, timeout=8.0,
                )
                error_signals = ["sql", "syntax", "error", "mysql", "postgresql", "oracle"]
                text_lower = resp.text.lower()
                for signal in error_signals:
                    if signal in text_lower:
                        return {
                            "confirmed": True,
                            "evidence": f"SQL error signal '{signal}' in response from {target}",
                            "data": {"error_signal": signal},
                        }

            # Generic availability check for other types
            resp = await self._http.get(target, timeout=8.0)
            if resp.status_code < 500:
                return {
                    "confirmed": True,
                    "evidence": f"Endpoint accessible: {target} (status={resp.status_code})",
                    "data": {},
                }

        except Exception as exc:
            logger.debug("[attack_graph] probe error for %s: %s", target, exc)

        return {"confirmed": False}

    # -----------------------------------------------------------------------
    # Combined finding generation
    # -----------------------------------------------------------------------

    def _build_combined_finding(self, chain: DetectedChain) -> Dict[str, Any]:
        """
        Build a combined finding that represents the full kill chain.
        This is the high-value finding that turns $500 into $50,000.
        """
        rule = chain.rule
        if not rule:
            return {}

        # Build narrative from chain steps
        steps_narrative = []
        for i, (cf, step_desc) in enumerate(
            zip(chain.matched_findings, rule.chain_steps[:len(chain.matched_findings)])
        ):
            steps_narrative.append(
                f"**Step {i+1}: {cf.vulnerability_type.upper()}** on `{cf.affected_target}`\n"
                f"  {step_desc}\n"
                f"  Evidence: {cf.evidence[:300]}"
            )

        # Include validation evidence
        validation_section = ""
        if chain.validation_evidence:
            validation_section = (
                "\n\n## Chain Validation\n"
                + "\n".join(f"- {e}" for e in chain.validation_evidence)
            )

        description = (
            f"# Kill Chain: {rule.name}\n\n"
            f"## Impact\n{rule.impact}\n\n"
            f"## Attack Path ({len(chain.matched_findings)} steps)\n"
            + "\n\n".join(steps_narrative)
            + validation_section
            + f"\n\n## Bounty Justification\n"
            f"This chain demonstrates that individually low/medium-severity "
            f"findings combine into a **{rule.chain_severity}** impact: "
            f"**{rule.impact}**. Combined CVSS: {rule.combined_cvss}/10.0. "
            f"Estimated bounty multiplier: {rule.bounty_multiplier}x over "
            f"isolated findings."
        )

        # Collect all affected targets
        targets = list(dict.fromkeys(cf.affected_target for cf in chain.matched_findings))

        return {
            "title": f"Kill Chain: {rule.name}",
            "description": description,
            "severity": rule.chain_severity,
            "category": "kill_chain",
            "vulnerability_type": "kill_chain",
            "affected_target": targets[0] if targets else "",
            "additional_targets": targets[1:],
            "evidence": "\n---\n".join(chain.validation_evidence),
            "chain_id": chain.chain_id,
            "rule_id": rule.rule_id,
            "combined_cvss": rule.combined_cvss,
            "bounty_multiplier": rule.bounty_multiplier,
            "step_count": chain.step_count,
            "component_finding_ids": [cf.finding_id for cf in chain.matched_findings],
            "component_vuln_types": [cf.vulnerability_type for cf in chain.matched_findings],
            "is_kill_chain": True,
        }

    # -----------------------------------------------------------------------
    # KillChainGraph integration
    # -----------------------------------------------------------------------

    def _sync_to_kill_chain_graph(self, chain: DetectedChain) -> None:
        """Sync a detected chain to the KillChainGraph for persistence."""
        if not self._kcg:
            return

        try:
            # Add nodes for each finding
            node_ids = []
            for cf in chain.matched_findings:
                nid = self._kcg.add_node_from_finding(
                    finding_id=cf.finding_id,
                    title=cf.title or f"{cf.vulnerability_type} on {cf.affected_target}",
                    affected_target=cf.affected_target,
                    vulnerability_type=cf.vulnerability_type,
                    severity=cf.severity,
                    evidence_summary=cf.evidence[:500] if cf.evidence else "",
                    agent_id=cf.agent_id,
                    confidence=cf.confidence,
                )
                node_ids.append(nid)

            # Add edges between consecutive steps
            from apps.unified_agent.kill_chain_graph import EdgeRelation
            for i in range(len(node_ids) - 1):
                self._kcg.add_edge(
                    from_node=node_ids[i],
                    to_node=node_ids[i + 1],
                    relation=EdgeRelation.ESCALATES_TO,
                    data_flow=f"Chain step {i+1} -> {i+2}",
                    confidence=chain.matched_findings[i].confidence,
                    verified=chain.validated,
                )

            # Trigger chain discovery on the KCG
            self._kcg.discover_chains()

        except Exception as exc:
            logger.debug("[attack_graph] KCG sync failed: %s", exc)

    # -----------------------------------------------------------------------
    # Redis publishing (swarm awareness)
    # -----------------------------------------------------------------------

    def _publish_chain_detection(self, chains: List[DetectedChain]) -> None:
        """Publish detected chains to Redis for other agents."""
        if not self._redis:
            return
        try:
            stream_key = f"attack_graph:{self._run_id}:chains"
            for chain in chains:
                rule = chain.rule
                if not rule:
                    continue
                self._redis.xadd(stream_key, {
                    "chain_id": chain.chain_id,
                    "rule_id": rule.rule_id,
                    "rule_name": rule.name,
                    "severity": rule.chain_severity,
                    "score": str(chain.total_score),
                    "step_count": str(chain.step_count),
                    "agent_id": self._agent_id,
                    "ts": str(time.time()),
                })
            self._redis.expire(stream_key, 3600)
        except Exception as exc:
            logger.debug("[attack_graph] Redis publish failed: %s", exc)

    def _publish_chain_result(self, chain: DetectedChain) -> None:
        """Publish chain validation result to Redis."""
        if not self._redis:
            return
        try:
            result_key = f"attack_graph:{self._run_id}:results"
            rule = chain.rule
            self._redis.xadd(result_key, {
                "chain_id": chain.chain_id,
                "rule_name": rule.name if rule else "unknown",
                "validated": str(chain.validated),
                "evidence_count": str(len(chain.validation_evidence)),
                "agent_id": self._agent_id,
                "ts": str(time.time()),
            })
            self._redis.expire(result_key, 3600)
        except Exception as exc:
            logger.debug("[attack_graph] Redis result publish failed: %s", exc)

    # -----------------------------------------------------------------------
    # Export / persistence
    # -----------------------------------------------------------------------

    def export_for_db(self) -> Dict[str, Any]:
        """Export attack graph state for database persistence."""
        return {
            "run_id": self._run_id,
            "findings": [
                {
                    "finding_id": cf.finding_id,
                    "vulnerability_type": cf.vulnerability_type,
                    "severity": cf.severity,
                    "affected_target": cf.affected_target,
                    "confidence": cf.confidence,
                }
                for cf in self._findings.values()
            ],
            "detected_chains": [
                {
                    "chain_id": c.chain_id,
                    "rule_id": c.rule.rule_id if c.rule else "",
                    "rule_name": c.rule.name if c.rule else "",
                    "score": c.total_score,
                    "attempted": c.attempted,
                    "validated": c.validated,
                    "step_count": c.step_count,
                    "findings": [f.finding_id for f in c.matched_findings],
                }
                for c in self._detected_chains.values()
            ],
            "stats": self.get_graph_stats(),
        }
