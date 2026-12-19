"""
Shared finding quality gate used by autonomous, desktop, and swarm paths.

This module enforces a single evidence policy so every agent path applies
the same acceptance criteria before persisting findings.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional

BUG_BOUNTY_STRICT = "BUG_BOUNTY_STRICT"
CTF_EXPLOIT = "CTF_EXPLOIT"
CLIENT_COMPLIANCE = "CLIENT_COMPLIANCE"

_VALID_PROFILES = {BUG_BOUNTY_STRICT, CTF_EXPLOIT, CLIENT_COMPLIANCE}

_RECON_STAGES = {"RECON"}
_SAST_STAGES = {"SAST", "SOURCE_ANALYSIS"}

# ---------------------------------------------------------------------------
# Severity auto-correction: LLMs often under-rate severity (defaulting to
# INFO or LOW for real exploits).  Map finding_type + title keywords to
# minimum severity floors so we never persist a confirmed SQLi as INFO.
# ---------------------------------------------------------------------------
_SEVERITY_RANK = {"INFO": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}

# finding_type substring → minimum severity
_FINDING_TYPE_SEVERITY_FLOOR: dict[str, str] = {
    # CRITICAL
    "sqli": "CRITICAL", "sql_injection": "CRITICAL", "cmdi": "CRITICAL",
    "command_injection": "CRITICAL", "rce": "CRITICAL", "remote_code": "CRITICAL",
    "ssti": "CRITICAL", "auth_bypass": "CRITICAL", "mfa_bypass": "CRITICAL",
    "deserialization": "CRITICAL",
    # HIGH
    "xss_stored": "HIGH", "stored_xss": "HIGH", "xxe": "HIGH",
    "ssrf": "HIGH", "idor": "HIGH", "insecure_direct": "HIGH",
    "path_traversal": "HIGH", "lfi": "HIGH", "rfi": "HIGH",
    "jwt_bypass": "HIGH", "privilege_escalation": "HIGH",
    "broken_access": "HIGH",
    # MEDIUM
    "xss_reflected": "MEDIUM", "reflected_xss": "MEDIUM", "xss": "MEDIUM",
    "cross_site_scripting": "MEDIUM", "csrf": "MEDIUM",
    "open_redirect": "MEDIUM", "crlf": "MEDIUM", "header_injection": "MEDIUM",
    "cors_misconfiguration": "MEDIUM", "session_fixation": "MEDIUM",
    # Supply chain
    "dependency_confusion": "CRITICAL", "typosquatting": "CRITICAL",
    "build_pipeline": "CRITICAL", "transitive_cve": "HIGH",
    "manifest_exposure": "MEDIUM",
    # RCE variants
    "file_upload_rce": "CRITICAL", "eval_injection": "CRITICAL",
    "ssrf_to_rce": "CRITICAL", "ssti_to_rce": "CRITICAL",
}

# Title substring → minimum severity (fallback for when finding_type is generic)
_TITLE_SEVERITY_FLOOR: dict[str, str] = {
    "sql injection": "CRITICAL", "command injection": "CRITICAL",
    "remote code execution": "CRITICAL", "rce": "CRITICAL",
    "auth bypass": "CRITICAL", "authentication bypass": "CRITICAL",
    "stored xss": "HIGH", "stored cross-site": "HIGH",
    "xxe": "HIGH", "ssrf": "HIGH", "server-side request": "HIGH",
    "idor": "HIGH", "insecure direct object": "HIGH",
    "path traversal": "HIGH", "directory traversal": "HIGH",
    "local file inclusion": "HIGH", "lfi": "HIGH",
    "privilege escalation": "HIGH", "broken access control": "HIGH",
    "reflected xss": "MEDIUM", "cross-site scripting": "MEDIUM",
    "crlf injection": "MEDIUM", "header injection": "MEDIUM",
    "open redirect": "MEDIUM", "csrf": "MEDIUM",
    "cross-site request forgery": "MEDIUM",
    # Supply chain
    "dependency confusion": "CRITICAL", "typosquatting": "CRITICAL",
    "supply chain": "HIGH",
    # RCE variants
    "file upload to rce": "CRITICAL", "eval injection": "CRITICAL",
    "unsafe deserialization": "CRITICAL", "template injection": "CRITICAL",
}


# ---------------------------------------------------------------------------
# v104b: MITRE ATT&CK mapping — tag findings with technique IDs for
# enterprise compliance and SOAR/SIEM integration.
# ---------------------------------------------------------------------------
_CATEGORY_TO_MITRE: dict[str, list[str]] = {
    # Initial Access (TA0001)
    "sqli": ["T1190"],                    # Exploit Public-Facing Application
    "sql_injection": ["T1190"],
    "rce": ["T1190", "T1059.004"],        # Exploit App + Unix Shell
    "remote_code": ["T1190", "T1059"],
    "cmdi": ["T1059.004"],                # Command and Scripting Interpreter: Unix Shell
    "command_injection": ["T1059.004"],
    "ssti": ["T1059"],                    # Command and Scripting Interpreter
    "deserialization": ["T1059", "T1190"],
    "xxe": ["T1190"],
    "file_upload": ["T1190", "T1105"],    # Exploit App + Ingress Tool Transfer
    # Drive-by / Client-Side
    "xss": ["T1189"],                     # Drive-by Compromise
    "xss_reflected": ["T1189"],
    "xss_stored": ["T1189", "T1059.007"], # Drive-by + JavaScript
    "stored_xss": ["T1189", "T1059.007"],
    "open_redirect": ["T1189"],
    "crlf": ["T1189"],
    # Credential Access (TA0006)
    "ssrf": ["T1552", "T1190"],           # Unsecured Credentials + Exploit App
    "lfi": ["T1005", "T1552"],            # Data from Local System + Unsecured Credentials
    "rfi": ["T1105"],                     # Ingress Tool Transfer
    "path_traversal": ["T1005"],          # Data from Local System
    "info_disclosure": ["T1552"],         # Unsecured Credentials
    "jwt": ["T1556.001"],                 # Modify Authentication: Domain Controller Auth
    # Valid Accounts / Auth Issues (TA0001)
    "idor": ["T1078"],                    # Valid Accounts
    "insecure_direct": ["T1078"],
    "auth_bypass": ["T1078", "T1556"],    # Valid Accounts + Modify Auth
    "broken_access": ["T1078"],
    "privilege_escalation": ["T1078.004"],# Valid Accounts: Cloud Accounts
    "mfa_bypass": ["T1556"],              # Modify Authentication Process
    # Supply Chain (TA0001)
    "dependency_confusion": ["T1195.002"],# Supply Chain: Compromise Software Supply Chain
    "typosquatting": ["T1195.002"],
    "supply_chain": ["T1195"],            # Supply Chain Compromise
    # Defense Evasion
    "misconfig": ["T1562"],               # Impair Defenses
    "cors": ["T1557"],                    # Adversary-in-the-Middle
    "csrf": ["T1185"],                    # Browser Session Hijacking
    "race_condition": ["T1499"],          # Endpoint DoS
}


def map_to_mitre_attack(finding: dict[str, Any]) -> list[str]:
    """Map a finding to MITRE ATT&CK technique IDs based on category/type.

    Returns a list of technique IDs (e.g., ["T1190", "T1059"]).
    """
    techniques: set[str] = set()
    category = (finding.get("category") or finding.get("finding_type") or "").lower()
    title = (finding.get("title") or "").lower()

    # Direct category match
    for key, techs in _CATEGORY_TO_MITRE.items():
        if key in category:
            techniques.update(techs)

    # Title fallback if no category match
    if not techniques:
        for key, techs in _CATEGORY_TO_MITRE.items():
            if key.replace("_", " ") in title or key in title:
                techniques.update(techs)

    return sorted(techniques)


def infer_minimum_severity(finding: dict[str, Any]) -> str:
    """Return the minimum severity for a finding based on its type and title.

    This prevents LLMs from under-rating real exploits as INFO/LOW.
    Returns the corrected severity (uppercased), or the original if no
    correction is needed.
    """
    original = str(finding.get("severity") or "MEDIUM").strip().upper()
    if original not in _SEVERITY_RANK:
        original = "MEDIUM"

    floor = "INFO"  # default floor

    # Check finding_type first (most reliable signal)
    ft = str(finding.get("finding_type") or finding.get("type") or "").lower().replace("-", "_").replace(" ", "_")
    for pattern, min_sev in _FINDING_TYPE_SEVERITY_FLOOR.items():
        if pattern in ft:
            if _SEVERITY_RANK.get(min_sev, 0) > _SEVERITY_RANK.get(floor, 0):
                floor = min_sev
            break

    # Check title keywords (fallback)
    title_lower = str(finding.get("title") or "").lower()
    for pattern, min_sev in _TITLE_SEVERITY_FLOOR.items():
        if pattern in title_lower:
            if _SEVERITY_RANK.get(min_sev, 0) > _SEVERITY_RANK.get(floor, 0):
                floor = min_sev
            break

    # Apply floor: return whichever is higher
    if _SEVERITY_RANK.get(floor, 0) > _SEVERITY_RANK.get(original, 0):
        return floor
    return original

_BLIND_INJECTION_TYPES = {
    "sqli",
    "sql_injection",
    "nosql",
    "nosql_injection",
}

_BLOCKED_INDICATORS = [
    "attempt blocked",
    "blocked by",
    "not exploitable",
    "exploitation failed",
    "no vulnerabilit",
    "not vulnerable",
    "unable to exploit",
    "could not confirm",
    "no xss",
    "no injection",
    "no ssrf",
    "no idor",
    # v91: broader negative-finding patterns
    "no sensitive",
    "no cors",
    "no dom",
    "no csrf",
    "no reflected",
    "no stored",
    "no open redirect",
    "no sql",
    "no command injection",
    "no rce",
    "no lfi",
    "no path traversal",
    "no xxe",
    "no ssti",
    "no deserialization",
    "no file upload",
    "not detected",
    "no exploitable vectors",
    "no security issues",
    "no weaknesses",
    "vulnerability not found",
    "no findings",
    "non-interactive",
    "no flaws",
    "no exposed",
    "no clickjacking",
    "unreachable",
    "no evidence of",
    "does not appear vulnerable",
]

_OBSERVATION_INDICATORS = [
    "indicate",
    "suggests",
    "potential",
    "possible",
    "may be",
    "could be",
    "might be",
    "appears to",
    "seems to",
    "detected",
    "discovered",
    "observed",
    "security header",
    "missing header",
    "waf block",
    "waf detected",
    "rate limit",
    "rate limiting",
    "configuration issue",
    "misconfiguration",
]

_EXPLOIT_VERBS = [
    "bypass",
    "extract",
    "dump",
    "inject",
    "execute",
    "exfiltrat",
    "read file",
    "access unauthorized",
    "escalat",
    "overrid",
    "steal",
    "hijack",
    "takeover",
    "impersonat",
]

_CTF_KEYWORDS = (
    "ctf",
    "training",
    "juice-shop",
    "juice shop",
    "dvwa",
    "webgoat",
    "mutillidae",
    "bwapp",
    "demo",
)


# ---------------------------------------------------------------------------
# Finding Maturity Model
# ---------------------------------------------------------------------------

class FindingMaturity(str, Enum):
    """Progressive maturity levels for findings.

    DISCOVERY  — "this endpoint/resource exists" → never persisted
    HYPOTHESIS — "might be vulnerable because..." → agent memory only
    CANDIDATE  — "sent payload, got interesting response" → self-verify first
    FINDING    — "baseline differs from exploit response" → persist
    """

    DISCOVERY = "DISCOVERY"
    HYPOTHESIS = "HYPOTHESIS"
    CANDIDATE = "CANDIDATE"
    FINDING = "FINDING"


# Titles that are clearly observations, not exploitable findings.
# Matched case-insensitively against the full title.
_OBSERVATION_TITLE_PATTERNS = [
    # API / schema discovery
    "openapi schema",
    "api documentation",
    "swagger",
    "api endpoint found",
    "api endpoint list",
    "api access to",
    "unauthenticated api access",
    # Application structure / mapping
    "application structure",
    "application mapping",
    "application availability",
    "asset inventory",
    "directory listing",
    "endpoint discovery",
    "enumeration result",
    "scan result",
    "reconnaissance",
    "fingerprint",
    # Technology detection
    "technology stack",
    "server information",
    "version disclosure",
    "framework detection",
    "cms detection",
    "software version",
    "banner grab",
    # Default / discovery pages
    "default page",
    "default credentials page",
    "robots.txt",
    "sitemap.xml",
    "crossdomain.xml",
    "security.txt",
    ".well-known",
    "login page found",
    "registration page",
    "password reset page",
    "admin panel found",
    # HTTP method / header observations
    "http method",
    "options method",
    "trace method",
    "cors configuration",
    "cookie attribute",
    "content-type",
    "x-powered-by",
    "server header",
    "security header",
    "missing header",
    "missing security header",
    "header analysis",
    # Information disclosure (passive, no exploit)
    "information disclosure",
    "verbose error",
    "stack trace",
    "debug mode",
    "debug endpoint",
    "backup file",
    "source code disclosure",
    "internal ip",
    "email address found",
    # Network / infrastructure observations
    "port open",
    "service detected",
    "dns record",
    "subdomain found",
    "certificate information",
    "ssl/tls configuration",
    "target server unreachable",
    "target unreachable",
    "server unreachable",
    # Low-value / non-exploitable
    "clickjacking",
    "missing x-frame-options",
    "missing csp",
    "subresource integrity",
    "missing sri",
    "parameter fuzzing",
    "parameter anomaly",
    "functionality identified",
    "functionality detected",
    "functionality found",
    "form identified",
    "form detected",
    "form found",
    "file upload functionality",
    "upload functionality",
    "exposed ftp",
    "exposed directory",
    # Bug bounty noise: these are NOT real findings on public targets
    "graphql introspection",
    "schema introspection",
    "full schema exposure",
    "schema exposure",
    "introspection enabled",
    "graphql schema",
    "internal infrastructure detail",
    "internal runner",
    "runner infrastructure",
    "pipeline jobs",
    "pipeline details",
    "ci/cd pipeline",
    "ci pipeline",
    "commit author email",
    "email addresses without auth",
    "email address exposure",
    "developer email",
    "employee email",
    "container registry",
    "registry enumeration",
    "configuration example",
    "configuration exposed",
    "configuration exposure",
    "config exposes",
    "example configuration",
    "hardcoded.*example",
    "example.*hardcoded",
    "placeholder credentials",
    "csp configuration",
    "unsafe-eval",
    "unsafe-inline",
    "publicly disclosed hackerone",
    "hackerone vulnerability report",
    "data exposure via",
    "excessive data exposure",
    "internal ip address",
    "storage architecture",
    "release configuration",
    "unauthenticated ci",
    "unauthenticated rest api expos",
    "unauthenticated graphql",
    "exposed secret: box",  # test/example keys in OSS repos
    "exposed secret: privatekey",  # test keys
    "unsafe-usage",  # rust unsafe blocks are not vulns
    "use-of-sha1",  # weak crypto in non-security context
    "use-of-md5",
    "use_of_weak_crypto",
    "improper input validation",  # 500 error ≠ vuln
    "internal server error",
    "500 internal server",
    "causes 500",
    "integer overflow.*500",
    "integer overflow.*internal",
]

# Semantic keyword groups — if title contains ALL keywords in ANY group, it's an observation.
# Catches rephrased titles like "GitLab API User Enumeration Without Authentication"
_OBSERVATION_KEYWORD_GROUPS = [
    # API / endpoint enumeration
    {"api", "enumeration"},
    {"user", "enumeration"},
    {"endpoint", "enumeration"},
    {"username", "enumeration"},
    {"account", "enumeration"},
    # Unauthenticated access (observations, not exploits)
    {"without authentication"},
    {"without auth"},
    {"unauthenticated", "access"},
    {"publicly", "accessible"},
    # Public data exposure (not a vuln on public platforms)
    {"public", "api", "access"},
    {"public", "data", "exposure"},
    {"publicly", "available"},
    # Email / PII from public sources
    {"email", "exposure"},
    {"email", "enumeration"},
    {"email", "disclosure"},
    {"user", "information", "disclosure"},
    # Infrastructure observations
    {"pipeline", "exposure"},
    {"pipeline", "information"},
    {"infrastructure", "exposure"},
    {"infrastructure", "disclosure"},
    {"runner", "exposure"},
    {"runner", "information"},
    # GraphQL / Schema
    {"graphql", "exposure"},
    {"schema", "accessible"},
    # Registry / Container
    {"registry", "accessible"},
    {"registry", "public"},
    # Version / Technology
    {"version", "disclosure"},
    {"technology", "disclosure"},
    {"server", "disclosure"},
    # Missing security controls (not exploitable)
    {"missing", "header"},
    {"clickjacking", "possible"},
    # Generic information disclosure
    {"information", "leak"},
    {"information", "disclosure"},
]


def classify_finding_maturity(finding: Dict[str, Any]) -> FindingMaturity:
    """Classify a finding's maturity based on evidence quality.

    Returns the highest maturity level the finding qualifies for.
    """
    title = str(finding.get("title") or "").strip().lower()

    # ---- DISCOVERY: pure observations ----
    if any(pat in title for pat in _OBSERVATION_TITLE_PATTERNS):
        return FindingMaturity.DISCOVERY

    # Keyword-group matching (catches rephrased titles)
    for group in _OBSERVATION_KEYWORD_GROUPS:
        if all(kw in title for kw in group):
            return FindingMaturity.DISCOVERY

    # Gather evidence signals
    exploit_ev = finding.get("exploit_evidence") or {}
    payload = str(finding.get("payload_used") or exploit_ev.get("payload") or "").strip()
    # "N/A", "none", empty → treat as no payload
    if payload.lower() in ("n/a", "none", "null", "na", "-", "n.a.", "n.a"):
        payload = ""
    evidence_text = " ".join([
        str(finding.get("evidence") or ""),
        str(finding.get("evidence_text") or ""),
        str(payload),
        str(finding.get("summary") or ""),
    ]).strip()

    channels = _extract_proof_channels(finding)
    has_any_proof = (
        channels["has_http_response_proof"]
        or channels["has_confirmation"]
        or channels["has_timing_delta"]
    )

    # Check for baseline comparison (strongest signal of real exploitation)
    baseline = exploit_ev.get("baseline_response") or {}
    exploit_resp = exploit_ev.get("exploit_response") or {}
    has_baseline_comparison = bool(baseline and exploit_resp)

    # ---- FINDING: baseline differs from exploit ----
    if has_baseline_comparison:
        b_status = baseline.get("status_code")
        e_status = exploit_resp.get("status_code")
        b_len = baseline.get("body_length", 0)
        e_len = exploit_resp.get("body_length", 0)
        # Status code differs, or body length differs significantly
        # v93: Raised from 50 to 500 — API JSON endpoints often have small deltas
        if b_status != e_status or (b_len and e_len and abs(b_len - e_len) > 500):
            return FindingMaturity.FINDING
        # Has explicit confirmation alongside baseline
        if channels["has_confirmation"]:
            return FindingMaturity.FINDING

    # Also promote to FINDING if there's a strong proof channel + confirmation
    if channels["has_confirmation"] and channels["has_http_response_proof"]:
        return FindingMaturity.FINDING

    # ---- CANDIDATE: sent payload and got a proof channel ----
    if payload and has_any_proof:
        return FindingMaturity.CANDIDATE

    if has_any_proof and len(evidence_text) >= 100:
        return FindingMaturity.CANDIDATE

    # ---- HYPOTHESIS: has some evidence text but no proof channel ----
    if payload or len(evidence_text) >= 30:
        return FindingMaturity.HYPOTHESIS

    # ---- Default: DISCOVERY ----
    return FindingMaturity.DISCOVERY


@dataclass
class GateDecision:
    accepted: bool
    reason_code: str
    reason: str
    profile: str
    pipeline_stage: str
    maturity: Optional[FindingMaturity] = None


def normalize_profile(profile: Optional[str]) -> str:
    if not profile:
        return BUG_BOUNTY_STRICT
    normalized = str(profile).strip().upper()
    if normalized in {"CTF_FLAG", "CTF", "CTF_HUNTER", "CTF_EXHAUSTIVE"}:
        return CTF_EXPLOIT
    if normalized in {"BUG_BOUNTY", "BOUNTY"}:
        return BUG_BOUNTY_STRICT
    if normalized in _VALID_PROFILES:
        return normalized
    return BUG_BOUNTY_STRICT


def infer_profile(
    finding: Optional[Dict[str, Any]] = None,
    scope: Optional[Dict[str, Any]] = None,
    fallback: str = BUG_BOUNTY_STRICT,
) -> str:
    """Infer run profile when explicit profile is not provided."""
    finding = finding or {}
    scope = scope or {}

    explicit = (
        finding.get("engagement_intent")
        or finding.get("engagement_profile")
        or finding.get("run_profile")
        or finding.get("profile")
        or scope.get("engagement_intent")
        or scope.get("engagement_profile")
        or scope.get("run_profile")
        or scope.get("profile")
    )
    if explicit:
        return normalize_profile(str(explicit))

    is_ctf = bool(
        finding.get("is_ctf")
        or scope.get("is_ctf")
        or str(finding.get("tenant_id", "")).lower().startswith("ctf-")
        or str(scope.get("tenant_id", "")).lower().startswith("ctf-")
    )
    if is_ctf:
        return CTF_EXPLOIT

    corpus = " ".join(
        [
            str(finding.get("target_name", "")),
            str(finding.get("affected_target", "")),
            str(finding.get("url", "")),
            str(finding.get("location", "")),
            str(scope.get("target_url", "")),
            str(scope.get("start_url", "")),
            str(scope.get("name", "")),
            str(scope.get("objective", "")),
        ]
    ).lower()
    if any(k in corpus for k in _CTF_KEYWORDS):
        return CTF_EXPLOIT

    return normalize_profile(fallback)


def normalize_pipeline_stage(stage: Optional[str], default: str = "ATTACK") -> str:
    if not stage:
        return default
    return str(stage).strip().upper()


def resolve_pipeline_stage(
    finding: Optional[Dict[str, Any]] = None,
    fallback_stage: Optional[str] = None,
) -> str:
    finding = finding or {}
    stage = (
        finding.get("pipeline_stage")
        or finding.get("stage")
        or finding.get("agent_pipeline_stage")
    )
    return normalize_pipeline_stage(stage, default=(fallback_stage or "ATTACK"))


def _extract_proof_channels(finding: Dict[str, Any]) -> Dict[str, Any]:
    exploit_ev = finding.get("exploit_evidence") or {}
    timing = exploit_ev.get("timing") or {}
    delta_ms = float(timing.get("delta_ms") or timing.get("delta") or 0.0)

    http_proof = str(
        finding.get("http_response_proof")
        or finding.get("http_response")
        or exploit_ev.get("http_response", {}).get("body_excerpt", "")
        or exploit_ev.get("http_response_body_proof", "")
    ).strip()
    has_http_response_proof = len(http_proof) >= 50

    confirmation_type = str(exploit_ev.get("confirmation_type") or "").strip()
    has_confirmation = bool(confirmation_type)

    has_timing_delta = delta_ms >= 2000.0

    return {
        "has_http_response_proof": has_http_response_proof,
        "has_confirmation": has_confirmation,
        "has_timing_delta": has_timing_delta,
        "timing_delta_ms": delta_ms,
        "confirmation_type": confirmation_type,
        "http_response_proof": http_proof,
    }


def _has_valid_exploit_evidence(finding: Dict[str, Any]) -> bool:
    """Check if finding has valid exploit evidence (baseline vs exploit comparison).

    Returns True if exploit_evidence contains both baseline and exploit responses
    that differ meaningfully (status code or body length).
    """
    exploit_ev = finding.get("exploit_evidence") or {}
    if not exploit_ev or not isinstance(exploit_ev, dict):
        return False

    baseline = exploit_ev.get("baseline_response") or {}
    exploit_resp = exploit_ev.get("exploit_response") or {}

    # Has explicit confirmation
    if exploit_ev.get("confirmation_type"):
        return True

    # Has timing delta (blind injection)
    timing_delta = exploit_ev.get("timing_delta_ms", 0)
    if isinstance(timing_delta, (int, float)) and timing_delta >= 2000:
        return True

    # Has baseline vs exploit comparison with meaningful difference
    if baseline and exploit_resp:
        b_status = baseline.get("status_code")
        e_status = exploit_resp.get("status_code")
        b_len = baseline.get("body_length", 0)
        e_len = exploit_resp.get("body_length", 0)
        if b_status != e_status:
            return True
        if b_len and e_len and abs(int(b_len) - int(e_len)) > 50:
            return True

    return False


def evaluate_finding_for_persistence(
    finding: Dict[str, Any],
    profile: Optional[str] = None,
    pipeline_stage: Optional[str] = None,
) -> GateDecision:
    """Apply shared quality checks before persistence."""
    run_profile = normalize_profile(profile) if profile else infer_profile(finding=finding)
    stage = resolve_pipeline_stage(finding=finding, fallback_stage=pipeline_stage)

    if stage in _RECON_STAGES:
        return GateDecision(
            accepted=False,
            reason_code="RECON_OBSERVATION_ONLY",
            reason="RECON-stage findings are observations and are not persisted as vulnerabilities.",
            profile=run_profile,
            pipeline_stage=stage,
        )

    # ---- v93: Exploit chain gate DISABLED — chains are enrichment, not a gate ----
    # Findings are submitted with whatever chain state they have.
    # Chain evidence is attached as enrichment in autonomous_agent.py if available.

    # ---- SAST: static analysis findings have proof built-in ----
    # SAST tools (semgrep, bandit, trufflehog, trivy) produce findings where the
    # file path + rule match IS the evidence. Skip DAST-oriented maturity/proof
    # checks but still apply basic sanity (title, blocked indicators, severity).
    is_sast = stage in _SAST_STAGES

    title = str(finding.get("title") or "").strip()
    if not title:
        return GateDecision(
            accepted=False,
            reason_code="MISSING_TITLE",
            reason="Finding is missing a title.",
            profile=run_profile,
            pipeline_stage=stage,
        )

    # ---- v93: INFO severity no longer auto-rejected ----
    # Some INFO findings (version disclosure, config exposure) ARE bounty-eligible
    # on certain programs. Let the validator downstream decide.
    severity = str(finding.get("severity") or "").strip().upper()

    # ---- SAST early-accept: static analysis findings have built-in proof ----
    # File path + rule match + code snippet = sufficient evidence for SAST.
    # Skip DAST-oriented maturity/proof/evidence checks entirely.
    if is_sast:
        return GateDecision(
            accepted=True,
            reason_code="SAST_PASS",
            reason="SAST finding — static analysis rule match is sufficient evidence.",
            profile=run_profile,
            pipeline_stage=stage,
        )

    # ---- Maturity classification ----
    maturity = classify_finding_maturity(finding)

    if maturity == FindingMaturity.DISCOVERY:
        return GateDecision(
            accepted=False,
            reason_code="OBSERVATION_NOT_FINDING",
            reason=f"Title matches observation pattern — this is a discovery, not an exploitable finding: '{title}'",
            profile=run_profile,
            pipeline_stage=stage,
            maturity=maturity,
        )

    # ---- v93: HYPOTHESIS no longer auto-rejected ----
    # HYPOTHESIS findings are passed through to the deterministic validator
    # which is the real quality check. If the validator confirms, it's real.
    # Previously this gate killed real findings with minimal but valid evidence.

    # v62: "No Exploit, No Report" — CTF mode requires proven exploitation
    if run_profile == CTF_EXPLOIT and maturity in (FindingMaturity.HYPOTHESIS, FindingMaturity.CANDIDATE):
        # Always allow CTF flag findings through
        title_lower = title.lower()
        if "flag{" in title_lower or "ctf flag" in title_lower:
            pass  # Flag findings bypass exploit requirement
        elif not _has_valid_exploit_evidence(finding):
            return GateDecision(
                accepted=False,
                reason_code="CTF_NO_EXPLOIT_NO_REPORT",
                reason=(
                    f"Finding maturity is {maturity.value} — CTF_EXPLOIT requires baseline vs exploit "
                    "comparison proving actual exploitation. Re-exploit with proof before reporting."
                ),
                profile=run_profile,
                pipeline_stage=stage,
                maturity=maturity,
            )

    finding_type = str(finding.get("finding_type") or finding.get("type") or "").strip().lower()
    affected_target = str(
        finding.get("affected_target")
        or finding.get("url")
        or finding.get("location")
        or finding.get("affected_url")
        or ""
    ).strip()

    # ---- v93: Type-specific FP rules REMOVED ----
    # These gates were killing real findings based on heuristics that don't apply to
    # all targets. The deterministic validator downstream is the real quality check.
    #
    # Removed gates:
    # - Open Redirect: rejected findings on redirect_to/next/callback_url params
    # - CORS Wildcard: rejected ACAO:* without credentials (sometimes IS a vuln)
    # - SSRF Reflection: rejected URL reflection (sometimes IS SSRF with server-side fetch)
    # - XSS Without Execution: rejected if "blocked"/"403" in evidence (even if payload worked)
    # - IDOR Public Data: rejected if "only" public fields (but those CAN be bounty-eligible)
    # - IDOR Cross-User Proof: rejected without user_a/user_b contexts (too strict)
    #
    # All of these are now handled by the deterministic validators which test the actual
    # exploit condition rather than pattern-matching on evidence text.

    if run_profile == BUG_BOUNTY_STRICT:
        if not finding_type:
            return GateDecision(
                accepted=False,
                reason_code="MISSING_FINDING_TYPE",
                reason="ATTACK finding is missing finding_type.",
                profile=run_profile,
                pipeline_stage=stage,
            )
        if not affected_target:
            return GateDecision(
                accepted=False,
                reason_code="MISSING_AFFECTED_TARGET",
                reason="ATTACK finding is missing affected_target/url.",
                profile=run_profile,
                pipeline_stage=stage,
            )
    elif run_profile == CLIENT_COMPLIANCE:
        if not finding_type:
            return GateDecision(
                accepted=False,
                reason_code="COMPLIANCE_MISSING_FINDING_TYPE",
                reason="Compliance finding requires a normalized finding_type.",
                profile=run_profile,
                pipeline_stage=stage,
            )
        if not affected_target:
            return GateDecision(
                accepted=False,
                reason_code="COMPLIANCE_MISSING_AFFECTED_TARGET",
                reason="Compliance finding requires affected_target/url.",
                profile=run_profile,
                pipeline_stage=stage,
            )

    # ---- v93: Blocked indicators and observation-style title gates REMOVED ----
    # A finding is real regardless of how the agent worded the title.
    # "Attempt blocked" doesn't mean the finding isn't real — it could mean
    # the agent tried, WAF blocked, but the underlying vuln exists.
    # "Potential XSS detected" with execution proof IS a finding even though
    # "potential" and "detected" are observation indicators.
    # The validator confirms or denies — title wording is irrelevant.
    title_lower = title.lower()

    evidence_text = " ".join(
        [
            str(finding.get("evidence") or ""),
            str(finding.get("evidence_text") or ""),
            str(finding.get("payload_used") or ""),
            str(finding.get("summary") or ""),
        ]
    ).strip()

    channels = _extract_proof_channels(finding)
    has_any_proof_channel = (
        channels["has_http_response_proof"] or channels["has_confirmation"] or channels["has_timing_delta"]
    )

    # ---- v93: Proof channel and evidence length gates LOOSENED ----
    # These gates were killing findings before they reached the deterministic
    # validator which is the real quality check. If the validator can confirm
    # the finding programmatically, evidence text length is irrelevant.
    # Only reject if there is ZERO evidence of any kind.
    if run_profile == BUG_BOUNTY_STRICT:
        if not has_any_proof_channel and len(evidence_text) < 10:
            return GateDecision(
                accepted=False,
                reason_code="ZERO_EVIDENCE",
                reason="Finding has no proof channels and effectively no evidence text.",
                profile=run_profile,
                pipeline_stage=stage,
            )
    else:
        min_len = 10 if run_profile == CTF_EXPLOIT else 80
        reason_code = "CTF_THIN_SIGNAL" if run_profile == CTF_EXPLOIT else "COMPLIANCE_THIN_EVIDENCE"
        if not has_any_proof_channel and len(evidence_text) < min_len:
            return GateDecision(
                accepted=False,
                reason_code=reason_code,
                reason=f"Finding has weak signal ({len(evidence_text)} chars, no proof channels).",
                profile=run_profile,
                pipeline_stage=stage,
            )

    return GateDecision(
        accepted=True,
        reason_code="PASS",
        reason=f"Finding passed shared quality gate (maturity={maturity.value}).",
        profile=run_profile,
        pipeline_stage=stage,
        maturity=maturity,
    )
