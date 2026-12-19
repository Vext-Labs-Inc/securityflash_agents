"""
Causal Reasoning Engine — Understanding WHY vulnerabilities exist.

Not pattern matching. Actual causal inference from black-box observations.

Current pentesting (human and AI): "I found SQLi on /search" (pattern match)
Causal reasoning: "The /search endpoint concatenates user input into a query
because the ORM doesn't support JSONB operators. The same developer pattern
likely exists on /filter and /advanced-search because they share the same
query builder module. The root cause is a missing parameterization layer
for non-standard database operations."

This engine:
1. Observes application behavior (responses, errors, timing, structure)
2. Builds a CAUSAL MODEL of the application's architecture
3. Infers root causes of discovered vulnerabilities
4. Predicts WHERE ELSE the same root cause manifests
5. Generates developer-facing explanations (not scanner-speak)

Based on structural causal models (Pearl, 2009) adapted for black-box
web application analysis.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Causal model data structures
# ---------------------------------------------------------------------------

@dataclass
class CodePattern:
    """An inferred code pattern from black-box observations."""
    pattern_id: str = ""
    pattern_type: str = ""          # "string_concatenation", "missing_validation", "shared_module", etc.
    description: str = ""
    evidence: List[str] = field(default_factory=list)
    confidence: float = 0.0
    affected_endpoints: List[str] = field(default_factory=list)
    affected_params: List[str] = field(default_factory=list)


@dataclass
class DeveloperProfile:
    """
    Inferred developer behavior model.

    From black-box observations, we can infer:
    - Coding patterns (consistent vs inconsistent validation)
    - Experience level indicators
    - Framework knowledge gaps
    - Copy-paste patterns
    """
    profile_id: str = ""
    inferred_patterns: List[str] = field(default_factory=list)
    validation_consistency: float = 0.0      # 0 = wildly inconsistent, 1 = perfectly consistent
    error_handling_quality: float = 0.0      # 0 = raw stack traces, 1 = custom error pages
    security_awareness: float = 0.0          # 0 = no security headers/controls, 1 = comprehensive
    framework_usage: str = ""                # "standard", "custom", "misconfigured"
    indicators: Dict[str, str] = field(default_factory=dict)


@dataclass
class RootCause:
    """
    The inferred root cause of a vulnerability.

    Not just "SQLi exists" but "input is concatenated into a query because
    the developer used string formatting instead of parameterized queries,
    likely because they needed to support dynamic column names which the
    ORM doesn't handle natively."
    """
    cause_id: str = ""
    cause_type: str = ""                    # See CAUSE_TYPES below
    description: str = ""                   # Human-readable explanation
    technical_detail: str = ""              # Developer-facing technical detail
    affected_vuln_types: List[str] = field(default_factory=list)
    affected_endpoints: List[str] = field(default_factory=list)
    propagation_likelihood: float = 0.0     # How likely this cause appears elsewhere
    propagation_targets: List[str] = field(default_factory=list)  # Where else to check
    evidence_chain: List[str] = field(default_factory=list)
    confidence: float = 0.0
    remediation: str = ""                   # Root-cause-level fix (not per-finding)


# Root cause taxonomy
CAUSE_TYPES = {
    "string_concatenation": "User input is concatenated into a query/command instead of using parameterized methods",
    "missing_input_validation": "No server-side input validation (client-side only or none)",
    "broken_access_control": "Authorization checks missing or bypassable on protected resources",
    "insecure_deserialization": "Untrusted data deserialized without type checking or integrity verification",
    "security_misconfiguration": "Default credentials, debug mode enabled, or overly permissive configuration",
    "shared_vulnerable_module": "Multiple endpoints share a vulnerable code module/library",
    "inconsistent_encoding": "Encoding applied inconsistently — some paths encode, others don't",
    "framework_misuse": "Framework security features used incorrectly or not at all",
    "legacy_code": "Old code predating current security practices, not updated",
    "copy_paste_vuln": "Vulnerable pattern copied across multiple endpoints",
    "orm_bypass": "ORM used for most queries but raw SQL for edge cases (partial protection)",
    "race_condition": "Time-of-check to time-of-use gap exploitable under concurrent access",
    "trust_boundary_violation": "Internal service trusts data from external-facing service without validation",
    "missing_rate_limiting": "No rate limiting on sensitive operations (auth, API, file upload)",
    "overprivileged_service": "Service runs with more permissions than needed (violates least privilege)",
}


# ---------------------------------------------------------------------------
# Observation types for causal inference
# ---------------------------------------------------------------------------

@dataclass
class BehaviorObservation:
    """A single observation of application behavior."""
    endpoint: str = ""
    param: str = ""
    input_value: str = ""
    response_status: int = 0
    response_body_preview: str = ""
    response_time_ms: float = 0.0
    response_headers: Dict[str, str] = field(default_factory=dict)
    error_type: str = ""                    # "sql_error", "stack_trace", "custom_error", "waf_block"
    reflects_input: bool = False
    encodes_input: bool = False
    encoding_type: str = ""                 # "html_entity", "url_encode", "js_escape", "none"
    validates_type: bool = False            # Does it reject wrong types?
    validates_length: bool = False          # Does it enforce length limits?
    timestamp: float = 0.0


# ---------------------------------------------------------------------------
# Causal Reasoning Engine
# ---------------------------------------------------------------------------

class CausalReasoningEngine:
    """
    Infers root causes of vulnerabilities from black-box observations.

    Think of this as a detective examining evidence:
    - Error messages reveal backend technology and query structure
    - Inconsistent encoding reveals shared vs separate code paths
    - Similar vulnerable patterns across endpoints reveal shared modules
    - Response timing reveals backend processing architecture
    - Developer behavior patterns reveal security awareness level
    """

    def __init__(self, llm_provider=None):
        self._llm = llm_provider
        self._observations: List[BehaviorObservation] = []
        self._endpoint_profiles: Dict[str, Dict[str, Any]] = {}
        self._developer_profile: Optional[DeveloperProfile] = None
        self._root_causes: List[RootCause] = []
        self._code_patterns: List[CodePattern] = []

    def observe(self, obs: BehaviorObservation) -> None:
        """Record an observation about application behavior."""
        self._observations.append(obs)
        self._update_endpoint_profile(obs)

    def observe_finding(
        self,
        endpoint: str,
        vuln_type: str,
        param: str = "",
        evidence: str = "",
        response_status: int = 0,
    ) -> None:
        """Record a finding as a causal observation."""
        obs = BehaviorObservation(
            endpoint=endpoint,
            param=param,
            response_status=response_status,
            response_body_preview=evidence[:500],
            error_type=self._classify_error(evidence),
            timestamp=time.time(),
        )
        self._observations.append(obs)
        self._update_endpoint_profile(obs)

    # -----------------------------------------------------------------------
    # Root cause inference — the core intelligence
    # -----------------------------------------------------------------------

    def infer_root_causes(self, findings: List[Dict[str, Any]]) -> List[RootCause]:
        """
        Analyze all observations and findings to infer root causes.

        This is the main entry point — called after a run's findings are collected.
        """
        self._root_causes = []

        # 1. Detect shared vulnerable modules
        shared_modules = self._detect_shared_modules(findings)
        self._root_causes.extend(shared_modules)

        # 2. Detect inconsistent security controls
        inconsistencies = self._detect_inconsistent_controls()
        self._root_causes.extend(inconsistencies)

        # 3. Detect ORM bypass patterns
        orm_bypasses = self._detect_orm_bypass(findings)
        self._root_causes.extend(orm_bypasses)

        # 4. Detect copy-paste vulnerabilities
        copy_paste = self._detect_copy_paste_vulns(findings)
        self._root_causes.extend(copy_paste)

        # 5. Detect framework misuse
        framework_issues = self._detect_framework_misuse(findings)
        self._root_causes.extend(framework_issues)

        # 6. Detect trust boundary violations
        trust_violations = self._detect_trust_boundary_violations(findings)
        self._root_causes.extend(trust_violations)

        # 7. Build developer profile
        self._developer_profile = self._build_developer_profile()

        # 8. Predict propagation targets
        self._predict_propagation()

        # Sort by propagation likelihood (highest = most valuable to investigate)
        self._root_causes.sort(key=lambda c: c.propagation_likelihood, reverse=True)

        logger.info("CausalReasoner: inferred %d root causes from %d findings and %d observations",
                     len(self._root_causes), len(findings), len(self._observations))
        return self._root_causes

    # -----------------------------------------------------------------------
    # Detection algorithms
    # -----------------------------------------------------------------------

    def _detect_shared_modules(self, findings: List[Dict[str, Any]]) -> List[RootCause]:
        """
        Detect when multiple endpoints share the same vulnerable module.

        Evidence: multiple endpoints have the SAME vulnerability type with
        the SAME error signature, suggesting shared backend code.
        """
        causes = []

        # Group findings by (vuln_type, error_signature)
        vuln_groups: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
        for finding in findings:
            vuln_type = finding.get("finding_type", "")
            # Extract error signature from evidence
            evidence = finding.get("description_md", "") + finding.get("evidence_summary", "")
            error_sig = self._extract_error_signature(evidence)
            if vuln_type and error_sig:
                vuln_groups[(vuln_type, error_sig)].append(finding)

        for (vuln_type, error_sig), group in vuln_groups.items():
            if len(group) < 2:
                continue  # Need multiple instances

            endpoints = [f.get("affected_target", "") for f in group]
            params = list(set(
                p for f in group
                for p in self._extract_params(f.get("affected_target", ""))
            ))

            # Check if endpoints share a URL path prefix (suggesting shared module)
            common_prefix = self._find_common_prefix(endpoints)

            cause = RootCause(
                cause_id=f"rc-shared-{hashlib.sha256(f'{vuln_type}:{error_sig}'.encode()).hexdigest()[:8]}",
                cause_type="shared_vulnerable_module",
                description=(
                    f"Multiple endpoints share the same {vuln_type} vulnerability pattern, "
                    f"suggesting they use a common code module that lacks proper input handling."
                ),
                technical_detail=(
                    f"Error signature: {error_sig}\n"
                    f"Common path prefix: {common_prefix}\n"
                    f"Affected endpoints: {', '.join(endpoints[:5])}\n"
                    f"This pattern indicates a shared query builder, middleware, or utility function "
                    f"that concatenates user input without parameterization."
                ),
                affected_vuln_types=[vuln_type],
                affected_endpoints=endpoints,
                evidence_chain=[
                    f"Found {vuln_type} on {len(endpoints)} endpoints with identical error pattern",
                    f"Error signature: {error_sig}",
                    f"Shared path prefix: {common_prefix}",
                ],
                confidence=min(0.5 + len(group) * 0.1, 0.95),
                propagation_likelihood=0.8,  # High: if these share code, others likely do too
                remediation=(
                    f"Fix the shared module at the root level rather than patching individual endpoints. "
                    f"Look for the common code path under {common_prefix} and add parameterized input handling."
                ),
            )
            causes.append(cause)

        return causes

    def _detect_inconsistent_controls(self) -> List[RootCause]:
        """
        Detect when security controls are applied inconsistently.

        Evidence: some endpoints encode user input, others don't.
        Some require auth, similar ones don't.
        """
        causes = []

        # Group observations by endpoint path pattern
        path_groups: Dict[str, List[BehaviorObservation]] = defaultdict(list)
        for obs in self._observations:
            path_pattern = self._normalize_path(obs.endpoint)
            path_groups[path_pattern].append(obs)

        # Look for encoding inconsistency
        for pattern, obs_group in path_groups.items():
            encodes = [o for o in obs_group if o.encodes_input]
            no_encode = [o for o in obs_group if o.reflects_input and not o.encodes_input]

            if encodes and no_encode:
                cause = RootCause(
                    cause_type="inconsistent_encoding",
                    description=(
                        f"Input encoding is applied inconsistently across {pattern} endpoints. "
                        f"Some parameters are encoded, others reflect raw input."
                    ),
                    technical_detail=(
                        f"Encoded: {[o.param for o in encodes[:3]]}\n"
                        f"Unencoded: {[o.param for o in no_encode[:3]]}\n"
                        f"This suggests manual encoding applied per-parameter rather than "
                        f"a framework-level output encoding middleware."
                    ),
                    affected_vuln_types=["xss_reflected", "xss_stored"],
                    affected_endpoints=list(set(o.endpoint for o in no_encode)),
                    confidence=0.7,
                    propagation_likelihood=0.6,
                    propagation_targets=[o.endpoint for o in encodes],  # Test encoded ones too
                    remediation=(
                        "Implement output encoding at the template/framework level rather than "
                        "per-parameter. Use auto-escaping in template engines."
                    ),
                )
                causes.append(cause)

        # Look for validation inconsistency
        for pattern, obs_group in path_groups.items():
            validates = [o for o in obs_group if o.validates_type or o.validates_length]
            no_validate = [o for o in obs_group if not o.validates_type and not o.validates_length]

            if validates and no_validate and len(no_validate) >= 2:
                cause = RootCause(
                    cause_type="missing_input_validation",
                    description=(
                        f"Input validation is inconsistent across {pattern} endpoints. "
                        f"{len(validates)} parameters are validated, {len(no_validate)} are not."
                    ),
                    technical_detail=(
                        f"Validated params: {[o.param for o in validates[:3]]}\n"
                        f"Unvalidated params: {[o.param for o in no_validate[:3]]}\n"
                        f"Inconsistency suggests validation is applied manually per-endpoint "
                        f"rather than through a validation middleware or schema."
                    ),
                    affected_vuln_types=["sqli", "command_injection", "xss_reflected"],
                    affected_endpoints=list(set(o.endpoint for o in no_validate)),
                    confidence=0.6,
                    propagation_likelihood=0.7,
                    remediation=(
                        "Implement request validation at the middleware/schema level using "
                        "framework validation libraries (e.g., Joi, Pydantic, Django Forms)."
                    ),
                )
                causes.append(cause)

        return causes

    def _detect_orm_bypass(self, findings: List[Dict[str, Any]]) -> List[RootCause]:
        """
        Detect when ORM is used for most queries but raw SQL for edge cases.

        Evidence: SQLi found on specific endpoints while most endpoints
        appear to use ORM (no SQL errors on standard requests).
        """
        sqli_findings = [f for f in findings if f.get("finding_type") in ("sqli", "sqli_blind_boolean", "sqli_time_based")]
        if not sqli_findings:
            return []

        all_endpoints = set(o.endpoint for o in self._observations)
        sqli_endpoints = set(f.get("affected_target", "") for f in sqli_findings)
        safe_endpoints = all_endpoints - sqli_endpoints

        # If most endpoints are safe but some have SQLi → ORM bypass pattern
        if len(safe_endpoints) > len(sqli_endpoints) * 3:
            # Strong signal: ORM used generally, bypassed for these specific endpoints
            sqli_params = list(set(
                p for f in sqli_findings
                for p in self._extract_params(f.get("affected_target", ""))
            ))

            return [RootCause(
                cause_type="orm_bypass",
                description=(
                    f"SQL injection found on {len(sqli_endpoints)} endpoints while "
                    f"{len(safe_endpoints)} other endpoints appear to use an ORM. "
                    f"This indicates raw SQL is used for specific queries that the ORM "
                    f"can't express natively (e.g., full-text search, complex joins, "
                    f"database-specific operators)."
                ),
                technical_detail=(
                    f"Vulnerable endpoints: {', '.join(list(sqli_endpoints)[:5])}\n"
                    f"Vulnerable params: {', '.join(sqli_params[:5])}\n"
                    f"The ORM handles {len(safe_endpoints)} endpoints safely, but these "
                    f"{len(sqli_endpoints)} endpoints use string concatenation for queries "
                    f"that require features outside the ORM's query builder.\n"
                    f"Common causes: JSONB operators, full-text search, dynamic column names, "
                    f"complex aggregate queries, database-specific functions."
                ),
                affected_vuln_types=["sqli"],
                affected_endpoints=list(sqli_endpoints),
                confidence=0.8,
                propagation_likelihood=0.5,
                propagation_targets=[
                    ep for ep in safe_endpoints
                    if any(p in ep for p in ["search", "filter", "sort", "query", "report", "export", "aggregate"])
                ][:10],
                remediation=(
                    "Replace raw SQL with parameterized queries even for complex operations. "
                    "Most ORMs support raw SQL with parameter binding (e.g., Sequelize.query with replacements, "
                    "Django .raw() with params, SQLAlchemy text() with bindparams). "
                    "Never use string formatting/concatenation for SQL regardless of query complexity."
                ),
            )]

        return []

    def _detect_copy_paste_vulns(self, findings: List[Dict[str, Any]]) -> List[RootCause]:
        """
        Detect copy-pasted vulnerable code patterns.

        Evidence: Multiple endpoints have the same vuln type with similar
        URL patterns but DIFFERENT error signatures (suggesting separate
        but duplicated code rather than shared module).
        """
        causes = []

        # Group by vuln_type
        by_type: Dict[str, List[Dict]] = defaultdict(list)
        for f in findings:
            by_type[f.get("finding_type", "")].append(f)

        for vuln_type, group in by_type.items():
            if len(group) < 3:
                continue

            # Check for similar URL patterns with different error sigs
            error_sigs = set()
            for f in group:
                evidence = f.get("description_md", "") + f.get("evidence_summary", "")
                sig = self._extract_error_signature(evidence)
                error_sigs.add(sig)

            # Multiple different error sigs → likely copy-paste, not shared module
            if len(error_sigs) >= 2 and len(error_sigs) >= len(group) * 0.5:
                endpoints = [f.get("affected_target", "") for f in group]
                cause = RootCause(
                    cause_type="copy_paste_vuln",
                    description=(
                        f"{len(group)} instances of {vuln_type} across endpoints with different "
                        f"error patterns suggest the vulnerable code was copy-pasted across "
                        f"multiple handlers rather than shared through a common module."
                    ),
                    technical_detail=(
                        f"Distinct error signatures: {len(error_sigs)}\n"
                        f"Endpoints: {', '.join(endpoints[:5])}\n"
                        f"Each endpoint has slightly different vulnerability characteristics, "
                        f"indicating separate implementations of the same vulnerable pattern."
                    ),
                    affected_vuln_types=[vuln_type],
                    affected_endpoints=endpoints,
                    confidence=0.65,
                    propagation_likelihood=0.7,
                    remediation=(
                        f"Consolidate {vuln_type}-prone operations into a single secure utility function. "
                        f"Search the codebase for similar patterns (grep for the vulnerable construct) "
                        f"and replace all instances with the secure version."
                    ),
                )
                causes.append(cause)

        return causes

    def _detect_framework_misuse(self, findings: List[Dict[str, Any]]) -> List[RootCause]:
        """
        Detect when a framework's security features are misconfigured or unused.

        Evidence: Framework-specific error messages, missing security headers
        that the framework normally sets, etc.
        """
        causes = []

        # Analyze response headers for missing security features
        header_observations = [o for o in self._observations if o.response_headers]
        if not header_observations:
            return causes

        # Check for missing security headers
        security_headers = {
            "x-content-type-options": "Prevents MIME-type sniffing",
            "x-frame-options": "Prevents clickjacking",
            "x-xss-protection": "Browser XSS filter (legacy)",
            "strict-transport-security": "Forces HTTPS",
            "content-security-policy": "Prevents XSS via CSP",
            "referrer-policy": "Controls referrer leakage",
        }

        all_headers = set()
        for obs in header_observations:
            all_headers.update(k.lower() for k in obs.response_headers.keys())

        missing = {h: desc for h, desc in security_headers.items() if h not in all_headers}
        if len(missing) >= 3:
            causes.append(RootCause(
                cause_type="security_misconfiguration",
                description=(
                    f"{len(missing)} standard security headers are missing, suggesting "
                    f"the framework's security middleware is not configured."
                ),
                technical_detail=(
                    f"Missing headers:\n" +
                    "\n".join(f"  - {h}: {desc}" for h, desc in missing.items()) +
                    f"\n\nMost frameworks (Express with helmet, Django with SecurityMiddleware, "
                    f"Spring Security) set these automatically when properly configured."
                ),
                affected_vuln_types=["xss_reflected", "xss_stored", "information_disclosure"],
                confidence=0.75,
                propagation_likelihood=0.3,
                remediation=(
                    "Enable the framework's security middleware:\n"
                    "- Express: app.use(helmet())\n"
                    "- Django: Add SecurityMiddleware to MIDDLEWARE\n"
                    "- Spring: configure HttpSecurity headers\n"
                    "- FastAPI: add middleware for security headers"
                ),
            ))

        # Check for debug mode indicators
        for obs in self._observations:
            body = obs.response_body_preview.lower()
            if any(indicator in body for indicator in [
                "traceback", "stack trace", "debug =", "debug=true",
                "django debug", "flask debugger", "werkzeug", "laravel_session",
            ]):
                causes.append(RootCause(
                    cause_type="security_misconfiguration",
                    description="Application appears to be running in debug mode in production.",
                    technical_detail=(
                        f"Debug indicators found in responses from {obs.endpoint}. "
                        f"Stack traces and debug information leak internal paths, "
                        f"library versions, and query structures."
                    ),
                    affected_vuln_types=["information_disclosure"],
                    affected_endpoints=[obs.endpoint],
                    confidence=0.9,
                    propagation_likelihood=0.2,
                    remediation="Disable debug mode in production. Set DEBUG=False, NODE_ENV=production, etc.",
                ))
                break  # One is enough

        return causes

    def _detect_trust_boundary_violations(self, findings: List[Dict[str, Any]]) -> List[RootCause]:
        """
        Detect when internal services trust data from external-facing services.

        Evidence: SSRF that reaches internal APIs which process the request
        without validation, or internal API endpoints accessible without auth.
        """
        ssrf_findings = [f for f in findings if "ssrf" in f.get("finding_type", "").lower()]
        auth_findings = [f for f in findings if f.get("finding_type") in ("auth_bypass", "idor")]

        causes = []

        if ssrf_findings:
            internal_targets = [
                f for f in ssrf_findings
                if any(indicator in f.get("affected_target", "").lower()
                       for indicator in ["internal", "localhost", "127.0.0.1", "169.254", "10.", "172.16", "192.168"])
            ]
            if internal_targets:
                causes.append(RootCause(
                    cause_type="trust_boundary_violation",
                    description=(
                        f"SSRF vulnerability allows accessing {len(internal_targets)} internal services. "
                        f"Internal services appear to trust requests from the external-facing application "
                        f"without additional authentication or validation."
                    ),
                    technical_detail=(
                        f"The external application can make requests to internal services, and those "
                        f"services process the requests as if they're legitimate internal traffic. "
                        f"This violates the trust boundary — internal services should validate the "
                        f"source and content of requests regardless of network origin.\n"
                        f"Affected internal services: {[f.get('affected_target', '') for f in internal_targets[:5]]}"
                    ),
                    affected_vuln_types=["ssrf"],
                    affected_endpoints=[f.get("affected_target", "") for f in internal_targets],
                    confidence=0.85,
                    propagation_likelihood=0.7,
                    propagation_targets=["Check ALL internal services for authentication requirements"],
                    remediation=(
                        "1. Implement allowlist-based URL validation on the SSRF-vulnerable endpoint\n"
                        "2. Add authentication requirements on ALL internal service endpoints\n"
                        "3. Use network segmentation to restrict which services can communicate\n"
                        "4. Disable cloud metadata access from application containers (IMDSv2 + hop limit)"
                    ),
                ))

        return causes

    # -----------------------------------------------------------------------
    # Developer profiling
    # -----------------------------------------------------------------------

    def _build_developer_profile(self) -> DeveloperProfile:
        """
        Infer developer security awareness from behavior observations.

        This helps predict WHERE mistakes are likely — less experienced
        developers make predictable types of mistakes.
        """
        profile = DeveloperProfile()

        # Validation consistency: ratio of validated to unvalidated params
        total_params = len(self._observations)
        validated = sum(1 for o in self._observations if o.validates_type or o.validates_length)
        profile.validation_consistency = validated / max(total_params, 1)

        # Error handling quality
        raw_errors = sum(1 for o in self._observations if o.error_type in ("stack_trace", "sql_error"))
        custom_errors = sum(1 for o in self._observations if o.error_type == "custom_error")
        total_errors = raw_errors + custom_errors
        if total_errors > 0:
            profile.error_handling_quality = custom_errors / total_errors
        else:
            profile.error_handling_quality = 0.5  # Neutral if no errors observed

        # Security awareness from headers
        security_headers_present = 0
        total_security_headers = 6  # x-content-type-options, x-frame-options, csp, hsts, etc.
        header_obs = [o for o in self._observations if o.response_headers]
        if header_obs:
            all_headers = set()
            for obs in header_obs:
                all_headers.update(k.lower() for k in obs.response_headers.keys())
            for h in ["x-content-type-options", "x-frame-options", "strict-transport-security",
                       "content-security-policy", "x-xss-protection", "referrer-policy"]:
                if h in all_headers:
                    security_headers_present += 1
            profile.security_awareness = security_headers_present / total_security_headers

        # Infer patterns
        if profile.validation_consistency < 0.3:
            profile.inferred_patterns.append("Minimal input validation — likely no validation middleware")
        if profile.error_handling_quality < 0.3:
            profile.inferred_patterns.append("Raw error exposure — debug mode or missing error middleware")
        if profile.security_awareness < 0.3:
            profile.inferred_patterns.append("Low security header coverage — framework security features not configured")
        if profile.validation_consistency > 0.5 and any(o.validates_type and not o.validates_length for o in self._observations):
            profile.inferred_patterns.append("Type validation without length limits — partial security implementation")

        return profile

    # -----------------------------------------------------------------------
    # Propagation prediction
    # -----------------------------------------------------------------------

    def _predict_propagation(self) -> None:
        """
        For each root cause, predict where else the same issue might exist.

        Uses the causal model to suggest endpoints worth investigating.
        """
        all_endpoints = set(o.endpoint for o in self._observations)

        for cause in self._root_causes:
            if cause.propagation_targets:
                continue  # Already has targets

            affected = set(cause.affected_endpoints)
            candidates = all_endpoints - affected

            if cause.cause_type == "shared_vulnerable_module":
                # Look for endpoints with the same URL path prefix
                prefixes = set()
                for ep in affected:
                    parts = ep.split("/")
                    if len(parts) >= 3:
                        prefixes.add("/".join(parts[:3]))

                cause.propagation_targets = [
                    ep for ep in candidates
                    if any(ep.startswith(prefix) for prefix in prefixes)
                ][:10]

            elif cause.cause_type == "orm_bypass":
                # Look for endpoints that might use non-standard queries
                search_patterns = ["search", "filter", "sort", "query", "report", "export",
                                   "aggregate", "analytics", "dashboard", "stats"]
                cause.propagation_targets = [
                    ep for ep in candidates
                    if any(pat in ep.lower() for pat in search_patterns)
                ][:10]

            elif cause.cause_type == "copy_paste_vuln":
                # Look for structurally similar endpoints
                for ep in affected:
                    similar = self._find_structurally_similar(ep, candidates)
                    cause.propagation_targets.extend(similar)
                cause.propagation_targets = list(set(cause.propagation_targets))[:10]

            elif cause.cause_type == "inconsistent_encoding":
                # All endpoints that reflect input are candidates
                cause.propagation_targets = [
                    o.endpoint for o in self._observations
                    if o.reflects_input and o.endpoint not in affected
                ][:10]

    # -----------------------------------------------------------------------
    # Output formatting
    # -----------------------------------------------------------------------

    def format_for_prompt(self, max_chars: int = 3000) -> str:
        """Format causal analysis for injection into agent prompt."""
        if not self._root_causes:
            return ""

        lines = ["=== CAUSAL ANALYSIS (why these vulns exist) ==="]
        chars = len(lines[0])

        for cause in self._root_causes[:5]:
            header = f"\n## ROOT CAUSE: {cause.cause_type}"
            desc = f"  {cause.description}"
            if chars + len(header) + len(desc) > max_chars:
                break
            lines.append(header)
            lines.append(desc)
            chars += len(header) + len(desc)

            if cause.propagation_targets:
                targets = f"  CHECK THESE (same root cause likely): {', '.join(cause.propagation_targets[:3])}"
                lines.append(targets)
                chars += len(targets)

            if cause.remediation:
                fix = f"  FIX: {cause.remediation[:200]}"
                lines.append(fix)
                chars += len(fix)

        if self._developer_profile and self._developer_profile.inferred_patterns:
            dev_section = f"\n## DEVELOPER PROFILE"
            lines.append(dev_section)
            for pattern in self._developer_profile.inferred_patterns[:3]:
                lines.append(f"  - {pattern}")

        return "\n".join(lines)

    def get_full_analysis(self) -> Dict[str, Any]:
        """Get complete causal analysis for API/report consumption."""
        return {
            "root_causes": [
                {
                    "cause_id": c.cause_id,
                    "type": c.cause_type,
                    "description": c.description,
                    "technical_detail": c.technical_detail,
                    "affected_endpoints": c.affected_endpoints,
                    "propagation_targets": c.propagation_targets,
                    "propagation_likelihood": c.propagation_likelihood,
                    "confidence": c.confidence,
                    "remediation": c.remediation,
                }
                for c in self._root_causes
            ],
            "developer_profile": {
                "validation_consistency": self._developer_profile.validation_consistency if self._developer_profile else 0,
                "error_handling_quality": self._developer_profile.error_handling_quality if self._developer_profile else 0,
                "security_awareness": self._developer_profile.security_awareness if self._developer_profile else 0,
                "patterns": self._developer_profile.inferred_patterns if self._developer_profile else [],
            },
            "total_observations": len(self._observations),
            "unique_endpoints": len(self._endpoint_profiles),
        }

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _update_endpoint_profile(self, obs: BehaviorObservation) -> None:
        """Update the profile for an endpoint based on new observation."""
        key = obs.endpoint
        if key not in self._endpoint_profiles:
            self._endpoint_profiles[key] = {
                "observations": 0,
                "error_types": Counter(),
                "encodes_input": False,
                "validates": False,
                "reflects_input": False,
            }

        profile = self._endpoint_profiles[key]
        profile["observations"] += 1
        if obs.error_type:
            profile["error_types"][obs.error_type] += 1
        if obs.encodes_input:
            profile["encodes_input"] = True
        if obs.validates_type or obs.validates_length:
            profile["validates"] = True
        if obs.reflects_input:
            profile["reflects_input"] = True

    def _classify_error(self, evidence: str) -> str:
        """Classify error type from evidence text."""
        lower = evidence.lower()
        if any(pat in lower for pat in ["sql syntax", "mysql", "postgres", "ora-", "sqlite"]):
            return "sql_error"
        if any(pat in lower for pat in ["traceback", "stack trace", "at line", "exception in"]):
            return "stack_trace"
        if any(pat in lower for pat in ["not found", "404", "page not found"]):
            return "not_found"
        if any(pat in lower for pat in ["forbidden", "access denied", "unauthorized"]):
            return "auth_error"
        return "custom_error"

    def _extract_error_signature(self, evidence: str) -> str:
        """Extract a normalized error signature from evidence text."""
        if not evidence:
            return ""
        # Extract the first error-like line
        for line in evidence.split("\n"):
            line = line.strip()
            if any(keyword in line.lower() for keyword in [
                "error", "exception", "syntax", "warning", "traceback",
                "denied", "forbidden", "invalid",
            ]):
                # Normalize: remove specific values, keep structure
                normalized = re.sub(r'["\'].*?["\']', "'?'", line)
                normalized = re.sub(r'\d+', 'N', normalized)
                return hashlib.sha256(normalized.encode()).hexdigest()[:12]
        return ""

    def _extract_params(self, url: str) -> List[str]:
        """Extract parameter names from URL."""
        if "?" not in url:
            return []
        query = url.split("?", 1)[1]
        return [p.split("=")[0] for p in query.split("&") if "=" in p]

    def _normalize_path(self, endpoint: str) -> str:
        """Normalize URL path for grouping."""
        path = endpoint.split("://", 1)[-1]
        path = path.split("?")[0]
        # Replace numeric IDs with placeholder
        path = re.sub(r'/\d+', '/:id', path)
        # Replace UUIDs
        path = re.sub(r'/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}', '/:uuid', path)
        return path

    def _find_common_prefix(self, paths: List[str]) -> str:
        """Find common URL path prefix."""
        if not paths:
            return ""
        normalized = [p.split("://", 1)[-1].split("?")[0] for p in paths]
        parts_list = [p.split("/") for p in normalized]
        common = []
        for i in range(min(len(p) for p in parts_list)):
            values = set(p[i] for p in parts_list)
            if len(values) == 1:
                common.append(values.pop())
            else:
                break
        return "/".join(common) if common else ""

    def _find_structurally_similar(self, endpoint: str, candidates: Set[str]) -> List[str]:
        """Find structurally similar endpoints to a given one."""
        normalized = self._normalize_path(endpoint)
        similar = []
        for candidate in candidates:
            if self._normalize_path(candidate) == normalized:
                similar.append(candidate)
        return similar[:5]
