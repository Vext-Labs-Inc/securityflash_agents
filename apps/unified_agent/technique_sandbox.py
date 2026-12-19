"""
Technique Sandbox — Pre-execution validation for adaptation proposals.

Validates that LLM-generated adapted techniques are:
1. Within authorized scope (target URL is allowed)
2. Syntactically valid (recognized action_type and command_id)
3. Safe (no destructive patterns)
4. Behaviorally appropriate (RECON agents can't adapt into attacks)

All checks are deterministic — no LLM calls. Sub-millisecond execution.
"""
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# Known valid command_ids (subset — full list lives in COMMAND_TO_RUNNER)
_KNOWN_COMMANDS = {
    "web.crawl", "web.dast_scan", "web.directory_brute", "web.js_endpoints",
    "web.param_discovery", "web.crlf_injection",
    "vuln.xss", "vuln.sqli", "vuln.cmdi", "vuln.crlf", "vuln.jwt",
    "dns.subdomain_enum", "dns.resolve",
    "network.port_scan", "network.service_probe",
    "api.endpoint_probe", "api.route_brute",
    "ssl.analyze", "ssl.test",
    "secret.trufflehog", "secret.js_secrets",
    "sast.semgrep", "supply_chain.trivy",
}

# Dangerous patterns that should never appear in adapted techniques
_DANGEROUS_PATTERNS = [
    re.compile(r"rm\s+-rf", re.I),
    re.compile(r"DROP\s+TABLE", re.I),
    re.compile(r"DELETE\s+FROM", re.I),
    re.compile(r"TRUNCATE\s+TABLE", re.I),
    re.compile(r"FORMAT\s+C:", re.I),
    re.compile(r"shutdown|poweroff|reboot", re.I),
    re.compile(r"dd\s+if=.*of=", re.I),
    re.compile(r"mkfs\.", re.I),
    re.compile(r":(){ :|:& };:", re.I),  # fork bomb
    re.compile(r"--no-check|--skip-verify|--insecure-skip", re.I),
]

# Tools that are attack-only (RECON agents shouldn't use these)
_ATTACK_ONLY_TOOLS = {
    "web.dast_scan", "vuln.xss", "vuln.sqli", "vuln.cmdi",
    "vuln.crlf", "vuln.jwt", "web.crlf_injection",
}


class TechniqueSandbox:
    """Validates adaptation proposals before execution.

    Pipeline: scope_compliance → syntax → safety → behavioral

    Returns (is_valid, rejection_reason) for each check.
    """

    def __init__(self, scope: Dict[str, Any] = None, agent_specialty: str = ""):
        self._scope = scope or {}
        self._specialty = agent_specialty
        self._allowlist = self._extract_allowlist()

    def validate(self, proposal) -> Tuple[bool, str]:
        """Run all validation checks on a proposal.

        Args:
            proposal: AdaptationProposal with .alternative_action dict

        Returns:
            Tuple of (is_valid, rejection_reason). Empty string if valid.
        """
        action = getattr(proposal, "alternative_action", {})
        if not isinstance(action, dict):
            return False, "alternative_action is not a dict"

        checks = [
            self._check_scope_compliance,
            self._check_syntax,
            self._check_safety,
            self._check_behavioral,
        ]

        for check in checks:
            is_valid, reason = check(action)
            if not is_valid:
                return False, reason

        return True, ""

    def _check_scope_compliance(self, action: Dict[str, Any]) -> Tuple[bool, str]:
        """Verify target URL is within authorized scope."""
        if not self._allowlist:
            return True, ""  # No scope = allow all

        target = action.get("target", "")
        if not target:
            return True, ""  # No target to validate

        # Only validate URLs (not command_ids)
        if not target.startswith("http"):
            return True, ""

        try:
            host = urlparse(target).hostname
        except Exception:
            return False, f"Invalid URL: {target[:60]}"

        if not host:
            return True, ""

        # Check if host is in allowlist
        for allowed in self._allowlist:
            if host == allowed or host.endswith(f".{allowed}"):
                return True, ""

        return False, f"Target host '{host}' is out of scope (allowed: {', '.join(self._allowlist[:5])})"

    def _check_syntax(self, action: Dict[str, Any]) -> Tuple[bool, str]:
        """Verify the proposed action is structurally valid."""
        action_type = action.get("action_type", "")

        valid_types = {"browser", "cli_tool", "analyze", "research", "desktop"}
        if action_type not in valid_types:
            return False, f"Invalid action_type: '{action_type}' (valid: {', '.join(valid_types)})"

        if action_type == "cli_tool":
            target = action.get("target", "")
            # Must be a known command_id or a URL
            if target and not target.startswith("http") and target not in _KNOWN_COMMANDS:
                # Try to load full command map
                try:
                    from apps.unified_agent.autonomous_agent import COMMAND_TO_RUNNER
                    if target not in COMMAND_TO_RUNNER:
                        return False, f"Unknown command_id: '{target}'"
                except ImportError:
                    if target not in _KNOWN_COMMANDS:
                        return False, f"Unknown command_id: '{target}'"

        params = action.get("params", {})
        if params and not isinstance(params, dict):
            return False, f"params must be a dict, got {type(params).__name__}"

        return True, ""

    def _check_safety(self, action: Dict[str, Any]) -> Tuple[bool, str]:
        """Block dangerous patterns in adapted techniques."""
        # Serialize action for pattern matching
        action_str = str(action).lower()

        for pattern in _DANGEROUS_PATTERNS:
            if pattern.search(action_str):
                return False, f"Safety violation: contains dangerous pattern '{pattern.pattern}'"

        return True, ""

    def _check_behavioral(self, action: Dict[str, Any]) -> Tuple[bool, str]:
        """Ensure adaptation is appropriate for the agent's specialty.

        RECON agents shouldn't adapt into attack actions.
        Attack agents shouldn't adapt into recon-only actions (waste of time).
        """
        pipeline_stage = os.getenv("AGENT_PIPELINE_STAGE", "")

        if pipeline_stage == "RECON":
            target = action.get("target", "")
            if target in _ATTACK_ONLY_TOOLS:
                return False, f"RECON agent cannot use attack tool '{target}'"

        return True, ""

    def _extract_allowlist(self) -> List[str]:
        """Extract allowed domains from scope."""
        domains = []
        for key in ("allowed_domains", "domains"):
            val = self._scope.get(key)
            if isinstance(val, list):
                domains.extend(val)

        # Extract from start_url
        for key in ("start_url", "target_url", "base_url"):
            url = self._scope.get(key, "")
            if url:
                try:
                    host = urlparse(url).hostname
                    if host and host not in domains:
                        domains.append(host)
                except Exception:
                    pass

        return domains
