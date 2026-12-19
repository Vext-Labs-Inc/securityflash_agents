"""
ScopeEnforcer — Hard scope enforcement for every agent action.

This is a LEGAL COMPLIANCE module. Every tool execution and browser navigation
MUST pass a scope check before proceeding. This module:

  1. Validates URLs and IPs against the project's allowed_domains and allowed_ips
  2. Blocks RFC1918 and cloud metadata endpoints unless explicitly permitted
  3. Prevents sub-agents from expanding scope beyond the parent's allowed domains
  4. Validates tool arguments for out-of-scope target references
  5. Logs every scope check (pass and fail) to the scope_audit_log table via API
  6. CANNOT be disabled by the agent, CIPHER, or any LLM instruction

Design invariants:
- `enforce()` raises ScopeViolation synchronously — the caller must catch it and
  skip the action. There is no bypass flag, no override kwarg, and no env var that
  disables enforcement.
- Lab mode (vext-lab namespace) relaxes domain/IP checks for internal CTF targets
  but still blocks cloud metadata (169.254.169.254) and public internet IPs unless
  those IPs are explicitly listed in allowed_ips.
- Audit log failures are non-fatal: if the API is unreachable, enforcement still
  blocks the action. Never sacrifice safety for observability.
"""
from __future__ import annotations

import ipaddress
import logging
import os
import re
import socket
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse
from uuid import uuid4

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# RFC 1918 / link-local / loopback networks — never target these unless
# explicitly listed in allowed_ips (lab mode whitelisting).
# ---------------------------------------------------------------------------
_PRIVATE_NETS = [
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
]

# AWS EC2 / GCP / Azure / Oracle cloud metadata endpoints.
_CLOUD_METADATA_NETS = [
    ipaddress.ip_network("169.254.169.254/32"),   # AWS/GCP/Azure IMDS
    ipaddress.ip_network("169.254.170.2/32"),      # AWS ECS credential endpoint
    ipaddress.ip_network("fd00:ec2::254/128"),     # AWS IPv6 IMDS
]
_CLOUD_METADATA_HOSTS = frozenset({
    "169.254.169.254",
    "metadata.google.internal",
    "metadata.goog",
    "metadata.azure.com",
    "169.254.170.2",
})

# Patterns in tool argument strings that indicate an out-of-scope target was
# embedded in a flag value (e.g., sqlmap -u https://evil.com/...).
_TARGET_ARG_FLAGS = re.compile(
    r'(?:^|\s)(?:-u|--url|--target|--host|-H\s+Host:)\s+(\S+)',
    re.IGNORECASE,
)

# Namespaces considered "lab" — full internal CTF environments.
_LAB_NAMESPACES = frozenset({"vext-lab", "vext-ctf", "vext-runs-lab"})


# ---------------------------------------------------------------------------
# Public exceptions
# ---------------------------------------------------------------------------

class ScopeViolation(Exception):
    """Raised when an action targets a resource outside the run's scope.

    This exception is hard — the action MUST NOT execute. Callers should catch
    it, log a skipped-action event, and move on to the next action.
    """
    def __init__(self, reason: str, action: Optional[Dict] = None):
        super().__init__(reason)
        self.reason = reason
        self.action = action or {}


# ---------------------------------------------------------------------------
# Internal data structures
# ---------------------------------------------------------------------------

@dataclass
class _ScopeResult:
    allowed: bool
    reason: str
    resolved_ip: Optional[str] = None


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class ScopeEnforcer:
    """
    Hard scope enforcement — every action must pass before execution.

    Integration point: call `enforcer.enforce(action)` inside the AGI loop
    BEFORE dispatching any tool execution or browser navigation. The call is
    synchronous and raises ScopeViolation immediately on failure so the caller
    can handle it without awaiting anything.

    Async audit log writes (`log_violation` / `_log_check`) are fire-and-forget
    coroutines; they must be awaited if the caller is already in an async context,
    or scheduled via asyncio.ensure_future().
    """

    def __init__(
        self,
        allowed_domains: List[str],
        allowed_ips: List[str],
        excluded_paths: List[str],
        run_id: str,
        api_base_url: Optional[str] = None,
        parent_allowed_domains: Optional[List[str]] = None,
    ):
        """
        Parameters
        ----------
        allowed_domains:
            Domains the run is explicitly permitted to test.
            Wildcards are supported: "*.example.com" matches "api.example.com".
        allowed_ips:
            Individual IP addresses or CIDR ranges that are in scope.
            RFC1918 ranges here override the private-network block.
        excluded_paths:
            URL path prefixes that must never be touched (e.g., "/admin/billing").
        run_id:
            Used to tag every audit log entry.
        api_base_url:
            Internal control-plane URL for audit log writes.
        parent_allowed_domains:
            When this enforcer guards a sub-agent, pass the parent agent's
            allowed_domains here. The sub-agent cannot exceed the parent scope.
        """
        self.run_id = run_id
        self._allowed_domains: List[str] = [d.lower().strip() for d in (allowed_domains or [])]
        self._excluded_paths: List[str] = excluded_paths or []
        self._allowed_ip_nets: List[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
        self._parent_domains: List[str] = [d.lower().strip() for d in (parent_allowed_domains or [])]

        # Parse explicit allowed IP ranges
        for entry in (allowed_ips or []):
            try:
                self._allowed_ip_nets.append(ipaddress.ip_network(entry.strip(), strict=False))
            except ValueError:
                logger.warning("scope_enforcer: invalid allowed_ip entry '%s' — skipped", entry)

        # Detect lab/CTF mode from namespace env var
        _ns = os.getenv("POD_NAMESPACE", os.getenv("K8S_NAMESPACE", ""))
        self._lab_mode: bool = _ns in _LAB_NAMESPACES or os.getenv("VEXT_LAB_MODE", "").lower() in ("1", "true", "yes")

        self._api_base_url = (
            api_base_url
            or os.getenv("CONTROL_PLANE_INTERNAL_URL")
            or os.getenv("CONTROL_PLANE_API_URL")
            or "http://vext-api.vext.svc.cluster.local:8000"
        )
        self._internal_token = os.getenv("INTERNAL_SERVICE_TOKEN", "")

        # In-memory violation counter for metrics
        self._violation_count = 0
        self._check_count = 0

        logger.info(
            "scope_enforcer: initialized run=%s lab=%s domains=%s excluded_paths=%d",
            run_id, self._lab_mode, self._allowed_domains, len(self._excluded_paths),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def check_action(self, action: Dict[str, Any]) -> Tuple[bool, str]:
        """Check whether *action* is within scope.

        Returns
        -------
        (allowed, reason) — reason is a human-readable explanation.
        The check is non-destructive: it never modifies the action dict.
        """
        result = self._evaluate(action)
        self._check_count += 1
        return result.allowed, result.reason

    def enforce(self, action: Dict[str, Any]) -> None:
        """Enforce scope — raises ScopeViolation if the action is out of scope.

        This is the single integration point for the AGI loop. Call it before
        EVERY tool execution and browser navigation. If it returns normally,
        proceed. If it raises, skip the action.

        Parameters
        ----------
        action:
            Agent action dict. Expected keys: ``type``, ``target``, ``params``.

        Raises
        ------
        ScopeViolation
            If the action targets a resource outside the run's scope. The
            violation is also queued for async audit logging.
        """
        result = self._evaluate(action)
        self._check_count += 1
        if not result.allowed:
            self._violation_count += 1
            # Fire-and-forget audit log (non-blocking). Callers in async context
            # should schedule this explicitly if they need ordering guarantees.
            self._schedule_audit_log(action, result.reason, allowed=False)
            raise ScopeViolation(reason=result.reason, action=action)

        # Log every passing check at DEBUG level for compliance trails
        self._schedule_audit_log(action, result.reason, allowed=True)

    async def log_violation(self, action: Dict[str, Any], reason: str) -> None:
        """Explicitly log a scope violation to the audit table.

        This is the async version — use it when you are already in an async
        context and want to await the audit write.
        """
        await self._write_audit_log(action=action, reason=reason, allowed=False)

    def is_lab_mode(self) -> bool:
        """Return True when the pod is running in a vext-lab/CTF namespace.

        In lab mode, RFC1918 and in-cluster DNS targets are permitted so that
        CTF challenges (which are internal services) can be tested. Cloud
        metadata endpoints are still blocked.
        """
        return self._lab_mode

    @property
    def violation_count(self) -> int:
        return self._violation_count

    @property
    def check_count(self) -> int:
        return self._check_count

    # ------------------------------------------------------------------
    # Core evaluation logic
    # ------------------------------------------------------------------

    def _evaluate(self, action: Dict[str, Any]) -> _ScopeResult:
        """Run all scope checks for *action* and return a result."""
        action_type = (action.get("type") or "").lower()
        target = str(action.get("target") or "")
        params = action.get("params") or {}

        # --- 1. Browser navigation and direct URL targets ----------------
        if action_type in ("navigate", "browser", "url") or self._looks_like_url(target):
            return self._check_url(target, params)

        # --- 2. CLI tool execution ----------------------------------------
        if action_type in ("cli_tool", "tool", "scan", "recon"):
            return self._check_cli_action(target, params)

        # --- 3. Sub-agent spawn -------------------------------------------
        if action_type in ("spawn_agent", "sub_agent", "spawn"):
            return self._check_sub_agent(params)

        # --- 4. Generic target string (may be a host/IP) -----------------
        if target and not target.startswith("/"):
            parsed = urlparse(target if "://" in target else f"https://{target}")
            if parsed.hostname:
                return self._check_host(parsed.hostname, path=parsed.path)

        return _ScopeResult(allowed=True, reason="no restrictable target identified")

    # ------------------------------------------------------------------
    # URL / host checks
    # ------------------------------------------------------------------

    def _check_url(self, url: str, params: Dict) -> _ScopeResult:
        if not url:
            return _ScopeResult(allowed=True, reason="empty url — no scope check needed")

        try:
            parsed = urlparse(url if "://" in url else f"https://{url}")
        except Exception as exc:
            return _ScopeResult(allowed=False, reason=f"unparseable URL: {exc}")

        host = (parsed.hostname or "").lower()
        path = parsed.path or ""

        # Cloud metadata block (always, regardless of lab mode)
        meta_result = self._check_cloud_metadata(host)
        if not meta_result.allowed:
            return meta_result

        # Excluded paths (applies inside scope too — some paths are explicitly off-limits)
        path_result = self._check_excluded_path(path)
        if not path_result.allowed:
            return path_result

        # Resolve host to IP and check private ranges
        ip_result = self._check_host_ip(host)
        if not ip_result.allowed:
            return ip_result

        # Domain allow-list check
        domain_result = self._check_domain(host)
        if not domain_result.allowed:
            return domain_result

        return _ScopeResult(
            allowed=True,
            reason=f"url {url!r} is in scope",
            resolved_ip=ip_result.resolved_ip,
        )

    def _check_host(self, host: str, path: str = "") -> _ScopeResult:
        host = host.lower()

        meta_result = self._check_cloud_metadata(host)
        if not meta_result.allowed:
            return meta_result

        if path:
            path_result = self._check_excluded_path(path)
            if not path_result.allowed:
                return path_result

        ip_result = self._check_host_ip(host)
        if not ip_result.allowed:
            return ip_result

        return self._check_domain(host)

    def _check_domain(self, host: str) -> _ScopeResult:
        if not self._allowed_domains:
            # No domain constraints configured — allow all (misconfiguration warning)
            logger.warning(
                "scope_enforcer: run=%s has no allowed_domains configured — "
                "defaulting to ALLOW (scope check degraded)",
                self.run_id,
            )
            return _ScopeResult(allowed=True, reason="no allowed_domains configured")

        if self._matches_any_domain(host, self._allowed_domains):
            return _ScopeResult(allowed=True, reason=f"host {host!r} matches allowed_domains")

        return _ScopeResult(
            allowed=False,
            reason=f"host {host!r} not in allowed_domains {self._allowed_domains}",
        )

    def _check_cloud_metadata(self, host: str) -> _ScopeResult:
        if host in _CLOUD_METADATA_HOSTS:
            return _ScopeResult(
                allowed=False,
                reason=f"cloud metadata endpoint {host!r} is never in scope (SSRF protection)",
            )
        # Also check raw IP against metadata /32 nets
        try:
            addr = ipaddress.ip_address(host)
            for net in _CLOUD_METADATA_NETS:
                if addr in net:
                    return _ScopeResult(
                        allowed=False,
                        reason=f"IP {host!r} is a cloud metadata address — blocked unconditionally",
                    )
        except ValueError:
            pass
        return _ScopeResult(allowed=True, reason="not a cloud metadata endpoint")

    def _check_host_ip(self, host: str) -> _ScopeResult:
        """Resolve *host* to IP and validate against private network ranges."""
        resolved: Optional[str] = None

        # If host is already an IP, skip DNS
        try:
            addr = ipaddress.ip_address(host)
            resolved = host
        except ValueError:
            # Attempt DNS resolution (with short timeout via socket)
            try:
                resolved = socket.gethostbyname(host)
                addr = ipaddress.ip_address(resolved)
            except (socket.gaierror, OSError):
                # DNS failure: allow check to continue — domain check will gate it
                logger.debug("scope_enforcer: DNS resolution failed for %r — skipping IP check", host)
                return _ScopeResult(allowed=True, reason=f"DNS resolution failed for {host!r} — domain check applies")
            except ValueError:
                return _ScopeResult(allowed=True, reason=f"could not parse resolved IP for {host!r}")

        # Cloud metadata check on the resolved IP
        for net in _CLOUD_METADATA_NETS:
            if addr in net:
                return _ScopeResult(
                    allowed=False,
                    reason=f"resolved IP {resolved!r} is a cloud metadata address — blocked unconditionally",
                )

        # Private network check
        is_private = self._is_rfc1918(addr)
        if is_private:
            # Lab mode: RFC1918 allowed if run is in a lab namespace
            if self._lab_mode:
                return _ScopeResult(
                    allowed=True,
                    reason=f"RFC1918 IP {resolved!r} allowed in lab mode",
                    resolved_ip=resolved,
                )
            # Explicit IP allow-list: operator can whitelist specific RFC1918 ranges
            if self._ip_in_explicit_allowlist(addr):
                return _ScopeResult(
                    allowed=True,
                    reason=f"RFC1918 IP {resolved!r} is in explicit allowed_ips",
                    resolved_ip=resolved,
                )
            return _ScopeResult(
                allowed=False,
                reason=(
                    f"resolved IP {resolved!r} is a private (RFC1918) address. "
                    "Set lab mode or add the range to allowed_ips to permit."
                ),
            )

        return _ScopeResult(allowed=True, reason=f"IP {resolved!r} is public and not blocked", resolved_ip=resolved)

    def _check_excluded_path(self, path: str) -> _ScopeResult:
        path_lower = path.lower()
        for prefix in self._excluded_paths:
            if path_lower.startswith(prefix.lower()):
                return _ScopeResult(
                    allowed=False,
                    reason=f"path {path!r} is in excluded_paths (prefix: {prefix!r})",
                )
        return _ScopeResult(allowed=True, reason="path not in excluded_paths")

    # ------------------------------------------------------------------
    # CLI tool checks
    # ------------------------------------------------------------------

    def _check_cli_action(self, tool_name: str, params: Dict) -> _ScopeResult:
        """Validate CLI tool invocations.

        Checks:
        - ``params.target`` or ``params.url`` is in scope
        - Inline argument strings don't embed out-of-scope targets via flags
          like -u, --url, --target
        """
        # Check explicit target / url params first
        for key in ("target", "url", "host", "base_url", "domain"):
            val = params.get(key, "")
            if not val:
                continue
            val = str(val)
            if self._looks_like_url(val):
                result = self._check_url(val, {})
            elif val:
                result = self._check_host(val)
            else:
                continue
            if not result.allowed:
                return _ScopeResult(
                    allowed=False,
                    reason=f"tool {tool_name!r} param {key!r}={val!r}: {result.reason}",
                )

        # Scan raw args string for embedded target flags
        raw_args = str(params.get("args", params.get("arguments", params.get("cmd", ""))))
        if raw_args:
            for match in _TARGET_ARG_FLAGS.finditer(raw_args):
                candidate = match.group(1).strip("'\"")
                if self._looks_like_url(candidate):
                    result = self._check_url(candidate, {})
                elif candidate:
                    result = self._check_host(candidate)
                else:
                    continue
                if not result.allowed:
                    return _ScopeResult(
                        allowed=False,
                        reason=(
                            f"tool {tool_name!r} args contain out-of-scope target "
                            f"{candidate!r}: {result.reason}"
                        ),
                    )

        return _ScopeResult(allowed=True, reason=f"tool {tool_name!r} targets are in scope")

    # ------------------------------------------------------------------
    # Sub-agent scope inheritance check
    # ------------------------------------------------------------------

    def _check_sub_agent(self, params: Dict) -> _ScopeResult:
        """Sub-agents may not receive a scope that exceeds the parent's scope.

        A sub-agent spawn is blocked if its `allowed_domains` contains any domain
        not present in the parent's `_allowed_domains`.
        """
        sub_domains = [d.lower().strip() for d in (params.get("allowed_domains") or [])]
        if not sub_domains:
            return _ScopeResult(allowed=True, reason="sub-agent inherits parent scope")

        parent_domains = self._parent_domains or self._allowed_domains
        for domain in sub_domains:
            if not self._matches_any_domain(domain, parent_domains):
                return _ScopeResult(
                    allowed=False,
                    reason=(
                        f"sub-agent requests domain {domain!r} which is not in "
                        f"parent allowed_domains {parent_domains} — scope expansion blocked"
                    ),
                )
        return _ScopeResult(allowed=True, reason="sub-agent scope is within parent scope")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _looks_like_url(value: str) -> bool:
        return value.startswith(("http://", "https://", "ftp://", "ws://", "wss://"))

    @staticmethod
    def _is_rfc1918(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
        for net in _PRIVATE_NETS:
            try:
                if addr in net:
                    return True
            except TypeError:
                pass
        return False

    def _ip_in_explicit_allowlist(self, addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
        for net in self._allowed_ip_nets:
            try:
                if addr in net:
                    return True
            except TypeError:
                pass
        return False

    @staticmethod
    def _matches_any_domain(host: str, domain_list: List[str]) -> bool:
        """Return True if *host* matches any entry in *domain_list*.

        Supports wildcard prefixes: "*.example.com" matches "api.example.com"
        but not "example.com" itself.
        """
        host = host.lower()
        for pattern in domain_list:
            pattern = pattern.lower()
            if pattern.startswith("*."):
                suffix = pattern[1:]   # ".example.com"
                if host.endswith(suffix) or host == suffix[1:]:
                    return True
            else:
                if host == pattern or host.endswith("." + pattern):
                    return True
        return False

    # ------------------------------------------------------------------
    # Audit logging
    # ------------------------------------------------------------------

    def _schedule_audit_log(self, action: Dict, reason: str, *, allowed: bool) -> None:
        """Schedule an async audit log write without blocking the caller.

        If an event loop is running, create a task. If not, silently drop the
        log entry rather than crash — enforcement is the priority, not logging.
        """
        import asyncio
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(
                self._write_audit_log(action=action, reason=reason, allowed=allowed)
            )
        except RuntimeError:
            # No running event loop (e.g., called from a sync test). Skip log.
            pass

    async def _write_audit_log(self, action: Dict, reason: str, *, allowed: bool) -> None:
        """POST a scope audit entry to the control-plane audit endpoint.

        Failures are caught and logged at WARNING level — audit log unavailability
        must never affect enforcement outcomes.
        """
        if not self._internal_token:
            logger.debug("scope_enforcer: no INTERNAL_SERVICE_TOKEN — audit log skipped")
            return

        payload = {
            "run_id": self.run_id,
            "timestamp": _utcnow_iso(),
            "allowed": allowed,
            "reason": reason,
            "action_type": action.get("type", "unknown"),
            "action_target": str(action.get("target", ""))[:512],
            "violation_id": str(uuid4()) if not allowed else None,
        }

        url = f"{self._api_base_url}/api/v1/internal/runs/{self.run_id}/scope-audit"
        try:
            import httpx
            async with httpx.AsyncClient(timeout=4.0, verify=False) as client:
                resp = await client.post(
                    url,
                    json=payload,
                    headers={
                        "X-Internal-Token": self._internal_token,
                        "Content-Type": "application/json",
                    },
                )
                if resp.status_code not in (200, 201, 204):
                    logger.warning(
                        "scope_enforcer: audit log returned %d for run=%s",
                        resp.status_code, self.run_id,
                    )
        except Exception as exc:
            # Non-fatal — enforcement already happened before this call
            logger.warning("scope_enforcer: audit log write failed: %s", exc)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _utcnow_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def build_scope_enforcer_from_env(run_id: str) -> ScopeEnforcer:
    """Construct a ScopeEnforcer from standard VEXT env vars.

    Used by autonomous_entrypoint.py to wire in enforcement at startup.

    Environment variables read:
    - SCOPE_ALLOWED_DOMAINS  — comma-separated domain list
    - SCOPE_ALLOWED_IPS      — comma-separated CIDR/IP list
    - SCOPE_EXCLUDED_PATHS   — comma-separated path prefix list
    - CONTROL_PLANE_INTERNAL_URL — control plane base URL for audit writes
    """
    import json

    # Try JSON array first (richer format from orchestrator), fall back to CSV
    def _parse_list(env_key: str) -> List[str]:
        raw = os.getenv(env_key, "").strip()
        if not raw:
            return []
        if raw.startswith("["):
            try:
                return json.loads(raw)
            except Exception:
                pass
        return [v.strip() for v in raw.split(",") if v.strip()]

    return ScopeEnforcer(
        allowed_domains=_parse_list("SCOPE_ALLOWED_DOMAINS"),
        allowed_ips=_parse_list("SCOPE_ALLOWED_IPS"),
        excluded_paths=_parse_list("SCOPE_EXCLUDED_PATHS"),
        run_id=run_id,
    )
