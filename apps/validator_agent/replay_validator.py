"""
Replay Validator — Independent reproduction of findings.

Validators get ONLY {vuln_type, target_url, payload, affected_param} — NOT the
agent's evidence text, description, or assessment. They must independently
attempt reproduction.

Key principle (from Codex report):
  "Does this evidence demonstrate attacker-controlled OUTCOME,
   not just attacker-controlled INPUT?"
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode, urljoin, urlparse, parse_qs, urlunparse

logger = logging.getLogger(__name__)

REPLAY_VALIDATOR_ENABLED = os.getenv("REPLAY_VALIDATOR_ENABLED", "true").lower() in ("true", "1", "yes")


@dataclass
class FindingStub:
    """Stripped finding data for independent validation — NO agent narrative."""
    vuln_type: str
    target_url: str
    payload: str
    affected_param: Optional[str] = None
    method: str = "GET"
    chain_group: str = ""
    chain_steps: List[Dict] = field(default_factory=list)
    headers: Dict[str, str] = field(default_factory=dict)
    body_params: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_finding(cls, finding: Dict) -> FindingStub:
        """Extract stub from a finding — strips all agent narrative."""
        from apps.unified_agent.exploit_chain import resolve_chain_group

        vuln_type = (finding.get("finding_type") or finding.get("type") or "unknown").lower()
        target_url = finding.get("affected_target") or finding.get("url") or finding.get("location") or ""

        # Extract payload from various fields
        payload = (
            finding.get("payload_used")
            or finding.get("payload")
            or finding.get("exploit_payload")
            or ""
        )

        affected_param = (
            finding.get("affected_parameter")
            or finding.get("parameter")
            or finding.get("param")
            or None
        )

        return cls(
            vuln_type=vuln_type,
            target_url=target_url,
            payload=payload,
            affected_param=affected_param,
            method=finding.get("method", "GET").upper(),
            chain_group=resolve_chain_group(vuln_type),
            chain_steps=finding.get("exploit_chain", []),
        )


@dataclass
class ReplayResult:
    """Result of an independent reproduction attempt."""
    confirmed: bool = False
    inconclusive: bool = False
    confidence: float = 0.0
    evidence: Dict[str, Any] = field(default_factory=dict)
    steps: List[str] = field(default_factory=list)
    reproduction_method: str = ""
    reason: str = ""


class ReplayValidator:
    """
    Validates findings by independent reproduction, not text assessment.
    Each vuln class has a specific replay handler.
    """

    def __init__(self, http_client=None, browser_factory=None, oob_manager=None):
        self._http = http_client
        self._browser_factory = browser_factory
        self._oob = oob_manager

    async def validate(self, finding_stub: FindingStub) -> ReplayResult:
        """
        Attempt independent reproduction of the finding.
        Returns ReplayResult with confirmed/inconclusive/false_positive.
        """
        if not REPLAY_VALIDATOR_ENABLED:
            return ReplayResult(inconclusive=True, reason="Replay validation disabled")

        # Dispatch to group-specific replay handler
        handler = REPLAY_HANDLERS.get(finding_stub.chain_group)
        if handler:
            try:
                return await handler(self, finding_stub)
            except Exception as e:
                logger.warning("Replay handler error for %s: %s", finding_stub.chain_group, e)
                return ReplayResult(inconclusive=True, reason=f"Replay error: {e}")
        else:
            return ReplayResult(
                inconclusive=True,
                reason=f"No replay handler for group: {finding_stub.chain_group}",
            )

    async def _get_http_client(self):
        """Lazy-load HTTP client."""
        if not self._http:
            try:
                import httpx
                self._http = httpx.AsyncClient(timeout=15.0, follow_redirects=False, verify=False)
            except ImportError:
                raise RuntimeError("httpx required for replay validation")
        return self._http

    def _inject_param(self, url: str, param: str, value: str) -> str:
        """Inject payload into URL parameter."""
        parsed = urlparse(url)
        params = parse_qs(parsed.query, keep_blank_values=True)
        params[param] = [value]
        new_query = urlencode(params, doseq=True)
        return urlunparse(parsed._replace(query=new_query))

    async def _replay_injection(self, stub: FindingStub) -> ReplayResult:
        """Replay SQL/command injection — send payload, check for data extraction or timing."""
        client = await self._get_http_client()
        steps = []

        try:
            # 1. Baseline request
            if stub.affected_param and stub.method == "GET":
                baseline_url = self._inject_param(stub.target_url, stub.affected_param, "normalvalue123")
                baseline = await client.get(baseline_url)
            else:
                baseline = await client.request(stub.method, stub.target_url)
            steps.append(f"Baseline: {baseline.status_code} ({len(baseline.content)} bytes)")

            # 2. Exploit request with timing
            t0 = time.monotonic()
            if stub.affected_param and stub.method == "GET":
                exploit_url = self._inject_param(stub.target_url, stub.affected_param, stub.payload)
                exploit = await client.get(exploit_url)
            elif stub.affected_param and stub.method == "POST":
                exploit = await client.post(stub.target_url, data={stub.affected_param: stub.payload})
            else:
                exploit = await client.request(stub.method, stub.target_url)
            timing = time.monotonic() - t0
            steps.append(f"Exploit: {exploit.status_code} ({len(exploit.content)} bytes, {timing:.2f}s)")

            # 3. Analyze differences
            status_diff = baseline.status_code != exploit.status_code
            size_diff = abs(len(baseline.content) - len(exploit.content))
            timing_suspicious = timing > 2.0  # Possible time-based injection
            body_diff = baseline.content != exploit.content

            # Check for SQL error signatures in exploit response
            exploit_text = exploit.text.lower()
            sql_errors = any(sig in exploit_text for sig in (
                "sql syntax", "you have an error in your sql", "sqlstate",
                "unclosed quotation", "unterminated", "ora-", "pg_query",
                "sqlite3", "mysql", "postgresql", "mssql",
            ))

            confirmed = False
            evidence = {
                "baseline_status": baseline.status_code,
                "exploit_status": exploit.status_code,
                "baseline_size": len(baseline.content),
                "exploit_size": len(exploit.content),
                "timing_sec": round(timing, 3),
                "status_diff": status_diff,
                "size_diff": size_diff,
                "sql_errors": sql_errors,
            }

            if sql_errors:
                confirmed = True
                steps.append("SQL error signature detected in response")
            elif timing_suspicious:
                # Do 2 more timing tests for consistency
                times = [timing]
                for _ in range(2):
                    t0 = time.monotonic()
                    if stub.affected_param and stub.method == "GET":
                        await client.get(exploit_url)
                    else:
                        await client.request(stub.method, stub.target_url)
                    times.append(time.monotonic() - t0)
                avg = sum(times) / len(times)
                if avg > 2.0 and all(t > 1.5 for t in times):
                    confirmed = True
                    evidence["timing_measurements"] = [round(t, 3) for t in times]
                    steps.append(f"Timing confirmed: {[round(t, 2) for t in times]}s (avg {avg:.2f}s)")
            elif status_diff and exploit.status_code == 500:
                confirmed = True
                steps.append(f"Status diff: {baseline.status_code} → {exploit.status_code}")
            elif size_diff > 100 and body_diff:
                steps.append(f"Body diff: {size_diff} bytes difference")
                # Could be injection output — partial confirmation
                evidence["body_diff_excerpt"] = exploit.text[:500]

            return ReplayResult(
                confirmed=confirmed,
                inconclusive=not confirmed and (size_diff > 50 or body_diff),
                confidence=0.9 if confirmed else 0.3,
                evidence=evidence,
                steps=steps,
                reproduction_method="http_replay",
            )

        except Exception as e:
            return ReplayResult(inconclusive=True, reason=f"HTTP replay error: {e}")

    async def _replay_xss(self, stub: FindingStub) -> ReplayResult:
        """Replay XSS — check if payload appears in response body in executable context."""
        client = await self._get_http_client()
        steps = []

        try:
            # Inject payload
            if stub.affected_param and stub.method == "GET":
                exploit_url = self._inject_param(stub.target_url, stub.affected_param, stub.payload)
                resp = await client.get(exploit_url)
            elif stub.affected_param:
                resp = await client.post(stub.target_url, data={stub.affected_param: stub.payload})
            else:
                resp = await client.get(stub.target_url)

            steps.append(f"Response: {resp.status_code} ({len(resp.content)} bytes)")

            body = resp.text
            payload = stub.payload

            # Check if payload is reflected in response
            reflected = payload in body
            if not reflected and payload:
                # Try URL-decoded version
                from urllib.parse import unquote
                reflected = unquote(payload) in body

            if not reflected:
                return ReplayResult(
                    confirmed=False,
                    confidence=0.1,
                    evidence={"reflected": False},
                    steps=steps + ["Payload NOT reflected in response"],
                    reproduction_method="http_replay",
                )

            # Check context — is it in an executable position?
            # Look for the payload in script/event handler/unquoted attribute context
            body_lower = body.lower()
            in_script = f"<script" in body_lower and payload.lower() in body_lower
            in_event = any(f'on{evt}=' in body_lower for evt in (
                "click", "load", "error", "mouseover", "focus", "submit",
            )) and payload.lower() in body_lower

            # Check CSP header
            csp = resp.headers.get("content-security-policy", "")
            csp_blocks = "script-src" in csp and "'unsafe-inline'" not in csp

            confirmed = reflected and (in_script or in_event) and not csp_blocks
            evidence = {
                "reflected": reflected,
                "in_script_context": in_script,
                "in_event_handler": in_event,
                "csp_present": bool(csp),
                "csp_blocks_inline": csp_blocks,
            }

            if reflected and csp_blocks:
                steps.append("Payload reflected but CSP blocks inline scripts")
                return ReplayResult(
                    confirmed=False,
                    inconclusive=True,
                    confidence=0.4,
                    evidence=evidence,
                    steps=steps,
                    reproduction_method="http_replay",
                    reason="CSP blocks inline script execution",
                )

            return ReplayResult(
                confirmed=confirmed,
                inconclusive=reflected and not confirmed,
                confidence=0.85 if confirmed else 0.5 if reflected else 0.1,
                evidence=evidence,
                steps=steps,
                reproduction_method="http_replay",
            )

        except Exception as e:
            return ReplayResult(inconclusive=True, reason=f"XSS replay error: {e}")

    async def _replay_redirect(self, stub: FindingStub) -> ReplayResult:
        """Replay open redirect — follow redirect chain, check final destination."""
        client = await self._get_http_client()
        steps = []

        try:
            if stub.affected_param:
                exploit_url = self._inject_param(stub.target_url, stub.affected_param, stub.payload)
            else:
                exploit_url = stub.target_url

            resp = await client.get(exploit_url)
            steps.append(f"Response: {resp.status_code}")

            # Check for 3xx + Location header
            if 300 <= resp.status_code < 400 and "location" in resp.headers:
                location = resp.headers["location"]
                steps.append(f"Location: {location}")

                # Check if redirect goes to external domain
                target_domain = urlparse(stub.target_url).hostname or ""
                redirect_domain = urlparse(location).hostname or ""
                is_external = redirect_domain and redirect_domain != target_domain

                evidence = {
                    "status_code": resp.status_code,
                    "location_header": location,
                    "target_domain": target_domain,
                    "redirect_domain": redirect_domain,
                    "is_external": is_external,
                }

                return ReplayResult(
                    confirmed=is_external,
                    confidence=0.9 if is_external else 0.3,
                    evidence=evidence,
                    steps=steps,
                    reproduction_method="http_replay",
                )

            # Check for meta refresh or JS redirect in body
            body_lower = resp.text.lower()
            has_meta_redirect = "http-equiv=\"refresh\"" in body_lower or "http-equiv='refresh'" in body_lower
            has_js_redirect = ("window.location" in body_lower or "document.location" in body_lower)

            return ReplayResult(
                confirmed=False,
                inconclusive=has_meta_redirect or has_js_redirect,
                confidence=0.4 if (has_meta_redirect or has_js_redirect) else 0.1,
                evidence={
                    "status_code": resp.status_code,
                    "meta_redirect": has_meta_redirect,
                    "js_redirect": has_js_redirect,
                },
                steps=steps,
                reproduction_method="http_replay",
                reason="No server-side redirect (3xx+Location)" if not (has_meta_redirect or has_js_redirect) else "Client-side redirect detected",
            )

        except Exception as e:
            return ReplayResult(inconclusive=True, reason=f"Redirect replay error: {e}")

    async def _replay_ssrf(self, stub: FindingStub) -> ReplayResult:
        """Replay SSRF — inject OOB callback URL, check for interaction."""
        if not self._oob:
            return ReplayResult(inconclusive=True, reason="No OOB manager available for SSRF replay")

        client = await self._get_http_client()
        steps = []

        try:
            # Generate unique callback URL
            callback_id = f"replay-{int(time.time())}"
            callback_url = self._oob.generate_url(callback_id)
            steps.append(f"OOB callback URL: {callback_url}")

            # Send request with callback URL as payload
            if stub.affected_param and stub.method == "GET":
                exploit_url = self._inject_param(stub.target_url, stub.affected_param, callback_url)
                resp = await client.get(exploit_url)
            elif stub.affected_param:
                resp = await client.post(stub.target_url, data={stub.affected_param: callback_url})
            else:
                resp = await client.get(stub.target_url)

            steps.append(f"Response: {resp.status_code}")

            # Wait for OOB callback
            received = await self._oob.wait_for_interaction(callback_id, timeout=10)

            return ReplayResult(
                confirmed=received,
                inconclusive=not received,
                confidence=0.95 if received else 0.2,
                evidence={
                    "callback_received": received,
                    "callback_url": callback_url,
                    "response_status": resp.status_code,
                },
                steps=steps,
                reproduction_method="oob_callback",
            )

        except Exception as e:
            return ReplayResult(inconclusive=True, reason=f"SSRF replay error: {e}")

    async def _replay_secrets(self, stub: FindingStub) -> ReplayResult:
        """Replay secret/credential exposure — check if credential is in response."""
        client = await self._get_http_client()
        steps = []

        try:
            resp = await client.get(stub.target_url)
            steps.append(f"Response: {resp.status_code} ({len(resp.content)} bytes)")

            body = resp.text
            # Check if the reported credential/payload is still present
            if stub.payload and stub.payload in body:
                steps.append("Credential/secret found in response body")

                # Check if it looks like a real credential (not a placeholder)
                is_placeholder = any(p in stub.payload.lower() for p in (
                    "example", "placeholder", "test", "demo", "sample",
                    "changeme", "password123", "admin123",
                ))

                return ReplayResult(
                    confirmed=not is_placeholder,
                    inconclusive=is_placeholder,
                    confidence=0.8 if not is_placeholder else 0.3,
                    evidence={
                        "credential_found": True,
                        "is_placeholder": is_placeholder,
                        "response_status": resp.status_code,
                    },
                    steps=steps,
                    reproduction_method="http_replay",
                    reason="Credential appears to be a placeholder" if is_placeholder else "",
                )

            return ReplayResult(
                confirmed=False,
                confidence=0.1,
                evidence={"credential_found": False},
                steps=steps + ["Credential NOT found in response"],
                reproduction_method="http_replay",
            )

        except Exception as e:
            return ReplayResult(inconclusive=True, reason=f"Secrets replay error: {e}")


# Dispatch table: chain_group → replay handler
REPLAY_HANDLERS = {
    "injection_exec": ReplayValidator._replay_injection,
    "xss": ReplayValidator._replay_xss,
    "auth_access": None,  # Requires multi-user context — inconclusive by default
    "ssrf": ReplayValidator._replay_ssrf,
    "file_ops": ReplayValidator._replay_injection,  # Similar: inject path, check response
    "business_logic": None,  # Requires stateful workflow — inconclusive
    "client_side": ReplayValidator._replay_redirect,
    "deserial_crypto": None,  # Complex gadget chains — inconclusive
    "infra_config": ReplayValidator._replay_injection,  # CORS/headers: inject origin, check
    "supply_chain": None,  # Requires dep analysis — inconclusive
    "secrets": ReplayValidator._replay_secrets,
    "cache_http": None,  # Requires multi-request timing — complex
    "cloud": ReplayValidator._replay_ssrf,  # Similar OOB pattern
    "subdomain_dns": None,  # Requires DNS verification
    "api_security": ReplayValidator._replay_injection,  # Similar HTTP pattern
    "cms": ReplayValidator._replay_injection,  # CVE exploit replay
    "websocket": None,  # Requires WebSocket client
    "waf_bypass": ReplayValidator._replay_injection,  # Payload delivery test
    "zero_day": ReplayValidator._replay_injection,  # Generic differential
    "rce_chain": ReplayValidator._replay_injection,  # Command injection pattern
    "tls_ssl": None,  # Requires TLS handshake tools
}
