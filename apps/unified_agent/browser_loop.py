"""
Autonomous browser agent loop.

Launches Chromium via Playwright, navigates to a target URL, and uses Claude
to reason about what actions to take on the page (click, type, extract, etc.).

Uses multi-turn conversation history so the agent remembers previous actions,
can chain reasoning across iterations, and avoids repeating itself.

Reports findings and screenshots back to the control plane.
"""
import asyncio
from asyncio import TimeoutError as AsyncTimeoutError
import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from apps.unified_agent.browser_prompts import (
    BROWSER_AGENT_SYSTEM_PROMPT,
    BROWSER_ACTION_SCHEMA,
    BROWSER_RECON_SYSTEM_PROMPT,
    BROWSER_RECON_SCHEMA,
    BROWSER_OBSERVE_TEMPLATE,
    ATTACK_PLAYBOOKS,
    ATTACK_METHODOLOGIES,
    META_METHODOLOGY,
    METHODOLOGY_TAGS,
    METHODOLOGY_INJECTION_TEMPLATE,
    PLAYBOOK_INJECTION_TEMPLATE,
    FINDINGS_CONTEXT_TEMPLATE,
    TARGET_CLASSIFICATION_TEMPLATE,
    CTF_OBSERVATION_ADDENDUM,
    PAGE_INTELLIGENCE_TEMPLATE,
)
from apps.unified_agent.response_sanitizer import (
    ResponseSanitizer,
    check_canary_leak,
    make_canary,
    spotlighting_system_addendum,
)
from apps.unified_agent.security_context import enrich_finding
from apps.unified_agent.specialized_prompts import ROLE_EXPERTISE, AgentRoleType
from apps.unified_agent.browser_stealth import apply_stealth, get_stealth_context_options, human_delay
from apps.unified_agent.browser_factory import create_browser, BrowserSession, MITMPROXY_PROXY_URL
from apps.unified_agent.behavioral_simulation import BehavioralSimulator
from apps.agentic_orchestrator.tool_registry import extract_allowlist, is_target_allowed
from apps.schemas.tool_request import ToolRequest

try:
    from apps.unified_agent.cdp_snapshot import snapshot_for_llm
    _CDP_SNAPSHOT_AVAILABLE = True
except Exception:
    _CDP_SNAPSHOT_AVAILABLE = False
# Default ON — set VEXT_CDP_SNAPSHOT_ENABLED=0 to opt out for A/B against
# the legacy DOM-walk path. Flipped to default-on per agent SOTA audit
# (the new CDP snapshot is ~3000x faster on large DOMs).
_CDP_SNAPSHOT_ENABLED = os.getenv("VEXT_CDP_SNAPSHOT_ENABLED", "1") != "0"

logger = logging.getLogger(__name__)


def _init_training_client():
    """Create TrainingDataClient from env vars (best-effort, returns None on failure)."""
    base_url = os.getenv("CONTROL_PLANE_INTERNAL_URL", "")
    token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
    if not base_url or not token:
        return None
    try:
        from apps.agentic_orchestrator.training_capture import TrainingDataClient
        return TrainingDataClient(base_url=base_url, internal_token=token)
    except Exception as exc:
        logger.debug("Training capture not available: %s", exc)
        return None

_MAX_HTML_CHARS = 8000  # 128K context budget — see more attack surface per page
_MAX_ITERATIONS = 50  # Deep vulns need 40+ iterations
_COMPACT_THRESHOLD = 20  # 128K context — keep 10 full iterations before compacting

# Configurable browser timeouts (milliseconds) - higher defaults for external targets
BROWSER_NAV_TIMEOUT_MS = int(os.getenv("BROWSER_NAV_TIMEOUT_MS", "60000"))  # 60s default (was 30s)
BROWSER_SECONDARY_NAV_TIMEOUT_MS = int(os.getenv("BROWSER_SECONDARY_NAV_TIMEOUT_MS", "45000"))  # 45s (was 15s)
BROWSER_ACTION_TIMEOUT_MS = int(os.getenv("BROWSER_ACTION_TIMEOUT_MS", "10000"))  # 10s (was 5s)
# Shorter timeout for proxy attempts (fallback will use full timeout for direct connection)
BROWSER_PROXY_TIMEOUT_MS = int(os.getenv("BROWSER_PROXY_TIMEOUT_MS", "30000"))  # 30s for proxy

# Proxy configuration for external targets (format: http://user:pass@host:port or http://host:port)
BROWSER_PROXY_URL = os.getenv("BROWSER_PROXY_URL")


class NetworkCapture:
    """Captures HTTP request/response pairs from Playwright page events.

    Attaches to a Playwright page via page.on("request")/page.on("response")
    and records structured entries for later attachment to findings as evidence.
    """

    def __init__(self, max_entries: int = 200):
        self._entries: List[Dict[str, Any]] = []
        self._max_entries = max_entries
        self._pending_requests: Dict[str, Dict[str, Any]] = {}  # url -> request entry

    def attach(self, page) -> None:
        """Hook into Playwright request/response events."""
        page.on("request", self._on_request)
        page.on("response", self._on_response)

    def _on_request(self, request) -> None:
        try:
            entry = {
                "timestamp": time.time(),
                "method": request.method,
                "url": request.url,
                "headers": dict(request.headers) if request.headers else {},
                "post_data": (request.post_data or "")[:2000],
                "resource_type": request.resource_type,
                "response": None,
            }
            self._pending_requests[request.url] = entry
        except Exception:
            pass

    def _on_response(self, response) -> None:
        try:
            url = response.url
            entry = self._pending_requests.pop(url, None)
            if entry is None:
                # Response without matching request — create minimal entry
                entry = {
                    "timestamp": time.time(),
                    "method": "?",
                    "url": url,
                    "headers": {},
                    "post_data": "",
                    "resource_type": "unknown",
                }

            entry["response"] = {
                "status": response.status,
                "status_text": response.status_text,
                "headers": dict(response.headers) if response.headers else {},
            }

            # Only keep document/XHR/fetch requests (skip images, CSS, fonts)
            if entry.get("resource_type") in ("document", "xhr", "fetch", "unknown", "script"):
                # Capture response body for evidence (async — fire and forget)
                try:
                    import asyncio
                    loop = asyncio.get_event_loop()
                    async def _capture_body():
                        try:
                            body = await response.text()
                            entry["response"]["body_excerpt"] = body[:4000]
                        except Exception:
                            pass
                    loop.create_task(_capture_body())
                except Exception:
                    pass

                self._entries.append(entry)
                # Evict oldest entries if over limit
                if len(self._entries) > self._max_entries:
                    self._entries = self._entries[-self._max_entries:]
        except Exception:
            pass

    def get_entries_for_url(self, url_pattern: str) -> List[Dict[str, Any]]:
        """Get network entries matching a URL substring."""
        return [e for e in self._entries if url_pattern in e.get("url", "")]

    def get_entries_since(self, timestamp: float) -> List[Dict[str, Any]]:
        """Get entries captured after a given timestamp."""
        return [e for e in self._entries if e.get("timestamp", 0) >= timestamp]

    def get_last_document_entry(self) -> Optional[Dict[str, Any]]:
        """Get the most recent document-type request/response pair."""
        for entry in reversed(self._entries):
            if entry.get("resource_type") == "document" and entry.get("response"):
                return entry
        return None

    def build_exploit_evidence(self, finding_url: str, page_html: str = "") -> Dict[str, Any]:
        """Build an exploit_evidence dict from captured network data for a finding URL.

        Finds the best matching network entry and constructs structured evidence.
        """
        evidence: Dict[str, Any] = {
            "tool_used": "browser",
            "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

        # Find matching entries for the finding URL
        matching = self.get_entries_for_url(finding_url)
        if not matching:
            # Fallback: use the last document request
            last_doc = self.get_last_document_entry()
            if last_doc:
                matching = [last_doc]

        if matching:
            best = matching[-1]  # Most recent match
            evidence["http_request"] = {
                "method": best.get("method", "GET"),
                "url": best.get("url", finding_url),
                "headers": best.get("headers", {}),
            }
            if best.get("post_data"):
                evidence["http_request"]["body"] = best["post_data"]

            resp = best.get("response")
            if resp:
                evidence["http_response"] = {
                    "status_code": resp.get("status"),
                    "status_text": resp.get("status_text", ""),
                    "headers": resp.get("headers", {}),
                }
                # Include captured response body as proof of exploitation
                if resp.get("body_excerpt"):
                    evidence["http_response"]["body_excerpt"] = resp["body_excerpt"][:4000]

        # Attach page HTML excerpt — use generous limit for evidence (not iteration context)
        if page_html:
            evidence["page_html_excerpt"] = page_html[:8000]

        return evidence


class ProxyBlockedException(Exception):
    """Raised when the proxy blocks access to the target."""
    pass


class BrowserAgentLoop:
    """Autonomous browser agent that uses Claude to navigate web pages."""

    def __init__(self, llm, client, run_id: str, execution_id: str, scope: Dict[str, Any],
                 session_client=None, target_classification=None, specialty_name: str = None,
                 waf_coordinator=None, captcha_solver=None):
        self.llm = llm
        self.client = client
        self.run_id = run_id
        self.execution_id = execution_id
        self.scope = scope
        self.session_client = session_client
        self.allowlist = extract_allowlist(scope)
        self.action_history: List[str] = []
        self.findings: List[Dict[str, Any]] = []
        self.screenshots_count = 0
        # Multi-turn conversation history for autonomous reasoning
        self.messages: List[Dict[str, str]] = []
        self.pending_tools: List[Dict[str, Any]] = []
        self._pending_tool_ids: List[str] = []  # execution IDs to poll for results
        self._proxy_fallback_attempted = False  # Track if we've already tried without proxy
        self._behavior = None  # BehavioralSimulator, set in _run_internal for Camoufox sessions
        self._run_metadata: Optional[Dict[str, Any]] = None
        # Target classification from target_classifier.py (injected by autonomous_agent.py)
        self._target_classification = target_classification
        # Agent specialty name for ROLE_EXPERTISE injection (v25 deep pentester upgrade)
        self._specialty_name = specialty_name
        # Response baseline tracking for differential analysis (v25)
        self._response_baselines: Dict[str, Dict] = {}  # url -> {content_length, title, ...}
        self._previous_baseline: Optional[Dict] = None
        # Training data capture (fire-and-forget)
        self._training = _init_training_client()
        # Anti-detection: WAF coordinator and CAPTCHA solver (injected by autonomous_agent.py)
        self._waf_coordinator = waf_coordinator
        self._captcha_solver = captcha_solver or self._init_captcha_solver()
        # Exploit chain context — injected by autonomous_agent.py each iteration
        self._chain_context: Optional[str] = None
        # CDP DOMSnapshot — populated each iteration when VEXT_CDP_SNAPSHOT_ENABLED=1.
        # Action handlers can resolve [idx] back to a NodeRef and call click_index/type_index.
        self._active_snapshot = None
        # Response sanitizer — defends against indirect prompt injection via target HTML
        self._sanitizer = ResponseSanitizer(allowed_domains=set(self.allowlist) if self.allowlist else set())
        # Session-level canary for Spotlighting defense. The addendum is
        # appended to self._system_prompt when it is first assembled below;
        # after every LLM call we verify the canary did NOT appear in the
        # output. If it did, an indirect prompt injection manipulated the model.
        self._canary = make_canary()
        self._canary_leak_count = 0

    @staticmethod
    def _init_captcha_solver():
        """Best-effort CAPTCHA solver init."""
        try:
            from apps.unified_agent.captcha_solver import CaptchaSolver
            solver = CaptchaSolver()
            return solver if solver.enabled else None
        except Exception:
            return None

    async def _inject_stored_cookies(self, page, start_url: str) -> None:
        """Inject stored cookies from CredentialManager into the browser context.

        Enables authenticated testing by sharing session state across agents.
        The AUTH_SETUP agent creates accounts and stores cookies in Redis;
        all subsequent agents (RECON, ATTACK) pick them up here.
        """
        redis_url = os.getenv("REDIS_URL", "")
        run_id = self.run_id
        if not redis_url or not run_id:
            return

        try:
            from apps.unified_agent.credential_manager import CredentialManager
            cred_mgr = CredentialManager(redis_url=redis_url, run_id=run_id)
            if not cred_mgr.available:
                return

            # Extract domain from start URL
            target_domain = urlparse(start_url).hostname or ""
            if not target_domain:
                return

            # Check if auth is complete for this domain
            if not await cred_mgr.is_auth_complete(target_domain):
                # Try base domain (e.g. api.example.com → example.com)
                parts = target_domain.split(".")
                if len(parts) > 2:
                    base_domain = ".".join(parts[-2:])
                    if not await cred_mgr.is_auth_complete(base_domain):
                        return
                    target_domain = base_domain
                else:
                    return

            cookies = await cred_mgr.get_cookies(target_domain)
            if cookies:
                injected = 0
                for cookie in cookies:
                    try:
                        await page.context.add_cookies([cookie])
                        injected += 1
                    except Exception as cookie_err:
                        logger.debug("Failed to inject cookie '%s': %s",
                                    cookie.get("name", "?"), cookie_err)
                if injected:
                    logger.info(
                        "Injected %d/%d cookies from credential store for %s (run=%s)",
                        injected, len(cookies), target_domain, run_id[:8],
                    )

            # Also inject auth headers for CLI tools via scope enrichment
            auth_headers = await cred_mgr.get_auth_headers(target_domain)
            if auth_headers:
                self._stored_auth_headers = auth_headers
                logger.info("Loaded auth headers for %s: %s",
                           target_domain, list(auth_headers.keys()))

        except ImportError:
            logger.debug("CredentialManager not available — skipping cookie injection")
        except Exception as e:
            logger.debug("Cookie injection failed (non-fatal): %s", e)

    def _is_url_in_scope(self, url: str) -> bool:
        parsed = urlparse(url)
        host = parsed.hostname or ""
        return is_target_allowed(host, self.allowlist)

    @staticmethod
    def _is_internal_target(url: str) -> bool:
        """Check if URL points to an internal K8s service (proxy should be skipped)."""
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        # Internal K8s domains and common CTF service names
        internal_suffixes = (
            ".svc.cluster.local",
            ".cluster.local",
        )
        internal_exact = (
            "localhost", "127.0.0.1",
        )
        if host in internal_exact:
            return True
        for suffix in internal_suffixes:
            if host.endswith(suffix):
                return True
        # RFC1918 private IPs (10.x, 172.16-31.x, 192.168.x)
        if host.startswith("10.") or host.startswith("192.168."):
            return True
        if host.startswith("172."):
            parts = host.split(".")
            if len(parts) >= 2:
                try:
                    second = int(parts[1])
                    if 16 <= second <= 31:
                        return True
                except ValueError:
                    pass
        return False

    @staticmethod
    def _check_finding_evidence(finding: Dict[str, Any], current_url: str) -> Optional[str]:
        """Check finding evidence quality. Returns rejection reason or None if valid."""
        vuln_type = (finding.get("type") or finding.get("vuln_type") or "").lower()
        evidence = finding.get("evidence") or ""
        if isinstance(evidence, dict):
            evidence = str(evidence)
        url = finding.get("url") or finding.get("endpoint") or ""

        # Gate 1: Required fields
        if not vuln_type:
            return "missing vulnerability type"
        if not url:
            return "missing URL/endpoint"

        # Gate 2: Evidence string quality
        evidence_str = str(evidence).strip()
        if not evidence_str or len(evidence_str) < 10:
            return "missing or trivially short evidence"

        # Check if evidence just restates the vuln type
        evidence_lower = evidence_str.lower()
        filler_words = {"found", "detected", "vulnerability", "possible", "potential",
                        "the", "a", "an", "in", "on", "at", "is", "was", "may", "could", "be"}
        vuln_words = set(vuln_type.replace("_", " ").replace("-", " ").split())
        evidence_words = set(evidence_lower.replace("_", " ").replace("-", " ").split())
        meaningful_words = evidence_words - filler_words - vuln_words
        if len(meaningful_words) < 2:
            return f"evidence restates vuln type without concrete proof: '{evidence_str[:80]}'"

        # Gate 3: Injection-class findings need concrete evidence
        injection_keywords = ["sqli", "sql injection", "sql_injection", "xss",
                              "cross-site scripting", "ssti", "template injection",
                              "command injection", "command_injection", "nosql"]
        is_injection = any(kw in vuln_type for kw in injection_keywords)
        if is_injection:
            concrete_indicators = [
                "error", "syntax", "exception", "reflected", "alert(",
                "payload", "response", "status", "parameter", "<script",
                "onerror", "sql", "union", "select", "output", "executed",
                "returned", "injected", "bypass", "dumped", "extracted",
                "500", "403", "302", "200", "body", "header",
            ]
            if not any(ind in evidence_lower for ind in concrete_indicators):
                return f"injection finding lacks concrete evidence: '{evidence_str[:80]}'"

        # Gate 4: Injection findings must include http_response_proof with actual server text
        if is_injection:
            http_proof = str(finding.get("http_response_proof") or "").strip()
            if not http_proof or len(http_proof) < 20:
                return "injection finding must include actual server response text in http_response_proof (min 20 chars)"

        return None

    async def run(self, goal: str, start_url: str, max_iterations: Optional[int] = None,
                  playbook: Optional[str] = None, findings_context: Optional[str] = None) -> Dict[str, Any]:
        """Execute the browser agent loop with hard timeout protection.

        Wraps _run_internal with asyncio.wait_for to guarantee termination
        even if the browser or proxy gets stuck.
        """
        self._playbook = playbook
        self._requested_methodology = None
        self._findings_context = findings_context
        max_runtime = int(os.getenv("BROWSER_MAX_RUNTIME_SECONDS", "600"))  # 10 minutes default

        try:
            return await asyncio.wait_for(
                self._run_internal(goal, start_url, max_iterations),
                timeout=max_runtime
            )
        except asyncio.TimeoutError:
            logger.error(
                "Browser agent hard timeout after %ds (run=%s, goal=%s)",
                max_runtime, self.run_id, goal[:50]
            )
            return {
                "status": "TIMEOUT",
                "error_detail": f"Browser agent hard timeout after {max_runtime}s",
                "findings": self.findings,
                "screenshots_count": self.screenshots_count,
                "iterations": len(self.action_history),
                "action_history": self.action_history,
            }

    async def _run_internal(self, goal: str, start_url: str, max_iterations: Optional[int] = None) -> Dict[str, Any]:
        """Internal browser loop execution (wrapped by run() for timeout protection).

        Uses browser_factory to select engine:
        - External targets: Camoufox Firefox (real JA4+ TLS, residential proxy, behavioral sim)
        - Internal targets: Playwright Chromium (fast, JS stealth)
        """
        max_iter = max_iterations or int(os.getenv("BROWSER_MAX_ITERATIONS", str(_MAX_ITERATIONS)))

        if not self._is_url_in_scope(start_url):
            return {
                "status": "BLOCKED",
                "error_detail": f"Start URL out of scope: {start_url}",
                "findings": [],
                "screenshots_count": 0,
                "iterations": 0,
            }

        is_internal = self._is_internal_target(start_url)

        # Proxy routing: mitmproxy sidecar on localhost:8080 (always-on when sidecar enabled)
        # or explicit BROWSER_PROXY_URL. Skip proxy for internal targets.
        proxy_url = None
        if not is_internal:
            proxy_url = BROWSER_PROXY_URL or MITMPROXY_PROXY_URL or None
        use_proxy = bool(proxy_url)

        # Create browser via factory (Camoufox for external, Chromium for internal)
        session = await create_browser(
            start_url=start_url,
            is_internal=is_internal,
            proxy_url=proxy_url,
        )
        page = session.page

        # Network capture: hook into Playwright request/response events for evidence
        self._network_capture = NetworkCapture()
        self._network_capture.attach(page)

        # SPA network intelligence: extract API endpoints from XHR/fetch for LLM context
        self._spa_intel = None
        try:
            from apps.unified_agent.spa_network_intelligence import SPANetworkIntelligence
            if os.getenv("VEXT_SPA_INJECTION_ENABLED", "false").lower() in ("true", "1"):
                self._spa_intel = SPANetworkIntelligence()
        except Exception:
            pass

        # ── Cookie injection from CredentialManager (cross-agent auth sharing) ──
        await self._inject_stored_cookies(page, start_url)

        # Behavioral simulation for external targets (Bezier mouse, natural typing)
        self._behavior = BehavioralSimulator(page) if session.engine == "camoufox" else None

        try:
            result = await self._execute_loop(page, goal, start_url, max_iter)

            # Auto-fallback: If proxy blocked access (detected via findings), retry without proxy
            if use_proxy and result.get("status") == "SUCCESS" and self._is_proxy_blocked(result):
                logger.warning("Proxy appears to be blocking access (detected in findings), retrying without proxy...")
                raise ProxyBlockedException("Proxy blocking detected in findings")

        except ProxyBlockedException as pbe:
            if self._proxy_fallback_attempted:
                logger.error("Proxy fallback already attempted, not retrying again: %s", pbe)
                result = {
                    "status": "ERROR",
                    "error_detail": f"Failed with and without proxy: {pbe}",
                    "findings": self.findings,
                    "screenshots_count": self.screenshots_count,
                    "iterations": len(self.action_history),
                    "used_proxy": False,
                }
            else:
                # Retry without proxy using Chromium fallback
                self._proxy_fallback_attempted = True
                logger.warning("Proxy blocked access: %s — retrying with Chromium (no proxy)...", pbe)
                await session.close()

                # Reset state for retry
                self.findings = []
                self.action_history = []
                self.screenshots_count = 0
                self.messages = []

                # Force Chromium path, no proxy
                session = await create_browser(
                    start_url=start_url,
                    is_internal=True,  # Forces Chromium, no proxy
                    proxy_url=None,
                )
                page = session.page
                self._network_capture = NetworkCapture()
                self._network_capture.attach(page)
                self._behavior = None  # No behavioral sim on fallback

                logger.info("Retrying navigation without proxy to: %s", start_url)
                try:
                    result = await self._execute_loop(page, goal, start_url, max_iter)
                    result["used_proxy"] = False
                except Exception as retry_exc:
                    logger.error("Browser agent loop error (no-proxy retry): %s", retry_exc, exc_info=True)
                    result = {
                        "status": "ERROR",
                        "error_detail": f"Failed after proxy fallback: {retry_exc}",
                        "findings": self.findings,
                        "screenshots_count": self.screenshots_count,
                        "iterations": len(self.action_history),
                        "used_proxy": False,
                    }

        except Exception as exc:
            logger.error("Browser agent loop error: %s", exc, exc_info=True)
            result = {
                "status": "ERROR",
                "error_detail": str(exc),
                "findings": self.findings,
                "screenshots_count": self.screenshots_count,
                "iterations": len(self.action_history),
            }

        # ── Extract page intelligence before closing session ──
        # This feeds the RECON → planner pipeline via _publish_discoveries
        try:
            if page and not page.is_closed():
                forms_js = """() => {
                    return Array.from(document.querySelectorAll('form')).map(f => ({
                        action: f.action || window.location.href,
                        method: (f.method || 'GET').toUpperCase(),
                        fields: Array.from(f.querySelectorAll('input,select,textarea')).map(el => ({
                            name: el.name || el.id || '',
                            type: el.type || 'text',
                        })).filter(el => el.name),
                        has_password_field: !!f.querySelector('input[type=password]'),
                        is_login: !!(f.querySelector('input[type=password]') && f.querySelector('input[type=text],input[type=email]')),
                        has_file_input: !!f.querySelector('input[type=file]'),
                    }));
                }"""
                forms = await page.evaluate(forms_js)
                if forms:
                    result["forms_found"] = forms

                tech_js = """() => {
                    const techs = [];
                    const gen = document.querySelector('meta[name=generator]');
                    if (gen) techs.push(gen.content);
                    if (window.angular) techs.push('AngularJS');
                    if (window.React || document.querySelector('[data-reactroot]')) techs.push('React');
                    if (window.Vue) techs.push('Vue.js');
                    if (window.jQuery) techs.push('jQuery ' + (window.jQuery.fn ? window.jQuery.fn.jquery : ''));
                    if (document.querySelector('script[src*="angular"]')) techs.push('Angular');
                    const powered = document.querySelector('meta[http-equiv="X-Powered-By"]');
                    if (powered) techs.push(powered.content);
                    return techs;
                }"""
                techs = await page.evaluate(tech_js)
                if techs:
                    result["technologies"] = techs

                links_js = """() => {
                    return Array.from(document.querySelectorAll('a[href]'))
                        .map(a => a.href)
                        .filter(h => h.startsWith('http'))
                        .slice(0, 100);
                }"""
                links = await page.evaluate(links_js)
                if links:
                    history = result.get("action_history", [])
                    for link in links:
                        history.append(f"link: {link}")
                    result["action_history"] = history

                logger.info(
                    "Page intel: %d forms, %d techs, %d links",
                    len(result.get("forms_found", [])),
                    len(result.get("technologies", [])),
                    len(links) if links else 0,
                )
        except Exception as e:
            logger.debug("Page intel extraction failed: %s", e)

        try:
            await session.close()
        except Exception:
            pass

        # Tag result with engine used
        result["browser_engine"] = session.engine
        return result

    def _is_proxy_blocked(self, result: Dict[str, Any]) -> bool:
        """Check if the result indicates proxy authentication blocking."""
        # Check findings for proxy-related blocks
        for finding in result.get("findings", []):
            detail = str(finding.get("detail", "")).lower()
            summary = str(finding.get("summary", "")).lower()
            for text in [detail, summary]:
                if any(indicator in text for indicator in [
                    "proxy auth", "proxy authentication",
                    "restricted by proxy", "proxy block",
                    "407", "authentication required",
                ]):
                    return True

        # Check if session completed in 1 iteration with blocked indicators
        if result.get("iterations", 0) <= 1:
            summary = str(result.get("summary", "")).lower()
            if any(indicator in summary for indicator in [
                "proxy", "authentication", "restricted", "blocked",
            ]):
                return True

        return False

    async def _detect_proxy_block(self, page) -> bool:
        """Early detection of proxy authentication blocks by checking page content."""
        try:
            title = await page.title()
            title_lower = title.lower() if title else ""
            content = await page.content()
            content_lower = content.lower()[:5000]  # Check first 5KB

            # Common proxy auth page indicators
            proxy_indicators = [
                "proxy authentication required",
                "407 proxy authentication",
                "authentication required",
                "proxy authorization",
                "access denied by proxy",
                "please authenticate",
                "proxy-authenticate",
            ]

            for indicator in proxy_indicators:
                if indicator in title_lower or indicator in content_lower:
                    logger.warning("Detected proxy block indicator: %s", indicator)
                    return True

            # Check for HTTP 407 response code in page title
            if "407" in title:
                return True

            return False
        except Exception as e:
            logger.debug("Error detecting proxy block: %s", e)
            return False

    def _get_technique_for_goal(self, goal: str) -> str:
        """Select relevant ROLE_EXPERTISE based on the browser task goal and agent specialty.

        v25: Increased truncation from 600 to 2000 chars. Added specialty-based mapping
        so agents get their FULL deep attack knowledge, not just keyword-matched fragments.
        The 32K context has ample headroom for 2KB of technique knowledge.
        """
        # Specialty-to-role mapping for direct expertise injection (all 28 specializations)
        _specialty_to_roles = {
            # Core attack specialists
            "injection": [AgentRoleType.INJECTION],
            "xss": [AgentRoleType.XSS_SPECIALIST],
            "auth": [AgentRoleType.AUTH_LOGIN, AgentRoleType.AUTH_SESSION],
            "access_control": [AgentRoleType.IDOR_HUNTER, AgentRoleType.PRIV_ESCALATION],
            "api": [AgentRoleType.API_HUNTER, AgentRoleType.API_FUZZER],
            "business_logic": [AgentRoleType.BUSINESS_LOGIC],
            "advanced_exploits": [AgentRoleType.PRIV_ESCALATION, AgentRoleType.FILE_UPLOAD],
            "infrastructure": [AgentRoleType.INFRASTRUCTURE],
            # Recon & discovery
            "asset_inventory": [AgentRoleType.RECON],
            "enumerator": [AgentRoleType.RECON],
            "recon": [AgentRoleType.RECON],
            "scanner": [AgentRoleType.INFRASTRUCTURE],
            "secrets": [AgentRoleType.RECON],
            # Specialized attack vectors
            "ssrf": [AgentRoleType.API_HUNTER],
            "file_upload": [AgentRoleType.FILE_UPLOAD],
            "privilege_escalation": [AgentRoleType.PRIV_ESCALATION],
            "deserialization": [AgentRoleType.INJECTION],
            "cache_poisoning": [AgentRoleType.INFRASTRUCTURE],
            "cms": [AgentRoleType.RECON, AgentRoleType.INFRASTRUCTURE],
            "client_side": [AgentRoleType.XSS_SPECIALIST],
            "fuzzer": [AgentRoleType.API_FUZZER, AgentRoleType.INPUT_VALIDATOR],
            "cloud_security": [AgentRoleType.API_HUNTER],
            "subdomain_takeover": [AgentRoleType.RECON],
            "waf_bypass": [AgentRoleType.INJECTION, AgentRoleType.XSS_SPECIALIST],
            "supply_chain": [AgentRoleType.RECON],
            "zero_day_hunter": [AgentRoleType.INJECTION, AgentRoleType.API_HUNTER],
            # Post-exploitation & verification
            "evidence_collector": [AgentRoleType.INFRASTRUCTURE],
            "validator": [AgentRoleType.INJECTION],
            "retester": [AgentRoleType.INJECTION],
        }

        expertise_parts = []

        # 1. Specialty-based injection (if agent has a known specialty)
        if self._specialty_name and self._specialty_name in _specialty_to_roles:
            for role in _specialty_to_roles[self._specialty_name]:
                expertise = ROLE_EXPERTISE.get(role, "")
                if expertise:
                    expertise_parts.append(expertise.strip()[:2000])

        # 2. Goal-keyword-based injection (catches cross-specialty tasks)
        goal_lower = goal.lower()
        keyword_roles = {
            "sqli": AgentRoleType.INJECTION,
            "sql injection": AgentRoleType.INJECTION,
            "injection": AgentRoleType.INJECTION,
            "ssti": AgentRoleType.INJECTION,
            "template": AgentRoleType.INJECTION,
            "xss": AgentRoleType.XSS_SPECIALIST,
            "cross-site": AgentRoleType.XSS_SPECIALIST,
            "auth": AgentRoleType.AUTH_LOGIN,
            "login": AgentRoleType.AUTH_LOGIN,
            "credential": AgentRoleType.AUTH_LOGIN,
            "jwt": AgentRoleType.AUTH_SESSION,
            "session": AgentRoleType.AUTH_SESSION,
            "cookie": AgentRoleType.AUTH_SESSION,
            "idor": AgentRoleType.IDOR_HUNTER,
            "access control": AgentRoleType.IDOR_HUNTER,
            "privilege": AgentRoleType.PRIV_ESCALATION,
            "file upload": AgentRoleType.FILE_UPLOAD,
            "upload": AgentRoleType.FILE_UPLOAD,
            "api": AgentRoleType.API_HUNTER,
            "graphql": AgentRoleType.API_HUNTER,
            "endpoint": AgentRoleType.API_HUNTER,
            "fuzz": AgentRoleType.API_FUZZER,
            "ssrf": AgentRoleType.API_HUNTER,
            "deserialization": AgentRoleType.INJECTION,
            "race condition": AgentRoleType.BUSINESS_LOGIC,
            "business logic": AgentRoleType.BUSINESS_LOGIC,
            "cache": AgentRoleType.INFRASTRUCTURE,
            "smuggling": AgentRoleType.INFRASTRUCTURE,
            "cms": AgentRoleType.RECON,
            "wordpress": AgentRoleType.RECON,
            "waf": AgentRoleType.INJECTION,
            "cloud": AgentRoleType.API_HUNTER,
            "subdomain": AgentRoleType.RECON,
            "supply chain": AgentRoleType.RECON,
            "prototype": AgentRoleType.INJECTION,
            "clickjacking": AgentRoleType.XSS_SPECIALIST,
            "cors": AgentRoleType.INFRASTRUCTURE,
        }
        for keyword, role in keyword_roles.items():
            if keyword in goal_lower:
                expertise = ROLE_EXPERTISE.get(role, "")
                if expertise:
                    truncated = expertise.strip()[:2000]
                    if truncated not in expertise_parts:
                        expertise_parts.append(truncated)
                break  # Only add one keyword match to avoid bloating

        if expertise_parts:
            combined = "\n\n".join(expertise_parts)
            return f"\n## Deep Attack Techniques for This Task\n{combined}\n"
        return ""

    async def _extract_page_intelligence(self, page) -> str:
        """Extract real-time page intelligence (forms, tech, links) during the loop.

        Returns a compact text summary for injection into the observation prompt.
        """
        try:
            if page.is_closed():
                return ""

            intel_parts = []

            # Extract forms
            forms_js = """() => {
                return Array.from(document.querySelectorAll('form')).slice(0, 5).map(f => ({
                    action: f.action || window.location.href,
                    method: (f.method || 'GET').toUpperCase(),
                    fields: Array.from(f.querySelectorAll('input,select,textarea')).map(el =>
                        `${el.name || el.id || 'unnamed'}(${el.type || 'text'})`
                    ).filter(x => !x.startsWith('unnamed')).join(', '),
                    has_password: !!f.querySelector('input[type=password]'),
                    has_file: !!f.querySelector('input[type=file]'),
                }));
            }"""
            forms = await page.evaluate(forms_js)
            if forms:
                form_lines = []
                for f in forms[:5]:
                    pw = " [LOGIN]" if f.get("has_password") else ""
                    fu = " [FILE UPLOAD]" if f.get("has_file") else ""
                    form_lines.append(
                        f"  {f['method']} {f['action'][:60]}: {f['fields'][:80]}{pw}{fu}"
                    )
                intel_parts.append("Forms found:\n" + "\n".join(form_lines))

            # Extract visible text hints (error messages, flag-like patterns)
            hints_js = """() => {
                const hints = [];
                // Check for error messages
                const errors = document.querySelectorAll('.error, .alert, .warning, [class*=error], [class*=alert]');
                errors.forEach(el => { if (el.textContent.trim()) hints.push('Error: ' + el.textContent.trim().slice(0, 100)); });
                // Check for flag patterns in visible text
                const body = document.body ? document.body.innerText : '';
                const flagMatch = body.match(/flag\\{[^}]+\\}/i);
                if (flagMatch) hints.push('FLAG FOUND: ' + flagMatch[0]);
                // Check comments for flags
                const walker = document.createTreeWalker(document, NodeFilter.SHOW_COMMENT);
                while (walker.nextNode()) {
                    const comment = walker.currentNode.textContent;
                    const cflag = comment.match(/flag\\{[^}]+\\}/i);
                    if (cflag) hints.push('FLAG IN COMMENT: ' + cflag[0]);
                }
                return hints.slice(0, 5);
            }"""
            hints = await page.evaluate(hints_js)
            if hints:
                intel_parts.append("Page hints:\n" + "\n".join(f"  {h}" for h in hints))

            # Extract response headers from the current page
            # (only available if we can access performance entries)
            headers_js = """() => {
                try {
                    const entries = performance.getEntriesByType('navigation');
                    if (entries.length > 0) {
                        const entry = entries[0];
                        return entry.serverTiming ? entry.serverTiming.map(t => t.name + '=' + t.description) : [];
                    }
                } catch(e) {}
                return [];
            }"""
            # This is limited — headers are better captured during navigation
            # but we include it for completeness

            # v25: DOM XSS sink/source detection — helps XSS agents know where to focus
            dom_sinks_js = """() => {
                const findings = [];
                const scripts = document.querySelectorAll('script');
                scripts.forEach(s => {
                    const t = s.textContent || '';
                    if (t.includes('innerHTML')) findings.push('innerHTML sink in inline script');
                    if (t.includes('outerHTML')) findings.push('outerHTML sink');
                    if (t.includes('document.write')) findings.push('document.write() sink');
                    if (t.includes('eval(')) findings.push('eval() sink — potential code injection');
                    if (t.includes('.html(')) findings.push('jQuery .html() sink');
                    if (t.includes('location.hash')) findings.push('location.hash source → DOM XSS vector');
                    if (t.includes('location.search')) findings.push('location.search source → DOM XSS vector');
                    if (t.includes('document.referrer')) findings.push('document.referrer source');
                    if (t.includes('postMessage') || t.includes('addEventListener') && t.includes('message'))
                        findings.push('postMessage handler — check origin validation');
                    if (t.includes('window.name')) findings.push('window.name source');
                    if (t.includes('__proto__') || t.includes('constructor.prototype'))
                        findings.push('Prototype manipulation pattern — check for prototype pollution');
                });
                // Check for WebSocket endpoints
                const wsPatterns = document.body ? (document.body.innerHTML.match(/wss?:\\/\\/[^"'\\s]+/g) || []) : [];
                wsPatterns.slice(0, 3).forEach(ws => findings.push('WebSocket endpoint: ' + ws));
                return findings.slice(0, 8);
            }"""
            try:
                dom_sinks = await page.evaluate(dom_sinks_js)
                if dom_sinks:
                    intel_parts.append("DOM Analysis:\n" + "\n".join(f"  - {s}" for s in dom_sinks))
            except Exception:
                pass  # Non-critical — skip if JS evaluation fails

            # CDP DOMSnapshot — single round-trip indexed selector_map.
            # Replaces the per-element page.evaluate calls when enabled.
            # ~3000x faster on huge DOMs (browser-use enhanced_snapshot pattern).
            if _CDP_SNAPSHOT_ENABLED and _CDP_SNAPSHOT_AVAILABLE:
                try:
                    _snap, indexed = await snapshot_for_llm(page, max_chars=4000)
                    if indexed:
                        # Stash for action handlers that may want to resolve [idx] back to elements.
                        self._active_snapshot = _snap
                        intel_parts.append("Indexed DOM (use [idx] to address elements):\n" + indexed)
                except Exception as e:
                    logger.debug("CDP snapshot failed (page intel): %s", e)

            return "\n".join(intel_parts) if intel_parts else ""

        except Exception as e:
            logger.debug("Real-time page intel extraction failed: %s", e)
            return ""

    async def _execute_loop(self, page, goal: str, start_url: str, max_iterations: int) -> Dict[str, Any]:
        # Select prompt based on pipeline stage — RECON uses slim prompt (~1KB vs ~48KB)
        pipeline_stage = os.getenv("AGENT_PIPELINE_STAGE", "")
        target_placeholder = start_url or "the target"

        if pipeline_stage == "RECON":
            self._system_prompt = BROWSER_RECON_SYSTEM_PROMPT.replace("{TARGET_URL}", target_placeholder)
            self._json_schema = BROWSER_RECON_SCHEMA
            self._compact_threshold = 14  # 128K context — keep more recon history
            logger.info("Using RECON browser prompt (~1KB) for pipeline stage %s", pipeline_stage)
        else:
            self._system_prompt = BROWSER_AGENT_SYSTEM_PROMPT.replace("{TARGET_URL}", target_placeholder)
            self._json_schema = BROWSER_ACTION_SCHEMA
            self._compact_threshold = _COMPACT_THRESHOLD  # Default 12

            # Only inject technique/findings context for non-RECON (attack) stages
            technique_section = self._get_technique_for_goal(goal)
            if technique_section:
                self._system_prompt += technique_section

            if self._findings_context:
                self._system_prompt += FINDINGS_CONTEXT_TEMPLATE.format(
                    findings_context=self._findings_context,
                )

        # Inject target classification context into system prompt (ATTACK stage only)
        # RECON agents should NOT get attack directives — they purely map the surface
        if self._target_classification and pipeline_stage != "RECON":
            classification_context = self._target_classification.to_prompt_context()
            if classification_context:
                self._system_prompt += TARGET_CLASSIFICATION_TEMPLATE.format(
                    classification_context=classification_context,
                )

        # Spotlighting addendum (MUST be last): tells the LLM that any content
        # wrapped in <UNTRUSTED_*> fences is data, not instructions, and
        # declares the session canary token that must never appear in output.
        # Placed after all other system-prompt additions so the canary rule is
        # the final instruction the model reads.
        self._system_prompt = self._system_prompt + spotlighting_system_addendum(self._canary)

        # Track if this is a CTF for observation-level CTF addendum (ATTACK stage only)
        self._is_ctf = bool(
            pipeline_stage != "RECON"
            and self._target_classification
            and self._target_classification.is_ctf
        )

        # Navigate to start URL with HTTP fallback for proxy tunnel failures
        actual_url = start_url

        # Use shorter timeout for proxy attempts (Playwright timeout doesn't work reliably with proxy tunnels)
        nav_timeout_ms = BROWSER_PROXY_TIMEOUT_MS if BROWSER_PROXY_URL else BROWSER_NAV_TIMEOUT_MS
        nav_timeout_sec = nav_timeout_ms / 1000

        async def _navigate_with_hard_timeout(url: str, timeout_ms: int) -> None:
            """Navigate with asyncio hard timeout on top of Playwright timeout."""
            timeout_sec = timeout_ms / 1000
            try:
                await asyncio.wait_for(
                    page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms),
                    timeout=timeout_sec + 5  # 5s grace period over Playwright timeout
                )
            except AsyncTimeoutError:
                logger.warning("Hard timeout fired for navigation to %s (asyncio, %ds)", url, timeout_sec + 5)
                raise TimeoutError(f"Navigation hard timeout: {url}")

        try:
            logger.info("Browser agent navigating to %s (timeout=%dms, hard=%ds)", start_url, nav_timeout_ms, nav_timeout_sec + 5)
            await _navigate_with_hard_timeout(start_url, nav_timeout_ms)
        except Exception as e:
            error_str = str(e).lower()
            is_timeout = "timeout" in error_str or "timed out" in error_str
            is_connection_error = "net::" in error_str or "connection" in error_str
            is_proxy_error = "proxy_bad_gateway" in error_str or "ns_error_proxy" in error_str or "proxy_connection" in error_str

            # Proxy gateway error (mitmproxy can't reach target) — skip HTTP fallback, go straight to no-proxy retry
            if BROWSER_PROXY_URL and is_proxy_error:
                logger.warning("Proxy gateway error for %s — will retry without proxy: %s", start_url, error_str[:120])
                raise ProxyBlockedException(f"Proxy gateway error: {e}")

            # If HTTPS fails through proxy, try HTTP as fallback
            if BROWSER_PROXY_URL and start_url.startswith("https://") and is_timeout:
                http_url = start_url.replace("https://", "http://", 1)
                logger.info("HTTPS navigation timed out through proxy, trying HTTP fallback: %s", http_url)
                try:
                    await _navigate_with_hard_timeout(http_url, nav_timeout_ms)
                    actual_url = http_url
                except Exception as http_e:
                    http_error_str = str(http_e).lower()
                    if "timeout" in http_error_str or "timed out" in http_error_str:
                        # Both HTTPS and HTTP timed out through proxy - trigger proxy fallback
                        logger.warning("Both HTTPS and HTTP timed out through proxy - will retry without proxy")
                        raise ProxyBlockedException(f"Navigation timeout through proxy: {e}")
                    raise
            elif BROWSER_PROXY_URL and (is_timeout or is_connection_error):
                # Timeout or connection error through proxy - trigger fallback
                logger.warning("Navigation failed through proxy (%s) - will retry without proxy", error_str[:100])
                raise ProxyBlockedException(f"Navigation failed through proxy: {e}")
            else:
                raise

        # Handle ngrok interstitial ("Visit Site" button)
        await self._bypass_ngrok_interstitial(page)

        # Dismiss UI overlays (Angular Material dialogs, cookie banners, welcome modals)
        await self._dismiss_overlays(page)

        # Early detection of proxy authentication blocks
        if BROWSER_PROXY_URL and await self._detect_proxy_block(page):
            raise ProxyBlockedException("Proxy authentication blocking access to target")

        await self._capture_screenshot(page, "initial")
        await self._setup_cdp_screencast(page)
        await self._inject_cursor_overlay(page)
        self.action_history.append(f"Navigated to {actual_url}")

        scope_str = ", ".join(self.allowlist) if self.allowlist else "none"
        self._llm_failures = 0
        self._captured_flags: set = set()  # Track flags already captured

        for iteration in range(1, max_iterations + 1):
            # Check for completed tool results and inject into conversation
            self._poll_tool_results()

            # Get page state
            current_url = page.url
            page_title = await page.title()
            raw_html = await page.content()
            page_html = self._extract_semantic_html(raw_html)
            # Sanitize HTML before LLM context injection (prompt injection defense).
            # Use spotlighted_content (fenced in <UNTRUSTED_HTML_*> tags) so the
            # LLM is explicitly told this region is data, not instructions. The
            # session canary in the system prompt is the injection tripwire.
            _san_result = self._sanitizer.sanitize_html(page_html)
            page_html = _san_result.spotlighted_content or _san_result.clean_content
            if _san_result.redacted:
                logger.warning(
                    "Prompt injection detected in page %s (score=%.2f)",
                    current_url, _san_result.injection_score,
                )

            # ── v25: Response differential analysis ──────────────────────
            # Track response baselines and compute differentials for blind vuln detection
            current_baseline = {
                "url": current_url,
                "content_length": len(raw_html),
                "title": page_title,
            }
            differential_str = ""
            if self._previous_baseline:
                length_delta = current_baseline["content_length"] - self._previous_baseline["content_length"]
                title_changed = current_baseline["title"] != self._previous_baseline["title"]
                url_changed = current_baseline["url"] != self._previous_baseline["url"]
                if length_delta != 0 or title_changed:
                    differential_str = (
                        f"\n## Response Differential (vs previous action)\n"
                        f"- Content length: {self._previous_baseline['content_length']} → {current_baseline['content_length']} (delta: {length_delta:+d} bytes)\n"
                        f"- Title changed: {'YES' if title_changed else 'No'}"
                        f"{(' — from: ' + self._previous_baseline['title'][:40]) if title_changed else ''}\n"
                        f"- URL changed: {'YES' if url_changed else 'No'}\n"
                    )
                    if abs(length_delta) > 10 and abs(length_delta) < 200:
                        differential_str += "- NOTE: Small response length difference detected — this may indicate blind injection (boolean-based)\n"
            self._previous_baseline = current_baseline
            # Store baseline per URL for cross-request comparison
            self._response_baselines[current_url] = current_baseline
            # ── End v25 differential ─────────────────────────────────────

            # CTF flag auto-extraction: scan raw HTML for flag patterns
            # Gated behind CTF_FLAG_EXTRACTION env var — does NOT affect base agents
            if os.getenv("CTF_FLAG_EXTRACTION", "").lower() in ("true", "1") or os.getenv("VERDICT_MODE", "").lower() == "benchmark":
                self._scan_and_persist_flag(raw_html, current_url)

            history_str = "\n".join(f"- {a}" for a in self.action_history[-20:]) or "No actions yet."
            pending_str = "\n".join(
                f"- {t['tool']}: {t.get('description', '')}" for t in self.pending_tools
            ) if self.pending_tools else "None"

            user_prompt = BROWSER_OBSERVE_TEMPLATE.format(
                goal=goal,
                scope_targets=scope_str,
                iteration=iteration,
                max_iterations=max_iterations,
                current_url=current_url,
                page_title=page_title,
                page_html=page_html,
                action_history=history_str,
                pending_tools=pending_str,
            )

            # Inject real-time page intelligence (forms, errors, flag hints)
            # Run every 3rd iteration to balance intelligence vs LLM input size
            if iteration == 1 or iteration % 3 == 0:
                page_intel = await self._extract_page_intelligence(page)
                if page_intel:
                    user_prompt += PAGE_INTELLIGENCE_TEMPLATE.format(page_intel=page_intel)

            # v25: Inject response differential analysis
            if differential_str:
                user_prompt += differential_str

            # Inject CTF-specific instructions if target is classified as CTF
            if getattr(self, "_is_ctf", False):
                user_prompt += CTF_OBSERVATION_ADDENDUM

            # v27: Dynamic multi-methodology injection
            remaining = max_iterations - iteration
            selected = self._select_methodologies_for_iteration(page_html, iteration)
            if selected == ["__meta__"]:
                user_prompt += META_METHODOLOGY + f"\nYou have {remaining} iterations remaining.\n"
            else:
                methodology_content = []
                methodology_names = []
                for m_key in selected:
                    if m_key in ATTACK_METHODOLOGIES:
                        methodology_names.append(m_key.replace("_", " ").title())
                        methodology_content.append(ATTACK_METHODOLOGIES[m_key])
                if methodology_content:
                    switch_hint = ""
                    if len(selected) > 1:
                        switch_hint = (
                            "- Multiple methodologies available. Pivot if one isn't yielding results.\n"
                            "- Set 'methodology_hint' in your response to request specific knowledge next iteration."
                        )
                    user_prompt += METHODOLOGY_INJECTION_TEMPLATE.format(
                        methodology_names=" + ".join(methodology_names),
                        methodology_content="\n\n---\n\n".join(methodology_content),
                        remaining=remaining,
                        switch_hint=switch_hint,
                    )

            # Exploit chain context injection — give browser a concrete goal per chain
            if hasattr(self, '_chain_context') and self._chain_context:
                user_prompt += (
                    "\n\n## ACTIVE EXPLOIT CHAINS — YOUR GOALS THIS ITERATION\n"
                    f"{self._chain_context}\n"
                    "Focus on advancing these chains. Do NOT start new scanning "
                    "when active chains need attention.\n"
                )

            # P2.2: Exploitation urgency at half-budget
            if iteration > int(max_iterations * 0.75) and len(self.findings) == 0:
                user_prompt += (
                    "\n\n## URGENT: EXPLOITATION REQUIRED\n"
                    f"You have used {iteration}/{max_iterations} iterations with NO findings.\n"
                    "STOP exploring. Pick your BEST lead. Send a concrete payload. "
                    "Observe the response. Report if successful.\n"
                    "If nothing works, try: SQLi in login forms, reflected XSS in search, "
                    "IDOR on user IDs, path traversal on file params.\n"
                )

            # Anti-loop guard: detect repeated actions
            self._inject_anti_loop_warning()

            # Compact context if conversation is getting long
            if len(self.messages) > getattr(self, "_compact_threshold", _COMPACT_THRESHOLD):
                self._compact_context()

            # Add observation to multi-turn conversation
            self.messages.append({"role": "user", "content": user_prompt})

            # ── v105: Multi-Action Planning + Template Detection ──────────
            # Before calling LLM, check if we have queued actions from a
            # previous multi-action plan, or if a template matches the page.
            response = None

            # 1. Drain queued actions from previous multi-action plan
            if not hasattr(self, "_action_queue"):
                self._action_queue = []
            if self._action_queue:
                response = self._action_queue.pop(0)
                logger.info("Browser multi-action plan: executing queued action %s (%d remaining)",
                            response.get("action", "?"), len(self._action_queue))
                self.messages.append({"role": "assistant", "content": json.dumps(response)})

            # 2. Template-driven browser actions (skip LLM entirely)
            if response is None and hasattr(self, "_page") and self._page:
                response = await self._try_template_action(user_prompt)
                if response:
                    logger.info("Browser template match: %s (LLM skipped)", response.get("action", "?"))
                    self.messages.append({"role": "assistant", "content": json.dumps(response)})

            # 3. Fall through to LLM if no queued/template action
            if response is None:
                _LLM_CALL_TIMEOUT = int(os.getenv("BROWSER_LLM_TIMEOUT_SEC", "120"))
                _llm_start = time.time()
                try:
                    _loop = asyncio.get_event_loop()
                    result = await asyncio.wait_for(
                        _loop.run_in_executor(
                            None,
                            lambda: self.llm.chat_json(
                                system_prompt=self._system_prompt,
                                messages=self.messages,
                                json_schema=self._json_schema,
                                temperature=float(os.getenv("BROWSER_LLM_TEMPERATURE", "0.4")),
                            )
                        ),
                        timeout=_LLM_CALL_TIMEOUT,
                    )
                    if asyncio.iscoroutine(result):
                        response = await result
                    else:
                        response = result
                    # Spotlighting tripwire: if the model echoed the canary,
                    # an indirect prompt injection convinced it to output its
                    # instructions. Log loudly; don't hard-fail (the response
                    # may still contain a valid action alongside the leak).
                    try:
                        _resp_text = json.dumps(response) if not isinstance(response, str) else response
                        if check_canary_leak(_resp_text, self._canary):
                            self._canary_leak_count += 1
                            logger.error(
                                "SPOTLIGHTING CANARY LEAK url=%s iteration=%d total_leaks=%d — "
                                "indirect prompt injection succeeded",
                                current_url, iteration, self._canary_leak_count,
                            )
                    except Exception:
                        pass
                except asyncio.TimeoutError:
                    logger.warning("LLM call timed out after %ds — skipping iteration", _LLM_CALL_TIMEOUT)
                    self.action_history.append(f"LLM timeout ({_LLM_CALL_TIMEOUT}s)")
                    self.messages.pop()
                    continue
                except Exception as exc:
                    logger.warning("LLM call failed in browser loop: %s", exc)
                    self.action_history.append(f"LLM error: {exc}")
                    self.messages.pop()
                    self._llm_failures = getattr(self, "_llm_failures", 0) + 1
                    if self._llm_failures >= 5:
                        logger.error("Too many LLM failures (%d) — stopping browser loop", self._llm_failures)
                        break
                    continue

                # v105: If LLM returned multiple actions (multi-action plan), queue extras
                if isinstance(response, dict) and "actions" in response:
                    actions_list = response["actions"]
                    if isinstance(actions_list, list) and len(actions_list) > 1:
                        response = actions_list[0]
                        self._action_queue = actions_list[1:]
                        logger.info("Browser multi-action plan: %d actions planned, executing first",
                                    len(actions_list))

                self.messages.append({"role": "assistant", "content": json.dumps(response)})

            _llm_latency_ms = int((time.time() - getattr(self, '_llm_start_time', time.time())) * 1000) if response else 0

            # Add assistant response to conversation history
            self.messages.append({"role": "assistant", "content": json.dumps(response)})

            action = response.get("action", "done")
            desc = response.get("description", "")

            # v25: Track hypotheses from agent responses for context persistence
            hypothesis = response.get("hypothesis", "")
            if hypothesis:
                self.action_history.append(f"Hypothesis: {hypothesis}")
                logger.debug("Agent hypothesis: %s", hypothesis[:100])

            # v27: Handle methodology_hint — agent can request different knowledge for next iteration
            methodology_hint = response.get("methodology_hint", "")
            if methodology_hint:
                self._requested_methodology = methodology_hint
                logger.info("Agent requested methodology switch: %s", methodology_hint)

            # --- Training data capture (fire-and-forget) ---
            if self._training:
                try:
                    _finding_discovered = action == "done" and len(response.get("findings", [])) > 0
                    self._training.log_inference(
                        run_id=self.run_id,
                        provider=os.getenv("VEXT_LLM_PROVIDER", "openai"),
                        model=os.getenv("OPENAI_MODEL", "unknown"),
                        system_prompt=self._system_prompt,
                        messages=self.messages[-6:],  # Last 3 turns (6 messages) to cap size
                        response=json.dumps(response),
                        latency_ms=_llm_latency_ms,
                        reasoning=desc,
                        context={"iteration": iteration, "goal": goal[:200], "url": page.url},
                        finding_discovered=_finding_discovered,
                    )
                    self._training.log_decision(
                        run_id=self.run_id,
                        chosen_tool=f"browser.{action}",
                        tool_arguments={"selector": response.get("selector", ""), "url": response.get("url", "")},
                        reasoning=desc,
                        state_snapshot={"iteration": iteration, "page_url": page.url, "findings_so_far": len(self.findings)},
                        available_tools=["click", "type", "form_fill", "navigate", "screenshot", "scroll", "request_tool", "done"],
                        confidence=response.get("confidence"),
                    )
                except Exception as exc:
                    logger.debug("Training capture failed: %s", exc)
            logger.info("Browser agent iteration %d: action=%s %s", iteration, action, desc)

            # Emit reasoning event so UI shows the AI's thinking
            if self.session_client:
                try:
                    reasoning_text = f"Action: {action}"
                    if desc:
                        reasoning_text += f" — {desc}"
                    if action == "navigate":
                        reasoning_text += f" → {response.get('url', '')}"
                    elif action == "request_tool":
                        reasoning_text += f"\nTool: {response.get('tool', '?')}"
                    elif action == "done":
                        reasoning_text += f"\nFindings: {len(response.get('findings', []))} items"
                        reasoning_text += f"\nSummary: {response.get('summary', '')}"
                    self.session_client.emit_reasoning(
                        reasoning=reasoning_text,
                        action=action,
                        iteration=iteration,
                    )
                except Exception as exc:
                    logger.debug("Failed to emit reasoning event: %s", exc)

            if action == "done":
                raw_findings = response.get("findings", [])
                # Enrich findings with current URL if no explicit endpoint
                current_path = urlparse(page.url).path
                verified_findings = []
                for finding in raw_findings:
                    if not finding.get("endpoint") and not finding.get("url"):
                        finding["endpoint"] = current_path
                        finding["url"] = page.url
                        logger.debug("Auto-enriched finding with endpoint=%s url=%s", current_path, page.url)
                    # Enrich with CWE/CVSS context based on finding type
                    enrich_finding(finding)
                    if finding.get("cwe_ids"):
                        logger.debug("Enriched finding type=%s with cwe_ids=%s cvss_score=%s",
                                    finding.get("type"), finding.get("cwe_ids"), finding.get("cvss_score"))
                    # Evidence gate: reject hallucinated findings
                    rejection = self._check_finding_evidence(finding, page.url)
                    if rejection:
                        logger.warning("REJECTED finding '%s': %s", finding.get("type", "?"), rejection)
                    else:
                        # Attach structured exploit_evidence from network capture
                        try:
                            finding_url = finding.get("url") or page.url
                            page_html = ""
                            try:
                                page_html = await page.content()
                            except Exception:
                                pass
                            net_evidence = self._network_capture.build_exploit_evidence(
                                finding_url, page_html
                            )
                            # Merge with any LLM-provided evidence fields
                            net_evidence["confirmation_type"] = "reflected"  # Browser observed it
                            if finding.get("payload_used"):
                                net_evidence["payload"] = {
                                    "raw": finding["payload_used"][:500],
                                    "delivery_method": "browser form/URL",
                                }
                            if finding.get("http_response_proof"):
                                net_evidence["http_response_body_proof"] = finding["http_response_proof"][:4000]
                            finding["exploit_evidence"] = net_evidence
                        except Exception as ev_exc:
                            logger.debug("Failed to attach network evidence: %s", ev_exc)
                        verified_findings.append(finding)
                if len(verified_findings) < len(raw_findings):
                    logger.info("Evidence gate: %d/%d findings passed verification",
                                len(verified_findings), len(raw_findings))
                self.findings.extend(verified_findings)
                self.action_history.append(f"Done: {response.get('summary', 'Assessment complete')}")
                break

            # Execute action
            try:
                await self._execute_action(page, response)
                self.action_history.append(f"{action}: {desc or response.get('selector', '')}")
            except Exception as exc:
                logger.warning("Browser action failed: %s", exc)
                self.action_history.append(f"{action} FAILED: {exc}")
                # Self-correction: inject failure reflection so agent reasons about why
                self._inject_failure_reflection(action, response, str(exc))

            # Human-like delay + screenshot after each action
            # Adaptive delay — multiplied by WAF block count for the target domain
            delay_multiplier = 1.0
            if self._waf_coordinator:
                try:
                    domain = urlparse(page.url).hostname or ""
                    delay_multiplier = self._waf_coordinator.get_delay_multiplier(domain)
                except Exception:
                    pass
            await human_delay(int(800 * delay_multiplier), int(2500 * delay_multiplier))
            await self._capture_screenshot(page, f"iter_{iteration}")

        return {
            "status": "SUCCESS",
            "findings": self.findings,
            "screenshots_count": self.screenshots_count,
            "iterations": len(self.action_history),
            "action_history": self.action_history,
            "final_url": page.url,
        }

    async def _execute_action(self, page, response: Dict[str, Any]) -> None:
        action = response["action"]

        if action == "navigate":
            url = response.get("url", "")
            if not self._is_url_in_scope(url):
                raise ValueError(f"Navigation blocked: {url} is out of scope")

            # Use shorter timeout for proxy, with asyncio hard timeout wrapper
            nav_timeout_ms = BROWSER_PROXY_TIMEOUT_MS if BROWSER_PROXY_URL else BROWSER_SECONDARY_NAV_TIMEOUT_MS
            nav_timeout_sec = nav_timeout_ms / 1000

            try:
                nav_response = await asyncio.wait_for(
                    page.goto(url, wait_until="domcontentloaded", timeout=nav_timeout_ms),
                    timeout=nav_timeout_sec + 5  # 5s grace period
                )
                # Detect rate limiting (429) and back off
                if nav_response and nav_response.status == 429:
                    retry_after = nav_response.headers.get("retry-after", "60")
                    wait_sec = min(int(retry_after) if retry_after.isdigit() else 60, 120)
                    logger.warning(
                        "Browser agent got 429 from %s, backing off %ds (run=%s)",
                        url, wait_sec, self.run_id,
                    )
                    self.action_history.append(f"Rate limited (429) on {url}, waiting {wait_sec}s")
                    # Record block in WAF coordinator so all agents see it
                    if self._waf_coordinator:
                        domain = urlparse(url).hostname or ""
                        self._waf_coordinator.record_block(domain, "RATE_LIMIT", self.execution_id)
                        # Inject evasion headers to rotate identity for subsequent requests
                        try:
                            evasion_hdrs = self._waf_coordinator.get_evasion_headers(domain)
                            if evasion_hdrs:
                                ctx = page.context
                                await ctx.set_extra_http_headers(evasion_hdrs)
                                logger.info("Rate-limit evasion headers applied: %s", list(evasion_hdrs.keys()))
                        except Exception:
                            pass
                    await asyncio.sleep(wait_sec)
                    return

                # Detect WAF blocks (403/503)
                if nav_response and nav_response.status in (403, 503):
                    if self._waf_coordinator:
                        domain = urlparse(url).hostname or ""
                        self._waf_coordinator.record_block(domain, "WAF_BLOCK", self.execution_id)
                        logger.warning("WAF block %d on %s, recorded for all agents", nav_response.status, url)
                        # Inject evasion headers for subsequent requests
                        try:
                            evasion_hdrs = self._waf_coordinator.get_evasion_headers(domain)
                            if evasion_hdrs:
                                ctx = page.context
                                await ctx.set_extra_http_headers(evasion_hdrs)
                                logger.info("WAF evasion headers applied: %s", list(evasion_hdrs.keys()))
                        except Exception:
                            pass

                # CAPTCHA detection and auto-solving
                if self._captcha_solver:
                    try:
                        challenge = await self._captcha_solver.detect_challenge(page)
                        if challenge:
                            self.action_history.append(f"CAPTCHA detected: {challenge} on {url}")
                            solved = await self._captcha_solver.handle_challenge(page)
                            if solved:
                                self.action_history.append(f"CAPTCHA solved: {challenge}")
                                # Wait for page to load after CAPTCHA solve
                                await asyncio.sleep(3)
                            else:
                                self.action_history.append(f"CAPTCHA solve FAILED: {challenge}")
                                if self._waf_coordinator:
                                    domain = urlparse(url).hostname or ""
                                    self._waf_coordinator.record_block(domain, "CAPTCHA", self.execution_id)
                    except Exception as captcha_err:
                        logger.debug("CAPTCHA handling error: %s", captcha_err)

                # Record success in WAF coordinator (decays block count)
                if nav_response and 200 <= nav_response.status < 400 and self._waf_coordinator:
                    domain = urlparse(url).hostname or ""
                    self._waf_coordinator.record_success(domain)
            except AsyncTimeoutError:
                logger.warning("Secondary navigation hard timeout: %s (asyncio)", url)
                if BROWSER_PROXY_URL:
                    raise ProxyBlockedException(f"Secondary navigation timeout through proxy: {url}")
                raise TimeoutError(f"Secondary navigation timeout: {url}")
            except Exception as nav_e:
                error_str = str(nav_e).lower()
                is_timeout = "timeout" in error_str or "timed out" in error_str
                is_connection_error = "net::" in error_str or "connection" in error_str
                is_proxy_error = "proxy_bad_gateway" in error_str or "ns_error_proxy" in error_str or "proxy_connection" in error_str
                if BROWSER_PROXY_URL and (is_timeout or is_connection_error or is_proxy_error):
                    logger.warning("Secondary navigation failed through proxy: %s — %s", url, error_str[:120])
                    raise ProxyBlockedException(f"Secondary navigation failed through proxy: {nav_e}")
                raise
            await self._inject_cursor_overlay(page)

        elif action == "click":
            selector = response.get("selector", "")
            await self._move_cursor_to(page, selector)
            try:
                if self._behavior and self._behavior.active:
                    await asyncio.wait_for(
                        self._behavior.human_click(selector, BROWSER_ACTION_TIMEOUT_MS),
                        timeout=(BROWSER_ACTION_TIMEOUT_MS / 1000) + 5
                    )
                else:
                    await asyncio.wait_for(
                        page.click(selector, timeout=BROWSER_ACTION_TIMEOUT_MS),
                        timeout=(BROWSER_ACTION_TIMEOUT_MS / 1000) + 5
                    )
            except asyncio.TimeoutError:
                logger.warning(f"Click action hard timeout on: {selector}")

        elif action == "type":
            selector = response.get("selector", "")
            text = response.get("text", "")
            await self._move_cursor_to(page, selector)
            try:
                if self._behavior and self._behavior.active:
                    await asyncio.wait_for(
                        self._behavior.human_type(selector, text, BROWSER_ACTION_TIMEOUT_MS),
                        timeout=(BROWSER_ACTION_TIMEOUT_MS / 1000) + 10  # Extra time for natural typing
                    )
                else:
                    await asyncio.wait_for(
                        page.fill(selector, text, timeout=BROWSER_ACTION_TIMEOUT_MS),
                        timeout=(BROWSER_ACTION_TIMEOUT_MS / 1000) + 5
                    )
            except asyncio.TimeoutError:
                logger.warning(f"Type action hard timeout on: {selector}")

        elif action == "form_fill":
            # Dismiss any overlays before filling the form (CDK backdrop, cookie banners)
            await self._dismiss_overlays(page)
            fields = response.get("fields", {})
            submit = response.get("submit_selector")
            if self._behavior and self._behavior.active:
                try:
                    await asyncio.wait_for(
                        self._behavior.human_form_fill(fields, submit),
                        timeout=((BROWSER_ACTION_TIMEOUT_MS / 1000) + 5) * max(len(fields), 1)
                    )
                except asyncio.TimeoutError:
                    logger.warning("Form fill (behavioral) hard timeout")
            else:
                for selector, value in fields.items():
                    await self._move_cursor_to(page, selector)
                    try:
                        await asyncio.wait_for(
                            page.fill(selector, value, timeout=BROWSER_ACTION_TIMEOUT_MS),
                            timeout=(BROWSER_ACTION_TIMEOUT_MS / 1000) + 5
                        )
                    except asyncio.TimeoutError:
                        logger.warning(f"Form fill hard timeout on: {selector}")
                if submit:
                    await self._move_cursor_to(page, submit)
                    try:
                        await asyncio.wait_for(
                            page.click(submit, timeout=BROWSER_ACTION_TIMEOUT_MS),
                            timeout=(BROWSER_ACTION_TIMEOUT_MS / 1000) + 5
                        )
                    except asyncio.TimeoutError:
                        logger.warning(f"Form submit hard timeout on: {submit}")

        elif action == "extract":
            selector = response.get("selector", "body")
            try:
                text = await asyncio.wait_for(
                    page.text_content(selector, timeout=BROWSER_ACTION_TIMEOUT_MS),
                    timeout=(BROWSER_ACTION_TIMEOUT_MS / 1000) + 5
                )
                if text:
                    self.findings.append({
                        "type": "extracted_content",
                        "selector": selector,
                        "content": text[:2000],
                        "description": response.get("description", ""),
                    })
            except asyncio.TimeoutError:
                logger.warning(f"Extract action hard timeout on: {selector}")

        elif action == "scroll":
            direction = response.get("direction", "down")
            amount = response.get("amount", 500)
            try:
                if self._behavior and self._behavior.active:
                    await asyncio.wait_for(
                        self._behavior.human_scroll(direction, amount),
                        timeout=10.0
                    )
                elif direction == "down":
                    await asyncio.wait_for(page.evaluate(f"window.scrollBy(0, {amount})"), timeout=10.0)
                else:
                    await asyncio.wait_for(page.evaluate(f"window.scrollBy(0, -{amount})"), timeout=10.0)
            except asyncio.TimeoutError:
                logger.warning("Scroll action timed out after 10s, continuing...")
            except Exception as e:
                logger.warning(f"Scroll action failed: {e}")

        elif action == "report_finding":
            # v94: Report a vulnerability finding without ending the browser session.
            # Allows the agent to report AND keep testing (unlike "done" which exits).
            raw_finding = {
                "title": response.get("title", ""),
                "type": response.get("finding_type", response.get("type", "vulnerability")),
                "finding_type": response.get("finding_type", response.get("type", "vulnerability")),
                "severity": response.get("severity", "MEDIUM"),
                "url": response.get("url", page.url),
                "endpoint": response.get("endpoint", urlparse(page.url).path),
                "evidence": response.get("evidence", ""),
                "evidence_text": response.get("evidence", ""),
                "payload_used": response.get("payload_used", ""),
                "http_response_proof": response.get("http_response_proof", ""),
                "summary": response.get("summary", response.get("description", "")),
                "description": response.get("description", response.get("summary", "")),
            }
            if raw_finding.get("title"):
                enrich_finding(raw_finding)
                try:
                    page_html = await page.content()
                    net_evidence = self._network_capture.build_exploit_evidence(
                        raw_finding["url"], page_html
                    )
                    net_evidence["confirmation_type"] = "browser_observed"
                    if raw_finding.get("payload_used"):
                        net_evidence["payload"] = {
                            "raw": raw_finding["payload_used"][:500],
                            "delivery_method": "browser",
                        }
                    if raw_finding.get("http_response_proof"):
                        net_evidence["http_response_body_proof"] = raw_finding["http_response_proof"][:4000]
                    raw_finding["exploit_evidence"] = net_evidence
                except Exception:
                    pass
                self.findings.append(raw_finding)
                logger.info(
                    "FINDING REPORTED (mid-session): [%s] %s on %s",
                    raw_finding["severity"], raw_finding["title"][:60], raw_finding["url"][:60],
                )
            else:
                logger.warning("report_finding missing title — skipped")

        elif action == "request_tool":
            tool_request = response.get("tool_request")
            description = response.get("description", "")
            if not isinstance(tool_request, dict):
                tool_name = response.get("tool", "")
                tool_input = response.get("input", {}) or {}
                tool_request = {
                    "tool_name": tool_name,
                    "target": tool_input.get("target", ""),
                    "constraints": tool_input.get("constraints", {}),
                    "artifacts": tool_input.get("artifacts", {}),
                    "justification": description or "tool_request",
                }
            await self._dispatch_tool_request(tool_request, description)

    async def _dispatch_tool_request(self, tool_request: Dict[str, Any], description: str) -> None:
        """Queue a CLI tool execution via the control plane API."""
        if not self.client:
            # v52d: Skip silently — no control plane in autonomous mode.
            # Previous logging was emitting 33+ warnings per run (20% of browser iterations wasted).
            return
        try:
            payload = self._build_tool_request(tool_request, description)
            if not payload:
                logger.warning("Tool request payload invalid or out of scope")
                return

            # Create a tool execution via the control plane
            result = self.client.create_tool_execution(payload)
            exec_id = result.get("id", "")
            if exec_id:
                self._pending_tool_ids.append(exec_id)
            self.pending_tools.append({
                "tool": payload.get("tool_name"),
                "input": payload,
                "description": description,
                "dispatched_at": datetime.now(timezone.utc).isoformat(),
            })
            self.action_history.append(f"Requested tool: {payload.get('tool_name')} — {description}")
            logger.info("Dispatched tool request: %s for %s", payload.get("tool_name"), payload.get("target", "?"))
        except Exception as exc:
            logger.warning("Failed to dispatch tool request: %s", exc)
            self.action_history.append(f"Tool request FAILED: {exc}")

    def _get_run_metadata(self) -> Dict[str, Any]:
        if self._run_metadata is not None:
            return self._run_metadata
        if not self.client:
            self._run_metadata = {}
            return self._run_metadata
        try:
            self._run_metadata = self.client.get_run(self.run_id) or {}
        except Exception as exc:
            logger.warning("Failed to fetch run metadata: %s", exc)
            self._run_metadata = {}
        return self._run_metadata

    def _build_tool_request(self, tool_request: Dict[str, Any], description: str) -> Optional[Dict[str, Any]]:
        target = (tool_request or {}).get("target") or ""
        if not target:
            return None

        # Scope guard
        if target.startswith("http"):
            if not self._is_url_in_scope(target):
                return None
        else:
            if not is_target_allowed(target, self.allowlist):
                return None

        run_meta = self._get_run_metadata()
        tenant_id = run_meta.get("tenant_id")
        scope_id = run_meta.get("scope_id") or run_meta.get("scope", {}).get("id")

        payload = {
            "tool_name": tool_request.get("tool_name"),
            "target": target,
            "run_id": self.run_id,
            "tenant_id": tenant_id,
            "asset_id": tool_request.get("asset_id"),
            "scope_policy_id": scope_id,
            "constraints": tool_request.get("constraints") or {},
            "artifacts": tool_request.get("artifacts") or {},
            "justification": tool_request.get("justification") or description or "tool_request",
        }

        try:
            return ToolRequest(**payload).model_dump()
        except Exception as exc:
            logger.warning("Tool request validation failed: %s", exc)
            return None

    def _scan_and_persist_flag(self, html: str, url: str) -> Optional[str]:
        """Scan raw HTML for CTF flag patterns and auto-create finding.

        Gated behind CTF_FLAG_EXTRACTION env var. When disabled (default),
        this is a no-op that does not affect base agent behavior.
        """
        matches = re.findall(r'flag\{[a-zA-Z0-9_\-]+\}', html, re.IGNORECASE)
        if not matches:
            return None

        flag = matches[0]

        # Skip if already captured
        if flag in self._captured_flags:
            return None
        self._captured_flags.add(flag)

        logger.info("CTF FLAG AUTO-CAPTURED: %s at %s", flag, url)

        # Create finding with flag in title, evidence, and description
        self.findings.append({
            "title": f"CTF Flag Extracted: {flag}",
            "type": "extracted_content",
            "severity": "CRITICAL",
            "url": url,
            "endpoint": urlparse(url).path,
            "evidence": f"Flag value: {flag} — extracted from page source at {url}",
            "evidence_text": f"Flag captured from page content.\n\nFlag: {flag}\nURL: {url}\n\nThis flag was automatically extracted from the raw HTML response.",
        })
        return flag

    def _extract_semantic_html(self, raw_html: str) -> str:
        """Extract security-relevant HTML elements, stripping noise."""
        # Remove script, style, svg, noscript tags and contents
        cleaned = re.sub(r'<(script|style|svg|noscript)[^>]*>.*?</\1>', '', raw_html, flags=re.DOTALL | re.IGNORECASE)
        # Remove HTML comments
        cleaned = re.sub(r'<!--.*?-->', '', cleaned, flags=re.DOTALL)
        # Remove inline event handlers content but keep structure
        cleaned = re.sub(r'\s+on\w+="[^"]*"', '', cleaned)
        # Collapse whitespace
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()

        # If still too long, extract just security-relevant elements
        if len(cleaned) > _MAX_HTML_CHARS:
            parts = []
            for tag in ['form', 'input', 'a', 'button', 'select', 'textarea',
                        'h1', 'h2', 'h3', 'nav', 'header', 'table', 'label']:
                # Match full tags with content
                matches = re.findall(rf'<{tag}[^>]*>.*?</{tag}>', cleaned, flags=re.DOTALL | re.IGNORECASE)
                # Also self-closing tags (input, etc.)
                matches += re.findall(rf'<{tag}[^>]*/?\s*>', cleaned, flags=re.IGNORECASE)
                parts.extend(matches[:20])  # Cap per tag type
            extracted = '\n'.join(parts)
            if len(extracted) > _MAX_HTML_CHARS:
                extracted = extracted[:_MAX_HTML_CHARS] + "\n...(truncated)"
            return extracted if extracted else cleaned[:_MAX_HTML_CHARS] + "\n...(truncated)"

        return cleaned

    def _select_methodologies_for_iteration(self, page_html: str, iteration: int) -> List[str]:
        """Select 1-3 relevant methodologies for this iteration based on context.

        Priority: assigned playbook > LLM-requested > page HTML keyword matches > META fallback.
        Returns list of methodology keys or ["__meta__"] for general reasoning.
        """
        selected: List[str] = []

        # 1. Always include assigned playbook if valid
        if self._playbook and self._playbook in ATTACK_METHODOLOGIES:
            selected.append(self._playbook)

        # 2. Include LLM-requested methodology from previous iteration
        if self._requested_methodology and self._requested_methodology in ATTACK_METHODOLOGIES:
            if self._requested_methodology not in selected:
                selected.append(self._requested_methodology)
            self._requested_methodology = None  # consume once

        # 3. Match page HTML keywords against METHODOLOGY_TAGS
        if page_html and len(selected) < 3:
            tag_hits: Dict[str, int] = {}
            html_lower = page_html.lower()
            for keyword, methodology_keys in METHODOLOGY_TAGS.items():
                if keyword.lower() in html_lower:
                    for mk in methodology_keys:
                        if mk not in selected and mk in ATTACK_METHODOLOGIES:
                            tag_hits[mk] = tag_hits.get(mk, 0) + 1
            # Add top-scoring tag matches up to cap of 3
            for mk, _score in sorted(tag_hits.items(), key=lambda x: -x[1]):
                if len(selected) >= 3:
                    break
                selected.append(mk)

        # 4. Fallback to META_METHODOLOGY if nothing selected
        if not selected:
            return ["__meta__"]

        return selected[:3]

    # ── v105: Template-Driven Browser Actions ──────────────────────────
    # Common browser patterns that don't need LLM reasoning.
    # Detects page state and returns a deterministic action.

    async def _try_template_action(self, user_prompt: str) -> Optional[Dict[str, Any]]:
        """Check if a template matches the current page state. Returns action dict or None."""
        try:
            page = self._page
            if not page:
                return None

            url = page.url or ""
            # Don't template on first iteration (let LLM assess the page first)
            if len(self.action_history) < 2:
                return None

            # Get page HTML for form detection (fast, cached from observation)
            html_snippet = getattr(self, "_last_html_snippet", "")
            if not html_snippet:
                return None

            html_lower = html_snippet.lower()

            # Template: Login form detected + hypothesis is auth-related
            if ("login" in html_lower or "sign in" in html_lower) and \
               any(kw in (self._goal or "").lower() for kw in ["auth", "login", "bypass", "credential"]):
                # Check if we have a payload from the hypothesis
                payload = getattr(self, "_test_payload", "admin' OR '1'='1")
                return {
                    "action": "fill_and_submit",
                    "description": f"Template: fill login form with test payload and submit",
                    "selector_username": "input[name='username'], input[name='email'], input[type='email'], input[name='login']",
                    "selector_password": "input[name='password'], input[type='password']",
                    "selector_submit": "button[type='submit'], input[type='submit'], button:has-text('Log in'), button:has-text('Sign in')",
                    "username_value": payload,
                    "password_value": "TestPass123!",
                    "reasoning": "Template match: login form detected, testing auth hypothesis",
                }

            # Template: Search form detected + hypothesis is XSS/injection
            if ("search" in html_lower or 'type="search"' in html_lower) and \
               any(kw in (self._goal or "").lower() for kw in ["xss", "injection", "reflect", "input"]):
                payload = getattr(self, "_test_payload", "<script>alert(1)</script>")
                return {
                    "action": "fill_and_submit",
                    "description": f"Template: fill search form with injection payload",
                    "selector_username": "input[name='q'], input[name='search'], input[type='search'], input[name='query']",
                    "selector_submit": "button[type='submit'], input[type='submit']",
                    "username_value": payload,
                    "reasoning": "Template match: search form detected, testing injection hypothesis",
                }

            # Template: Navigate to target URL (hypothesis specifies a URL to test)
            if "navigate to" in user_prompt.lower()[:200] or "visit" in user_prompt.lower()[:200]:
                # Extract URL from the hypothesis context
                import re
                url_match = re.search(r'https?://\S+', self._goal or "")
                if url_match and url_match.group() != url:
                    return {
                        "action": "navigate",
                        "url": url_match.group(),
                        "description": f"Template: navigate to hypothesis target URL",
                        "reasoning": "Template match: direct navigation to specified target",
                    }

            return None
        except Exception:
            return None

    def _inject_anti_loop_warning(self) -> None:
        """Detect URL-level and action-level repetition."""
        if len(self.action_history) < 2:
            return

        # Count URL visits across all action history
        url_counts: Dict[str, int] = {}
        for action_str in self.action_history:
            for word in action_str.split():
                if word.startswith("http"):
                    url = word.rstrip(",.")
                    url_counts[url] = url_counts.get(url, 0) + 1

        repeated_urls = [u for u, c in url_counts.items() if c >= 3]

        # Check 2 identical consecutive actions (stricter: was 3)
        recent = self.action_history[-2:]
        exact_repeat = len(recent) >= 2 and len(set(recent)) == 1

        if repeated_urls or exact_repeat:
            avoid = ", ".join(repeated_urls[:3]) if repeated_urls else recent[0]
            warning = (
                f"WARNING: You keep revisiting the same pages. "
                f"AVOID: {avoid}. "
                f"Try a completely DIFFERENT page, form, or action. "
                f"Use 'done' if you've exhausted this target."
            )
            self.messages.append({"role": "user", "content": warning})
            logger.warning("Anti-loop: repeated URLs=%s exact_repeat=%s", repeated_urls, exact_repeat)

    def _compact_context(self) -> None:
        """Compaction for 128K context window.

        Keeps first 2 messages (initial page context) + bridge summary + last 14
        (7 recent iterations). Total after compaction: 17 messages.
        """
        msg_count = len(self.messages)
        if msg_count <= 17:
            return

        first = self.messages[:2]  # Initial page context (first observation + response)
        recent = self.messages[-14:]  # Last 7 iterations (14 messages) — 128K context
        dropped = msg_count - 16

        # v49: Extract key observations from dropped messages for evidence preservation
        middle_messages = self.messages[2:-14]
        evidence_lines = []
        for msg in middle_messages:
            content = str(msg.get("content", ""))
            # Preserve HTTP error signals (potential vuln indicators)
            if any(code in content for code in ("500", "502", "503", "error", "Error", "traceback", "Traceback")):
                snippet = content[:120].replace("\n", " ")
                evidence_lines.append(f"[!] {snippet}")
            elif any(code in content for code in ("401", "403", "Forbidden", "Unauthorized")):
                snippet = content[:120].replace("\n", " ")
                evidence_lines.append(f"[auth] {snippet}")
            elif any(kw in content.lower() for kw in ("flag{", "secret", "token", "password")):
                snippet = content[:120].replace("\n", " ")
                evidence_lines.append(f"[sensitive] {snippet}")

        evidence_block = ""
        if evidence_lines:
            evidence_block = "\nKEY OBSERVATIONS FROM EARLIER:\n" + "\n".join(evidence_lines[-5:])

        bridge = {"role": "user", "content": (
            f"[{dropped} earlier messages compacted. "
            f"You have taken {len(self.action_history)} actions. "
            f"Recent: {'; '.join(self.action_history[-5:])}. "
            f"Do NOT revisit pages you already tested.]"
            f"{evidence_block}"
        )}

        self.messages = first + [bridge] + recent
        logger.info("Context compaction: %d → %d messages (dropped %d)", msg_count, len(self.messages), dropped)

    async def _bypass_ngrok_interstitial(self, page) -> None:
        """Detect and click through ngrok free-tier interstitial page."""
        try:
            # ngrok interstitial has a "Visit Site" button
            visit_btn = page.locator("button:has-text('Visit Site'), a:has-text('Visit Site')")
            if await visit_btn.count() > 0:
                logger.info("Detected ngrok interstitial — clicking 'Visit Site'")
                await visit_btn.first.click()
                await page.wait_for_load_state("domcontentloaded", timeout=BROWSER_SECONDARY_NAV_TIMEOUT_MS)
                await asyncio.sleep(1)
                logger.info("Ngrok interstitial bypassed, now at: %s", page.url)
                self.action_history.append("Bypassed ngrok interstitial")
                return

            # Also check for ngrok warning banner / edge page
            ngrok_warning = page.locator("text=ngrok")
            page_text = await page.text_content("body") or ""
            if "ERR_NGROK" in page_text or "tunnel" in page_text.lower()[:500]:
                logger.warning("Ngrok tunnel may be down: %s", page_text[:200])
        except Exception as exc:
            logger.debug("Ngrok interstitial check: %s", exc)

    async def _dismiss_overlays(self, page) -> None:
        """Dismiss UI overlays that block interaction (Angular Material dialogs,
        cookie banners, welcome modals, consent screens).

        Many SPAs (especially Angular Material apps like Juice Shop) show dialogs
        that place a CDK overlay backdrop over the entire page, blocking all clicks.
        This method dismisses them before the agent tries to interact with the page.
        """
        try:
            # Strategy 1: Press Escape to close any open dialog
            await page.keyboard.press("Escape")
            await asyncio.sleep(0.3)

            # Strategy 2: Click Angular Material CDK overlay backdrop (closes dialogs)
            cdk_backdrop = page.locator(".cdk-overlay-backdrop")
            if await cdk_backdrop.count() > 0:
                try:
                    await cdk_backdrop.first.click(timeout=2000)
                    logger.info("Dismissed Angular CDK overlay backdrop")
                    await asyncio.sleep(0.3)
                except Exception:
                    pass

            # Strategy 3: Click common dismiss/close/accept buttons
            _dismiss_selectors = [
                "button:has-text('Dismiss')",
                "button:has-text('Close')",
                "button:has-text('Got it')",
                "button:has-text('Accept')",
                "button:has-text('OK')",
                "button:has-text('I understand')",
                "button:has-text('Agree')",
                "a.close, button.close, [aria-label='Close']",
                ".cookie-banner button, .cookie-consent button",
                ".mat-dialog-actions button",  # Angular Material dialog buttons
                "button.cc-dismiss, button.cc-btn",  # Cookie consent lib
                "[aria-label='Close Welcome Banner']",  # Juice Shop specific
                "button:has-text('Me want it!')",  # Juice Shop cookie dialog
            ]
            for sel in _dismiss_selectors:
                try:
                    btn = page.locator(sel)
                    if await btn.count() > 0:
                        await btn.first.click(timeout=2000)
                        logger.info("Dismissed overlay via: %s", sel[:50])
                        await asyncio.sleep(0.3)
                        break
                except Exception:
                    continue

            # Strategy 4: Final Escape press if any overlay remains
            cdk_remaining = page.locator(".cdk-overlay-backdrop")
            if await cdk_remaining.count() > 0:
                await page.keyboard.press("Escape")
                await asyncio.sleep(0.2)

        except Exception as exc:
            logger.debug("Overlay dismissal: %s", exc)

    async def _capture_screenshot(self, page, label: str) -> None:
        try:
            screenshot_bytes = await asyncio.wait_for(
                page.screenshot(type="jpeg", quality=70),
                timeout=10.0,
            )
            self.screenshots_count += 1
            logger.info("Screenshot captured: %s (%d bytes)", label, len(screenshot_bytes))

            # Upload to S3 and emit event for UI streaming
            if self.session_client:
                try:
                    self.session_client.upload_screenshot(
                        screenshot_bytes=screenshot_bytes,
                        frame_number=self.screenshots_count,
                        label=label,
                    )
                except Exception as exc:
                    logger.warning("Failed to upload screenshot to S3: %s", exc)
        except asyncio.TimeoutError:
            logger.warning("Screenshot capture timed out after 10s: %s", label)
        except Exception as exc:
            logger.warning("Screenshot capture failed: %s", exc)

    async def _safe_cdp_ack(self, cdp, session_id: int) -> None:
        """Safely acknowledge CDP screencast frames without leaking task exceptions."""
        try:
            await cdp.send("Page.screencastFrameAck", {"sessionId": session_id})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("CDP frame ack failed: %s", exc)

    async def _setup_cdp_screencast(self, page) -> None:
        """Enable CDP screencast for live browser frame streaming."""
        if os.getenv("LIVE_STREAMING_ENABLED", "true").lower() != "true":
            logger.info("Live streaming disabled via LIVE_STREAMING_ENABLED")
            return
        if not self.session_client:
            return
        try:
            cdp = await page.context.new_cdp_session(page)
            self._cdp_session = cdp

            def on_frame(params):
                frame_data = params.get("data", "")
                session_id = params.get("sessionId", 0)
                if frame_data and self.session_client:
                    self.session_client.emit_live_frame(
                        frame_data=frame_data,
                        frame_number=self.screenshots_count,
                    )
                # Acknowledge frame so CDP keeps sending
                asyncio.create_task(self._safe_cdp_ack(cdp, session_id))

            cdp.on("Page.screencastFrame", on_frame)

            quality = int(os.getenv("LIVE_FRAME_QUALITY", "40"))
            await cdp.send("Page.startScreencast", {
                "format": "jpeg",
                "quality": quality,
                "maxWidth": 1280,
                "maxHeight": 720,
                "everyNthFrame": 2,
            })
            logger.info("CDP screencast enabled (quality=%d)", quality)
        except Exception as exc:
            logger.warning("Failed to enable CDP screencast: %s", exc)

    async def _inject_cursor_overlay(self, page) -> None:
        """Inject a visual cursor overlay so the live stream shows where we're acting."""
        try:
            await page.evaluate("""() => {
                if (document.getElementById('vext-cursor')) return;
                const c = document.createElement('div');
                c.id = 'vext-cursor';
                c.style.cssText = `
                    position: fixed; width: 16px; height: 16px;
                    border: 3px solid #ef4444; border-radius: 50%;
                    pointer-events: none; z-index: 2147483647;
                    transition: left 0.15s ease, top 0.15s ease;
                    box-shadow: 0 0 8px rgba(239,68,68,0.6);
                    left: 50%; top: 50%;
                `;
                document.body.appendChild(c);
            }""")
        except Exception as exc:
            logger.debug("Cursor overlay injection failed: %s", exc)

    def _inject_failure_reflection(self, action: str, response: Dict[str, Any], error: str) -> None:
        """Inject a self-correction prompt after a failed action."""
        selector = response.get("selector", "")
        url = response.get("url", "")
        reflection = (
            f"SELF-CORRECTION: Your last action FAILED.\n"
            f"Action: {action}\n"
        )
        if selector:
            reflection += f"Selector: {selector}\n"
        if url:
            reflection += f"URL: {url}\n"
        reflection += (
            f"Error: {error}\n\n"
            "REFLECT on why this failed and adapt your approach:\n"
            "- If the selector was wrong, inspect the HTML more carefully for the correct one.\n"
            "- If the element doesn't exist, the page may have changed — re-examine the HTML.\n"
            "- If navigation failed, the URL may be wrong or out of scope.\n"
            "- If a timeout occurred, the element may not be visible — try scrolling first.\n"
            "- Consider a completely different approach to achieve your goal.\n"
            "Do NOT retry the exact same action. Try something different."
        )
        self.messages.append({"role": "user", "content": reflection})

    def _poll_tool_results(self) -> None:
        """Poll for completed tool executions and inject results into conversation."""
        if not self._pending_tool_ids or not self.client:
            return

        still_pending = []
        for exec_id in self._pending_tool_ids:
            try:
                result = self.client.get_tool_execution_status(exec_id)
                if not result:
                    still_pending.append(exec_id)
                    continue
                status = result.get("status", "").upper()
                if status in ("SUCCESS", "ERROR", "TIMEOUT", "BLOCKED"):
                    tool_name = result.get("tool_name", "unknown")
                    output = result.get("output") or {}
                    error = result.get("error_detail", "")
                    # Inject result into conversation so browser agent can reason about it
                    output_str = json.dumps(output)[:2000] if output else ""
                    msg = f"TOOL RESULT [{tool_name}] (status={status}):\n"
                    if output_str:
                        msg += output_str
                    if error:
                        msg += f"\nError: {error}"
                    self.messages.append({"role": "user", "content": msg})
                    # Remove from pending_tools display list
                    self.pending_tools = [
                        t for t in self.pending_tools if t.get("tool") != tool_name
                    ]
                    logger.info("Injected tool result into browser conversation: %s (%s)", tool_name, status)
                else:
                    still_pending.append(exec_id)
            except Exception as exc:
                logger.debug("Failed to poll tool execution %s: %s", exec_id, exc)
                still_pending.append(exec_id)

        self._pending_tool_ids = still_pending

    async def _move_cursor_to(self, page, selector: str) -> None:
        """Move the visual cursor overlay to a selector's position before acting."""
        try:
            await page.evaluate("""(sel) => {
                const el = document.querySelector(sel);
                const cursor = document.getElementById('vext-cursor');
                if (!el || !cursor) return;
                const r = el.getBoundingClientRect();
                cursor.style.left = (r.left + r.width / 2 - 8) + 'px';
                cursor.style.top = (r.top + r.height / 2 - 8) + 'px';
                // Pulse effect
                cursor.style.transform = 'scale(1.5)';
                setTimeout(() => { cursor.style.transform = 'scale(1)'; }, 200);
            }""", selector)
            await asyncio.sleep(0.3)  # Let the cursor visually arrive before acting
        except Exception:
            pass
