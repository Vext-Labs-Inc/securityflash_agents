"""
ToolForge — Dynamic tool creation when existing tools fail.

When the agent encounters repeated failures against the same endpoint with
the same tool category, ToolForge generates a bespoke Python script via
Cipher, validates it for safety (reusing AutonomousExploitDeveloper's AST
checks), runs it in a sandboxed subprocess, and iterates on failures.

Successful forged tools are registered in a run-local registry and shared
via the collab board so other swarm agents can reuse them.

Safety invariants:
  - Only allowed imports: httpx, json, base64, hashlib, re, time, sys,
    argparse, urllib, collections, typing, html, string, math, io.
  - Blocked: os.system, subprocess, socket.connect, eval, exec, reverse
    shells, data destruction.
  - Sandboxed execution: 30s timeout, restricted env, /tmp only.
  - Scope enforcement: forged tool can only target in-scope domains.

Integration:
  Called from agi_loop._act() when action_type is "forge".
  Triggered from agi_loop._plan() when Brain v4 confidence < 0.3 AND
  failure_count > 3 for the current target endpoint.
"""

from __future__ import annotations

import ast
import json
import logging
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urlparse

from apps.unified_agent.scope_enforcer import ScopeEnforcer, ScopeViolation

logger = logging.getLogger(__name__)

# Feature flag
TOOL_FORGE_ENABLED = os.getenv("TOOL_FORGE_ENABLED", "false").lower() == "true"

# ---------------------------------------------------------------------------
# Safety — reuse constants from exploit_developer
# ---------------------------------------------------------------------------

ALLOWED_IMPORTS: Set[str] = {
    "httpx", "json", "sys", "argparse", "urllib", "urllib.parse",
    "urllib.request", "base64", "hashlib", "re", "time", "collections",
    "typing", "html", "xml", "xml.etree", "xml.etree.ElementTree",
    "io", "string", "math", "requests",
}

_BLOCKED_REGEX_STRS: List[str] = [
    r"socket\.connect\s*\(",
    r"nc\s+-[elp]",
    r"/bin/(ba)?sh",
    r"mkfifo",
    r"bash\s+-i",
    r"devtcp",
    r"\bDROP\s+(TABLE|DATABASE)\b",
    r"\bDELETE\s+FROM\b",
    r"\bTRUNCATE\b",
    r"rm\s+-rf\s+/",
    r"shutil\.rmtree\s*\(\s*['\"]\/",
    r"crontab",
    r"systemctl\s+enable",
    r"\.bashrc",
    r"authorized_keys",
    r"\beval\s*\(",
    r"\bexec\s*\(",
    r"\bcompile\s*\(",
    r"__import__\s*\(",
    r"\bos\.system\s*\(",
    r"\bos\.popen\s*\(",
    r"\bos\.exec",
    r"\bsubprocess\.(run|call|Popen|check_output|check_call)\s*\(",
    r"\bpty\.spawn\s*\(",
]
BLOCKED_PATTERNS: List[re.Pattern] = [
    re.compile(p, re.IGNORECASE) for p in _BLOCKED_REGEX_STRS
]

BLOCKED_AST_CALLS: Set[str] = {
    "os.system", "os.popen", "os.exec", "os.execl", "os.execle",
    "os.execlp", "os.execv", "os.execve", "os.execvp", "os.execvpe",
    "os.spawn", "os.spawnl", "os.spawnle", "os.spawnlp", "os.spawnv",
    "subprocess.run", "subprocess.call", "subprocess.Popen",
    "subprocess.check_output", "subprocess.check_call",
    "pty.spawn", "commands.getoutput",
}

_SANDBOX_TIMEOUT_S = 30


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class ForgedTool:
    """A dynamically generated tool."""
    name: str
    code: str
    description: str
    created_by_agent: str
    objective: str = ""
    target_endpoint: str = ""
    success_count: int = 0
    failure_count: int = 0
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "created_by_agent": self.created_by_agent,
            "objective": self.objective,
            "target_endpoint": self.target_endpoint,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "created_at": self.created_at,
        }


@dataclass
class SafetyCheckResult:
    safe: bool = True
    violations: List[str] = field(default_factory=list)


@dataclass
class ForgeExecutionResult:
    success: bool = False
    stdout: str = ""
    stderr: str = ""
    exit_code: int = -1
    elapsed_s: float = 0.0
    parsed_json: Optional[Dict[str, Any]] = None
    error_summary: str = ""


# ---------------------------------------------------------------------------
# AST visitors (mirrored from exploit_developer)
# ---------------------------------------------------------------------------

class _ImportVisitor(ast.NodeVisitor):
    def __init__(self):
        self.imports: List[str] = []

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.imports.append(alias.name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module:
            self.imports.append(node.module)
        self.generic_visit(node)


class _CallVisitor(ast.NodeVisitor):
    def __init__(self):
        self.calls: List[str] = []

    def visit_Call(self, node: ast.Call) -> None:
        name = self._resolve_name(node.func)
        if name:
            self.calls.append(name)
        self.generic_visit(node)

    def _resolve_name(self, node: ast.expr) -> Optional[str]:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            parent = self._resolve_name(node.value)
            if parent:
                return f"{parent}.{node.attr}"
            return node.attr
        return None


# ---------------------------------------------------------------------------
# Failure tracking
# ---------------------------------------------------------------------------

@dataclass
class FailureRecord:
    """Track failures per endpoint + tool category."""
    tool_category: str
    endpoint: str
    error_summary: str
    iteration: int


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class ToolForge:
    """
    Dynamic tool creation when existing tools fail repeatedly.

    The agent can CREATE new tools when:
    - Same tool failed 3+ times on the same endpoint
    - All tools in a category failed on the same endpoint
    - A novel defense mechanism is detected

    Forged tools are:
    - Generated by Cipher LLM with strict constraints
    - Validated via AST analysis (import whitelist, blocked calls)
    - Executed in sandboxed subprocess with timeout
    - Iterated on failure (max 3 iterations)
    - Registered in run-local registry for other agents

    Parameters
    ----------
    cipher_client :
        CipherClient instance with .generate() async method.
    scope_domains : list[str]
        Allowed target domains for forged tools.
    run_id : str
        Current run ID for registry scoping.
    agent_id : str
        Current agent ID for attribution.
    redis_client : optional
        Redis client for sharing forged tools via collab board.
    """

    # Threshold: failures before forging is triggered
    FORGE_THRESHOLD = 3

    def __init__(
        self,
        cipher_client: Any,
        scope_domains: Optional[List[str]] = None,
        run_id: str = "",
        agent_id: str = "",
        redis_client: Any = None,
        scope_enforcer: Optional[ScopeEnforcer] = None,
    ):
        self._cipher = cipher_client
        self._scope_domains: List[str] = scope_domains or []
        self._run_id = run_id
        self._agent_id = agent_id
        self._redis = redis_client
        self._scope_enforcer: Optional[ScopeEnforcer] = scope_enforcer

        # Failure history: key = (endpoint, tool_category) -> list of failures
        self._failure_history: Dict[tuple, List[FailureRecord]] = {}

        # Registry of forged tools: name -> ForgedTool
        self._registry: Dict[str, ForgedTool] = {}

        # Load any shared tools from Redis
        self._load_shared_tools()

    # -----------------------------------------------------------------------
    # 1. Should we forge?
    # -----------------------------------------------------------------------

    def record_failure(
        self,
        tool_name: str,
        endpoint: str,
        error_summary: str,
        iteration: int,
    ) -> None:
        """Record a tool failure for forge-trigger evaluation."""
        category = tool_name.split(".")[0] if "." in tool_name else tool_name
        key = (endpoint, category)
        if key not in self._failure_history:
            self._failure_history[key] = []
        self._failure_history[key].append(FailureRecord(
            tool_category=category,
            endpoint=endpoint,
            error_summary=error_summary,
            iteration=iteration,
        ))

    def should_forge(
        self,
        endpoint: str,
        tool_name: str = "",
    ) -> bool:
        """
        Determine if forging should be triggered.

        Triggers when:
        - Same tool failed 3+ times on this endpoint
        - All tools in a category failed on this endpoint
        - Novel defense detected (WAF pattern not in known set)
        """
        if not TOOL_FORGE_ENABLED:
            return False

        category = tool_name.split(".")[0] if "." in tool_name else tool_name

        # Check same-tool failures
        key = (endpoint, category)
        failures = self._failure_history.get(key, [])
        if len(failures) >= self.FORGE_THRESHOLD:
            return True

        # Check if ALL tools in category failed (cross-tool exhaustion)
        all_category_failures = [
            f for (ep, cat), flist in self._failure_history.items()
            if ep == endpoint and cat == category
            for f in flist
        ]
        if len(all_category_failures) >= self.FORGE_THRESHOLD:
            return True

        # Check for novel defense patterns
        recent_errors = [f.error_summary for f in failures[-3:]] if failures else []
        novel_defense_signals = [
            "custom waf", "unknown block", "novel defense",
            "unexpected response", "behavior change",
        ]
        if any(
            any(sig in err.lower() for sig in novel_defense_signals)
            for err in recent_errors
        ):
            return True

        return False

    def get_failure_context(self, endpoint: str) -> List[Dict[str, str]]:
        """Get failure history for an endpoint (for Cipher context)."""
        context = []
        for (ep, cat), failures in self._failure_history.items():
            if ep == endpoint:
                for f in failures[-5:]:  # Last 5 per category
                    context.append({
                        "tool_category": f.tool_category,
                        "endpoint": f.endpoint,
                        "error": f.error_summary[:200],
                    })
        return context

    # -----------------------------------------------------------------------
    # 2. Generate tool
    # -----------------------------------------------------------------------

    async def generate_tool(
        self,
        context: Dict[str, Any],
        objective: str,
        failed_approaches: List[Dict[str, str]],
    ) -> Optional[str]:
        """
        Call Cipher to generate a custom tool script.

        Parameters
        ----------
        context : dict
            Target context: endpoint URL, tech stack, response samples.
        objective : str
            What the tool should achieve (e.g., "test for blind SQLi").
        failed_approaches : list
            List of dicts with tool_category + error for each failed attempt.

        Returns
        -------
        str : Python source code, or None on failure.
        """
        endpoint = context.get("endpoint", context.get("url", ""))
        tech_stack = json.dumps(context.get("tech_stack", {}), default=str)[:300]

        failed_text = "\n".join(
            f"  - {a.get('tool_category', 'unknown')}: {a.get('error', 'failed')[:150]}"
            for a in failed_approaches[:10]
        )

        prompt = (
            f"I need a custom security testing tool. Write a self-contained Python script.\n\n"
            f"OBJECTIVE: {objective}\n"
            f"TARGET ENDPOINT: {endpoint}\n"
            f"TECH STACK: {tech_stack}\n\n"
            f"These approaches have already failed:\n{failed_text}\n\n"
            f"REQUIREMENTS:\n"
            f"- Accept target URL as sys.argv[1]\n"
            f"- Use ONLY: httpx, json, base64, hashlib, re, time, sys, argparse, "
            f"urllib, requests, collections, typing, html, string, math, io\n"
            f"- Print a JSON object to stdout: "
            f'{{"success": bool, "evidence": str, "details": str}}\n'
            f"- Handle all errors gracefully — always print JSON even on failure\n"
            f"- Include clear comments explaining each step\n"
            f"- Do NOT use os.system, subprocess, eval, exec, or socket\n"
            f"- Do NOT use reverse shells, data destruction, or persistence\n"
            f"- The script must be completely different from standard tool approaches\n"
            f"- Think creatively: what would a senior pentester hand-code?\n\n"
            f"Return ONLY the Python code block, nothing else."
        )

        try:
            raw = await self._cipher.generate(
                prompt=prompt,
                system=(
                    "You are an expert penetration tester who writes custom "
                    "security testing scripts when off-the-shelf tools fail. "
                    "Your scripts are precise, creative, and safe."
                ),
                temperature=0.4,
                max_tokens=4096,
            )
            return self._extract_code_block(raw)
        except Exception as exc:
            logger.warning("ToolForge: Cipher generation failed: %s", exc)
            return None

    # -----------------------------------------------------------------------
    # 3. Validate safety
    # -----------------------------------------------------------------------

    def validate_tool_safety(self, code: str) -> SafetyCheckResult:
        """
        AST analysis + regex scan for dangerous patterns.

        Reuses the same safety invariants as AutonomousExploitDeveloper.
        """
        result = SafetyCheckResult()

        # Regex scan
        for pattern in BLOCKED_PATTERNS:
            matches = pattern.findall(code)
            if matches:
                result.safe = False
                result.violations.append(
                    f"Blocked pattern: {pattern.pattern!r} matched {len(matches)}x"
                )

        # AST analysis
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            result.safe = False
            result.violations.append(f"SyntaxError: {exc}")
            return result

        # Check imports
        import_visitor = _ImportVisitor()
        import_visitor.visit(tree)
        for imp in import_visitor.imports:
            top_module = imp.split(".")[0]
            if imp not in ALLOWED_IMPORTS and top_module not in ALLOWED_IMPORTS:
                result.safe = False
                result.violations.append(f"Disallowed import: {imp}")

        # Check function calls
        call_visitor = _CallVisitor()
        call_visitor.visit(tree)
        for call_name in call_visitor.calls:
            if call_name in BLOCKED_AST_CALLS:
                result.safe = False
                result.violations.append(f"Blocked call: {call_name}")
            for blocked in BLOCKED_AST_CALLS:
                if call_name.startswith(blocked):
                    result.safe = False
                    result.violations.append(f"Blocked call prefix: {call_name}")
                    break

        if result.safe:
            logger.info("ToolForge safety check PASSED (%d lines)", code.count("\n") + 1)
        else:
            logger.warning(
                "ToolForge safety check FAILED: %d violations — %s",
                len(result.violations),
                "; ".join(result.violations[:3]),
            )

        return result

    # -----------------------------------------------------------------------
    # 4. Sandbox execute
    # -----------------------------------------------------------------------

    def sandbox_execute(
        self,
        code: str,
        target_url: str,
        timeout: int = _SANDBOX_TIMEOUT_S,
    ) -> ForgeExecutionResult:
        """
        Run forged tool code in a sandboxed subprocess.

        Sandbox: restricted env, /tmp working dir, 30s timeout,
        stdout/stderr captured. Only in-scope targets allowed.

        Scope enforcement runs BEFORE any execution:
        1. ScopeEnforcer.enforce() validates URL against allowed_domains and IPs
        2. Fallback to _url_in_scope() if no ScopeEnforcer is configured
        """
        # Scope enforcement via ScopeEnforcer (hard check — raises on violation)
        if self._scope_enforcer is not None:
            try:
                self._scope_enforcer.enforce({
                    "type": "tool",
                    "target": target_url,
                    "params": {"tool": "forge", "action": "sandbox_execute"},
                })
            except ScopeViolation as exc:
                logger.warning(
                    "ToolForge: ScopeEnforcer blocked execution — %s", exc.reason,
                )
                return ForgeExecutionResult(
                    error_summary=f"Scope violation: {exc.reason}",
                )

        # Fallback scope check (domain allow-list when ScopeEnforcer unavailable)
        if not self._url_in_scope(target_url):
            return ForgeExecutionResult(
                error_summary=f"Target {target_url} is not in scope: {self._scope_domains}",
            )

        # Safety check
        safety = self.validate_tool_safety(code)
        if not safety.safe:
            return ForgeExecutionResult(
                error_summary=f"Safety check failed: {'; '.join(safety.violations[:3])}",
            )

        result = ForgeExecutionResult()
        start = time.monotonic()

        with tempfile.TemporaryDirectory(prefix="vext_forge_") as tmpdir:
            script_path = os.path.join(tmpdir, "forged_tool.py")
            with open(script_path, "w") as f:
                f.write(code)

            try:
                proc = subprocess.run(
                    ["python3", script_path, target_url],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    cwd=tmpdir,
                    env={
                        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                        "HOME": tmpdir,
                        "TMPDIR": tmpdir,
                        "PYTHONDONTWRITEBYTECODE": "1",
                        "PYTHONPATH": "",
                    },
                )
                result.exit_code = proc.returncode
                result.stdout = proc.stdout[:10000]
                result.stderr = proc.stderr[:5000]

            except subprocess.TimeoutExpired:
                result.exit_code = -1
                result.error_summary = f"Timed out after {timeout}s"
                result.elapsed_s = time.monotonic() - start
                return result

            except Exception as exc:
                result.exit_code = -1
                result.error_summary = f"Execution error: {exc}"
                result.elapsed_s = time.monotonic() - start
                return result

        result.elapsed_s = time.monotonic() - start

        # Parse JSON output
        if result.stdout.strip():
            try:
                json_match = re.findall(r"\{[^{}]*\}", result.stdout)
                if json_match:
                    result.parsed_json = json.loads(json_match[-1])
            except (ValueError, IndexError):
                pass

        # Determine success
        if result.exit_code == 0 and result.parsed_json:
            result.success = bool(result.parsed_json.get("success", False))
            if not result.success:
                result.error_summary = "Tool ran but reported no success"
        elif result.exit_code == 0:
            result.error_summary = "Tool exited 0 but no parseable JSON"
        else:
            stderr_lines = result.stderr.strip().splitlines()
            result.error_summary = (
                stderr_lines[-1] if stderr_lines
                else f"Exit code {result.exit_code}"
            )

        logger.info(
            "ToolForge execute: success=%s exit=%d elapsed=%.1fs error=%s",
            result.success, result.exit_code, result.elapsed_s,
            result.error_summary[:100] if result.error_summary else "none",
        )

        return result

    # -----------------------------------------------------------------------
    # 5. Iterate on failure
    # -----------------------------------------------------------------------

    async def iterate_tool(
        self,
        code: str,
        error: str,
        target_url: str,
        max_iterations: int = 3,
    ) -> tuple:
        """
        If execution failed, feed error back to Cipher for fix.

        Returns (final_code, final_result).
        """
        current_code = code
        current_error = error

        for i in range(max_iterations):
            logger.info(
                "ToolForge iteration %d/%d: fixing — %s",
                i + 1, max_iterations, current_error[:100],
            )

            prompt = (
                f"The following custom security tool failed. Fix it.\n\n"
                f"Error: {current_error}\n\n"
                f"Script:\n```python\n{current_code}\n```\n\n"
                f"Fix the script and return ONLY the corrected Python code block. "
                f"Do NOT change the import constraints or add subprocess/os calls."
            )

            try:
                raw = await self._cipher.generate(
                    prompt=prompt,
                    system="You are a security researcher fixing a custom testing tool.",
                    temperature=0.2,
                    max_tokens=4096,
                )
            except Exception as exc:
                logger.warning("ToolForge iteration failed (Cipher error): %s", exc)
                break

            new_code = self._extract_code_block(raw)
            if not new_code or new_code == current_code:
                logger.warning("Cipher returned empty or identical code — stopping iteration")
                break

            safety = self.validate_tool_safety(new_code)
            if not safety.safe:
                logger.warning(
                    "Iterated code failed safety check: %s",
                    "; ".join(safety.violations[:3]),
                )
                break

            new_result = self.sandbox_execute(new_code, target_url)
            if new_result.success:
                return new_code, new_result

            current_code = new_code
            current_error = new_result.error_summary

        # Return last attempt
        final_result = self.sandbox_execute(current_code, target_url)
        return current_code, final_result

    # -----------------------------------------------------------------------
    # 6. Register tool
    # -----------------------------------------------------------------------

    def register_tool(
        self,
        name: str,
        code: str,
        description: str,
        objective: str = "",
        target_endpoint: str = "",
    ) -> ForgedTool:
        """
        Add a successful forged tool to the run-local registry.

        Also publishes to Redis so other agents can discover and reuse it.
        """
        tool = ForgedTool(
            name=name,
            code=code,
            description=description,
            created_by_agent=self._agent_id,
            objective=objective,
            target_endpoint=target_endpoint,
        )
        self._registry[name] = tool
        logger.info("ToolForge: registered tool '%s' — %s", name, description[:80])

        # Share via Redis
        if self._redis:
            try:
                key = f"forged_tools:{self._run_id}"
                self._redis.hset(key, name, json.dumps({
                    "name": name,
                    "code": code,
                    "description": description,
                    "created_by_agent": self._agent_id,
                    "objective": objective,
                    "target_endpoint": target_endpoint,
                    "created_at": tool.created_at,
                }))
                self._redis.expire(key, 7200)  # 2h TTL

                # Publish notification to collab board stream
                stream_key = f"collab_stream:{self._run_id}"
                self._redis.xadd(stream_key, {
                    "msg_type": "FORGED_TOOL_AVAILABLE",
                    "agent_id": self._agent_id,
                    "data": json.dumps(tool.to_dict()),
                }, maxlen=5000)
            except Exception as exc:
                logger.debug("ToolForge: Redis publish failed: %s", exc)

        return tool

    def get_tool(self, name: str) -> Optional[ForgedTool]:
        """Retrieve a forged tool by name."""
        return self._registry.get(name)

    def list_tools(self) -> List[ForgedTool]:
        """List all registered forged tools."""
        return list(self._registry.values())

    def record_tool_outcome(self, name: str, success: bool) -> None:
        """Update success/failure counts for a forged tool."""
        tool = self._registry.get(name)
        if tool:
            if success:
                tool.success_count += 1
            else:
                tool.failure_count += 1

    # -----------------------------------------------------------------------
    # Full pipeline: generate -> validate -> execute -> iterate -> register
    # -----------------------------------------------------------------------

    async def forge(
        self,
        endpoint: str,
        objective: str,
        context: Dict[str, Any],
        max_iterations: int = 3,
    ) -> Optional[ForgedTool]:
        """
        Run the full forge pipeline.

        Returns ForgedTool on success, None if the pipeline fails.
        """
        if not TOOL_FORGE_ENABLED:
            logger.debug("ToolForge is disabled (TOOL_FORGE_ENABLED=false)")
            return None

        # Hard scope enforcement via ScopeEnforcer before any forge activity
        if self._scope_enforcer is not None:
            try:
                self._scope_enforcer.enforce({
                    "type": "tool",
                    "target": endpoint,
                    "params": {"tool": "forge", "action": "forge_pipeline"},
                })
            except ScopeViolation as exc:
                logger.warning("ToolForge: scope enforcer blocked forge — %s", exc.reason)
                return None

        if not self._url_in_scope(endpoint):
            logger.warning("ToolForge: endpoint %s not in scope", endpoint)
            return None

        failed_approaches = self.get_failure_context(endpoint)

        logger.info(
            "ToolForge: starting forge for objective='%s' endpoint=%s (%d prior failures)",
            objective[:60], endpoint, len(failed_approaches),
        )

        # 1. Generate
        code = await self.generate_tool(
            context={"endpoint": endpoint, **context},
            objective=objective,
            failed_approaches=failed_approaches,
        )
        if not code:
            logger.warning("ToolForge: Cipher returned no code")
            return None

        # 2. Validate
        safety = self.validate_tool_safety(code)
        if not safety.safe:
            logger.warning("ToolForge: generated code failed safety: %s", safety.violations[:3])
            return None

        # 3. Execute
        result = self.sandbox_execute(code, endpoint)

        # 4. Iterate if needed
        if not result.success:
            code, result = await self.iterate_tool(
                code, result.error_summary, endpoint,
                max_iterations=max_iterations,
            )

        if not result.success:
            logger.info(
                "ToolForge: forge FAILED after iterations — objective='%s'",
                objective[:60],
            )
            return None

        # 5. Register
        # Generate a unique name from objective
        safe_name = re.sub(r"[^a-z0-9_]", "_", objective.lower()[:40])
        tool_name = f"forge.{safe_name}_{int(time.time()) % 100000}"

        tool = self.register_tool(
            name=tool_name,
            code=code,
            description=f"Forged tool: {objective}",
            objective=objective,
            target_endpoint=endpoint,
        )
        tool.success_count = 1  # First execution succeeded

        logger.info(
            "ToolForge: SUCCESS — registered '%s' (elapsed=%.1fs)",
            tool_name, result.elapsed_s,
        )

        return tool

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _extract_code_block(self, raw_text: str) -> str:
        """Extract Python code from Cipher response."""
        fence_match = re.search(r"```python\s*\n(.*?)```", raw_text, re.DOTALL)
        if fence_match:
            return fence_match.group(1).strip()
        fence_match = re.search(r"```\s*\n(.*?)```", raw_text, re.DOTALL)
        if fence_match:
            return fence_match.group(1).strip()
        stripped = raw_text.strip()
        if stripped.startswith(("import ", "from ", "#!/", "#", "def ", "class ")):
            return stripped
        return stripped

    def _url_in_scope(self, url: str) -> bool:
        """Check if URL hostname is in allowed scope."""
        if not self._scope_domains:
            return True
        try:
            parsed = urlparse(url)
            hostname = parsed.hostname or ""
        except Exception:
            return False
        for domain in self._scope_domains:
            if hostname == domain or hostname.endswith(f".{domain}"):
                return True
        return False

    def _load_shared_tools(self) -> None:
        """Load forged tools shared by other agents from Redis."""
        if not self._redis:
            return
        try:
            key = f"forged_tools:{self._run_id}"
            tools_raw = self._redis.hgetall(key)
            for name, data_str in (tools_raw or {}).items():
                if name in self._registry:
                    continue
                try:
                    data = json.loads(data_str)
                    self._registry[name] = ForgedTool(
                        name=data["name"],
                        code=data["code"],
                        description=data.get("description", ""),
                        created_by_agent=data.get("created_by_agent", "unknown"),
                        objective=data.get("objective", ""),
                        target_endpoint=data.get("target_endpoint", ""),
                        created_at=data.get("created_at", 0.0),
                    )
                except (json.JSONDecodeError, KeyError):
                    continue
            if tools_raw:
                logger.info(
                    "ToolForge: loaded %d shared tools from Redis", len(tools_raw),
                )
        except Exception as exc:
            logger.debug("ToolForge: Redis load failed: %s", exc)
