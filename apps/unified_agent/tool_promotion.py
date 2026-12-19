"""
Tool Promotion Pipeline — Promotes forged ephemeral tools to permanent tools.

Tool Forge creates ephemeral tools during runs.  This pipeline identifies the
best-performing ones, runs them through CIPHER code review and auto-generated
tests, then ships them as first-class permanent tools.

Promotion criteria:
  - success_count >= 5
  - failure rate < 10 %
  - Used across >= 2 different runs
  - Generalises across >= 2 different target types

Pipeline stages:
  scan_candidates  ->  code_review  ->  generate_tests  ->  sandbox_test  ->  promote

Safety invariants:
  - Code review by CIPHER with senior-engineer persona — zero critical issues.
  - Auto-generated pytest suite must pass in a sandboxed subprocess.
  - Promoted tool inherits the same import whitelist / blocked-call rules
    as the original forge pipeline.
  - All promotions are logged and stored in S3 for persistence.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)

# Feature flag
TOOL_PROMOTION_ENABLED = os.getenv("TOOL_PROMOTION_ENABLED", "false").lower() == "true"

# Thresholds
MIN_SUCCESS_COUNT = 5
MAX_FAILURE_RATE = 0.1  # 10 %
MIN_RUNS_USED = 2
MIN_TARGET_TYPES = 2

# S3 destination for promoted tools
S3_PROMOTED_TOOLS_PREFIX = os.getenv(
    "S3_PROMOTED_TOOLS_PREFIX", "promoted-tools/latest/"
)
S3_BUCKET = os.getenv("S3_BUCKET", "vext-models")

# Paths
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
FORGED_TOOLS_DIR = os.path.join(_THIS_DIR, "forged_tools")
REGISTRY_PATH = os.path.join(FORGED_TOOLS_DIR, "registry.json")


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class PromotionCandidate:
    """A forged tool that meets minimum promotion criteria."""

    tool_name: str
    code: str
    description: str
    created_by_agent: str
    success_count: int = 0
    failure_count: int = 0
    run_ids_used: List[str] = field(default_factory=list)
    target_types_used: List[str] = field(default_factory=list)
    avg_execution_time: float = 0.0
    created_at: float = 0.0

    @property
    def failure_rate(self) -> float:
        total = self.success_count + self.failure_count
        if total == 0:
            return 1.0
        return self.failure_count / total

    def meets_criteria(self) -> bool:
        return (
            self.success_count >= MIN_SUCCESS_COUNT
            and self.failure_rate < MAX_FAILURE_RATE
            and len(set(self.run_ids_used)) >= MIN_RUNS_USED
            and len(set(self.target_types_used)) >= MIN_TARGET_TYPES
        )


@dataclass
class CodeReviewResult:
    """Result of CIPHER code review."""

    approved: bool = False
    issues: List[str] = field(default_factory=list)
    suggested_fixes: str = ""


@dataclass
class TestResult:
    """Result of sandbox test execution."""

    passed: bool = False
    output: str = ""


# ---------------------------------------------------------------------------
# Main pipeline class
# ---------------------------------------------------------------------------

class ToolPromotionPipeline:
    """
    Promotes the best forged tools to permanent first-class tools.

    Flow:
    1. scan_candidates()  — find forged tools across all runs in Redis
    2. code_review()      — CIPHER reviews each candidate for production safety
    3. generate_tests()   — CIPHER writes pytest tests from execution traces
    4. sandbox_test()     — run the tests in a sandboxed subprocess
    5. promote()          — write to disk, register, push to VAULT + S3
    6. run_promotion_cycle() — orchestrate the full pipeline
    """

    def __init__(
        self,
        cipher_client: Any = None,
        redis_client: Any = None,
        vault_kg: Any = None,
        s3_bucket: str = S3_BUCKET,
    ):
        self._cipher = cipher_client
        self._redis = redis_client
        self._vault_kg = vault_kg
        self._s3_bucket = s3_bucket

    # -----------------------------------------------------------------------
    # 1. Scan candidates
    # -----------------------------------------------------------------------

    def scan_candidates(self, redis_client: Any = None) -> List[PromotionCandidate]:
        """
        Scan Redis for forged tools across all runs.

        Forged tools are stored in Redis hashes keyed ``forged_tools:{run_id}``.
        We also look at ``forged_tool_stats:{tool_name}`` hashes that track
        cross-run metrics published by ToolForge.record_tool_outcome().

        A tool is a candidate when:
        - success_count >= 5
        - failure rate < 10 %
        - Used in >= 2 different runs
        - Used against >= 2 different target types
        """
        client = redis_client or self._redis
        if not client:
            logger.warning("ToolPromotion: no Redis client — cannot scan candidates")
            return []

        # Discover all forged_tools:* keys
        try:
            all_keys = []
            cursor = 0
            while True:
                cursor, keys = client.scan(cursor, match="forged_tools:*", count=500)
                all_keys.extend(keys)
                if cursor == 0:
                    break
        except Exception as exc:
            logger.error("ToolPromotion: Redis SCAN failed: %s", exc)
            return []

        # Aggregate tool data across runs
        tool_data: Dict[str, Dict[str, Any]] = {}  # tool_name -> aggregated info

        for key in all_keys:
            # key looks like "forged_tools:<run_id>"
            run_id = key.split(":", 1)[1] if ":" in key else "unknown"
            try:
                entries = client.hgetall(key)
            except Exception:
                continue

            for tool_name, raw_json in (entries or {}).items():
                try:
                    data = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
                except (json.JSONDecodeError, TypeError):
                    continue

                if tool_name not in tool_data:
                    tool_data[tool_name] = {
                        "code": data.get("code", ""),
                        "description": data.get("description", ""),
                        "created_by_agent": data.get("created_by_agent", "unknown"),
                        "created_at": data.get("created_at", 0.0),
                        "success_count": 0,
                        "failure_count": 0,
                        "run_ids": set(),
                        "target_types": set(),
                        "execution_times": [],
                    }

                tool_data[tool_name]["run_ids"].add(run_id)

                # Accumulate per-entry stats (stored at forge time)
                tool_data[tool_name]["success_count"] += int(
                    data.get("success_count", 0)
                )
                tool_data[tool_name]["failure_count"] += int(
                    data.get("failure_count", 0)
                )

                # Infer target type from endpoint
                endpoint = data.get("target_endpoint", "")
                if endpoint:
                    target_type = self._classify_target_type(endpoint)
                    tool_data[tool_name]["target_types"].add(target_type)

        # Also read cross-run stats keys (populated by promotion-aware agents)
        try:
            stat_cursor = 0
            stat_keys: List[str] = []
            while True:
                stat_cursor, skeys = client.scan(
                    stat_cursor, match="forged_tool_stats:*", count=500
                )
                stat_keys.extend(skeys)
                if stat_cursor == 0:
                    break

            for skey in stat_keys:
                tool_name = skey.split(":", 1)[1] if ":" in skey else ""
                if tool_name not in tool_data:
                    continue
                try:
                    stats = client.hgetall(skey)
                    if stats:
                        tool_data[tool_name]["success_count"] += int(
                            stats.get("success_count", 0)
                        )
                        tool_data[tool_name]["failure_count"] += int(
                            stats.get("failure_count", 0)
                        )
                        for rid in json.loads(stats.get("run_ids", "[]")):
                            tool_data[tool_name]["run_ids"].add(rid)
                        for tt in json.loads(stats.get("target_types", "[]")):
                            tool_data[tool_name]["target_types"].add(tt)
                        exec_times_raw = stats.get("execution_times", "[]")
                        tool_data[tool_name]["execution_times"].extend(
                            json.loads(exec_times_raw)
                        )
                except Exception:
                    continue
        except Exception as exc:
            logger.debug("ToolPromotion: stat keys scan failed: %s", exc)

        # Build candidates
        candidates: List[PromotionCandidate] = []
        for tool_name, info in tool_data.items():
            exec_times = info.get("execution_times", [])
            avg_time = (
                sum(exec_times) / len(exec_times) if exec_times else 0.0
            )

            candidate = PromotionCandidate(
                tool_name=tool_name,
                code=info["code"],
                description=info["description"],
                created_by_agent=info["created_by_agent"],
                success_count=info["success_count"],
                failure_count=info["failure_count"],
                run_ids_used=sorted(info["run_ids"]),
                target_types_used=sorted(info["target_types"]),
                avg_execution_time=avg_time,
                created_at=info["created_at"],
            )

            if candidate.meets_criteria():
                candidates.append(candidate)

        logger.info(
            "ToolPromotion: scanned %d forged tools, %d meet promotion criteria",
            len(tool_data),
            len(candidates),
        )
        return candidates

    # -----------------------------------------------------------------------
    # 2. Code review
    # -----------------------------------------------------------------------

    async def code_review(self, candidate: PromotionCandidate) -> CodeReviewResult:
        """
        Call CIPHER as a code-review agent.

        The review checks for:
        - Safety issues (scope violations, injection risks in the tool itself)
        - Error handling completeness
        - Idempotency
        - Edge cases
        - Resource leaks
        - Import whitelist compliance

        Returns CodeReviewResult. Must pass with zero critical issues.
        """
        if not self._cipher:
            logger.warning("ToolPromotion: no cipher client — skipping code review")
            return CodeReviewResult(approved=False, issues=["No cipher client available"])

        system_prompt = (
            "You are a senior security engineer reviewing code for inclusion "
            "in a production pentest tool. Be EXTREMELY critical. Check for:\n"
            "1. Safety issues — any way this code could harm the host, "
            "   exfiltrate data, or violate target scope.\n"
            "2. Scope violations — does it ONLY target the URL passed as argv[1]?\n"
            "3. Error handling — does every HTTP call, parse, and file op "
            "   have proper try/except with graceful JSON output?\n"
            "4. Idempotency — is it safe to run multiple times?\n"
            "5. Edge cases — empty responses, timeouts, malformed data.\n"
            "6. Resource leaks — unclosed connections, temp files not cleaned.\n"
            "7. Injection risks in the tool itself — string interpolation "
            "   of user input into URLs/headers without sanitization.\n"
            "8. Import compliance — ONLY allowed: httpx, json, base64, hashlib, "
            "   re, time, sys, argparse, urllib, requests, collections, typing, "
            "   html, xml, io, string, math.\n\n"
            "Respond with a JSON object:\n"
            '{"approved": true/false, "critical_issues": [...], '
            '"warnings": [...], "suggested_fixes": "..."}\n\n'
            "If ANY critical issue exists, set approved=false."
        )

        prompt = (
            f"Review this forged security tool for production inclusion.\n\n"
            f"Tool name: {candidate.tool_name}\n"
            f"Description: {candidate.description}\n"
            f"Success count: {candidate.success_count}\n"
            f"Failure rate: {candidate.failure_rate:.1%}\n"
            f"Used across {len(candidate.run_ids_used)} runs, "
            f"{len(candidate.target_types_used)} target types\n\n"
            f"```python\n{candidate.code}\n```"
        )

        try:
            raw = await self._cipher.generate(
                prompt=prompt,
                system=system_prompt,
                temperature=0.1,
                max_tokens=2048,
            )
            return self._parse_review_response(raw)
        except Exception as exc:
            logger.warning("ToolPromotion: code review failed: %s", exc)
            return CodeReviewResult(
                approved=False,
                issues=[f"Code review LLM call failed: {exc}"],
            )

    # -----------------------------------------------------------------------
    # 3. Generate tests
    # -----------------------------------------------------------------------

    async def generate_tests(self, candidate: PromotionCandidate) -> str:
        """
        Call CIPHER to generate pytest tests from the tool's execution traces.

        Tests verify:
        1. The tool runs without errors
        2. It produces the expected JSON output format
        3. It handles errors gracefully (bad URL, timeout, malformed response)
        4. It respects scope limits
        """
        if not self._cipher:
            logger.warning("ToolPromotion: no cipher client — cannot generate tests")
            return ""

        # Fetch execution traces from Redis if available
        traces = self._fetch_execution_traces(candidate.tool_name)
        traces_text = ""
        if traces:
            traces_text = "\n\nSuccessful execution traces:\n"
            for i, trace in enumerate(traces[:5], 1):
                traces_text += (
                    f"\n--- Trace {i} ---\n"
                    f"Exit code: {trace.get('exit_code', 'unknown')}\n"
                    f"Stdout (truncated): {trace.get('stdout', '')[:500]}\n"
                )

        prompt = (
            f"Given this tool code and its execution history, write pytest tests "
            f"that verify the tool works correctly.\n\n"
            f"Tool name: {candidate.tool_name}\n"
            f"Description: {candidate.description}\n\n"
            f"```python\n{candidate.code}\n```\n"
            f"{traces_text}\n\n"
            f"Write pytest tests that verify:\n"
            f"1. The tool module can be imported and has a main() or runs as __main__\n"
            f"2. It produces valid JSON output with 'success', 'evidence', and 'details' keys\n"
            f"3. It handles errors gracefully (invalid URL, connection timeout)\n"
            f"4. It respects scope — only contacts the target URL from argv[1]\n\n"
            f"REQUIREMENTS:\n"
            f"- Use unittest.mock to patch httpx/requests calls (do NOT make real HTTP)\n"
            f"- Each test must be independent\n"
            f"- All tests must be runnable via `pytest <file>`\n"
            f"- Return ONLY the Python test code block, nothing else."
        )

        try:
            raw = await self._cipher.generate(
                prompt=prompt,
                system=(
                    "You are a senior QA engineer writing thorough pytest tests "
                    "for a security tool. Mock all external HTTP calls. "
                    "Tests must be deterministic and run in < 10 seconds."
                ),
                temperature=0.2,
                max_tokens=4096,
            )
            return self._extract_code_block(raw)
        except Exception as exc:
            logger.warning("ToolPromotion: test generation failed: %s", exc)
            return ""

    # -----------------------------------------------------------------------
    # 4. Sandbox test
    # -----------------------------------------------------------------------

    def sandbox_test(
        self,
        candidate: PromotionCandidate,
        test_code: str,
        timeout: int = 60,
    ) -> TestResult:
        """
        Run the generated pytest tests in a sandboxed subprocess.

        The tool code and test code are written to a temp directory and
        pytest is invoked with a timeout. All tests must pass.
        """
        if not test_code.strip():
            return TestResult(passed=False, output="No test code provided")

        with tempfile.TemporaryDirectory(prefix="vext_promo_test_") as tmpdir:
            # Write the tool code
            safe_module = re.sub(r"[^a-z0-9_]", "_", candidate.tool_name.lower())
            tool_path = os.path.join(tmpdir, f"{safe_module}.py")
            with open(tool_path, "w") as f:
                f.write(candidate.code)

            # Write the test code, injecting the tool module path
            test_path = os.path.join(tmpdir, f"test_{safe_module}.py")
            # Prepend sys.path fix so imports work
            test_preamble = (
                f"import sys\n"
                f"sys.path.insert(0, {tmpdir!r})\n\n"
            )
            with open(test_path, "w") as f:
                f.write(test_preamble + test_code)

            try:
                proc = subprocess.run(
                    ["python3", "-m", "pytest", test_path, "-v", "--tb=short", "-x"],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    cwd=tmpdir,
                    env={
                        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                        "HOME": tmpdir,
                        "TMPDIR": tmpdir,
                        "PYTHONDONTWRITEBYTECODE": "1",
                        "PYTHONPATH": tmpdir,
                    },
                )
                output = proc.stdout + "\n" + proc.stderr
                passed = proc.returncode == 0

                logger.info(
                    "ToolPromotion: sandbox test %s (exit=%d) for %s",
                    "PASSED" if passed else "FAILED",
                    proc.returncode,
                    candidate.tool_name,
                )
                return TestResult(passed=passed, output=output[:5000])

            except subprocess.TimeoutExpired:
                return TestResult(
                    passed=False,
                    output=f"Tests timed out after {timeout}s",
                )
            except Exception as exc:
                return TestResult(
                    passed=False,
                    output=f"Test execution error: {exc}",
                )

    # -----------------------------------------------------------------------
    # 5. Promote
    # -----------------------------------------------------------------------

    async def promote(
        self,
        candidate: PromotionCandidate,
        review: CodeReviewResult,
        tests: str,
    ) -> bool:
        """
        Promote a candidate to a permanent forged tool.

        Steps:
        1. Write tool to forged_tools/{tool_name}.py
        2. Register in forged_tools/registry.json
        3. Store in VAULT knowledge graph as a permanent technique
        4. Publish to collab board so all agents discover it
        5. Upload to S3 for persistence across deployments
        """
        if not review.approved:
            logger.warning(
                "ToolPromotion: cannot promote %s — review not approved: %s",
                candidate.tool_name,
                review.issues[:3],
            )
            return False

        safe_name = re.sub(r"[^a-z0-9_]", "_", candidate.tool_name.lower())

        # 1. Write tool to disk
        os.makedirs(FORGED_TOOLS_DIR, exist_ok=True)

        tool_file = os.path.join(FORGED_TOOLS_DIR, f"{safe_name}.py")
        header = (
            f'"""\nPromoted forged tool: {candidate.tool_name}\n'
            f"Description: {candidate.description}\n"
            f"Created by: {candidate.created_by_agent}\n"
            f"Promoted at: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}\n"
            f"Success count: {candidate.success_count}\n"
            f"Failure rate: {candidate.failure_rate:.1%}\n"
            f"Runs used: {len(candidate.run_ids_used)}\n"
            f"Target types: {', '.join(candidate.target_types_used)}\n"
            f'"""\n\n'
        )
        with open(tool_file, "w") as f:
            f.write(header + candidate.code)
        logger.info("ToolPromotion: wrote %s", tool_file)

        # Write tests alongside
        if tests:
            test_file = os.path.join(FORGED_TOOLS_DIR, f"test_{safe_name}.py")
            with open(test_file, "w") as f:
                f.write(tests)

        # 2. Register in registry.json
        registry = self._load_registry()
        registry[safe_name] = {
            "tool_name": candidate.tool_name,
            "module": safe_name,
            "description": candidate.description,
            "created_by_agent": candidate.created_by_agent,
            "success_count": candidate.success_count,
            "failure_rate": round(candidate.failure_rate, 4),
            "run_ids_used": candidate.run_ids_used,
            "target_types_used": candidate.target_types_used,
            "avg_execution_time": round(candidate.avg_execution_time, 3),
            "promoted_at": time.time(),
            "action_vocab_key": f"forged.{safe_name}",
        }
        self._save_registry(registry)
        logger.info("ToolPromotion: registered %s in registry.json", safe_name)

        # 3. Store in VAULT knowledge graph
        if self._vault_kg:
            try:
                self._vault_kg.add_bypass(
                    bypass_technique=f"forged_tool:{candidate.tool_name}",
                    waf_type="generic",
                    success_rate=1.0 - candidate.failure_rate,
                    payload_template=f"[forged tool] {candidate.description}",
                    context={
                        "tool_code_lines": candidate.code.count("\n") + 1,
                        "success_count": candidate.success_count,
                        "target_types": candidate.target_types_used,
                    },
                )
                logger.info("ToolPromotion: stored %s in VAULT KG", candidate.tool_name)
            except Exception as exc:
                logger.debug("ToolPromotion: VAULT KG store failed: %s", exc)

        # 4. Publish to collab board via Redis
        if self._redis:
            try:
                # Publish to a global stream (not run-scoped)
                self._redis.xadd(
                    "promoted_tools_stream",
                    {
                        "msg_type": "TOOL_PROMOTED",
                        "tool_name": candidate.tool_name,
                        "module": safe_name,
                        "description": candidate.description,
                        "action_vocab_key": f"forged.{safe_name}",
                    },
                    maxlen=1000,
                )

                # Also store in a persistent hash for load_forged_tools()
                self._redis.hset(
                    "promoted_tools",
                    safe_name,
                    json.dumps(registry[safe_name], default=str),
                )
                logger.info("ToolPromotion: published %s to Redis", safe_name)
            except Exception as exc:
                logger.debug("ToolPromotion: Redis publish failed: %s", exc)

        # 5. Upload to S3
        self._upload_to_s3(safe_name, candidate.code, registry[safe_name])

        logger.info(
            "ToolPromotion: PROMOTED %s — success=%d, failure_rate=%.1f%%, "
            "runs=%d, target_types=%s",
            candidate.tool_name,
            candidate.success_count,
            candidate.failure_rate * 100,
            len(candidate.run_ids_used),
            candidate.target_types_used,
        )
        return True

    # -----------------------------------------------------------------------
    # 6. Full promotion cycle (CronJob entrypoint)
    # -----------------------------------------------------------------------

    async def run_promotion_cycle(self) -> Dict[str, Any]:
        """
        CronJob entrypoint: scan -> review -> test -> promote for all candidates.

        Returns summary dict with counts and details.
        """
        summary: Dict[str, Any] = {
            "started_at": time.time(),
            "candidates_found": 0,
            "reviewed": 0,
            "tests_generated": 0,
            "tests_passed": 0,
            "promoted": 0,
            "rejected": [],
            "promoted_tools": [],
        }

        logger.info("ToolPromotion: starting promotion cycle")

        # 1. Scan
        candidates = self.scan_candidates()
        summary["candidates_found"] = len(candidates)

        if not candidates:
            logger.info("ToolPromotion: no candidates found — cycle complete")
            summary["completed_at"] = time.time()
            return summary

        # Filter out already-promoted tools
        registry = self._load_registry()
        candidates = [
            c for c in candidates
            if re.sub(r"[^a-z0-9_]", "_", c.tool_name.lower()) not in registry
        ]

        logger.info(
            "ToolPromotion: %d new candidates after filtering already-promoted",
            len(candidates),
        )

        for candidate in candidates:
            tool_id = candidate.tool_name

            # 2. Code review
            review = await self.code_review(candidate)
            summary["reviewed"] += 1

            if not review.approved:
                logger.info(
                    "ToolPromotion: %s REJECTED by code review: %s",
                    tool_id,
                    review.issues[:2],
                )
                summary["rejected"].append({
                    "tool": tool_id,
                    "reason": "code_review",
                    "issues": review.issues[:3],
                })
                continue

            # 3. Generate tests
            test_code = await self.generate_tests(candidate)
            if not test_code:
                summary["rejected"].append({
                    "tool": tool_id,
                    "reason": "test_generation_failed",
                })
                continue
            summary["tests_generated"] += 1

            # 4. Run tests
            test_result = self.sandbox_test(candidate, test_code)
            if not test_result.passed:
                logger.info(
                    "ToolPromotion: %s FAILED sandbox tests: %s",
                    tool_id,
                    test_result.output[:200],
                )
                summary["rejected"].append({
                    "tool": tool_id,
                    "reason": "tests_failed",
                    "output": test_result.output[:300],
                })
                continue
            summary["tests_passed"] += 1

            # 5. Promote
            promoted = await self.promote(candidate, review, test_code)
            if promoted:
                summary["promoted"] += 1
                summary["promoted_tools"].append(tool_id)
            else:
                summary["rejected"].append({
                    "tool": tool_id,
                    "reason": "promotion_failed",
                })

        summary["completed_at"] = time.time()
        elapsed = summary["completed_at"] - summary["started_at"]

        logger.info(
            "ToolPromotion: cycle complete in %.1fs — "
            "candidates=%d, reviewed=%d, promoted=%d, rejected=%d",
            elapsed,
            summary["candidates_found"],
            summary["reviewed"],
            summary["promoted"],
            len(summary["rejected"]),
        )
        return summary

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _classify_target_type(self, endpoint: str) -> str:
        """Classify an endpoint URL into a target type category."""
        lower = endpoint.lower()
        if "/api/" in lower or "/graphql" in lower or "/v1/" in lower or "/v2/" in lower:
            return "api"
        if "/admin" in lower or "/dashboard" in lower:
            return "admin_panel"
        if "login" in lower or "auth" in lower or "oauth" in lower:
            return "auth"
        if ".js" in lower or ".json" in lower:
            return "static_asset"
        if "upload" in lower or "file" in lower:
            return "file_upload"
        if "websocket" in lower or "ws://" in lower or "wss://" in lower:
            return "websocket"
        return "web_app"

    def _parse_review_response(self, raw: str) -> CodeReviewResult:
        """Parse CIPHER code review JSON response."""
        result = CodeReviewResult()

        # Try to extract JSON
        try:
            json_match = re.search(r"\{[\s\S]*\}", raw)
            if json_match:
                data = json.loads(json_match.group(0))
                result.approved = bool(data.get("approved", False))
                result.issues = (
                    data.get("critical_issues", [])
                    + data.get("warnings", [])
                )
                result.suggested_fixes = data.get("suggested_fixes", "")
                return result
        except (json.JSONDecodeError, AttributeError):
            pass

        # Fallback: if we can't parse, fail-closed
        result.approved = False
        result.issues = ["Could not parse review response"]
        return result

    def _extract_code_block(self, raw_text: str) -> str:
        """Extract Python code from a fenced code block."""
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

    def _fetch_execution_traces(self, tool_name: str) -> List[Dict[str, Any]]:
        """Fetch execution traces for a forged tool from Redis."""
        if not self._redis:
            return []
        try:
            key = f"forged_tool_traces:{tool_name}"
            raw = self._redis.lrange(key, 0, 9)  # Last 10 traces
            traces = []
            for item in (raw or []):
                try:
                    traces.append(json.loads(item))
                except json.JSONDecodeError:
                    continue
            return traces
        except Exception:
            return []

    def _load_registry(self) -> Dict[str, Any]:
        """Load the forged tools registry from disk."""
        if not os.path.exists(REGISTRY_PATH):
            return {}
        try:
            with open(REGISTRY_PATH, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}

    def _save_registry(self, registry: Dict[str, Any]) -> None:
        """Save the forged tools registry to disk."""
        os.makedirs(FORGED_TOOLS_DIR, exist_ok=True)
        with open(REGISTRY_PATH, "w") as f:
            json.dump(registry, f, indent=2, default=str)

    def _upload_to_s3(
        self,
        safe_name: str,
        code: str,
        metadata: Dict[str, Any],
    ) -> None:
        """Upload promoted tool + metadata to S3."""
        try:
            import boto3

            s3 = boto3.client("s3")
            prefix = S3_PROMOTED_TOOLS_PREFIX.rstrip("/")

            # Upload tool code
            s3.put_object(
                Bucket=self._s3_bucket,
                Key=f"{prefix}/{safe_name}.py",
                Body=code.encode("utf-8"),
                ContentType="text/x-python",
            )

            # Upload metadata
            s3.put_object(
                Bucket=self._s3_bucket,
                Key=f"{prefix}/{safe_name}.meta.json",
                Body=json.dumps(metadata, indent=2, default=str).encode("utf-8"),
                ContentType="application/json",
            )

            logger.info("ToolPromotion: uploaded %s to s3://%s/%s/", safe_name, self._s3_bucket, prefix)
        except Exception as exc:
            logger.warning("ToolPromotion: S3 upload failed: %s", exc)
