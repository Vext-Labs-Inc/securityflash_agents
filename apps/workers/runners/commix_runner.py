"""
Commix OS command injection scanner runner.

Tests for OS command injection vulnerabilities.
Captures structured evidence including injection technique and command output.
"""
import re
import subprocess
import shutil
import time
import logging
from typing import Dict, Any, List
from .base import BaseRunner, ToolResult

logger = logging.getLogger(__name__)


def _parse_commix_evidence(stdout: str, target: str) -> Dict[str, Any]:
    """Parse commix output for structured evidence."""
    evidence: Dict[str, Any] = {
        "tool_used": "commix",
        "confirmation_type": None,
        "injection_techniques": [],
        "command_output": None,
        "vulnerable_params": [],
        "tool_raw_output": stdout[:4000],
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    for line in stdout.splitlines():
        line_lower = line.lower()

        # Detect injection technique
        if "classic" in line_lower and ("injection" in line_lower or "vulnerable" in line_lower):
            if "classic" not in evidence["injection_techniques"]:
                evidence["injection_techniques"].append("classic")
                evidence["confirmation_type"] = "data_extracted"
        elif "eval-based" in line_lower:
            if "eval_based" not in evidence["injection_techniques"]:
                evidence["injection_techniques"].append("eval_based")
                evidence["confirmation_type"] = "data_extracted"
        elif "time-based" in line_lower and ("injection" in line_lower or "vulnerable" in line_lower):
            if "time_based" not in evidence["injection_techniques"]:
                evidence["injection_techniques"].append("time_based")
                evidence["confirmation_type"] = evidence["confirmation_type"] or "time_based"

        # Extract vulnerable parameter
        param_match = re.search(r"parameter '([^']+)'", line, re.IGNORECASE)
        if param_match:
            p = param_match.group(1)
            if p not in evidence["vulnerable_params"]:
                evidence["vulnerable_params"].append(p)

        # Extract command output (commix outputs results like: "hostname: web-server-01")
        output_match = re.search(r'The output of.*?:\s*(.+)', line)
        if output_match:
            evidence["command_output"] = output_match.group(1).strip()[:500]

    return evidence


class CommixRunner(BaseRunner):
    """Commix command injection tester."""

    def __init__(self):
        super().__init__(
            tool_name="commix",
            max_runtime_sec=0,
            output_cap_kb=500
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        if not shutil.which("commix"):
            return ToolResult(
                success=False, stdout="", stderr="commix not installed",
                exit_code=127, artifacts=[], execution_time_sec=0.0,
                error_message="commix not installed"
            )

        try:
            target = action_json.get("target") or action_json.get("arguments", {}).get("target")
            if not target:
                return ToolResult(
                    success=False, stdout="", stderr="No target",
                    exit_code=1, artifacts=[], execution_time_sec=0.0,
                    error_message="Missing target"
                )

            args = action_json.get("arguments", {})
            cmd = [
                "commix",
                "--url", target,
                "--batch",
                "--crawl=2",         # Crawl target to find injectable params
                "-v", "2",           # Verbose for evidence capture
                "--output-dir", "/tmp/commix_output",
            ]

            if args.get("data"):
                cmd.extend(["--data", args["data"]])
            if args.get("level"):
                cmd.extend(["--level", str(args["level"])])

            from .base import get_subprocess_env
            env = get_subprocess_env(target)

            start_time = time.time()
            result = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=self.effective_timeout,
                env=env
            )
            execution_time = time.time() - start_time

            # Parse evidence
            exploit_evidence = _parse_commix_evidence(result.stdout, target)
            is_vulnerable = bool(exploit_evidence["injection_techniques"])

            parsed_findings = []
            if is_vulnerable:
                for param in exploit_evidence["vulnerable_params"] or ["unknown"]:
                    parsed_findings.append({
                        "title": f"Command Injection in parameter '{param}'",
                        "type": "command_injection",
                        "severity": "CRITICAL",
                        "url": target,
                        "exploit_evidence": exploit_evidence,
                    })

            artifacts = [
                self._create_artifact("commix_results.txt", result.stdout, "text/plain"),
            ]

            return ToolResult(
                success=result.returncode == 0 or is_vulnerable,
                stdout=self._cap_output(result.stdout),
                stderr=self._cap_output(result.stderr),
                exit_code=result.returncode,
                artifacts=artifacts,
                execution_time_sec=execution_time,
                parsed_findings=parsed_findings if parsed_findings else None,
            )

        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False, stdout="", stderr="commix timed out",
                exit_code=124, artifacts=[], execution_time_sec=0.0,
                error_message="Timeout"
            )
        except Exception as e:
            return ToolResult(
                success=False, stdout="", stderr=str(e),
                exit_code=1, artifacts=[], execution_time_sec=0.0,
                error_message=str(e)
            )
