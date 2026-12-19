"""
TruffleHog secret detection runner.

Scans URLs, repos, and responses for leaked secrets, API keys,
credentials, and other sensitive data.
"""
import subprocess
import shutil
import time
from typing import Dict, Any
from .base import BaseRunner, ToolResult


class TrufflehogRunner(BaseRunner):
    """TruffleHog secret detector."""

    def __init__(self):
        super().__init__(
            tool_name="trufflehog",
            max_runtime_sec=0,
            output_cap_kb=500
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        if not shutil.which("trufflehog"):
            return ToolResult(
                success=False, stdout="", stderr="trufflehog not installed",
                exit_code=127, artifacts=[], execution_time_sec=0.0,
                error_message="trufflehog not installed"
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
            scan_type = args.get("scan_type", "filesystem")

            if scan_type == "git":
                cmd = ["trufflehog", "git", target, "--json", "--no-update"]
            elif scan_type == "filesystem":
                cmd = ["trufflehog", "filesystem", target, "--json", "--no-update"]
            else:
                cmd = ["trufflehog", "filesystem", target, "--json", "--no-update"]

            start_time = time.time()
            result = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=self.effective_timeout
            )
            execution_time = time.time() - start_time

            artifacts = [
                self._create_artifact("trufflehog_results.json", result.stdout, "application/json"),
            ]

            return ToolResult(
                success=True,
                stdout=self._cap_output(result.stdout),
                stderr=self._cap_output(result.stderr),
                exit_code=result.returncode,
                artifacts=artifacts,
                execution_time_sec=execution_time
            )

        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False, stdout="", stderr="trufflehog timed out",
                exit_code=124, artifacts=[], execution_time_sec=0.0,
                error_message="Timeout"
            )
        except Exception as e:
            return ToolResult(
                success=False, stdout="", stderr=str(e),
                exit_code=1, artifacts=[], execution_time_sec=0.0,
                error_message=str(e)
            )
