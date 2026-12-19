"""
SecretFinder JS secret extraction runner.

Extracts API keys, tokens, and secrets from JavaScript files.
"""
import subprocess
import time
from typing import Dict, Any
from .base import BaseRunner, ToolResult


class SecretfinderRunner(BaseRunner):
    """SecretFinder JS secret extractor."""

    def __init__(self):
        super().__init__(
            tool_name="secretfinder",
            max_runtime_sec=0,
            output_cap_kb=500
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        try:
            target = action_json.get("target") or action_json.get("arguments", {}).get("target")
            if not target:
                return ToolResult(
                    success=False, stdout="", stderr="No target",
                    exit_code=1, artifacts=[], execution_time_sec=0.0,
                    error_message="Missing target"
                )

            cmd = [
                "python3", "/opt/secretfinder/SecretFinder.py",
                "-i", target,
                "-o", "cli",
            ]

            start_time = time.time()
            result = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=self.effective_timeout
            )
            execution_time = time.time() - start_time

            artifacts = [
                self._create_artifact("secretfinder_results.txt", result.stdout, "text/plain"),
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
                success=False, stdout="", stderr="secretfinder timed out",
                exit_code=124, artifacts=[], execution_time_sec=0.0,
                error_message="Timeout"
            )
        except Exception as e:
            return ToolResult(
                success=False, stdout="", stderr=str(e),
                exit_code=1, artifacts=[], execution_time_sec=0.0,
                error_message=str(e)
            )
