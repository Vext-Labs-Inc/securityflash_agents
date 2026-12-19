"""
testssl.sh SSL/TLS testing runner.

SAFE: Read-only SSL/TLS testing.
"""
import subprocess
import shutil
import time
from typing import Dict, Any
from .base import BaseRunner, ToolResult


class TestsslRunner(BaseRunner):
    """testssl.sh SSL/TLS tester."""

    def __init__(self):
        super().__init__(
            tool_name="testssl",
            max_runtime_sec=0,  # Unlimited
            output_cap_kb=500
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute testssl.sh scan.

        Expected action_json:
        {
            "tool": "testssl",
            "arguments": {
                "target": "example.com:443"
            },
            "target": "example.com"
        }
        """
        if not shutil.which("testssl"):
            return ToolResult(
                success=False,
                stdout="",
                stderr="testssl is not installed in this container",
                exit_code=127,
                artifacts=[],
                execution_time_sec=0.0,
                error_message="testssl not installed"
            )

        try:
            target = action_json.get("target") or action_json.get("arguments", {}).get("target")
            if not target:
                return ToolResult(
                    success=False,
                    stdout="",
                    stderr="No target provided",
                    exit_code=1,
                    artifacts=[],
                    execution_time_sec=0.0,
                    error_message="Missing target"
                )

            # Add port if not specified
            if ":" not in target and not target.startswith("http"):
                target = f"{target}:443"

            # Build testssl command
            cmd = [
                "testssl",
                "--quiet",
                "--color", "0",
                "--jsonfile", "/dev/stdout",
                target
            ]

            start_time = time.time()

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.effective_timeout
            )

            execution_time = time.time() - start_time

            summary = f"""testssl.sh SSL/TLS Test Results
Target: {target}
Command: {' '.join(cmd)}
Execution Time: {execution_time:.2f}s
Exit Code: {result.returncode}

Output:
{result.stdout}
"""

            artifacts = [
                self._create_artifact(
                    filename="testssl_results.txt",
                    content=summary,
                    mime_type="text/plain"
                )
            ]

            return ToolResult(
                success=result.returncode == 0,
                stdout=self._cap_output(result.stdout),
                stderr=self._cap_output(result.stderr),
                exit_code=result.returncode,
                artifacts=artifacts,
                execution_time_sec=execution_time
            )

        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"testssl scan timed out after {self.max_runtime_sec} seconds",
                exit_code=124,
                artifacts=[],
                execution_time_sec=self.max_runtime_sec,
                error_message="Timeout"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"Error executing testssl: {str(e)}",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message=str(e)
            )
