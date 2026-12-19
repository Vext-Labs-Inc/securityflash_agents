"""
SSLyze SSL/TLS configuration analyzer runner.

SAFE: Read-only SSL/TLS analysis, no exploitation.
"""
import subprocess
import shutil
import json
import time
from typing import Dict, Any
from .base import BaseRunner, ToolResult


class SslyzeRunner(BaseRunner):
    """SSLyze SSL/TLS analyzer."""

    def __init__(self):
        super().__init__(
            tool_name="sslyze",
            max_runtime_sec=0,  # Unlimited
            output_cap_kb=300
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute SSLyze scan.

        Expected action_json:
        {
            "tool": "sslyze",
            "arguments": {
                "target": "example.com:443"
            },
            "target": "example.com"
        }
        """
        if not shutil.which("sslyze"):
            return ToolResult(
                success=False,
                stdout="",
                stderr="sslyze is not installed in this container",
                exit_code=127,
                artifacts=[],
                execution_time_sec=0.0,
                error_message="sslyze not installed"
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
            if ":" not in target:
                target = f"{target}:443"

            # Build sslyze command (v6+ syntax: --regular removed, --json_out uses file path)
            cmd = [
                "sslyze",
                "--json_out", "/dev/stdout",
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

            # Try to parse JSON output
            scan_results = {}
            try:
                scan_results = json.loads(result.stdout)
            except json.JSONDecodeError:
                pass

            summary = f"""SSLyze SSL/TLS Analysis
Target: {target}
Command: {' '.join(cmd)}
Execution Time: {execution_time:.2f}s
Exit Code: {result.returncode}

Output:
{result.stdout}
"""

            artifacts = [
                self._create_artifact(
                    filename="sslyze_results.json",
                    content=json.dumps(scan_results, indent=2) if scan_results else result.stdout,
                    mime_type="application/json"
                ),
                self._create_artifact(
                    filename="sslyze_scan.txt",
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
                stderr=f"sslyze scan timed out after {self.max_runtime_sec} seconds",
                exit_code=124,
                artifacts=[],
                execution_time_sec=self.max_runtime_sec,
                error_message="Timeout"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"Error executing sslyze: {str(e)}",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message=str(e)
            )
