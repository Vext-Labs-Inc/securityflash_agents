"""
WPScan WordPress security scanner runner.

SAFE FLAGS: Enumeration only, no brute forcing.
"""
import subprocess
import shutil
import json
import time
from typing import Dict, Any
from .base import BaseRunner, ToolResult


class WpscanRunner(BaseRunner):
    """WPScan WordPress scanner with safety constraints."""

    def __init__(self):
        super().__init__(
            tool_name="wpscan",
            max_runtime_sec=0,  # Unlimited
            output_cap_kb=500
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute WPScan scan.

        Expected action_json:
        {
            "tool": "wpscan",
            "arguments": {
                "target": "https://example.com",
                "enumerate": "vp,vt,u"
            },
            "target": "https://example.com"
        }
        """
        if not shutil.which("wpscan"):
            return ToolResult(
                success=False,
                stdout="",
                stderr="wpscan is not installed in this container",
                exit_code=127,
                artifacts=[],
                execution_time_sec=0.0,
                error_message="wpscan not installed"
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

            args = action_json.get("arguments", {})
            enumerate = args.get("enumerate", "vp,vt,u")  # Vulnerable plugins, themes, users

            # Build wpscan command with SAFE defaults (enumeration only)
            cmd = [
                "wpscan",
                "--url", target,
                "--enumerate", enumerate,
                "--format", "json",
                "--no-banner",
                "--random-user-agent",
                "--connect-timeout", "30",
                "--request-timeout", "30",
                "--max-threads", "5"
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

            summary = f"""WPScan Results
Target: {target}
Command: {' '.join(cmd)}
Execution Time: {execution_time:.2f}s
Exit Code: {result.returncode}

Output:
{result.stdout}
"""

            artifacts = [
                self._create_artifact(
                    filename="wpscan_results.json",
                    content=json.dumps(scan_results, indent=2) if scan_results else result.stdout,
                    mime_type="application/json"
                ),
                self._create_artifact(
                    filename="wpscan_scan.txt",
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
                stderr=f"wpscan scan timed out after {self.max_runtime_sec} seconds",
                exit_code=124,
                artifacts=[],
                execution_time_sec=self.max_runtime_sec,
                error_message="Timeout"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"Error executing wpscan: {str(e)}",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message=str(e)
            )
