"""
Nikto web server scanner runner.

SAFE FLAGS: Default tuning, no dangerous plugins.
"""
import subprocess
import shutil
import time
from typing import Dict, Any
from .base import BaseRunner, ToolResult


class NiktoRunner(BaseRunner):
    """Nikto web server scanner with safety constraints."""

    def __init__(self):
        super().__init__(
            tool_name="nikto",
            max_runtime_sec=0,  # Unlimited
            output_cap_kb=500
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute nikto scan.

        Expected action_json:
        {
            "tool": "nikto",
            "arguments": {
                "target": "https://example.com",
                "port": 443
            },
            "target": "https://example.com"
        }
        """
        if not shutil.which("nikto"):
            return ToolResult(
                success=False,
                stdout="",
                stderr="nikto is not installed in this container",
                exit_code=127,
                artifacts=[],
                execution_time_sec=0.0,
                error_message="nikto not installed"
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
            port = args.get("port")

            # Build nikto command (no maxtime — let it run to completion)
            cmd = [
                "nikto",
                "-host", target,
                "-Tuning", "1234567890abc",  # All safe tuning options
                "-timeout", "10",
                "-nointeractive"
            ]

            if port:
                cmd.extend(["-port", str(port)])

            start_time = time.time()

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.effective_timeout
            )

            execution_time = time.time() - start_time

            summary = f"""Nikto Scan Results
Target: {target}
Command: {' '.join(cmd)}
Execution Time: {execution_time:.2f}s
Exit Code: {result.returncode}

Output:
{result.stdout}
"""

            artifacts = [
                self._create_artifact(
                    filename="nikto_results.txt",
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
                stderr=f"nikto scan timed out after {self.max_runtime_sec} seconds",
                exit_code=124,
                artifacts=[],
                execution_time_sec=self.max_runtime_sec,
                error_message="Timeout"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"Error executing nikto: {str(e)}",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message=str(e)
            )
