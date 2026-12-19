"""
Arjun HTTP parameter discovery runner.

SAFE: Parameter discovery only, no exploitation.
"""
import subprocess
import shutil
import json
import time
import tempfile
import os
from typing import Dict, Any
from .base import BaseRunner, ToolResult


class ArjunRunner(BaseRunner):
    """Arjun HTTP parameter discovery."""

    def __init__(self):
        super().__init__(
            tool_name="arjun",
            max_runtime_sec=0,  # Unlimited
            output_cap_kb=300
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute Arjun parameter discovery.

        Expected action_json:
        {
            "tool": "arjun",
            "arguments": {
                "target": "https://example.com/page",
                "method": "GET"
            },
            "target": "https://example.com/page"
        }
        """
        if not shutil.which("arjun"):
            return ToolResult(
                success=False,
                stdout="",
                stderr="arjun is not installed in this container",
                exit_code=127,
                artifacts=[],
                execution_time_sec=0.0,
                error_message="arjun not installed"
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
            method = args.get("method", "GET").upper()

            # Create temp file for JSON output
            with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tmp:
                output_file = tmp.name

            try:
                # Build arjun command
                cmd = [
                    "arjun",
                    "-u", target,
                    "-m", method,
                    "-t", "5",  # Threads
                    "-T", "20",  # Timeout per request
                    "-o", output_file  # JSON output file
                ]

                from .base import get_subprocess_env
                env = get_subprocess_env(target)

                start_time = time.time()

                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=self.effective_timeout,
                    env=env
                )

                execution_time = time.time() - start_time

                # Read JSON output from temp file
                params = []
                json_output = ""
                try:
                    if os.path.exists(output_file):
                        with open(output_file, 'r') as f:
                            json_output = f.read()
                        output = json.loads(json_output)
                        if isinstance(output, dict):
                            params = output.get(target, {}).get("params", [])
                except (json.JSONDecodeError, FileNotFoundError):
                    json_output = result.stdout
            finally:
                # Clean up temp file
                if os.path.exists(output_file):
                    os.unlink(output_file)

            summary = f"""Arjun Parameter Discovery Results
Target: {target}
Method: {method}
Parameters Found: {len(params)}
Command: {' '.join(cmd)}
Execution Time: {execution_time:.2f}s
Exit Code: {result.returncode}

Discovered Parameters:
{chr(10).join(params) if params else "None found"}

Raw Output:
{json_output or result.stdout}
"""

            artifacts = [
                self._create_artifact(
                    filename="arjun_results.json",
                    content=json_output or result.stdout,
                    mime_type="application/json"
                ),
                self._create_artifact(
                    filename="arjun_summary.txt",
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
                stderr=f"arjun timed out after {self.max_runtime_sec} seconds",
                exit_code=124,
                artifacts=[],
                execution_time_sec=self.max_runtime_sec,
                error_message="Timeout"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"Error executing arjun: {str(e)}",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message=str(e)
            )
