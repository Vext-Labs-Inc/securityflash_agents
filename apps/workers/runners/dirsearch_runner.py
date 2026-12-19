"""
Dirsearch directory/file discovery runner.

SAFE: Rate limited, standard wordlists.
"""
import subprocess
import shutil
import json
import time
from typing import Dict, Any
from .base import BaseRunner, ToolResult


class DirsearchRunner(BaseRunner):
    """Dirsearch directory/file discovery."""

    def __init__(self):
        super().__init__(
            tool_name="dirsearch",
            max_runtime_sec=0,  # Unlimited
            output_cap_kb=500
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute dirsearch directory scan.

        Expected action_json:
        {
            "tool": "dirsearch",
            "arguments": {
                "target": "https://example.com",
                "extensions": "php,html,js"
            },
            "target": "https://example.com"
        }
        """
        if not shutil.which("dirsearch"):
            return ToolResult(
                success=False,
                stdout="",
                stderr="dirsearch is not installed in this container",
                exit_code=127,
                artifacts=[],
                execution_time_sec=0.0,
                error_message="dirsearch not installed"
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
            extensions = args.get("extensions", "php,html,js,txt")

            # Build dirsearch command
            cmd = [
                "dirsearch",
                "-u", target,
                "-e", extensions,
                "-t", "10",  # Threads
                "--timeout", "10",
                "--format", "json",
                "-o", "/dev/stdout",
                "-q"  # Quiet mode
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
            discovered = []
            try:
                data = json.loads(result.stdout)
                if isinstance(data, dict) and "results" in data:
                    discovered = data["results"]
            except json.JSONDecodeError:
                pass

            summary = f"""Dirsearch Results
Target: {target}
Extensions: {extensions}
Discovered Paths: {len(discovered)}
Command: {' '.join(cmd)}
Execution Time: {execution_time:.2f}s
Exit Code: {result.returncode}

Output:
{result.stdout[:5000]}
{"[...truncated]" if len(result.stdout) > 5000 else ""}
"""

            artifacts = [
                self._create_artifact(
                    filename="dirsearch_results.json",
                    content=result.stdout,
                    mime_type="application/json"
                ),
                self._create_artifact(
                    filename="dirsearch_summary.txt",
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
                stderr=f"dirsearch timed out after {self.max_runtime_sec} seconds",
                exit_code=124,
                artifacts=[],
                execution_time_sec=self.max_runtime_sec,
                error_message="Timeout"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"Error executing dirsearch: {str(e)}",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message=str(e)
            )
