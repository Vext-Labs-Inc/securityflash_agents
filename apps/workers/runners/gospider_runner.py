"""
gospider web spider runner.

SAFE: Passive crawling with JavaScript parsing.
"""
import subprocess
import shutil
import time
from typing import Dict, Any
from .base import BaseRunner, ToolResult


class GospiderRunner(BaseRunner):
    """gospider web spider."""

    def __init__(self):
        super().__init__(
            tool_name="gospider",
            max_runtime_sec=0,  # Unlimited
            output_cap_kb=500
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute gospider crawl.

        Expected action_json:
        {
            "tool": "gospider",
            "arguments": {
                "target": "https://example.com",
                "depth": 2
            },
            "target": "https://example.com"
        }
        """
        if not shutil.which("gospider"):
            return ToolResult(
                success=False,
                stdout="",
                stderr="gospider is not installed in this container",
                exit_code=127,
                artifacts=[],
                execution_time_sec=0.0,
                error_message="gospider not installed"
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
            depth = args.get("depth", 2)

            # Build gospider command
            cmd = [
                "gospider",
                "-s", target,
                "-d", str(depth),
                "-c", "5",  # Concurrent requests
                "-t", "5",  # Threads
                "--timeout", "10",
                "-q",  # Quiet mode
                "--js"  # Parse JavaScript files
            ]

            start_time = time.time()

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.effective_timeout
            )

            execution_time = time.time() - start_time

            # Parse discovered URLs/endpoints
            lines = result.stdout.strip().split("\n")
            urls = [line.strip() for line in lines if line.strip() and not line.startswith("[")]

            summary = f"""gospider Web Spider Results
Target: {target}
Depth: {depth}
Discovered Items: {len(urls)}
Command: {' '.join(cmd)}
Execution Time: {execution_time:.2f}s
Exit Code: {result.returncode}

Output:
{result.stdout[:5000]}
{"[...truncated]" if len(result.stdout) > 5000 else ""}
"""

            artifacts = [
                self._create_artifact(
                    filename="gospider_output.txt",
                    content=result.stdout,
                    mime_type="text/plain"
                ),
                self._create_artifact(
                    filename="gospider_summary.txt",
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
                stderr=f"gospider timed out after {self.max_runtime_sec} seconds",
                exit_code=124,
                artifacts=[],
                execution_time_sec=self.max_runtime_sec,
                error_message="Timeout"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"Error executing gospider: {str(e)}",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message=str(e)
            )
