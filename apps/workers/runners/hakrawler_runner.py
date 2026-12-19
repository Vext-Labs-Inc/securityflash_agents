"""
hakrawler endpoint discovery runner.

SAFE: Passive crawling, link extraction.
"""
import subprocess
import shutil
import time
from typing import Dict, Any
from .base import BaseRunner, ToolResult


class HakrawlerRunner(BaseRunner):
    """hakrawler endpoint discovery."""

    def __init__(self):
        super().__init__(
            tool_name="hakrawler",
            max_runtime_sec=0,  # Unlimited
            output_cap_kb=300
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute hakrawler crawl.

        Expected action_json:
        {
            "tool": "hakrawler",
            "arguments": {
                "target": "https://example.com",
                "depth": 2
            },
            "target": "https://example.com"
        }
        """
        if not shutil.which("hakrawler"):
            return ToolResult(
                success=False,
                stdout="",
                stderr="hakrawler is not installed in this container",
                exit_code=127,
                artifacts=[],
                execution_time_sec=0.0,
                error_message="hakrawler not installed"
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

            # Build hakrawler command
            cmd = [
                "hakrawler",
                "-d", str(depth),
                "-t", "5",  # Threads
                "-timeout", "10"
            ]

            start_time = time.time()

            # hakrawler reads URLs from stdin
            result = subprocess.run(
                cmd,
                input=target,
                capture_output=True,
                text=True,
                timeout=self.effective_timeout
            )

            execution_time = time.time() - start_time

            # Parse discovered URLs
            urls = [line.strip() for line in result.stdout.strip().split("\n") if line.strip()]

            summary = f"""hakrawler Endpoint Discovery
Target: {target}
Depth: {depth}
Discovered URLs: {len(urls)}
Command: echo "{target}" | {' '.join(cmd)}
Execution Time: {execution_time:.2f}s
Exit Code: {result.returncode}

URLs Found:
{chr(10).join(urls[:100])}
{"[...truncated]" if len(urls) > 100 else ""}
"""

            artifacts = [
                self._create_artifact(
                    filename="hakrawler_urls.txt",
                    content="\n".join(urls),
                    mime_type="text/plain"
                ),
                self._create_artifact(
                    filename="hakrawler_summary.txt",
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
                stderr=f"hakrawler timed out after {self.max_runtime_sec} seconds",
                exit_code=124,
                artifacts=[],
                execution_time_sec=self.max_runtime_sec,
                error_message="Timeout"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"Error executing hakrawler: {str(e)}",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message=str(e)
            )
