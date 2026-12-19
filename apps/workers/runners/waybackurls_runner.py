"""
waybackurls Wayback Machine URL fetcher runner.

SAFE: Passive URL enumeration from Wayback Machine.
"""
import subprocess
import shutil
import time
from typing import Dict, Any
from .base import BaseRunner, ToolResult


class WaybackurlsRunner(BaseRunner):
    """waybackurls Wayback Machine URL fetcher."""

    def __init__(self):
        super().__init__(
            tool_name="waybackurls",
            max_runtime_sec=0,  # Unlimited
            output_cap_kb=500
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute waybackurls URL enumeration.

        Expected action_json:
        {
            "tool": "waybackurls",
            "arguments": {
                "target": "example.com"
            },
            "target": "example.com"
        }
        """
        if not shutil.which("waybackurls"):
            return ToolResult(
                success=False,
                stdout="",
                stderr="waybackurls is not installed in this container",
                exit_code=127,
                artifacts=[],
                execution_time_sec=0.0,
                error_message="waybackurls not installed"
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

            # Remove protocol if present
            target = target.replace("https://", "").replace("http://", "").split("/")[0]

            start_time = time.time()

            # waybackurls reads domains from stdin
            result = subprocess.run(
                ["waybackurls"],
                input=target,
                capture_output=True,
                text=True,
                timeout=self.effective_timeout
            )

            execution_time = time.time() - start_time

            # Parse discovered URLs
            urls = [line.strip() for line in result.stdout.strip().split("\n") if line.strip()]

            summary = f"""waybackurls Results
Target: {target}
URLs Found: {len(urls)}
Command: echo "{target}" | waybackurls
Execution Time: {execution_time:.2f}s
Exit Code: {result.returncode}

Sample URLs:
{chr(10).join(urls[:50])}
{"[...truncated, " + str(len(urls) - 50) + " more URLs]" if len(urls) > 50 else ""}
"""

            artifacts = [
                self._create_artifact(
                    filename="waybackurls_urls.txt",
                    content="\n".join(urls),
                    mime_type="text/plain"
                ),
                self._create_artifact(
                    filename="waybackurls_summary.txt",
                    content=summary,
                    mime_type="text/plain"
                )
            ]

            return ToolResult(
                success=result.returncode == 0 or len(urls) > 0,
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
                stderr=f"waybackurls timed out after {self.max_runtime_sec} seconds",
                exit_code=124,
                artifacts=[],
                execution_time_sec=self.max_runtime_sec,
                error_message="Timeout"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"Error executing waybackurls: {str(e)}",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message=str(e)
            )
