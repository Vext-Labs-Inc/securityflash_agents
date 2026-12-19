"""
gau (GetAllUrls) archive URL fetching runner.

SAFE: Passive URL enumeration from web archives.
"""
import subprocess
import shutil
import time
from typing import Dict, Any
from .base import BaseRunner, ToolResult


class GauRunner(BaseRunner):
    """gau archive URL fetcher."""

    def __init__(self):
        super().__init__(
            tool_name="gau",
            max_runtime_sec=0,  # Unlimited
            output_cap_kb=500
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute gau URL enumeration.

        Expected action_json:
        {
            "tool": "gau",
            "arguments": {
                "target": "example.com"
            },
            "target": "example.com"
        }
        """
        if not shutil.which("gau"):
            return ToolResult(
                success=False,
                stdout="",
                stderr="gau is not installed in this container",
                exit_code=127,
                artifacts=[],
                execution_time_sec=0.0,
                error_message="gau not installed"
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

            # Build gau command
            cmd = [
                "gau",
                "--threads", "5",
                "--timeout", "30",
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

            # Parse discovered URLs
            urls = [line.strip() for line in result.stdout.strip().split("\n") if line.strip()]

            summary = f"""gau (GetAllUrls) Results
Target: {target}
URLs Found: {len(urls)}
Command: {' '.join(cmd)}
Execution Time: {execution_time:.2f}s
Exit Code: {result.returncode}

Sample URLs:
{chr(10).join(urls[:50])}
{"[...truncated, " + str(len(urls) - 50) + " more URLs]" if len(urls) > 50 else ""}
"""

            artifacts = [
                self._create_artifact(
                    filename="gau_urls.txt",
                    content="\n".join(urls),
                    mime_type="text/plain"
                ),
                self._create_artifact(
                    filename="gau_summary.txt",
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
                stderr=f"gau timed out after {self.max_runtime_sec} seconds",
                exit_code=124,
                artifacts=[],
                execution_time_sec=self.max_runtime_sec,
                error_message="Timeout"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"Error executing gau: {str(e)}",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message=str(e)
            )
