"""
Paramspider runner for parameter discovery.

Gracefully fails if paramspider CLI not installed.
"""
import shutil
import subprocess
import time
from typing import Dict, Any

from .base import BaseRunner, ToolResult


class ParamspiderRunner(BaseRunner):
    """Paramspider for parameterized URL discovery."""

    def __init__(self):
        super().__init__(
            tool_name="paramspider",
            max_runtime_sec=0,  # Unlimited
            output_cap_kb=200
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute paramspider.

        Expected action_json:
        {
            "tool": "paramspider",
            "arguments": {"target": "https://example.com"},
            "target": "https://example.com"
        }
        """
        if not shutil.which("paramspider"):
            return ToolResult(
                success=False,
                stdout="",
                stderr="paramspider is not installed in this container",
                exit_code=127,
                artifacts=[
                    self._create_artifact(
                        filename="paramspider_error.txt",
                        content="Tool unavailable: paramspider is not installed.",
                        mime_type="text/plain"
                    )
                ],
                execution_time_sec=0.0,
                error_message="paramspider not installed"
            )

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

        cmd = ["paramspider", "-d", target]

        start_time = time.time()
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=self.effective_timeout
        )
        execution_time = time.time() - start_time

        artifacts = [
            self._create_artifact(
                filename="paramspider_output.txt",
                content=result.stdout,
                mime_type="text/plain"
            )
        ]

        return ToolResult(
            success=result.returncode == 0,
            stdout=self._cap_output(result.stdout),
            stderr=self._cap_output(result.stderr),
            exit_code=result.returncode,
            artifacts=artifacts,
            execution_time_sec=execution_time,
            error_message=None if result.returncode == 0 else "paramspider execution failed",
        )
