"""
Amass runner for subdomain enumeration.

Runs amass in passive mode to avoid active probing.
Gracefully fails if amass CLI not installed.
"""
import json
import shutil
import subprocess
import time
from typing import Dict, Any

from .base import BaseRunner, ToolResult


class AmassRunner(BaseRunner):
    """Amass for subdomain enumeration (passive)."""

    def __init__(self):
        super().__init__(
            tool_name="amass",
            max_runtime_sec=0,  # Unlimited
            output_cap_kb=200
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute amass enumeration.

        Expected action_json:
        {
            "tool": "amass",
            "arguments": {"domain": "example.com"},
            "target": "example.com"
        }
        """
        if not shutil.which("amass"):
            return ToolResult(
                success=False,
                stdout="",
                stderr="amass is not installed in this container",
                exit_code=127,
                artifacts=[
                    self._create_artifact(
                        filename="amass_error.txt",
                        content="Tool unavailable: amass is not installed.",
                        mime_type="text/plain"
                    )
                ],
                execution_time_sec=0.0,
                error_message="amass not installed"
            )

        domain = action_json.get("target") or action_json.get("arguments", {}).get("domain")
        if not domain:
            return ToolResult(
                success=False,
                stdout="",
                stderr="No domain provided",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message="Missing domain"
            )

        cmd = ["amass", "enum", "-d", domain, "-passive"]

        start_time = time.time()
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=self.effective_timeout
        )
        execution_time = time.time() - start_time

        # Parse subdomains from stdout
        subdomains = []
        for line in result.stdout.strip().split("\n"):
            line = line.strip()
            if not line:
                continue
            if line.endswith(domain) or line == domain:
                subdomains.append(line)

        output = f"""Amass Results
Domain: {domain}
Subdomains Found: {len(subdomains)}
Execution Time: {execution_time:.2f}s
"""

        artifacts = [
            self._create_artifact(
                filename="amass_results.json",
                content=json.dumps({"domain": domain, "subdomains": subdomains, "count": len(subdomains)}, indent=2),
                mime_type="application/json"
            ),
            self._create_artifact(
                filename="amass_subdomains.txt",
                content="\n".join(subdomains),
                mime_type="text/plain"
            ),
        ]

        return ToolResult(
            success=result.returncode == 0,
            stdout=self._cap_output(result.stdout),
            stderr=self._cap_output(result.stderr),
            exit_code=result.returncode,
            artifacts=artifacts,
            execution_time_sec=execution_time,
            error_message=None if result.returncode == 0 else "amass execution failed",
        )
