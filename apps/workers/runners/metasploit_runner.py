"""
Metasploit Framework CLI runner using msfconsole -x.

Executes Metasploit modules in non-interactive mode for auxiliary scanning
and exploit verification. Only available on Kali-image agents.
"""
import re
import shutil
import subprocess
import time
from typing import Dict, Any, List

from .base import BaseRunner, ToolResult, get_subprocess_env

import logging

logger = logging.getLogger(__name__)

# Patterns indicating a successful finding
_VULN_PATTERNS = [
    r"\[\+\]",          # [+] success marker
    r"vulnerable",
    r"session \d+ opened",
    r"found",
    r"detected",
    r"allows",
]

# Blocked modules (safety: no destructive payloads)
_BLOCKED_MODULES = {
    "exploit/",        # Block generic exploit modules — use auxiliary/ only
}

# Allowed module prefixes
_ALLOWED_PREFIXES = [
    "auxiliary/scanner/",
    "auxiliary/gather/",
    "auxiliary/admin/",
    "auxiliary/analyze/",
    "auxiliary/fuzz/",
]


class MetasploitRunner(BaseRunner):
    """Metasploit Framework CLI runner using msfconsole -q -x."""

    def __init__(self):
        super().__init__(
            tool_name="metasploit",
            max_runtime_sec=0,  # Unlimited (effective_timeout → None)
            output_cap_kb=500,
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute a Metasploit module via msfconsole -q -x.

        Expected action_json:
        {
            "target": "10.0.1.50",
            "arguments": {
                "module": "auxiliary/scanner/http/http_version",
                "options": {"RHOSTS": "10.0.1.50", "RPORT": "8080"}
            }
        }
        """
        if not shutil.which("msfconsole"):
            return ToolResult(
                success=False,
                stdout="",
                stderr="msfconsole is not installed in this container (requires Kali image)",
                exit_code=127,
                artifacts=[],
                execution_time_sec=0.0,
                error_message="msfconsole not installed",
            )

        target = action_json.get("target", "")
        args = action_json.get("arguments", {})
        module = args.get("module", "")
        options = args.get("options", {})

        if not module:
            return ToolResult(
                success=False,
                stdout="",
                stderr="No module specified. Use arguments.module (e.g. auxiliary/scanner/http/http_version)",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message="Missing module",
            )

        # Safety: only allow auxiliary modules
        if not any(module.startswith(prefix) for prefix in _ALLOWED_PREFIXES):
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"Module '{module}' is not allowed. Only auxiliary/scanner/, auxiliary/gather/, auxiliary/admin/, auxiliary/analyze/, auxiliary/fuzz/ modules are permitted.",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message="Module not allowed",
            )

        # Build msfconsole -q -x command string
        # Set RHOSTS from target if not already in options
        if "RHOSTS" not in options and target:
            options["RHOSTS"] = target

        resource_commands = [f"use {module}"]
        for key, value in options.items():
            resource_commands.append(f"set {key} {value}")
        resource_commands.append("run")
        resource_commands.append("exit")

        msf_cmd = "; ".join(resource_commands)
        cmd = ["msfconsole", "-q", "-x", msf_cmd]

        logger.info("metasploit: running module %s against %s", module, target)

        try:
            start_time = time.time()
            env = get_subprocess_env(target)

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300,  # Hard 5-minute cap per module
                env=env,
            )

            execution_time = time.time() - start_time
            stdout = self._cap_output(result.stdout)
            stderr = self._cap_output(result.stderr)

            # Parse findings from output
            parsed_findings = self._parse_findings(stdout, module, target)

            artifacts = [
                self._create_artifact(
                    filename="metasploit_output.txt",
                    content=f"Module: {module}\nTarget: {target}\nOptions: {options}\n"
                            f"Command: {msf_cmd}\nExecution Time: {execution_time:.2f}s\n"
                            f"Exit Code: {result.returncode}\n\n{stdout}",
                    mime_type="text/plain",
                )
            ]

            return ToolResult(
                success=result.returncode == 0,
                stdout=stdout,
                stderr=stderr,
                exit_code=result.returncode,
                artifacts=artifacts,
                execution_time_sec=execution_time,
                parsed_findings=parsed_findings if parsed_findings else None,
            )

        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"msfconsole timed out after 300s running {module}",
                exit_code=124,
                artifacts=[],
                execution_time_sec=300.0,
                error_message="Timeout",
            )
        except Exception as e:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"Error executing msfconsole: {e}",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message=str(e),
            )

    def _parse_findings(self, stdout: str, module: str, target: str) -> List[Dict[str, Any]]:
        """Extract findings from msfconsole output."""
        findings = []
        combined = stdout.lower()

        for pattern in _VULN_PATTERNS:
            if re.search(pattern, combined):
                # Extract [+] lines as evidence
                evidence_lines = [
                    line.strip()
                    for line in stdout.splitlines()
                    if line.strip().startswith("[+]") or line.strip().startswith("[*]")
                ]
                if evidence_lines:
                    findings.append({
                        "title": f"Metasploit: {module} finding on {target}",
                        "description": "\n".join(evidence_lines[:10]),
                        "severity": "medium",
                        "tool": "metasploit",
                        "evidence": "\n".join(evidence_lines),
                    })
                break  # One finding per module run

        return findings
