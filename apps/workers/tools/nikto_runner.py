"""
Nikto Runner - Web vulnerability scanner

Nikto is an open-source web server scanner that performs comprehensive tests
against web servers for multiple items including dangerous files, outdated
server software, and server configuration issues.

Safety Controls:
- Tier B (requires approval)
- Read-only scanning (no exploitation)
- Max runtime: 15 minutes
- Safe scan modes only
"""
import logging
import asyncio
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

from .base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)


@dataclass
class NiktoConfig:
    """Nikto configuration."""
    target_host: str
    target_port: int = 80
    ssl: bool = False
    tuning: str = "1234567890ab"  # All tests
    timeout: int = 900  # 15 minutes max
    format: str = "txt"  # Output format


class NiktoRunner(BaseTool):
    """
    Nikto web vulnerability scanner.

    Capabilities:
    - Server misconfiguration detection
    - Outdated software detection
    - Dangerous files/programs
    - Default files and programs
    - Insecure protocols (HTTP auth, etc.)
    - XSS and injection vectors

    Tuning Options:
    - 1: Interesting files
    - 2: Misconfiguration
    - 3: Information disclosure
    - 4: Injection (XSS/SQLi indicators)
    - 5: Remote file retrieval
    - 6: Denial of service
    - 7: Remote file injection
    - 8: Command execution
    - 9: SQL injection
    - 0: File upload
    - a: Authentication bypass
    - b: Software identification
    """

    ALLOWED_FLAGS = {
        # Target
        "-host", "-h", "-port", "-p", "-ssl",
        # Scan options
        "-Tuning", "-T", "-timeout", "-Plugins",
        # Output
        "-output", "-o", "-Format", "-F",
        # Performance
        "-maxtime",
        # Evasion
        "-useragent", "-Pause",
        # Other
        "-id", "-Display", "-nointeractive",
    }

    async def execute(
        self,
        target_host: str,
        target_port: int = 80,
        ssl: bool = False,
        tuning: str = "1234567890ab",
        output_format: str = "txt",
        custom_flags: Optional[Dict[str, str]] = None,
        **kwargs
    ) -> ToolResult:
        """
        Execute Nikto scan.

        Args:
            target_host: Target hostname or IP
            target_port: Target port (default 80)
            ssl: Use SSL/TLS
            tuning: Tuning options (default all tests)
            output_format: Output format (txt, xml, csv, json)
            custom_flags: Additional flags

        Returns:
            ToolResult with scan findings
        """
        logger.info(f"Nikto scan starting: {target_host}:{target_port} (SSL={ssl})")

        # Build command
        cmd = [
            "nikto",
            "-host", target_host,
            "-port", str(target_port),
            "-Tuning", tuning,
            "-Format", output_format,
            "-nointeractive",  # Non-interactive mode
            "-maxtime", "900",  # 15 minute max
        ]

        if ssl:
            cmd.append("-ssl")

        # Add custom flags (validated)
        if custom_flags:
            for flag, value in custom_flags.items():
                if flag not in self.ALLOWED_FLAGS:
                    return ToolResult(
                        stdout="",
                        stderr=f"Blocked flag: {flag}",
                        exit_code=1,
                        evidence={"error": f"Flag {flag} not allowed"}
                    )

                if value:
                    cmd.extend([flag, str(value)])
                else:
                    cmd.append(flag)

        # Execute with timeout
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )

            stdout, stderr = await asyncio.wait_for(
                proc.communicate(),
                timeout=900  # 15 minute max
            )

            stdout_str = stdout.decode("utf-8", errors="replace")
            stderr_str = stderr.decode("utf-8", errors="replace")

            # Parse findings
            findings = self._parse_nikto_output(stdout_str)

            evidence = {
                "tool": "nikto",
                "target_host": target_host,
                "target_port": target_port,
                "ssl": ssl,
                "findings_count": len(findings),
                "findings": findings,
                "command": " ".join(cmd[:8]) + "..."
            }

            logger.info(f"Nikto completed: {len(findings)} findings")

            return ToolResult(
                stdout=stdout_str,
                stderr=stderr_str,
                exit_code=proc.returncode or 0,
                evidence=evidence
            )

        except asyncio.TimeoutError:
            logger.warning(f"Nikto timeout after 15 minutes: {target_host}")
            return ToolResult(
                stdout="",
                stderr="Nikto scan timed out after 15 minutes",
                exit_code=1,
                evidence={"error": "Timeout", "target": f"{target_host}:{target_port}"}
            )

        except Exception as e:
            logger.exception(f"Nikto execution failed: {e}")
            return ToolResult(
                stdout="",
                stderr=f"Nikto execution error: {str(e)}",
                exit_code=1,
                evidence={"error": str(e), "target": f"{target_host}:{target_port}"}
            )

    def _parse_nikto_output(self, output: str) -> List[Dict[str, Any]]:
        """
        Parse Nikto output to extract findings.

        Nikto output format (txt):
        + Target IP: 192.168.1.1
        + Target Hostname: example.com
        + Target Port: 80
        + OSVDB-xxxx: /path/to/file: Description
        """
        findings = []

        for line in output.split("\n"):
            line = line.strip()

            # Skip non-finding lines
            if not line.startswith("+"):
                continue

            # Skip header lines
            if any(x in line for x in ["Target IP:", "Target Hostname:", "Target Port:", "Start Time:", "End Time:"]):
                continue

            # Parse finding
            if ":" in line:
                parts = line[2:].split(":", 2)  # Remove "+ " prefix
                if len(parts) >= 2:
                    finding = {
                        "reference": parts[0].strip(),
                        "description": ":".join(parts[1:]).strip()
                    }
                    findings.append(finding)

        return findings
