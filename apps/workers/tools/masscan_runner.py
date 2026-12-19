"""
Masscan Runner - Ultra-fast port scanner

Masscan is the fastest port scanner, capable of scanning the entire
Internet in under 6 minutes. It transmits packets asynchronously and
can scan thousands of ports per second.

Safety Controls:
- Tier B (requires approval for large scans)
- Rate limiting enforced
- Max runtime: 10 minutes
- Scope validation required
"""
import logging
import asyncio
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
import re

from .base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)


@dataclass
class MasscanConfig:
    """Masscan configuration."""
    targets: List[str]  # IP addresses or ranges
    ports: str = "1-65535"  # Port range
    rate: int = 1000  # Packets per second
    timeout: int = 600  # 10 minutes max
    exclude_ports: Optional[str] = None


class MasscanRunner(BaseTool):
    """
    Masscan ultra-fast port scanner.

    Capabilities:
    - Scan entire networks in seconds
    - Asynchronous packet transmission
    - Banner grabbing
    - TCP, UDP, SCTP scanning
    - Output formats: list, json, xml

    Performance:
    - Default rate: 1,000 packets/sec (safe)
    - Max rate: 10,000 packets/sec (aggressive)
    - Can scan 65,535 ports in ~1 minute at 1000 pps

    Safety: Rate limited by default to avoid network disruption
    """

    ALLOWED_FLAGS = {
        # Target specification
        "-p", "--ports",
        # Scan options
        "--rate", "--max-rate",
        "--exclude-ports",
        # Banner grabbing
        "--banners",
        # Output
        "-oL", "-oJ", "-oX", "-oG",
        # Other
        "--wait", "--retries", "--adapter-ip", "--adapter-port",
    }

    # Blocked flags (dangerous operations)
    BLOCKED_FLAGS = {
        "--router-mac",  # Can cause routing issues
        "--adapter",  # Network adapter specification (security risk)
        "--resume",  # Resume from file (external file access)
        "--includefile",  # Include file (external file access)
        "--excludefile",  # Exclude file (external file access)
    }

    async def execute(
        self,
        targets: List[str],
        ports: str = "1-65535",
        rate: int = 1000,
        banners: bool = False,
        output_format: str = "list",
        custom_flags: Optional[Dict[str, str]] = None,
        **kwargs
    ) -> ToolResult:
        """
        Execute Masscan port scan.

        Args:
            targets: List of target IPs or CIDR ranges
            ports: Port specification (e.g., "80,443,8000-9000")
            rate: Packets per second (default 1000, max 10000)
            banners: Enable banner grabbing
            output_format: Output format (list, json, xml)
            custom_flags: Additional flags

        Returns:
            ToolResult with open ports
        """
        logger.info(f"Masscan starting: targets={len(targets)}, ports={ports}, rate={rate}")

        # Validate rate (prevent network flooding)
        if rate > 10000:
            return ToolResult(
                stdout="",
                stderr="Rate limited to 10,000 packets/sec maximum",
                exit_code=1,
                evidence={"error": "Rate too high"}
            )

        # Build command
        cmd = [
            "masscan",
            "-p", ports,
            "--rate", str(rate),
            "--wait", "3",  # Wait 3 seconds after scan
            "--retries", "1",
        ]

        # Add targets
        for target in targets:
            cmd.append(target)

        # Add banner grabbing
        if banners:
            cmd.append("--banners")

        # Add output format
        if output_format == "json":
            cmd.extend(["-oJ", "-"])  # Output to stdout
        elif output_format == "xml":
            cmd.extend(["-oX", "-"])
        elif output_format == "list":
            cmd.extend(["-oL", "-"])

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

                if flag in self.BLOCKED_FLAGS:
                    logger.warning(f"SECURITY: Blocked dangerous flag: {flag}")
                    return ToolResult(
                        stdout="",
                        stderr=f"Blocked dangerous flag: {flag}",
                        exit_code=1,
                        evidence={"error": f"Dangerous flag {flag} blocked"}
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
                timeout=600  # 10 minute max
            )

            stdout_str = stdout.decode("utf-8", errors="replace")
            stderr_str = stderr.decode("utf-8", errors="replace")

            # Parse results
            open_ports = self._parse_masscan_output(stdout_str, output_format)

            evidence = {
                "tool": "masscan",
                "targets": targets,
                "ports_scanned": ports,
                "rate_pps": rate,
                "open_ports_count": len(open_ports),
                "open_ports": open_ports[:100],  # Limit to first 100 for evidence
                "command": " ".join(cmd[:10]) + "..."
            }

            logger.info(f"Masscan completed: {len(open_ports)} open ports found")

            return ToolResult(
                stdout=stdout_str,
                stderr=stderr_str,
                exit_code=proc.returncode or 0,
                evidence=evidence
            )

        except asyncio.TimeoutError:
            logger.warning(f"Masscan timeout after 10 minutes")
            return ToolResult(
                stdout="",
                stderr="Masscan timed out after 10 minutes",
                exit_code=1,
                evidence={"error": "Timeout", "targets": targets}
            )

        except Exception as e:
            logger.exception(f"Masscan execution failed: {e}")
            return ToolResult(
                stdout="",
                stderr=f"Masscan execution error: {str(e)}",
                exit_code=1,
                evidence={"error": str(e), "targets": targets}
            )

    def _parse_masscan_output(self, output: str, format: str) -> List[Dict[str, Any]]:
        """
        Parse Masscan output to extract open ports.

        Masscan list format (-oL):
        open tcp 80 192.168.1.1 1234567890
        open tcp 443 192.168.1.1 1234567890
        """
        open_ports = []

        if format == "list":
            for line in output.split("\n"):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue

                # Parse: open tcp 80 192.168.1.1 1234567890
                match = re.match(r"open\s+(\w+)\s+(\d+)\s+([\d\.]+)\s+(\d+)", line)
                if match:
                    protocol, port, ip, timestamp = match.groups()
                    open_ports.append({
                        "protocol": protocol,
                        "port": int(port),
                        "ip": ip,
                        "timestamp": int(timestamp)
                    })

        elif format == "json":
            # Masscan JSON format is complex, just return raw for now
            import json
            try:
                data = json.loads(output)
                if isinstance(data, list):
                    open_ports = data
            except json.JSONDecodeError:
                pass

        return open_ports
