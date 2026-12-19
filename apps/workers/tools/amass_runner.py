"""
Amass Runner - Attack surface mapping and asset discovery

OWASP Amass is a comprehensive tool for network mapping and external
asset discovery using open source information gathering and active
reconnaissance techniques.

Safety Controls:
- Tier A (passive reconnaissance is safe)
- Tier B (active scanning requires approval)
- Max runtime: 20 minutes
- JSON output for parsing
"""
import logging
import asyncio
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
import json

from .base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)


@dataclass
class AmassConfig:
    """Amass configuration."""
    domain: str
    mode: str = "passive"  # passive or active
    timeout: int = 1200  # 20 minutes max
    max_dns_queries: int = 10000


class AmassRunner(BaseTool):
    """
    OWASP Amass attack surface mapper.

    Capabilities:
    - Subdomain enumeration (passive and active)
    - DNS resolution
    - ASN discovery
    - WHOIS lookups
    - Certificate transparency logs
    - Web archives
    - API integrations (VirusTotal, SecurityTrails, etc.)

    Modes:
    - intel: Collect OSINT on targets
    - enum: Enumerate subdomains (passive or active)
    - track: Track changes over time
    - db: Manage Amass database

    Safety: Passive mode is Tier A, active mode is Tier B
    """

    ALLOWED_FLAGS = {
        # Modes
        "intel", "enum", "track", "db",
        # Target specification
        "-d", "-df", "-src", "-include", "-exclude",
        # Enumeration
        "-active", "-passive", "-brute", "-min-for-recursive",
        "-max-dns-queries", "-max-depth",
        # Data sources
        "-srcdom", "-alts",
        # Performance
        "-timeout", "-max-depth",
        # Output
        "-o", "-dir", "-json", "-oA",
        # Other
        "-silent", "-config",
    }

    async def execute(
        self,
        domain: str,
        mode: str = "enum",
        active: bool = False,
        brute_force: bool = False,
        output_format: str = "json",
        max_dns_queries: int = 10000,
        custom_flags: Optional[Dict[str, str]] = None,
        **kwargs
    ) -> ToolResult:
        """
        Execute Amass scan.

        Args:
            domain: Target domain
            mode: Amass mode (intel, enum, track, db)
            active: Enable active scanning
            brute_force: Enable DNS brute forcing
            output_format: Output format (json, text)
            max_dns_queries: Max DNS queries
            custom_flags: Additional flags

        Returns:
            ToolResult with discovered assets
        """
        logger.info(f"Amass starting: domain={domain}, mode={mode}, active={active}")

        # Build command
        cmd = ["amass", mode]

        if mode == "enum":
            # Enumeration mode
            cmd.extend(["-d", domain])

            if active:
                cmd.append("-active")
            else:
                cmd.append("-passive")

            if brute_force and active:
                cmd.append("-brute")

            cmd.extend(["-max-dns-queries", str(max_dns_queries)])

        elif mode == "intel":
            # Intelligence gathering mode
            cmd.extend(["-d", domain])

        # Add output format
        if output_format == "json":
            cmd.append("-json")
            cmd.extend(["-o", "-"])  # Output to stdout

        cmd.append("-silent")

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
                timeout=1200  # 20 minute max
            )

            stdout_str = stdout.decode("utf-8", errors="replace")
            stderr_str = stderr.decode("utf-8", errors="replace")

            # Parse JSON output
            discovered_assets = []
            if output_format == "json":
                for line in stdout_str.strip().split("\n"):
                    if line:
                        try:
                            asset = json.loads(line)
                            discovered_assets.append(asset)
                        except json.JSONDecodeError:
                            logger.warning(f"Failed to parse Amass JSON: {line[:100]}")

            # Extract metrics
            subdomains = [a.get("name") for a in discovered_assets if a.get("name")]
            ip_addresses = []
            for asset in discovered_assets:
                if asset.get("addresses"):
                    ip_addresses.extend([addr.get("ip") for addr in asset["addresses"] if addr.get("ip")])

            evidence = {
                "tool": "amass",
                "domain": domain,
                "mode": mode,
                "active": active,
                "subdomains_found": len(set(subdomains)),
                "ip_addresses_found": len(set(ip_addresses)),
                "subdomains": list(set(subdomains))[:100],  # First 100
                "ip_addresses": list(set(ip_addresses))[:100],
                "assets": discovered_assets[:100],
                "command": " ".join(cmd[:8]) + "..."
            }

            logger.info(
                f"Amass completed: {len(set(subdomains))} subdomains, "
                f"{len(set(ip_addresses))} IPs"
            )

            return ToolResult(
                stdout=stdout_str,
                stderr=stderr_str,
                exit_code=proc.returncode or 0,
                evidence=evidence
            )

        except asyncio.TimeoutError:
            logger.warning(f"Amass timeout after 20 minutes: {domain}")
            return ToolResult(
                stdout="",
                stderr="Amass timed out after 20 minutes",
                exit_code=1,
                evidence={"error": "Timeout", "domain": domain}
            )

        except Exception as e:
            logger.exception(f"Amass execution failed: {e}")
            return ToolResult(
                stdout="",
                stderr=f"Amass execution error: {str(e)}",
                exit_code=1,
                evidence={"error": str(e), "domain": domain}
            )
