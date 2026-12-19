"""
Gau (GetAllUrls) Runner - URL discovery from multiple sources

Gau fetches known URLs from AlienVault's Open Threat Exchange, the
Wayback Machine, Common Crawl, and URLScan.

Safety Controls:
- Tier A (passive OSINT)
- Max runtime: 5 minutes
- No active scanning
"""
import logging
import asyncio
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

from .base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)


@dataclass
class GauConfig:
    """Gau configuration."""
    domain: str
    providers: List[str] = None  # wayback, commoncrawl, otx, urlscan
    timeout: int = 300  # 5 minutes max
    include_subs: bool = True


class GauRunner(BaseTool):
    """
    Gau (GetAllUrls) - Fetch known URLs from archives.

    Data Sources:
    - Wayback Machine (Internet Archive)
    - Common Crawl
    - AlienVault OTX (Open Threat Exchange)
    - URLScan.io

    Capabilities:
    - Historical URL discovery
    - Subdomain enumeration
    - Parameter discovery
    - Endpoint enumeration

    Safety: 100% passive, no active scanning
    """

    ALLOWED_FLAGS = {
        "--blacklist",
        "--fc", "--from",
        "--fp", "--providers",
        "--ft", "--to",
        "--json",
        "--mc",
        "--mt",
        "--o", "--output",
        "--retries",
        "--subs",
        "--threads",
        "--timeout",
        "--verbose",
    }

    async def execute(
        self,
        domain: str,
        providers: Optional[List[str]] = None,
        include_subs: bool = True,
        output_format: str = "text",
        threads: int = 5,
        custom_flags: Optional[Dict[str, str]] = None,
        **kwargs
    ) -> ToolResult:
        """
        Execute Gau.

        Args:
            domain: Target domain
            providers: Data sources (wayback, commoncrawl, otx, urlscan)
            include_subs: Include subdomains
            output_format: Output format (text or json)
            threads: Number of threads (default 5)
            custom_flags: Additional flags

        Returns:
            ToolResult with discovered URLs
        """
        logger.info(f"Gau starting: {domain}")

        # Build command
        cmd = ["gau"]

        # Add providers
        if providers:
            cmd.extend(["--providers", ",".join(providers)])

        # Add threading
        cmd.extend(["--threads", str(threads)])

        # Add subs
        if include_subs:
            cmd.append("--subs")

        # Add output format
        if output_format == "json":
            cmd.append("--json")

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

        # Add domain last
        cmd.append(domain)

        # Execute with timeout
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )

            stdout, stderr = await asyncio.wait_for(
                proc.communicate(),
                timeout=300  # 5 minute max
            )

            stdout_str = stdout.decode("utf-8", errors="replace")
            stderr_str = stderr.decode("utf-8", errors="replace")

            # Parse URLs
            discovered_urls = [line.strip() for line in stdout_str.split("\n") if line.strip()]

            # Extract parameters
            urls_with_params = [u for u in discovered_urls if "?" in u]
            unique_params = set()
            for url in urls_with_params:
                if "?" in url:
                    params = url.split("?")[1].split("&")
                    for param in params:
                        if "=" in param:
                            unique_params.add(param.split("=")[0])

            # Extract file extensions
            extensions = set()
            for url in discovered_urls:
                if "." in url.split("/")[-1]:
                    ext = url.split("/")[-1].split(".")[-1].split("?")[0]
                    extensions.add(ext)

            evidence = {
                "tool": "gau",
                "domain": domain,
                "urls_found": len(discovered_urls),
                "urls_with_params": len(urls_with_params),
                "unique_params": list(unique_params)[:100],
                "file_extensions": list(extensions)[:50],
                "discovered_urls": discovered_urls[:100],  # First 100
                "command": " ".join(cmd[:8]) + "..."
            }

            logger.info(
                f"Gau completed: {len(discovered_urls)} URLs, "
                f"{len(unique_params)} unique params"
            )

            return ToolResult(
                stdout=stdout_str,
                stderr=stderr_str,
                exit_code=proc.returncode or 0,
                evidence=evidence
            )

        except asyncio.TimeoutError:
            logger.warning(f"Gau timeout after 5 minutes: {domain}")
            return ToolResult(
                stdout="",
                stderr="Gau timed out after 5 minutes",
                exit_code=1,
                evidence={"error": "Timeout", "domain": domain}
            )

        except Exception as e:
            logger.exception(f"Gau execution failed: {e}")
            return ToolResult(
                stdout="",
                stderr=f"Gau execution error: {str(e)}",
                exit_code=1,
                evidence={"error": str(e), "domain": domain}
            )
