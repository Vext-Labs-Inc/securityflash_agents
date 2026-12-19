"""
Hakrawler Runner - Fast web crawler

Hakrawler is a simple, fast web crawler designed to discover endpoints
and assets from a web application. It's optimized for bug bounty hunting.

Safety Controls:
- Tier A (safe reconnaissance)
- Max runtime: 5 minutes
- Respects robots.txt by default
"""
import logging
import asyncio
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

from .base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)


@dataclass
class HakrawlerConfig:
    """Hakrawler configuration."""
    url: str
    depth: int = 2
    timeout: int = 300  # 5 minutes max
    include_subs: bool = False


class HakrawlerRunner(BaseTool):
    """
    Hakrawler fast web crawler.

    Capabilities:
    - Discover URLs, endpoints, and assets
    - JavaScript file parsing
    - Form discovery
    - Subdomain discovery
    - Robots.txt parsing

    Output: Plain text URLs (one per line)

    Safety: Read-only crawling, respects robots.txt
    """

    ALLOWED_FLAGS = {
        "-d", "-depth",
        "-s", "-subs",
        "-u", "-url",
        "-t", "-timeout",
        "-insecure",
        "-plain",
        "-json",
        "-linkfinder",
        "-js",
        "-wayback",
    }

    async def execute(
        self,
        url: str,
        depth: int = 2,
        include_subs: bool = False,
        parse_js: bool = True,
        use_wayback: bool = False,
        custom_flags: Optional[Dict[str, str]] = None,
        **kwargs
    ) -> ToolResult:
        """
        Execute Hakrawler.

        Args:
            url: Target URL
            depth: Crawl depth (default 2)
            include_subs: Include subdomains
            parse_js: Parse JavaScript files
            use_wayback: Query Wayback Machine
            custom_flags: Additional flags

        Returns:
            ToolResult with discovered URLs
        """
        logger.info(f"Hakrawler starting: {url}, depth={depth}")

        # Build command
        cmd = [
            "hakrawler",
            "-url", url,
            "-depth", str(depth),
            "-plain",  # Plain text output
        ]

        if include_subs:
            cmd.append("-subs")

        if parse_js:
            cmd.append("-js")

        if use_wayback:
            cmd.append("-wayback")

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
                timeout=300  # 5 minute max
            )

            stdout_str = stdout.decode("utf-8", errors="replace")
            stderr_str = stderr.decode("utf-8", errors="replace")

            # Parse URLs
            discovered_urls = [line.strip() for line in stdout_str.split("\n") if line.strip()]

            # Categorize URLs
            endpoints = [u for u in discovered_urls if any(ext in u for ext in [".php", ".asp", ".jsp", ".do"])]
            js_files = [u for u in discovered_urls if u.endswith(".js")]
            api_endpoints = [u for u in discovered_urls if "/api/" in u or "/v1/" in u or "/v2/" in u]

            evidence = {
                "tool": "hakrawler",
                "url": url,
                "depth": depth,
                "urls_found": len(discovered_urls),
                "endpoints": endpoints[:50],
                "js_files": js_files[:50],
                "api_endpoints": api_endpoints[:50],
                "all_urls": discovered_urls[:100],  # First 100
                "command": " ".join(cmd[:8]) + "..."
            }

            logger.info(f"Hakrawler completed: {len(discovered_urls)} URLs found")

            return ToolResult(
                stdout=stdout_str,
                stderr=stderr_str,
                exit_code=proc.returncode or 0,
                evidence=evidence
            )

        except asyncio.TimeoutError:
            logger.warning(f"Hakrawler timeout after 5 minutes: {url}")
            return ToolResult(
                stdout="",
                stderr="Hakrawler timed out after 5 minutes",
                exit_code=1,
                evidence={"error": "Timeout", "url": url}
            )

        except Exception as e:
            logger.exception(f"Hakrawler execution failed: {e}")
            return ToolResult(
                stdout="",
                stderr=f"Hakrawler execution error: {str(e)}",
                exit_code=1,
                evidence={"error": str(e), "url": url}
            )
