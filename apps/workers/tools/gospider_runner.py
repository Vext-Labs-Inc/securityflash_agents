"""
Gospider Runner - Fast web spider written in Go

Gospider is a fast web spider optimized for penetration testing and bug hunting.
It crawls websites and extracts URLs, subdomains, JavaScript files, and more.
"""
import logging
import asyncio
from typing import Dict, Any, Optional, List
import json

from .base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class GospiderRunner(BaseTool):
    """
    Gospider fast web crawler.

    Features:
    - Concurrent crawling
    - JavaScript parsing
    - AWS S3 bucket detection
    - Form extraction
    - Subdomain discovery
    """

    ALLOWED_FLAGS = {
        "-s", "--site", "-d", "--depth", "-c", "--concurrent",
        "-t", "--timeout", "--subs", "--json", "--js",
        "-a", "--user-agent", "--no-redirect", "--include-subs",
        "-o", "--output", "-w", "--whitelist",
    }

    async def execute(
        self,
        url: str,
        depth: int = 2,
        concurrent: int = 5,
        parse_js: bool = True,
        include_subs: bool = False,
        custom_flags: Optional[Dict[str, str]] = None,
        **kwargs
    ) -> ToolResult:
        """Execute Gospider crawl."""
        logger.info(f"Gospider starting: {url}")

        cmd = [
            "gospider",
            "-s", url,
            "-d", str(depth),
            "-c", str(concurrent),
            "-t", "10",
            "--json",
        ]

        if parse_js:
            cmd.append("--js")

        if include_subs:
            cmd.append("--subs")

        if custom_flags:
            for flag, value in custom_flags.items():
                if flag not in self.ALLOWED_FLAGS:
                    return ToolResult(
                        stdout="", stderr=f"Blocked flag: {flag}",
                        exit_code=1, evidence={"error": f"Flag {flag} not allowed"}
                    )
                if value:
                    cmd.extend([flag, str(value)])
                else:
                    cmd.append(flag)

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )

            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=300)
            stdout_str = stdout.decode("utf-8", errors="replace")
            stderr_str = stderr.decode("utf-8", errors="replace")

            # Parse JSON output
            results = []
            for line in stdout_str.strip().split("\n"):
                if line:
                    try:
                        results.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass

            urls = [r.get("output") for r in results if r.get("output")]
            js_files = [u for u in urls if u and u.endswith(".js")]
            forms = [r for r in results if r.get("type") == "form"]

            evidence = {
                "tool": "gospider",
                "url": url,
                "urls_found": len(urls),
                "js_files": len(js_files),
                "forms_found": len(forms),
                "urls": urls[:100],
                "js_files": js_files[:50],
                "command": " ".join(cmd[:8]) + "..."
            }

            logger.info(f"Gospider completed: {len(urls)} URLs, {len(js_files)} JS files")

            return ToolResult(
                stdout=stdout_str,
                stderr=stderr_str,
                exit_code=proc.returncode or 0,
                evidence=evidence
            )

        except asyncio.TimeoutError:
            logger.warning(f"Gospider timeout: {url}")
            return ToolResult(
                stdout="", stderr="Gospider timed out after 5 minutes",
                exit_code=1, evidence={"error": "Timeout", "url": url}
            )
        except Exception as e:
            logger.exception(f"Gospider failed: {e}")
            return ToolResult(
                stdout="", stderr=f"Gospider error: {str(e)}",
                exit_code=1, evidence={"error": str(e), "url": url}
            )
