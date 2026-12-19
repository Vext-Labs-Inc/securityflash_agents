"""
Waybackurls Runner - Fetch URLs from Wayback Machine

Fetches all URLs for a domain from the Wayback Machine (Internet Archive).
"""
import logging
import asyncio
from typing import Dict, Any, Optional, List

from .base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class WaybackurlsRunner(BaseTool):
    """Waybackurls - Historical URL discovery from Internet Archive."""

    ALLOWED_FLAGS = {
        "--get-versions", "--no-subs", "--dates",
    }

    async def execute(
        self,
        domain: str,
        get_versions: bool = False,
        include_subs: bool = True,
        custom_flags: Optional[Dict[str, str]] = None,
        **kwargs
    ) -> ToolResult:
        """Execute waybackurls."""
        logger.info(f"Waybackurls starting: {domain}")

        cmd = ["waybackurls", domain]

        if get_versions:
            cmd.append("--get-versions")

        if not include_subs:
            cmd.append("--no-subs")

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

            urls = [line.strip() for line in stdout_str.split("\n") if line.strip()]

            # Extract parameters
            params = set()
            for url in urls:
                if "?" in url:
                    for param in url.split("?")[1].split("&"):
                        if "=" in param:
                            params.add(param.split("=")[0])

            evidence = {
                "tool": "waybackurls",
                "domain": domain,
                "urls_found": len(urls),
                "unique_params": len(params),
                "urls": urls[:100],
                "params": list(params)[:100],
                "command": " ".join(cmd)
            }

            logger.info(f"Waybackurls completed: {len(urls)} URLs")

            return ToolResult(
                stdout=stdout_str,
                stderr=stderr_str,
                exit_code=proc.returncode or 0,
                evidence=evidence
            )

        except asyncio.TimeoutError:
            logger.warning(f"Waybackurls timeout: {domain}")
            return ToolResult(
                stdout="", stderr="Waybackurls timed out",
                exit_code=1, evidence={"error": "Timeout", "domain": domain}
            )
        except Exception as e:
            logger.exception(f"Waybackurls failed: {e}")
            return ToolResult(
                stdout="", stderr=f"Waybackurls error: {str(e)}",
                exit_code=1, evidence={"error": str(e), "domain": domain}
            )
