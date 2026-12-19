"""
ParamSpider Runner - Parameter mining from web archives

ParamSpider mines parameters from web archives (Wayback Machine).
"""
import logging
import asyncio
from typing import Dict, Any, Optional, List

from .base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class ParamSpiderRunner(BaseTool):
    """ParamSpider - Parameter discovery from web archives."""

    ALLOWED_FLAGS = {
        "-d", "--domain", "-l", "--level", "-e", "--exclude",
        "-o", "--output", "-p", "--placeholder", "-s", "--subs",
    }

    async def execute(
        self,
        domain: str,
        level: str = "high",
        include_subs: bool = False,
        custom_flags: Optional[Dict[str, str]] = None,
        **kwargs
    ) -> ToolResult:
        """Execute ParamSpider."""
        logger.info(f"ParamSpider starting: {domain}")

        cmd = [
            "paramspider",
            "-d", domain,
            "-l", level,
        ]

        if include_subs:
            cmd.append("-s")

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

            # Parse URLs with parameters
            urls = [line.strip() for line in stdout_str.split("\n") if line.strip() and "?" in line]

            # Extract unique parameters
            params = set()
            for url in urls:
                if "?" in url:
                    for param in url.split("?")[1].split("&"):
                        if "=" in param:
                            params.add(param.split("=")[0])

            evidence = {
                "tool": "paramspider",
                "domain": domain,
                "urls_with_params": len(urls),
                "unique_params": len(params),
                "urls": urls[:100],
                "params": list(params)[:100],
                "command": " ".join(cmd)
            }

            logger.info(f"ParamSpider completed: {len(urls)} URLs, {len(params)} params")

            return ToolResult(
                stdout=stdout_str,
                stderr=stderr_str,
                exit_code=proc.returncode or 0,
                evidence=evidence
            )

        except asyncio.TimeoutError:
            logger.warning(f"ParamSpider timeout: {domain}")
            return ToolResult(
                stdout="", stderr="ParamSpider timed out",
                exit_code=1, evidence={"error": "Timeout", "domain": domain}
            )
        except Exception as e:
            logger.exception(f"ParamSpider failed: {e}")
            return ToolResult(
                stdout="", stderr=f"ParamSpider error: {str(e)}",
                exit_code=1, evidence={"error": str(e), "domain": domain}
            )
