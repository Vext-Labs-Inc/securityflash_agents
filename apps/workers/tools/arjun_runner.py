"""
Arjun Runner - HTTP parameter discovery

Arjun can find query parameters for URL endpoints by brute-forcing
or analyzing JavaScript files.
"""
import logging
import asyncio
from typing import Dict, Any, Optional, List
import json

from .base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class ArjunRunner(BaseTool):
    """Arjun - HTTP parameter discovery tool."""

    ALLOWED_FLAGS = {
        "-u", "--url", "-oJ", "-m", "--methods",
        "-d", "--delay", "-t", "--threads", "-w", "--wordlist",
        "--passive", "--stable", "--include",
    }

    async def execute(
        self,
        url: str,
        methods: str = "GET",
        passive: bool = True,
        threads: int = 5,
        custom_flags: Optional[Dict[str, str]] = None,
        **kwargs
    ) -> ToolResult:
        """Execute Arjun parameter discovery."""
        logger.info(f"Arjun starting: {url}")

        cmd = [
            "arjun",
            "-u", url,
            "-m", methods,
            "-t", str(threads),
            "-oJ", "-",  # JSON output to stdout
        ]

        if passive:
            cmd.append("--passive")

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

            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=600)
            stdout_str = stdout.decode("utf-8", errors="replace")
            stderr_str = stderr.decode("utf-8", errors="replace")

            # Parse JSON output
            parameters = []
            try:
                data = json.loads(stdout_str)
                if isinstance(data, dict):
                    parameters = data.get("parameters", [])
                elif isinstance(data, list):
                    parameters = data
            except json.JSONDecodeError:
                pass

            evidence = {
                "tool": "arjun",
                "url": url,
                "parameters_found": len(parameters),
                "parameters": parameters[:100],
                "command": " ".join(cmd[:8]) + "..."
            }

            logger.info(f"Arjun completed: {len(parameters)} parameters found")

            return ToolResult(
                stdout=stdout_str,
                stderr=stderr_str,
                exit_code=proc.returncode or 0,
                evidence=evidence
            )

        except asyncio.TimeoutError:
            logger.warning(f"Arjun timeout: {url}")
            return ToolResult(
                stdout="", stderr="Arjun timed out after 10 minutes",
                exit_code=1, evidence={"error": "Timeout", "url": url}
            )
        except Exception as e:
            logger.exception(f"Arjun failed: {e}")
            return ToolResult(
                stdout="", stderr=f"Arjun error: {str(e)}",
                exit_code=1, evidence={"error": str(e), "url": url}
            )
