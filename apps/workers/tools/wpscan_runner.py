"""
WPScan Runner - WordPress security scanner

WPScan is a free, open-source security scanner for WordPress sites.
It enumerates themes, plugins, users, and checks for known vulnerabilities.

Safety Controls:
- Tier B (requires approval)
- Read-only enumeration (no exploitation)
- Max runtime: 10 minutes
- API token required for vulnerability data
"""
import logging
import asyncio
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
import json

from .base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)


@dataclass
class WPScanConfig:
    """WPScan configuration."""
    target_url: str
    api_token: Optional[str] = None
    enumerate: str = "vp,vt,u"  # Vulnerable plugins, themes, users
    timeout: int = 600  # 10 minutes max
    format: str = "json"


class WPScanRunner(BaseTool):
    """
    WPScan WordPress security scanner.

    Capabilities:
    - WordPress version detection
    - Theme enumeration and vulnerability checks
    - Plugin enumeration and vulnerability checks
    - User enumeration
    - Weak password detection (passive)
    - Security headers analysis
    - XML-RPC detection

    Enumeration Options:
    - vp: Vulnerable plugins
    - ap: All plugins
    - p: Popular plugins
    - vt: Vulnerable themes
    - at: All themes
    - t: Popular themes
    - u: Users (user IDs 1-10)
    - m: Media IDs
    - cb: Config backups
    - dbe: Database exports
    """

    ALLOWED_FLAGS = {
        # Target
        "--url", "-u",
        # Enumeration
        "--enumerate", "-e",
        # Detection
        "--detection-mode", "--plugins-detection", "--themes-detection",
        # Performance
        "--max-threads", "--throttle", "--request-timeout",
        # Output
        "--output", "-o", "--format", "-f",
        # API
        "--api-token",
        # Other
        "--random-user-agent", "--user-agent", "--force", "--wp-content-dir", "--wp-plugins-dir",
        "--disable-tls-checks", "--ignore-main-redirect",
    }

    async def execute(
        self,
        target_url: str,
        api_token: Optional[str] = None,
        enumerate: str = "vp,vt,u",
        detection_mode: str = "mixed",
        output_format: str = "json",
        custom_flags: Optional[Dict[str, str]] = None,
        **kwargs
    ) -> ToolResult:
        """
        Execute WPScan.

        Args:
            target_url: Target WordPress URL
            api_token: WPScan API token (for vulnerability data)
            enumerate: Enumeration options (vp,vt,u,etc.)
            detection_mode: Detection mode (mixed, passive, aggressive)
            output_format: Output format (json, cli-no-color, cli)
            custom_flags: Additional flags

        Returns:
            ToolResult with scan findings
        """
        logger.info(f"WPScan starting: {target_url}")

        # Build command
        cmd = [
            "wpscan",
            "--url", target_url,
            "--enumerate", enumerate,
            "--detection-mode", detection_mode,
            "--format", output_format,
            "--random-user-agent",
            "--max-threads", "5",  # Conservative
            "--request-timeout", "60",
            "--force",  # Skip WordPress check if unsure
            "--ignore-main-redirect",  # Follow redirects
        ]

        # Add API token if provided
        if api_token:
            cmd.extend(["--api-token", api_token])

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
                timeout=600  # 10 minute max
            )

            stdout_str = stdout.decode("utf-8", errors="replace")
            stderr_str = stderr.decode("utf-8", errors="replace")

            # Parse JSON output if format is json
            findings = {}
            if output_format == "json":
                try:
                    findings = json.loads(stdout_str)
                except json.JSONDecodeError:
                    logger.warning("Failed to parse WPScan JSON output")

            # Extract key metrics
            evidence = {
                "tool": "wpscan",
                "target_url": target_url,
                "wordpress_detected": self._is_wordpress_detected(stdout_str, findings),
                "wp_version": self._extract_wp_version(findings),
                "vulnerable_plugins": self._count_vulnerable_plugins(findings),
                "vulnerable_themes": self._count_vulnerable_themes(findings),
                "users_found": self._count_users(findings),
                "findings": findings,
                "command": " ".join(cmd[:6]) + "..."
            }

            logger.info(
                f"WPScan completed: WP={evidence['wordpress_detected']}, "
                f"Plugins={evidence['vulnerable_plugins']}, "
                f"Themes={evidence['vulnerable_themes']}, "
                f"Users={evidence['users_found']}"
            )

            return ToolResult(
                stdout=stdout_str,
                stderr=stderr_str,
                exit_code=proc.returncode or 0,
                evidence=evidence
            )

        except asyncio.TimeoutError:
            logger.warning(f"WPScan timeout after 10 minutes: {target_url}")
            return ToolResult(
                stdout="",
                stderr="WPScan timed out after 10 minutes",
                exit_code=1,
                evidence={"error": "Timeout", "target_url": target_url}
            )

        except Exception as e:
            logger.exception(f"WPScan execution failed: {e}")
            return ToolResult(
                stdout="",
                stderr=f"WPScan execution error: {str(e)}",
                exit_code=1,
                evidence={"error": str(e), "target_url": target_url}
            )

    def _is_wordpress_detected(self, output: str, findings: Dict) -> bool:
        """Check if WordPress was detected."""
        if findings and "version" in findings:
            return True
        return "wordpress" in output.lower()

    def _extract_wp_version(self, findings: Dict) -> Optional[str]:
        """Extract WordPress version from findings."""
        if not findings:
            return None
        version_info = findings.get("version", {})
        return version_info.get("number")

    def _count_vulnerable_plugins(self, findings: Dict) -> int:
        """Count vulnerable plugins."""
        if not findings:
            return 0
        plugins = findings.get("plugins", {})
        return sum(1 for plugin in plugins.values() if plugin.get("vulnerabilities"))

    def _count_vulnerable_themes(self, findings: Dict) -> int:
        """Count vulnerable themes."""
        if not findings:
            return 0
        themes = findings.get("themes", {})
        return sum(1 for theme in themes.values() if theme.get("vulnerabilities"))

    def _count_users(self, findings: Dict) -> int:
        """Count enumerated users."""
        if not findings:
            return 0
        users = findings.get("users", {})
        return len(users)
