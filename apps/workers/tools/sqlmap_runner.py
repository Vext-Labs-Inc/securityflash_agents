"""
SQLMap Runner - SQL injection detection and exploitation

SQLMap is the most popular SQL injection tool for automated detection
and exploitation of SQL injection vulnerabilities.

Safety Controls:
- Tier B (requires approval for exploitation)
- Read-only by default (no --sql-shell, --os-shell)
- Max runtime: 10 minutes
- Output sanitization (no credentials in logs)
"""
import logging
import asyncio
import os
from typing import Dict, Any, Optional
from dataclasses import dataclass

from .base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)


@dataclass
class SQLMapConfig:
    """SQLMap configuration with safety controls."""
    target_url: str
    detection_level: int = 1  # 1-5, default 1 (safest)
    risk_level: int = 1  # 1-3, default 1 (safest)
    technique: str = "BEUSTQ"  # All techniques
    batch_mode: bool = True  # Non-interactive
    timeout: int = 600  # 10 minutes max
    threads: int = 1  # Conservative threading
    custom_params: Optional[Dict[str, str]] = None


class SQLMapRunner(BaseTool):
    """
    SQLMap runner with safety controls.

    Capabilities:
    - Automatic SQL injection detection
    - Database fingerprinting
    - Data extraction (read-only)
    - WAF/IPS detection

    Restrictions:
    - No shell commands (--sql-shell, --os-shell blocked)
    - No file operations (--file-write, --file-read blocked)
    - No privilege escalation attempts
    - Read-only database access
    """

    ALLOWED_FLAGS = {
        # Target specification
        "-u", "--url", "--data", "--cookie", "--headers",
        # Detection
        "-p", "--level", "--risk", "--technique", "--dbms",
        # Enumeration
        "-b", "--banner", "--current-user", "--current-db", "--is-dba",
        "--dbs", "--tables", "-D", "-T", "-C", "--dump", "--dump-all",
        # Performance
        "--threads", "--time-sec", "--timeout",
        # Output
        "--batch", "--flush-session", "--fresh-queries",
        # Evasion
        "--random-agent", "--tamper",
        # WAF detection
        "--identify-waf", "--check-waf",
    }

    BLOCKED_FLAGS = {
        # Shell access (DANGEROUS)
        "--sql-shell", "--os-shell", "--os-pwn", "--os-cmd", "--os-bof",
        # File operations (DANGEROUS)
        "--file-read", "--file-write", "--file-dest",
        # Registry access (DANGEROUS)
        "--reg-read", "--reg-add", "--reg-del", "--reg-key", "--reg-value",
        # Privilege escalation (DANGEROUS)
        "--priv-esc",
        # UDF injection (DANGEROUS)
        "--udf-inject",
    }

    # CTF mode: allow file-read and os-shell for flag extraction
    CTF_UNLOCKED_FLAGS = {"--file-read", "--os-shell", "--os-cmd"}

    async def execute(
        self,
        target_url: str,
        detection_level: int = 1,
        risk_level: int = 1,
        technique: str = "BEUSTQ",
        batch_mode: bool = True,
        exploitation_mode: bool = False,
        custom_flags: Optional[Dict[str, str]] = None,
        **kwargs
    ) -> ToolResult:
        """
        Execute SQLMap scan.

        Args:
            target_url: Target URL to scan
            detection_level: Detection level (1-5, default 1)
            risk_level: Risk level (1-3, default 1)
            technique: Injection techniques (BEUSTQ)
            batch_mode: Run in non-interactive mode
            exploitation_mode: When True, raises detection to level=3/risk=2
                and adds --dbs --banner to prove data access. Use in attack
                phases or when a prior signal suggests injection is present.
            custom_flags: Additional flags (validated against allowlist)

        Returns:
            ToolResult with scan results
        """
        # In exploitation mode, raise levels to prove exploitability
        if exploitation_mode:
            detection_level = max(detection_level, 3)
            risk_level = max(risk_level, 2)

        logger.info(f"SQLMap scan starting: {target_url} (level={detection_level}, risk={risk_level}, exploit={exploitation_mode})")

        # Validate detection/risk levels
        if detection_level < 1 or detection_level > 5:
            return ToolResult(
                stdout="",
                stderr="Invalid detection_level: must be 1-5",
                exit_code=1,
                evidence={"error": "Invalid detection_level"}
            )

        if risk_level < 1 or risk_level > 3:
            return ToolResult(
                stdout="",
                stderr="Invalid risk_level: must be 1-3",
                exit_code=1,
                evidence={"error": "Invalid risk_level"}
            )

        # Build command
        cmd = [
            "sqlmap",
            "-u", target_url,
            f"--level={detection_level}",
            f"--risk={risk_level}",
            f"--technique={technique}",
            "--batch",  # Always non-interactive
            "--random-agent",  # Evade basic detection
            "--threads=1",  # Conservative
            "--timeout=600",  # 10 minute max
            "--flush-session",  # Don't reuse old data
        ]

        # In exploitation mode, add enumeration flags to prove data access
        if exploitation_mode:
            cmd.extend([
                "--banner",       # Database version (proof of access)
                "--current-user", # Current DB user (proof of access)
                "--current-db",   # Current database name (proof of access)
                "--dbs",          # List databases (proof of exploitation)
            ])

        # Add custom flags (validated)
        if custom_flags:
            for flag, value in custom_flags.items():
                # Check if flag is allowed
                if flag not in self.ALLOWED_FLAGS:
                    return ToolResult(
                        stdout="",
                        stderr=f"Blocked flag: {flag}",
                        exit_code=1,
                        evidence={"error": f"Flag {flag} not allowed"}
                    )

                # Check if flag is explicitly blocked (CTF mode unlocks file-read/os-shell)
                _is_ctf = os.getenv("CTF_MODE", "").lower() in ("true", "1", "yes")
                if flag in self.BLOCKED_FLAGS:
                    if _is_ctf and flag in self.CTF_UNLOCKED_FLAGS:
                        logger.info("CTF mode: allowing %s for flag extraction", flag)
                    else:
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

            # Sanitize output (remove potential credentials)
            stdout_str = self._sanitize_output(stdout_str)
            stderr_str = self._sanitize_output(stderr_str)

            # Parse results
            vulnerable = "sqlmap identified the following injection" in stdout_str.lower()
            waf_detected = "identified WAF/IPS" in stdout_str.lower()

            evidence = {
                "tool": "sqlmap",
                "target_url": target_url,
                "detection_level": detection_level,
                "risk_level": risk_level,
                "vulnerable": vulnerable,
                "waf_detected": waf_detected,
                "command": " ".join(cmd[:5]) + "..."  # Don't log full command
            }

            logger.info(f"SQLMap completed: vulnerable={vulnerable}, waf={waf_detected}")

            return ToolResult(
                stdout=stdout_str,
                stderr=stderr_str,
                exit_code=proc.returncode or 0,
                evidence=evidence
            )

        except asyncio.TimeoutError:
            logger.warning(f"SQLMap timeout after 10 minutes: {target_url}")
            return ToolResult(
                stdout="",
                stderr="SQLMap scan timed out after 10 minutes",
                exit_code=1,
                evidence={"error": "Timeout", "target_url": target_url}
            )

        except Exception as e:
            logger.exception(f"SQLMap execution failed: {e}")
            return ToolResult(
                stdout="",
                stderr=f"SQLMap execution error: {str(e)}",
                exit_code=1,
                evidence={"error": str(e), "target_url": target_url}
            )

    def _sanitize_output(self, output: str) -> str:
        """
        Sanitize SQLMap output to remove credentials.

        SQLMap may dump database contents including passwords.
        This sanitizes output for safe logging.
        """
        # Replace common password patterns
        import re

        # Redact potential passwords in dumps
        output = re.sub(
            r"(password|passwd|pwd|pass)[\s:=]+([^\s,\n]+)",
            r"\1: [REDACTED]",
            output,
            flags=re.IGNORECASE
        )

        # Redact API keys
        output = re.sub(
            r"(api[_-]?key|apikey|token)[\s:=]+([^\s,\n]+)",
            r"\1: [REDACTED]",
            output,
            flags=re.IGNORECASE
        )

        # Redact email addresses (may contain sensitive data)
        output = re.sub(
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
            "[EMAIL_REDACTED]",
            output
        )

        return output
