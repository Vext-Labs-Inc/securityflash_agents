"""
Testssl.sh Runner - SSL/TLS security testing

testssl.sh is a comprehensive SSL/TLS testing tool that checks servers
for supported ciphers, protocol versions, and various vulnerabilities.

Safety Controls:
- Tier A (passive SSL/TLS analysis)
- Max runtime: 10 minutes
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
class TestSSLConfig:
    """testssl.sh configuration."""
    target: str
    port: int = 443
    timeout: int = 600
    severity: str = "LOW"  # LOW, MEDIUM, HIGH, CRITICAL


class TestSSLRunner(BaseTool):
    """
    testssl.sh SSL/TLS security tester.

    Capabilities:
    - Protocol support detection (SSL 2.0, 3.0, TLS 1.0-1.3)
    - Cipher suite enumeration
    - Vulnerability checks (Heartbleed, CCS Injection, POODLE, etc.)
    - Certificate validation
    - PFS (Perfect Forward Secrecy) support
    - HSTS, HPKP, OCSP stapling checks

    Vulnerability Detection:
    - Heartbleed (CVE-2014-0160)
    - CCS Injection (CVE-2014-0224)
    - Ticketbleed (CVE-2016-9244)
    - ROBOT attack
    - CRIME, BREACH
    - POODLE, SWEET32
    - FREAK, LOGJAM
    """

    ALLOWED_FLAGS = {
        # Test options
        "-e", "--each-cipher", "-E", "--cipher-per-proto",
        "-s", "--std", "-p", "--protocols", "-P", "--preference",
        "-S", "--server-defaults", "-x", "--single-cipher",
        # Vulnerability checks
        "-U", "--vulnerable", "-H", "--heartbleed",
        "-I", "--ccs-injection", "-T", "--ticketbleed",
        "-BB", "--breach", "-R", "--renegotiation",
        # Output
        "--json", "--jsonfile", "--csv", "--csvfile",
        "--severity", "--hints",
        # Performance
        "--fast", "--parallel",
        # Other
        "--sneaky", "--warnings",
    }

    async def execute(
        self,
        target: str,
        port: int = 443,
        check_vulnerabilities: bool = True,
        severity: str = "LOW",
        output_format: str = "json",
        custom_flags: Optional[Dict[str, str]] = None,
        **kwargs
    ) -> ToolResult:
        """
        Execute testssl.sh scan.

        Args:
            target: Target hostname or IP
            port: Target port (default 443)
            check_vulnerabilities: Check for vulnerabilities
            severity: Minimum severity to report (LOW, MEDIUM, HIGH, CRITICAL)
            output_format: Output format (json, csv)
            custom_flags: Additional flags

        Returns:
            ToolResult with SSL/TLS analysis
        """
        logger.info(f"testssl.sh starting: {target}:{port}")

        # Build target URL
        target_url = f"{target}:{port}"

        # Build command
        cmd = ["testssl.sh"]

        # Add vulnerability checks
        if check_vulnerabilities:
            cmd.append("-U")  # Check all vulnerabilities

        # Add severity filtering
        cmd.extend(["--severity", severity])

        # Add output format
        if output_format == "json":
            cmd.extend(["--jsonfile", "-"])  # Output to stdout

        # Add target
        cmd.append(target_url)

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

            # Parse JSON output
            findings = {}
            if output_format == "json":
                try:
                    # testssl.sh outputs JSON objects line by line
                    findings_list = []
                    for line in stdout_str.strip().split("\n"):
                        if line:
                            try:
                                finding = json.loads(line)
                                findings_list.append(finding)
                            except json.JSONDecodeError:
                                pass
                    findings = {"findings": findings_list}
                except Exception as e:
                    logger.warning(f"Failed to parse testssl.sh JSON: {e}")

            # Extract vulnerabilities
            vulnerabilities = self._extract_vulnerabilities(findings)
            protocols = self._extract_protocols(findings)
            cipher_suites = self._extract_cipher_suites(findings)

            evidence = {
                "tool": "testssl.sh",
                "target": target,
                "port": port,
                "vulnerabilities": vulnerabilities,
                "protocols": protocols,
                "cipher_suites": cipher_suites,
                "findings": findings,
                "command": " ".join(cmd[:6]) + "..."
            }

            logger.info(
                f"testssl.sh completed: {len(vulnerabilities)} vulnerabilities, "
                f"{len(protocols)} protocols"
            )

            return ToolResult(
                stdout=stdout_str,
                stderr=stderr_str,
                exit_code=proc.returncode or 0,
                evidence=evidence
            )

        except asyncio.TimeoutError:
            logger.warning(f"testssl.sh timeout after 10 minutes: {target}")
            return ToolResult(
                stdout="",
                stderr="testssl.sh timed out after 10 minutes",
                exit_code=1,
                evidence={"error": "Timeout", "target": f"{target}:{port}"}
            )

        except Exception as e:
            logger.exception(f"testssl.sh execution failed: {e}")
            return ToolResult(
                stdout="",
                stderr=f"testssl.sh execution error: {str(e)}",
                exit_code=1,
                evidence={"error": str(e), "target": f"{target}:{port}"}
            )

    def _extract_vulnerabilities(self, findings: Dict) -> List[Dict[str, Any]]:
        """Extract vulnerabilities from testssl.sh findings."""
        vulnerabilities = []

        for finding in findings.get("findings", []):
            if finding.get("id", "").startswith("vuln_") or finding.get("severity") in ["CRITICAL", "HIGH"]:
                vulnerabilities.append({
                    "id": finding.get("id"),
                    "finding": finding.get("finding"),
                    "severity": finding.get("severity"),
                    "cve": finding.get("cve"),
                    "cwe": finding.get("cwe"),
                })

        return vulnerabilities

    def _extract_protocols(self, findings: Dict) -> List[str]:
        """Extract supported protocols."""
        protocols = []

        for finding in findings.get("findings", []):
            if finding.get("id", "").startswith("protocol_"):
                if finding.get("finding") == "offered":
                    protocols.append(finding.get("id").replace("protocol_", ""))

        return protocols

    def _extract_cipher_suites(self, findings: Dict) -> List[str]:
        """Extract cipher suites."""
        cipher_suites = []

        for finding in findings.get("findings", []):
            if finding.get("id", "").startswith("cipher_"):
                cipher_suites.append(finding.get("id"))

        return cipher_suites[:50]  # Limit to first 50
