"""
SSLyze Runner - SSL/TLS security scanner

SSLyze is a fast and powerful SSL/TLS scanning library used to analyze
the SSL/TLS configuration of servers by connecting to them.

Safety Controls:
- Tier A (safe reconnaissance)
- Read-only analysis (no exploitation)
- Max runtime: 5 minutes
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
class SSLyzeConfig:
    """SSLyze configuration."""
    target_host: str
    target_port: int = 443
    timeout: int = 300  # 5 minutes max
    format: str = "json"


class SSLyzeRunner(BaseTool):
    """
    SSLyze SSL/TLS security analyzer.

    Capabilities:
    - SSL/TLS protocol support detection
    - Cipher suite enumeration
    - Certificate validation
    - Vulnerability checks (Heartbleed, ROBOT, etc.)
    - OCSP stapling detection
    - Certificate transparency checks
    - Session resumption analysis
    - TLS 1.3 support detection

    Vulnerability Checks:
    - Heartbleed (CVE-2014-0160)
    - CCS Injection (CVE-2014-0224)
    - ROBOT attack
    - Downgrade attacks
    - Weak cipher suites
    - Certificate issues
    """

    ALLOWED_FLAGS = {
        # Scan options
        "--regular", "--mozilla_config",
        # Specific checks
        "--certinfo", "--tlsv1", "--tlsv1_1", "--tlsv1_2", "--tlsv1_3",
        "--sslv2", "--sslv3", "--http_get", "--reneg", "--resum",
        "--heartbleed", "--robot", "--openssl_ccs", "--fallback",
        "--early_data", "--compression",
        # Output
        "--json_out", "--xml_out",
        # Performance
        "--https_tunnel", "--starttls", "--timeout",
    }

    async def execute(
        self,
        target_host: str,
        target_port: int = 443,
        scan_commands: Optional[List[str]] = None,
        output_format: str = "json",
        custom_flags: Optional[Dict[str, str]] = None,
        **kwargs
    ) -> ToolResult:
        """
        Execute SSLyze scan.

        Args:
            target_host: Target hostname or IP
            target_port: Target port (default 443)
            scan_commands: Specific scan commands (or use --regular)
            output_format: Output format (json or xml)
            custom_flags: Additional flags

        Returns:
            ToolResult with SSL/TLS analysis
        """
        logger.info(f"SSLyze scan starting: {target_host}:{target_port}")

        # Build command
        target = f"{target_host}:{target_port}"
        cmd = ["sslyze"]

        # Add scan commands
        if scan_commands:
            cmd.extend(scan_commands)
        else:
            cmd.append("--regular")  # Standard scan

        # Add output format
        if output_format == "json":
            cmd.append("--json_out=-")  # Output to stdout
        elif output_format == "xml":
            cmd.append("--xml_out=-")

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

        # Add target last
        cmd.append(target)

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

            # Parse JSON output
            findings = {}
            if output_format == "json":
                try:
                    findings = json.loads(stdout_str)
                except json.JSONDecodeError:
                    logger.warning("Failed to parse SSLyze JSON output")

            # Extract key security metrics
            evidence = {
                "tool": "sslyze",
                "target_host": target_host,
                "target_port": target_port,
                "tls_versions": self._extract_tls_versions(findings),
                "vulnerabilities": self._extract_vulnerabilities(findings),
                "certificate_info": self._extract_certificate_info(findings),
                "cipher_suites": self._extract_cipher_suites(findings),
                "findings": findings,
                "command": " ".join(cmd[:5]) + "..."
            }

            logger.info(
                f"SSLyze completed: TLS={evidence['tls_versions']}, "
                f"Vulns={len(evidence['vulnerabilities'])}"
            )

            return ToolResult(
                stdout=stdout_str,
                stderr=stderr_str,
                exit_code=proc.returncode or 0,
                evidence=evidence
            )

        except asyncio.TimeoutError:
            logger.warning(f"SSLyze timeout after 5 minutes: {target_host}")
            return ToolResult(
                stdout="",
                stderr="SSLyze scan timed out after 5 minutes",
                exit_code=1,
                evidence={"error": "Timeout", "target": f"{target_host}:{target_port}"}
            )

        except Exception as e:
            logger.exception(f"SSLyze execution failed: {e}")
            return ToolResult(
                stdout="",
                stderr=f"SSLyze execution error: {str(e)}",
                exit_code=1,
                evidence={"error": str(e), "target": f"{target_host}:{target_port}"}
            )

    def _extract_tls_versions(self, findings: Dict) -> List[str]:
        """Extract supported TLS versions."""
        versions = []
        if not findings:
            return versions

        # SSLyze 5.x JSON format
        server_scan_results = findings.get("server_scan_results", [])
        if server_scan_results:
            scan_result = server_scan_results[0]
            scan_commands = scan_result.get("scan_commands_results", {})

            # Check each TLS version
            for version in ["ssl_2_0", "ssl_3_0", "tls_1_0", "tls_1_1", "tls_1_2", "tls_1_3"]:
                version_result = scan_commands.get(version + "_cipher_suites")
                if version_result and version_result.get("accepted_cipher_suites"):
                    versions.append(version.replace("_", ".").upper())

        return versions

    def _extract_vulnerabilities(self, findings: Dict) -> List[Dict[str, Any]]:
        """Extract detected vulnerabilities."""
        vulnerabilities = []
        if not findings:
            return vulnerabilities

        server_scan_results = findings.get("server_scan_results", [])
        if server_scan_results:
            scan_result = server_scan_results[0]
            scan_commands = scan_result.get("scan_commands_results", {})

            # Check Heartbleed
            heartbleed = scan_commands.get("heartbleed")
            if heartbleed and heartbleed.get("is_vulnerable_to_heartbleed"):
                vulnerabilities.append({
                    "name": "Heartbleed",
                    "cve": "CVE-2014-0160",
                    "severity": "CRITICAL"
                })

            # Check ROBOT
            robot = scan_commands.get("robot")
            if robot and robot.get("robot_result_enum") == "VULNERABLE":
                vulnerabilities.append({
                    "name": "ROBOT",
                    "severity": "HIGH"
                })

            # Check OpenSSL CCS Injection
            ccs = scan_commands.get("openssl_ccs_injection")
            if ccs and ccs.get("is_vulnerable_to_ccs_injection"):
                vulnerabilities.append({
                    "name": "OpenSSL CCS Injection",
                    "cve": "CVE-2014-0224",
                    "severity": "HIGH"
                })

        return vulnerabilities

    def _extract_certificate_info(self, findings: Dict) -> Optional[Dict[str, Any]]:
        """Extract certificate information."""
        if not findings:
            return None

        server_scan_results = findings.get("server_scan_results", [])
        if server_scan_results:
            scan_result = server_scan_results[0]
            scan_commands = scan_result.get("scan_commands_results", {})

            certinfo = scan_commands.get("certificate_info")
            if certinfo:
                cert_deployments = certinfo.get("certificate_deployments", [])
                if cert_deployments:
                    cert = cert_deployments[0]
                    return {
                        "subject": cert.get("received_certificate_chain", [{}])[0].get("subject", {}),
                        "issuer": cert.get("received_certificate_chain", [{}])[0].get("issuer", {}),
                        "valid_from": cert.get("received_certificate_chain", [{}])[0].get("not_valid_before"),
                        "valid_until": cert.get("received_certificate_chain", [{}])[0].get("not_valid_after"),
                    }

        return None

    def _extract_cipher_suites(self, findings: Dict) -> Dict[str, int]:
        """Extract cipher suite counts by TLS version."""
        cipher_counts = {}
        if not findings:
            return cipher_counts

        server_scan_results = findings.get("server_scan_results", [])
        if server_scan_results:
            scan_result = server_scan_results[0]
            scan_commands = scan_result.get("scan_commands_results", {})

            # Count cipher suites for each TLS version
            for version in ["tls_1_0", "tls_1_1", "tls_1_2", "tls_1_3"]:
                version_result = scan_commands.get(version + "_cipher_suites")
                if version_result:
                    accepted = version_result.get("accepted_cipher_suites", [])
                    cipher_counts[version.replace("_", ".")] = len(accepted)

        return cipher_counts
