"""
Nuclei Runner - Template-based vulnerability scanner

Nuclei is a fast and customizable vulnerability scanner based on simple
YAML-based templates. It enables flexible and efficient vulnerability
detection with community-contributed templates.

Safety Controls:
- Tier B (requires approval for active scanning)
- Template filtering (safe templates only)
- Max runtime: 10 minutes
- Rate limiting
"""
import logging
import asyncio
import os
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
import json

from .base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)


@dataclass
class NucleiConfig:
    """Nuclei configuration."""
    target_url: str
    templates: Optional[List[str]] = None  # Specific templates
    severity: str = "critical,high,medium,low,info"
    timeout: int = 600  # 10 minutes max
    rate_limit: int = 150  # Requests per second
    format: str = "json"


class NucleiRunner(BaseTool):
    """
    Nuclei template-based vulnerability scanner.

    Capabilities:
    - 5000+ community templates
    - CVE detection
    - Misconfiguration detection
    - Technology detection
    - Exposed panel detection
    - Custom YAML templates

    Template Categories:
    - cves: CVE vulnerabilities
    - exposures: Exposed files/directories
    - misconfigurations: Server/app misconfigurations
    - technologies: Technology fingerprinting
    - panels: Exposed admin panels
    - vulnerabilities: Generic vulnerabilities
    - default-logins: Default credentials
    - takeovers: Subdomain takeovers

    Safety: Only passive/safe templates by default
    """

    ALLOWED_FLAGS = {
        # Target
        "-u", "-target", "-l", "-list",
        # Templates
        "-t", "-templates", "-w", "-workflows", "-tags", "-etags",
        "-severity", "-exclude-severity", "-author", "-type",
        # Filters
        "-include-templates", "-exclude-templates", "-include-tags", "-exclude-tags",
        # Output
        "-o", "-output", "-json", "-jsonl", "-markdown", "-sarif",
        # Performance
        "-c", "-concurrency", "-rate-limit", "-rl", "-timeout",
        "-max-host-error", "-retries",
        # Network
        "-proxy", "-disable-redirects", "-follow-redirects",
        # Other
        "-silent", "-verbose", "-v", "-debug", "-update-templates",
        "-no-interactsh",  # Disable external interactions
        "-iserver", "-itoken",  # interactsh OOB server config
    }

    # Blocked template tags — always blocked even in exploitation mode
    ALWAYS_BLOCKED_TAGS = {
        "rce",  # Remote code execution — too dangerous for bug bounty
    }

    # Blocked template tags in safe_mode (recon/scanning phases)
    BLOCKED_TAGS = {
        "rce",  # Remote code execution
        "sqli",  # SQL injection (active)
        "xss",  # XSS (active)
        "ssrf",  # SSRF (active)
        "lfi",  # Local file inclusion (active)
        "ssti",  # Server-side template injection
    }

    # Safe template tags (passive detection only — used in recon phases)
    SAFE_TAGS = {
        "cve",  # CVE detection (passive)
        "exposure",  # Exposed files
        "misconfiguration",  # Misconfigurations
        "tech",  # Technology detection
        "panel",  # Exposed panels
        "default-login",  # Default credentials (passive check)
        "takeover",  # Subdomain takeover
        "ssl",  # SSL issues
        "dns",  # DNS issues
    }

    # Exploitation tags — unlocked in exploitation_mode for attack/hunting phases
    # These templates actively test for vulnerabilities and produce proof
    EXPLOITATION_TAGS = {
        "cve", "exposure", "misconfiguration", "tech", "panel",
        "default-login", "takeover", "ssl", "dns",
        # Active exploitation templates that prove vulnerabilities
        "sqli",  # SQL injection with data extraction proof
        "xss",   # XSS with reflection proof
        "ssrf",  # SSRF with internal data proof
        "lfi",   # LFI with file content proof
        "ssti",  # SSTI with evaluation proof
    }

    async def execute(
        self,
        target_url: str,
        templates: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
        severity: str = "critical,high,medium",
        rate_limit: int = 150,
        output_format: str = "json",
        safe_mode: bool = True,
        exploitation_mode: bool = False,
        custom_flags: Optional[Dict[str, str]] = None,
        **kwargs
    ) -> ToolResult:
        """
        Execute Nuclei scan.

        Args:
            target_url: Target URL
            templates: Specific template paths
            tags: Template tags to include
            severity: Severity levels (critical,high,medium,low,info)
            rate_limit: Requests per second
            output_format: Output format (json, jsonl, markdown)
            safe_mode: Only use safe templates (default True)
            exploitation_mode: Unlock active exploitation templates (sqli, xss,
                ssrf, lfi, ssti) to PROVE vulnerabilities. Still blocks rce.
                Use in attack/hunting phases only.
            custom_flags: Additional flags

        Returns:
            ToolResult with vulnerability findings
        """
        logger.info(f"Nuclei scan starting: {target_url} (exploitation_mode={exploitation_mode})")

        # In exploitation mode, override safe_mode
        if exploitation_mode:
            safe_mode = False

        # Validate tags — always block rce, block exploitation tags in safe_mode
        if tags:
            for tag in tags:
                if tag in self.ALWAYS_BLOCKED_TAGS:
                    return ToolResult(
                        stdout="",
                        stderr=f"Tag always blocked: {tag}",
                        exit_code=1,
                        evidence={"error": f"Tag {tag} is always blocked"}
                    )
                if safe_mode and tag in self.BLOCKED_TAGS:
                    return ToolResult(
                        stdout="",
                        stderr=f"Blocked tag in safe mode: {tag}",
                        exit_code=1,
                        evidence={"error": f"Tag {tag} requires safe_mode=False or exploitation_mode=True"}
                    )

        # Build command
        cmd = [
            "nuclei",
            "-u", target_url,
            "-severity", severity,
            "-rate-limit", str(rate_limit),
            "-timeout", "10",  # 10 second timeout per request
            "-retries", "1",
            "-silent",  # Minimal output
        ]

        # interactsh OOB: enable if server URL is configured, otherwise disable
        interactsh_server = os.getenv("INTERACTSH_SERVER_URL", "")
        if interactsh_server:
            cmd.extend(["-iserver", interactsh_server])
            interactsh_token = os.getenv("INTERACTSH_TOKEN", "")
            if interactsh_token:
                cmd.extend(["-itoken", interactsh_token])
            logger.info("Nuclei interactsh enabled: server=%s", interactsh_server)
        else:
            cmd.append("-no-interactsh")

        # Add output format
        if output_format == "json":
            cmd.append("-json")
        elif output_format == "jsonl":
            cmd.append("-jsonl")
        elif output_format == "markdown":
            cmd.append("-markdown")

        # Add templates
        if templates:
            for template in templates:
                cmd.extend(["-t", template])

        # Add tags
        if tags:
            cmd.extend(["-tags", ",".join(tags)])
        elif exploitation_mode:
            # Exploitation mode: use active vulnerability templates to prove findings
            cmd.extend(["-tags", ",".join(self.EXPLOITATION_TAGS)])
        elif safe_mode:
            # Default to safe tags only
            cmd.extend(["-tags", ",".join(self.SAFE_TAGS)])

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

            # Parse JSON output (nuclei outputs one JSON object per line with -jsonl)
            findings = []
            if output_format in ["json", "jsonl"]:
                for line in stdout_str.strip().split("\n"):
                    if line:
                        try:
                            findings.append(json.loads(line))
                        except json.JSONDecodeError:
                            logger.warning(f"Failed to parse Nuclei JSON line: {line[:100]}")

            # Extract metrics
            severity_counts = self._count_by_severity(findings)
            template_matches = len(findings)

            evidence = {
                "tool": "nuclei",
                "target_url": target_url,
                "template_matches": template_matches,
                "severity_counts": severity_counts,
                "critical_findings": [f for f in findings if f.get("info", {}).get("severity") == "critical"],
                "high_findings": [f for f in findings if f.get("info", {}).get("severity") == "high"],
                "findings": findings,
                "command": " ".join(cmd[:10]) + "..."
            }

            logger.info(
                f"Nuclei completed: {template_matches} matches, "
                f"Critical={severity_counts.get('critical', 0)}, "
                f"High={severity_counts.get('high', 0)}"
            )

            return ToolResult(
                stdout=stdout_str,
                stderr=stderr_str,
                exit_code=proc.returncode or 0,
                evidence=evidence
            )

        except asyncio.TimeoutError:
            logger.warning(f"Nuclei timeout after 10 minutes: {target_url}")
            return ToolResult(
                stdout="",
                stderr="Nuclei scan timed out after 10 minutes",
                exit_code=1,
                evidence={"error": "Timeout", "target_url": target_url}
            )

        except Exception as e:
            logger.exception(f"Nuclei execution failed: {e}")
            return ToolResult(
                stdout="",
                stderr=f"Nuclei execution error: {str(e)}",
                exit_code=1,
                evidence={"error": str(e), "target_url": target_url}
            )

    def _count_by_severity(self, findings: List[Dict]) -> Dict[str, int]:
        """Count findings by severity level."""
        counts = {"critical": 0, "high": 0, "medium": 0, "low": 0, "info": 0}

        for finding in findings:
            severity = finding.get("info", {}).get("severity", "unknown")
            if severity in counts:
                counts[severity] += 1

        return counts
