"""
Agent Doctor - Diagnose and surface risky configurations.

Like MoltBot's `openclaw doctor`, this command:
- Checks environment configuration
- Validates tool availability
- Identifies security risks
- Suggests fixes
"""

import os
import sys
import json
import asyncio
import logging
import subprocess
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
from enum import Enum

logger = logging.getLogger(__name__)


class Severity(Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class DiagnosticResult:
    """Result of a single diagnostic check."""
    name: str
    passed: bool
    severity: Severity
    message: str
    suggestion: Optional[str] = None
    details: Optional[Dict] = None


class AgentDoctor:
    """Diagnose agent configuration and environment."""

    def __init__(self):
        self.results: List[DiagnosticResult] = []

    def run_all_checks(self) -> List[DiagnosticResult]:
        """Run all diagnostic checks."""
        self.results = []

        # Environment checks
        self._check_llm_provider()
        self._check_api_connectivity()
        self._check_credentials()

        # Tool checks
        self._check_browser_tools()
        self._check_cli_tools()

        # Security checks
        self._check_sandbox_mode()
        self._check_permissions()
        self._check_exposed_secrets()

        # Performance checks
        self._check_resource_limits()
        self._check_rate_limiting()

        return self.results

    def _add_result(self, name: str, passed: bool, severity: Severity,
                    message: str, suggestion: str = None, details: Dict = None):
        self.results.append(DiagnosticResult(
            name=name,
            passed=passed,
            severity=severity,
            message=message,
            suggestion=suggestion,
            details=details,
        ))

    # Environment Checks
    def _check_llm_provider(self):
        """Check LLM provider configuration."""
        provider = os.getenv("VEXT_LLM_PROVIDER", "")
        api_key_env = {
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "gemini": "GEMINI_API_KEY",
            "groq": "GROQ_API_KEY",
            "deepseek": "DEEPSEEK_API_KEY",
        }

        if not provider:
            # Check for auto-detection
            found_any = False
            for p, key in api_key_env.items():
                if os.getenv(key):
                    found_any = True
                    self._add_result(
                        "llm_provider",
                        True,
                        Severity.INFO,
                        f"Auto-detected {p} provider from {key}",
                    )
                    break

            if not found_any:
                self._add_result(
                    "llm_provider",
                    False,
                    Severity.CRITICAL,
                    "No LLM provider configured",
                    "Set VEXT_LLM_PROVIDER and corresponding API key",
                )
        else:
            if provider in api_key_env:
                key_var = api_key_env[provider]
                if os.getenv(key_var):
                    self._add_result(
                        "llm_provider",
                        True,
                        Severity.INFO,
                        f"LLM provider {provider} configured with {key_var}",
                    )
                else:
                    self._add_result(
                        "llm_provider",
                        False,
                        Severity.ERROR,
                        f"LLM provider {provider} configured but {key_var} not set",
                        f"Set {key_var} environment variable",
                    )

    def _check_api_connectivity(self):
        """Check API connectivity."""
        api_url = os.getenv("API_URL", "http://vext-api:8000")

        try:
            import httpx
            response = httpx.get(f"{api_url}/health", timeout=5.0)
            if response.status_code == 200:
                self._add_result(
                    "api_connectivity",
                    True,
                    Severity.INFO,
                    f"API reachable at {api_url}",
                )
            else:
                self._add_result(
                    "api_connectivity",
                    False,
                    Severity.ERROR,
                    f"API returned status {response.status_code}",
                    "Check API_URL and ensure vext-api is running",
                )
        except Exception as e:
            self._add_result(
                "api_connectivity",
                False,
                Severity.ERROR,
                f"Cannot reach API at {api_url}: {e}",
                "Check API_URL and network connectivity",
            )

    def _check_credentials(self):
        """Check for exposed or weak credentials."""
        sensitive_vars = [
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GROQ_API_KEY",
            "DEEPSEEK_API_KEY",
            "GEMINI_API_KEY",
            "DATABASE_URL",
            "SECRET_KEY",
        ]

        exposed = []
        for var in sensitive_vars:
            value = os.getenv(var, "")
            if value:
                # Check if value is exposed in logs
                if len(value) < 10:
                    exposed.append(f"{var}: Suspiciously short value")
                # Check for common weak patterns
                if value.lower() in ["test", "demo", "changeme", "password"]:
                    exposed.append(f"{var}: Weak/default value detected")

        if exposed:
            self._add_result(
                "credentials",
                False,
                Severity.WARNING,
                "Potential credential issues detected",
                "Review and update weak/exposed credentials",
                {"issues": exposed},
            )
        else:
            self._add_result(
                "credentials",
                True,
                Severity.INFO,
                "Credentials appear properly configured",
            )

    # Tool Checks
    def _check_browser_tools(self):
        """Check browser automation tools."""
        try:
            import playwright
            from playwright.sync_api import sync_playwright

            self._add_result(
                "playwright",
                True,
                Severity.INFO,
                "Playwright is installed",
            )

            # Check if browsers are installed
            try:
                with sync_playwright() as p:
                    browser = p.chromium.launch(headless=True)
                    browser.close()
                self._add_result(
                    "chromium",
                    True,
                    Severity.INFO,
                    "Chromium browser is available",
                )
            except Exception as e:
                self._add_result(
                    "chromium",
                    False,
                    Severity.ERROR,
                    f"Chromium not available: {e}",
                    "Run: playwright install chromium",
                )

        except ImportError:
            self._add_result(
                "playwright",
                False,
                Severity.ERROR,
                "Playwright not installed",
                "Run: pip install playwright && playwright install",
            )

    def _check_cli_tools(self):
        """Check security CLI tools availability."""
        tools = {
            "httpx": "HTTP probing",
            "nuclei": "Vulnerability scanning",
            "sqlmap": "SQL injection testing",
            "nikto": "Web server scanning",
            "wpscan": "WordPress scanning",
            "amass": "Subdomain discovery",
            "gospider": "Web crawling",
            "hakrawler": "Endpoint discovery",
            "gau": "Archive URL discovery",
            "waybackurls": "Wayback URL discovery",
            "paramspider": "Parameter discovery",
            "arjun": "Parameter discovery",
            "masscan": "Port scanning",
            "sslyze": "TLS analysis",
            "testssl": "TLS analysis",
        }

        for tool, desc in tools.items():
            try:
                result = subprocess.run(
                    ["which", tool],
                    capture_output=True,
                    timeout=5
                )
                if result.returncode == 0:
                    self._add_result(
                        f"tool_{tool}",
                        True,
                        Severity.INFO,
                        f"{tool} ({desc}) is available",
                    )
                else:
                    self._add_result(
                        f"tool_{tool}",
                        False,
                        Severity.WARNING,
                        f"{tool} ({desc}) not found",
                        f"Install {tool} for full functionality",
                    )
            except Exception:
                self._add_result(
                    f"tool_{tool}",
                    False,
                    Severity.WARNING,
                    f"Could not check {tool}",
                )

    # Security Checks
    def _check_sandbox_mode(self):
        """Check if running in sandboxed mode."""
        in_docker = os.path.exists("/.dockerenv")
        in_k8s = os.getenv("KUBERNETES_SERVICE_HOST") is not None

        if in_docker or in_k8s:
            self._add_result(
                "sandbox",
                True,
                Severity.INFO,
                f"Running in container ({'Kubernetes' if in_k8s else 'Docker'})",
            )
        else:
            self._add_result(
                "sandbox",
                False,
                Severity.WARNING,
                "Not running in a container - consider sandboxing",
                "Run agent in Docker or Kubernetes for isolation",
            )

    def _check_permissions(self):
        """Check file system permissions."""
        risky_paths = [
            "/root/.ssh",
            os.path.expanduser("~/.aws/credentials"),
            os.path.expanduser("~/.kube/config"),
        ]

        accessible = []
        for path in risky_paths:
            if os.path.exists(path) and os.access(path, os.R_OK):
                accessible.append(path)

        if accessible:
            self._add_result(
                "permissions",
                False,
                Severity.WARNING,
                f"Agent has access to sensitive paths",
                "Consider running with reduced permissions",
                {"accessible_paths": accessible},
            )
        else:
            self._add_result(
                "permissions",
                True,
                Severity.INFO,
                "No access to common sensitive paths",
            )

    def _check_exposed_secrets(self):
        """Check for secrets in environment that could leak."""
        exposed = []

        # Check for plaintext secrets in env
        for key, value in os.environ.items():
            if any(s in key.lower() for s in ["password", "secret", "token", "key", "auth"]):
                # Check if it might be logged
                if "PATH" not in key and len(value) > 0:
                    exposed.append(key)

        if len(exposed) > 5:
            self._add_result(
                "exposed_secrets",
                False,
                Severity.WARNING,
                f"{len(exposed)} sensitive environment variables detected",
                "Ensure these are not logged or exposed",
                {"variables": exposed[:10]},  # Limit to first 10
            )

    # Performance Checks
    def _check_resource_limits(self):
        """Check resource limits and usage."""
        try:
            import psutil

            # Memory
            mem = psutil.virtual_memory()
            if mem.percent > 90:
                self._add_result(
                    "memory",
                    False,
                    Severity.WARNING,
                    f"High memory usage: {mem.percent}%",
                    "Consider increasing memory limits",
                )
            else:
                self._add_result(
                    "memory",
                    True,
                    Severity.INFO,
                    f"Memory usage: {mem.percent}%",
                )

            # CPU
            cpu = psutil.cpu_percent(interval=1)
            if cpu > 90:
                self._add_result(
                    "cpu",
                    False,
                    Severity.WARNING,
                    f"High CPU usage: {cpu}%",
                )
            else:
                self._add_result(
                    "cpu",
                    True,
                    Severity.INFO,
                    f"CPU usage: {cpu}%",
                )

        except ImportError:
            self._add_result(
                "resources",
                True,
                Severity.INFO,
                "psutil not installed - skipping resource checks",
            )

    def _check_rate_limiting(self):
        """Check rate limiting configuration."""
        decision_interval = float(os.getenv("AGENT_DECISION_INTERVAL", "2"))

        if decision_interval < 1:
            self._add_result(
                "rate_limiting",
                False,
                Severity.WARNING,
                f"Decision interval very low: {decision_interval}s",
                "Increase AGENT_DECISION_INTERVAL to avoid rate limits",
            )
        else:
            self._add_result(
                "rate_limiting",
                True,
                Severity.INFO,
                f"Decision interval: {decision_interval}s",
            )

    def print_report(self):
        """Print a human-readable diagnostic report."""
        print("\n" + "=" * 60)
        print("  VEXT Agent Doctor Report")
        print("=" * 60 + "\n")

        passed = [r for r in self.results if r.passed]
        failed = [r for r in self.results if not r.passed]

        # Summary
        print(f"Checks passed: {len(passed)}/{len(self.results)}")
        print()

        # Failed checks first
        if failed:
            print("⚠️  Issues Found:")
            print("-" * 40)
            for r in failed:
                icon = {"critical": "🔴", "error": "🔴", "warning": "🟡"}.get(r.severity.value, "⚪")
                print(f"  {icon} [{r.name}] {r.message}")
                if r.suggestion:
                    print(f"     → {r.suggestion}")
            print()

        # Passed checks
        print("✅ Passed Checks:")
        print("-" * 40)
        for r in passed:
            print(f"  ✓ [{r.name}] {r.message}")

        print("\n" + "=" * 60)

        return len(failed) == 0


def main():
    """Run agent doctor from command line."""
    logging.basicConfig(level=logging.INFO)

    doctor = AgentDoctor()
    doctor.run_all_checks()
    success = doctor.print_report()

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
