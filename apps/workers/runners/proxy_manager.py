"""
Centralized proxy configuration and fallback logic for all tool runners.

This module provides:
- Proxy detection from environment variables
- NO_PROXY pattern matching
- Tool-specific proxy CLI arguments
- Timeout configuration for proxy vs direct connections
"""

import os
import logging
import random
from typing import List, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# Realistic Chrome UAs for CLI tool HTTP headers (must match browser_stealth.py)
_CLI_USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/133.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/133.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36",
]

# Read proxy configuration from environment
HTTP_PROXY = os.getenv("HTTP_PROXY") or os.getenv("HTTPS_PROXY") or os.getenv("http_proxy") or os.getenv("https_proxy")
NO_PROXY = os.getenv("NO_PROXY", os.getenv("no_proxy", "")).split(",")

# Default timeouts
DEFAULT_TOOL_TIMEOUT_SEC = 300  # 5 minutes


class ProxyManager:
    """Centralized proxy management for tool runners."""

    @staticmethod
    def get_proxy_url() -> Optional[str]:
        """Get the configured proxy URL, or None if not set."""
        return HTTP_PROXY

    @staticmethod
    def get_proxy_display() -> str:
        """Get a safe display string for logging (hides credentials)."""
        if not HTTP_PROXY:
            return "None"
        try:
            parsed = urlparse(HTTP_PROXY)
            if parsed.username:
                return f"{parsed.scheme}://***:***@{parsed.hostname}:{parsed.port}"
            return HTTP_PROXY
        except Exception:
            return "***configured***"

    @staticmethod
    def should_use_proxy(target: str) -> bool:
        """
        Check if target should use proxy (respects NO_PROXY patterns).

        Args:
            target: URL or hostname to check

        Returns:
            True if proxy should be used, False if target matches NO_PROXY
        """
        if not HTTP_PROXY:
            return False

        # Extract hostname from URL if needed
        hostname = target
        if "://" in target:
            try:
                hostname = urlparse(target).hostname or target
            except Exception:
                pass

        hostname = hostname.lower()

        for pattern in NO_PROXY:
            pattern = pattern.strip().lower()
            if not pattern:
                continue

            # Exact match
            if hostname == pattern:
                return False

            # Suffix match (e.g., ".example.com" matches "api.example.com")
            if pattern.startswith(".") and hostname.endswith(pattern):
                return False

            # Subdomain match (e.g., "example.com" matches "api.example.com")
            if hostname.endswith("." + pattern):
                return False

            # Partial match for internal services
            if pattern in hostname:
                return False

        return True

    @staticmethod
    def get_proxy_args(tool: str) -> List[str]:
        """
        Get proxy CLI arguments for a specific tool.

        Args:
            tool: Tool name (e.g., "nuclei", "ffuf")

        Returns:
            List of CLI arguments to add proxy support
        """
        if not HTTP_PROXY:
            return []

        # Map of tool names to their proxy flag formats
        PROXY_FLAGS = {
            # ProjectDiscovery tools
            "nuclei": ["-proxy", HTTP_PROXY],
            "katana": ["-proxy", HTTP_PROXY],
            "subfinder": ["-proxy", HTTP_PROXY],
            "httpx": ["-proxy", HTTP_PROXY],
            "dnsx": [],  # dnsx doesn't support proxy
            "naabu": [],  # naabu doesn't support HTTP proxy (needs direct TCP)

            # Fuzzing/enumeration tools
            "ffuf": ["-x", HTTP_PROXY],
            "gobuster": ["--proxy", HTTP_PROXY],
            "dirb": ["-p", HTTP_PROXY],
            "dirsearch": ["--proxy", HTTP_PROXY],
            "wfuzz": ["-p", HTTP_PROXY],

            # Web application scanners
            "nikto": ["-useproxy", HTTP_PROXY],
            "sqlmap": ["--proxy", HTTP_PROXY],
            "wpscan": ["--proxy", HTTP_PROXY],
            "whatweb": ["--proxy", HTTP_PROXY],
            "wafw00f": ["-p", HTTP_PROXY],

            # Recon tools
            "gau": ["--proxy", HTTP_PROXY],
            "gospider": ["--proxy", HTTP_PROXY],
            "hakrawler": ["-proxy", HTTP_PROXY],
            "waybackurls": [],  # waybackurls doesn't have proxy flag
            "amass": [],  # amass has complex proxy config
            "theharvester": ["-p", HTTP_PROXY],
            "sublist3r": [],  # sublist3r doesn't have proxy flag
            "dnsrecon": [],  # dnsrecon doesn't have simple proxy flag

            # SSL/TLS tools
            "sslyze": ["--https_tunnel", HTTP_PROXY],
            "testssl": ["--proxy", HTTP_PROXY],

            # Network tools (don't support HTTP proxy)
            "nmap": [],
            "masscan": [],
            "rustscan": [],

            # Password tools (don't use HTTP proxy)
            "hydra": [],
            "john": [],
            "hashcat": [],
        }

        return PROXY_FLAGS.get(tool.lower(), [])

    @staticmethod
    def get_ua_args(tool: str) -> List[str]:
        """Get User-Agent CLI arguments for a specific tool.

        Rotates UA per call to avoid fingerprinting.
        """
        ua = random.choice(_CLI_USER_AGENTS)
        tool_lower = tool.lower()

        UA_FLAGS = {
            "nuclei": ["-H", f"User-Agent: {ua}"],
            "katana": ["-H", f"User-Agent: {ua}"],
            "httpx": ["-H", f"User-Agent: {ua}"],
            "gobuster": ["-a", ua],
            "ffuf": ["-H", f"User-Agent: {ua}"],
            "sqlmap": [f"--user-agent={ua}"],
            "dalfox": ["-H", f"User-Agent: {ua}"],
            "nikto": ["-useragent", ua],
            "wpscan": [f"--ua={ua}"],
            "whatweb": [f"--user-agent={ua}"],
            "crlfuzz": ["-H", f"User-Agent: {ua}"],
            "dirsearch": ["--user-agent", ua],
            "arjun": ["--headers", f"User-Agent: {ua}"],
            "kiterunner": ["-H", f"User-Agent: {ua}"],
        }

        return UA_FLAGS.get(tool_lower, [])

    @staticmethod
    def get_timeout(tool: str, base_timeout: int = DEFAULT_TOOL_TIMEOUT_SEC, use_proxy: bool = True) -> int:
        """Get appropriate timeout for a tool.

        With mitmproxy on localhost, proxy adds negligible latency —
        just use the base timeout.
        """
        return base_timeout

    @staticmethod
    def is_proxy_error(error_str: str) -> bool:
        """
        Check if an error string indicates a proxy-related failure.

        Args:
            error_str: Error message to check

        Returns:
            True if error appears to be proxy-related
        """
        error_lower = error_str.lower()
        proxy_indicators = [
            "proxy",
            "tunnel",
            "tun_err",
            "407",  # Proxy Authentication Required
            "502",  # Bad Gateway
            "503",  # Service Unavailable (common with overloaded proxies)
            "connection refused",
            "connection reset",
            "connection timed out",
            "timeout",
            "timed out",
            "network unreachable",
            "no route to host",
        ]
        return any(indicator in error_lower for indicator in proxy_indicators)

    @staticmethod
    def is_retryable_error(error_str: str) -> bool:
        """
        Check if an error should trigger a retry without proxy.

        Args:
            error_str: Error message to check

        Returns:
            True if error should trigger retry
        """
        error_lower = error_str.lower()
        retryable_indicators = [
            "timeout",
            "timed out",
            "connection refused",
            "connection reset",
            "network unreachable",
            "proxy",
            "tunnel",
            "tun_err",
            "502",
            "503",
        ]
        return any(indicator in error_lower for indicator in retryable_indicators)
