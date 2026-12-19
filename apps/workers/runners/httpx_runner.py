"""
HTTP probe runner using Python httpx library.

SAFE RECON ONLY - no exploitation, just HTTP probing.
Includes retry logic with exponential backoff for rate-limited targets.
"""
import os
import httpx
import json
import time
import random
import logging
from typing import Dict, Any, Optional
from .base import BaseRunner, ToolResult

logger = logging.getLogger(__name__)

# Proxy configuration for external targets
HTTP_PROXY = os.getenv("HTTP_PROXY") or os.getenv("HTTPS_PROXY")
NO_PROXY = os.getenv("NO_PROXY", "")


def should_bypass_proxy(url: str) -> bool:
    """Check if URL should bypass proxy based on NO_PROXY patterns."""
    if not NO_PROXY:
        return False
    from urllib.parse import urlparse
    host = urlparse(url).hostname or url
    for pattern in NO_PROXY.split(","):
        pattern = pattern.strip()
        if not pattern:
            continue
        # Exact match or suffix match (e.g., .vext-runs matches juice-shop.vext-runs)
        if host == pattern or host.endswith(pattern) or pattern.startswith(".") and host.endswith(pattern[1:]):
            return True
        # Check if host contains the pattern (for short names like "juice-shop")
        if pattern in host:
            return True
    return False

# User-agent rotation for avoiding detection
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.2 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
]

# Errors that trigger retry
RETRYABLE_ERRORS = [
    "connection reset",
    "connection refused",
    "timeout",
    "rate limit",
    "too many requests",
    "503",
    "502",  # Proxy tunnel errors
    "429",
    "temporary failure",
    "tun_err",  # BrightData tunnel errors
]

# Higher timeout for proxied requests (proxy tunnels are slower)
PROXY_TIMEOUT_MULTIPLIER = 2.0


def is_retryable_error(error: Exception) -> bool:
    """Check if error should trigger a retry."""
    error_str = str(error).lower()
    return any(e in error_str for e in RETRYABLE_ERRORS)


def normalize_url(url: str) -> str:
    """
    Normalize URL to ensure it has a protocol.

    If no protocol is specified, defaults to https.
    This is critical for external targets like flaws.cloud
    where the agent may pass domain names without protocol.
    """
    if not url:
        return url

    url = url.strip()

    # If already has a valid protocol, return as-is
    if url.startswith("http://") or url.startswith("https://"):
        return url

    # Default to https for security
    return f"https://{url}"


class HttpxRunner(BaseRunner):
    """HTTP probe using httpx Python library."""

    def __init__(self):
        super().__init__(
            tool_name="httpx",
            max_runtime_sec=0,  # Unlimited
            output_cap_kb=100
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute HTTP probe with retry logic for rate-limited targets.

        Expected action_json:
        {
            "tool": "httpx",
            "arguments": {"url": "https://example.com", "timeout": 30, "retries": 3},
            "target": "https://example.com"
        }
        """
        raw_target = action_json.get("target") or action_json.get("arguments", {}).get("url")
        if not raw_target:
            return ToolResult(
                success=False,
                stdout="",
                stderr="No target URL provided",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message="Missing target URL"
            )

        # Normalize URL - add protocol if missing (critical for external targets)
        target_url = normalize_url(raw_target)

        args = action_json.get("arguments", {})
        base_timeout = args.get("timeout", 30)
        follow_redirects = args.get("follow_redirects", True)
        verify_ssl = args.get("verify_ssl", True)
        max_retries = args.get("retries", 5)  # More retries for external targets

        start_time = time.time()
        last_error: Optional[Exception] = None

        # Determine if we're using proxy (for timeout adjustment)
        use_proxy = HTTP_PROXY and not should_bypass_proxy(target_url)
        timeout = base_timeout * PROXY_TIMEOUT_MULTIPLIER if use_proxy else base_timeout

        for attempt in range(max_retries):
            try:
                # Random user-agent to avoid detection
                user_agent = random.choice(USER_AGENTS)
                headers = {"User-Agent": user_agent}

                # Configure proxy if set (respect NO_PROXY for internal targets)
                proxies = None
                if use_proxy:
                    proxies = {"http://": HTTP_PROXY, "https://": HTTP_PROXY}
                    proxy_display = HTTP_PROXY.split('@')[-1] if '@' in HTTP_PROXY else HTTP_PROXY
                    logger.info(f"Using proxy for HTTP request (timeout={timeout}s): {proxy_display}")
                elif HTTP_PROXY:
                    logger.info(f"Bypassing proxy for internal target: {target_url}")

                # Execute HTTP request
                with httpx.Client(
                    timeout=timeout,
                    follow_redirects=follow_redirects,
                    verify=verify_ssl,
                    headers=headers,
                    proxy=proxies,
                ) as client:
                    response = client.get(target_url)

                execution_time = time.time() - start_time

                # Build result output
                result_data = {
                    "url": target_url,
                    "status_code": response.status_code,
                    "headers": dict(response.headers),
                    "content_length": len(response.content),
                    "response_time_sec": execution_time,
                    "redirect_chain": [str(r.url) for r in response.history] if response.history else [],
                    "attempt": attempt + 1
                }

                stdout = f"""HTTP Probe Results:
URL: {target_url}
Status: {response.status_code}
Content-Length: {len(response.content)} bytes
Response Time: {execution_time:.2f}s
Redirects: {len(response.history)}
Server: {response.headers.get('server', 'unknown')}
Attempt: {attempt + 1}/{max_retries}
"""

                # Create artifacts
                artifacts = [
                    self._create_artifact(
                        filename="httpx_result.json",
                        content=json.dumps(result_data, indent=2),
                        mime_type="application/json"
                    ),
                    self._create_artifact(
                        filename="httpx_headers.txt",
                        content="\n".join([f"{k}: {v}" for k, v in response.headers.items()]),
                        mime_type="text/plain"
                    )
                ]

                return ToolResult(
                    success=True,
                    stdout=self._cap_output(stdout),
                    stderr="",
                    exit_code=0,
                    artifacts=artifacts,
                    execution_time_sec=execution_time
                )

            except (httpx.TimeoutException, httpx.HTTPError, ConnectionError, OSError) as e:
                last_error = e
                error_str = str(e).lower()

                # If HTTPS tunnel fails through proxy, try HTTP as fallback
                if use_proxy and "tun_err" in error_str and target_url.startswith("https://"):
                    http_url = target_url.replace("https://", "http://", 1)
                    logger.info(f"HTTPS tunnel failed, trying HTTP fallback: {http_url}")
                    target_url = http_url
                    attempt = -1  # Reset attempt counter for HTTP retry
                    time.sleep(1)
                    continue

                if is_retryable_error(e) and attempt < max_retries - 1:
                    # Exponential backoff: 1s, 2s, 4s...
                    backoff = (2 ** attempt) + random.uniform(0, 1)
                    logger.info(f"Retryable error on {target_url}, attempt {attempt + 1}/{max_retries}, "
                               f"backing off {backoff:.1f}s: {e}")
                    time.sleep(backoff)
                    continue
                break

            except Exception as e:
                last_error = e
                break

        # All retries exhausted
        execution_time = time.time() - start_time
        error_msg = str(last_error) if last_error else "Unknown error"
        return ToolResult(
            success=False,
            stdout="",
            stderr=f"HTTP error after {max_retries} attempts: {error_msg}",
            exit_code=1,
            artifacts=[],
            execution_time_sec=execution_time,
            error_message=f"Failed after {max_retries} retries: {error_msg}"
        )
