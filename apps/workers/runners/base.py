"""
Base runner for tool execution.

Provides common interface and safety controls for all tool runners.
Supports execution in per-run isolated environments.
Includes proxy fallback logic for tools blocked by proxy.
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
import hashlib
import time
import os
import subprocess
import logging

from .proxy_manager import ProxyManager

logger = logging.getLogger(__name__)

# Internal target patterns — bypass proxy for these
_INTERNAL_SUFFIXES = (".svc.cluster.local", ".cluster.local")
_INTERNAL_HOSTS = ("localhost", "127.0.0.1")


def is_internal_target(url_or_host: str) -> bool:
    """Check if a target is internal (K8s service, localhost, RFC1918).
    Should bypass proxy for these targets."""
    from urllib.parse import urlparse
    if "://" in url_or_host:
        host = (urlparse(url_or_host).hostname or "").lower()
    else:
        host = url_or_host.lower().split(":")[0]

    if host in _INTERNAL_HOSTS:
        return True
    for suffix in _INTERNAL_SUFFIXES:
        if host.endswith(suffix):
            return True
    if host.startswith("10.") or host.startswith("192.168."):
        return True
    if host.startswith("172."):
        parts = host.split(".")
        if len(parts) >= 2:
            try:
                if 16 <= int(parts[1]) <= 31:
                    return True
            except ValueError:
                pass
    return False


# Patterns that indicate rate limiting (HTTP 429 or equivalent)
RATE_LIMIT_PATTERNS = [
    "429 too many requests",
    "rate limit exceeded",
    "rate-limit",
    "ratelimit",
    "too many requests",
    "retry-after",
    "request rate too large",
    "throttled",
    "slow down",
]


@dataclass
class ToolResult:
    """Result from tool execution."""
    success: bool
    stdout: str
    stderr: str
    exit_code: int
    artifacts: List[Dict[str, Any]]  # List of {filename, content, mime_type}
    execution_time_sec: float
    error_message: Optional[str] = None
    http_evidence: Optional[List[Dict[str, Any]]] = None  # Structured HTTP request/response pairs
    parsed_findings: Optional[List[Dict[str, Any]]] = None  # Tool-parsed findings with exploit_evidence


def get_subprocess_env(target: str) -> Optional[Dict[str, str]]:
    """Get subprocess environment dict, stripping proxy vars for internal targets.

    Go-based tools (nuclei, dalfox, gobuster, etc.) inherit HTTP_PROXY/HTTPS_PROXY
    and route traffic through the proxy. For internal K8s targets, the proxy can't
    reach them, so we strip these env vars.

    Returns None for external targets (use default env), or a filtered dict for internal.
    """
    if is_internal_target(target):
        return {k: v for k, v in os.environ.items()
                if k not in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")}
    return None


class BaseRunner(ABC):
    """Base class for tool runners."""

    def __init__(self, tool_name: str, max_runtime_sec: int, output_cap_kb: int, use_isolated_env: bool = True):
        self.tool_name = tool_name
        self.max_runtime_sec = max_runtime_sec
        self.output_cap_kb = output_cap_kb
        self.use_isolated_env = use_isolated_env and os.getenv("SF_USE_ISOLATED_ENV", "true").lower() == "true"

    @property
    def effective_timeout(self) -> Optional[int]:
        """Effective timeout for subprocess calls. 0 means unlimited (None)."""
        return self.max_runtime_sec if self.max_runtime_sec > 0 else None

    def _execute_in_environment(self, run_id: str, command: List[str]) -> Dict[str, Any]:
        """
        Execute command in run's isolated environment.

        Args:
            run_id: Run ID
            command: Command to execute

        Returns:
            Dict with stdout, stderr, exit_code, execution_time_sec
        """
        timeout = self.effective_timeout

        if not self.use_isolated_env:
            # Fallback to local execution
            import subprocess
            try:
                result = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    timeout=timeout
                )
                return {
                    "success": result.returncode == 0,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                    "exit_code": result.returncode,
                    "execution_time_sec": 0.0  # Approximate
                }
            except Exception as e:
                return {
                    "success": False,
                    "stdout": "",
                    "stderr": str(e),
                    "exit_code": -1,
                    "execution_time_sec": 0.0
                }

        try:
            from runtime.run_environment_manager import get_environment_manager
            env_manager = get_environment_manager()
            return env_manager.execute_in_environment(
                run_id=run_id,
                command=command,
                timeout_sec=timeout
            )
        except Exception as e:
            logger.warning(f"Failed to execute in environment, falling back to local: {e}")
            # Fallback to local
            import subprocess
            try:
                result = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    timeout=timeout
                )
                return {
                    "success": result.returncode == 0,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                    "exit_code": result.returncode,
                    "execution_time_sec": 0.0
                }
            except Exception as e2:
                return {
                    "success": False,
                    "stdout": "",
                    "stderr": str(e2),
                    "exit_code": -1,
                    "execution_time_sec": 0.0
                }

    @abstractmethod
    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute the tool with given arguments.

        Args:
            action_json: Action specification from ActionSpec.action_json

        Returns:
            ToolResult with stdout, stderr, artifacts, etc.
        """
        pass

    def _cap_output(self, output: str) -> str:
        """Cap output to maximum size."""
        max_bytes = self.output_cap_kb * 1024
        if len(output.encode('utf-8')) > max_bytes:
            return output[:max_bytes] + f"\n\n[OUTPUT TRUNCATED - exceeded {self.output_cap_kb}KB limit]"
        return output

    def _compute_hash(self, content: str) -> str:
        """Compute SHA256 hash of content."""
        return hashlib.sha256(content.encode('utf-8')).hexdigest()

    def _create_artifact(self, filename: str, content: str, mime_type: str = "text/plain") -> Dict[str, Any]:
        """Create artifact dictionary."""
        return {
            "filename": filename,
            "content": content,
            "mime_type": mime_type,
            "size_bytes": len(content.encode('utf-8')),
            "sha256": self._compute_hash(content)
        }

    def _detect_rate_limit(self, stdout: str, stderr: str) -> bool:
        """Check if tool output indicates a rate limit (429) response."""
        combined = f"{stdout} {stderr}".lower()
        return any(pattern in combined for pattern in RATE_LIMIT_PATTERNS)

    def _validate_target_in_scope(self, target: str, scope_targets: List[str]) -> bool:
        """
        Validate that target is within scope.

        Args:
            target: Target to validate
            scope_targets: List of allowed targets from scope

        Returns:
            True if target is in scope
        """
        # Simple substring match for now
        # In production, use proper domain/IP matching logic
        for scope_target in scope_targets:
            if scope_target in target or target in scope_target:
                return True
        return False

    def _execute_with_proxy_fallback(
        self,
        cmd: List[str],
        target: str,
        run_id: str = "",
        base_timeout: int = 300,
        env: Optional[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        """
        Execute command with proxy, fallback to direct connection if blocked.

        This method implements the following logic:
        1. Check if proxy should be used for target
        2. If yes, try with proxy first (shorter timeout)
        3. If proxy fails with retryable error, retry without proxy
        4. Return result with metadata about proxy usage

        Args:
            cmd: Base command to execute (without proxy args)
            target: Target URL/hostname
            run_id: Run ID for isolated environment execution
            base_timeout: Base timeout in seconds
            env: Optional environment variables

        Returns:
            Dict with success, stdout, stderr, exit_code, used_proxy, etc.
        """
        use_proxy = ProxyManager.should_use_proxy(target)
        proxy_display = ProxyManager.get_proxy_display()

        # Prepare environment
        exec_env = os.environ.copy()
        if env:
            exec_env.update(env)

        # Inject realistic User-Agent into all CLI tool requests
        ua_args = ProxyManager.get_ua_args(self.tool_name)
        if ua_args:
            cmd = cmd + ua_args

        # Try with proxy first if applicable
        if use_proxy:
            proxy_args = ProxyManager.get_proxy_args(self.tool_name)
            cmd_with_proxy = cmd + proxy_args
            proxy_timeout = ProxyManager.get_timeout(self.tool_name, base_timeout, use_proxy=True)

            if proxy_args:
                logger.info(f"{self.tool_name} using proxy: {proxy_display} (timeout={proxy_timeout}s)")

            try:
                start_time = time.time()
                result = subprocess.run(
                    cmd_with_proxy,
                    capture_output=True,
                    text=True,
                    timeout=proxy_timeout,
                    env=exec_env
                )
                execution_time = time.time() - start_time

                if result.returncode == 0:
                    return {
                        "success": True,
                        "stdout": result.stdout,
                        "stderr": result.stderr,
                        "exit_code": result.returncode,
                        "execution_time_sec": execution_time,
                        "used_proxy": True,
                    }

                # Check if error is retryable
                combined_output = f"{result.stdout} {result.stderr}"
                if ProxyManager.is_retryable_error(combined_output):
                    logger.warning(
                        f"{self.tool_name} failed with proxy (retryable error), "
                        f"retrying without proxy: {combined_output[:200]}"
                    )
                else:
                    # Non-retryable error, return as-is
                    return {
                        "success": False,
                        "stdout": result.stdout,
                        "stderr": result.stderr,
                        "exit_code": result.returncode,
                        "execution_time_sec": execution_time,
                        "used_proxy": True,
                    }

            except subprocess.TimeoutExpired as e:
                logger.warning(
                    f"{self.tool_name} timed out with proxy ({proxy_timeout}s), "
                    f"retrying without proxy"
                )

            except Exception as e:
                error_str = str(e)
                if ProxyManager.is_retryable_error(error_str):
                    logger.warning(
                        f"{self.tool_name} proxy error, retrying without: {error_str}"
                    )
                else:
                    return {
                        "success": False,
                        "stdout": "",
                        "stderr": error_str,
                        "exit_code": -1,
                        "execution_time_sec": 0.0,
                        "used_proxy": True,
                        "error": error_str,
                    }

        # Fallback: run without proxy (or if proxy not applicable)
        fallback_timeout = ProxyManager.get_fallback_timeout(base_timeout)
        logger.info(f"{self.tool_name} running without proxy (timeout={fallback_timeout}s)")

        try:
            start_time = time.time()
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=fallback_timeout,
                env=exec_env
            )
            execution_time = time.time() - start_time

            rate_limited = self._detect_rate_limit(result.stdout, result.stderr)
            if rate_limited:
                logger.warning(
                    "%s detected rate limiting (429) for target %s",
                    self.tool_name, target,
                )

            return {
                "success": result.returncode == 0,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "exit_code": result.returncode,
                "execution_time_sec": execution_time,
                "used_proxy": False,
                "rate_limited": rate_limited,
            }

        except subprocess.TimeoutExpired as e:
            return {
                "success": False,
                "stdout": e.stdout if e.stdout else "",
                "stderr": e.stderr if e.stderr else f"Timeout after {fallback_timeout}s",
                "exit_code": -1,
                "execution_time_sec": fallback_timeout,
                "used_proxy": False,
                "error": f"Timeout after {fallback_timeout}s",
            }

        except Exception as e:
            return {
                "success": False,
                "stdout": "",
                "stderr": str(e),
                "exit_code": -1,
                "execution_time_sec": 0.0,
                "used_proxy": False,
                "error": str(e),
            }
