"""
Katana runner for web crawling.

Gracefully fails if katana CLI not installed.
Handles version differences (some versions use -json, others -jsonl, some neither).
"""
import os
import subprocess
import shutil
import json
import logging
from typing import Dict, Any, List, Tuple
from .base import BaseRunner, ToolResult

logger = logging.getLogger(__name__)

# Proxy configuration for external targets
HTTP_PROXY = os.getenv("HTTP_PROXY") or os.getenv("HTTPS_PROXY")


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


class KatanaRunner(BaseRunner):
    """Katana for web crawling and URL discovery."""

    def __init__(self):
        super().__init__(
            tool_name="katana",
            max_runtime_sec=0,  # Unlimited
            output_cap_kb=500
        )

    def _execute_with_fallback(
        self, target_url: str, depth: int, timeout: int, silent: bool
    ) -> Tuple[List[str], subprocess.CompletedProcess, str]:
        """
        Execute katana with fallback for different versions.

        Some versions support -json, some -jsonl, some neither.
        Returns: (urls, result, format_used)
        """
        # Try different output format flags
        format_flags = [
            (["-jsonl"], "jsonl"),  # Newer versions
            (["-json"], "json"),     # Some versions
            ([], "plain"),           # Fallback - no JSON
        ]

        for flags, format_name in format_flags:
            cmd = ["katana", "-u", target_url, "-d", str(depth)]
            cmd.extend(flags)

            # Add proxy if configured (skip for internal K8s targets)
            from .base import is_internal_target
            if HTTP_PROXY and not is_internal_target(target_url):
                cmd.extend(["-proxy", HTTP_PROXY])
                proxy_display = HTTP_PROXY.split('@')[-1] if '@' in HTTP_PROXY else HTTP_PROXY
                logger.info(f"Katana using proxy: {proxy_display}")
            elif HTTP_PROXY:
                logger.info(f"Katana bypassing proxy for internal target: {target_url}")

            if silent:
                cmd.append("-silent")
            if timeout:
                cmd.extend(["-timeout", str(timeout)])

            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=self.effective_timeout
                )

                # Check if command failed due to unknown flag
                if "flag provided but not defined" in result.stderr or \
                   "unknown flag" in result.stderr.lower():
                    logger.info(f"Katana doesn't support {format_name} output, trying next format")
                    continue

                # Parse output based on format
                urls = self._parse_output(result.stdout, format_name)
                return urls, result, format_name

            except subprocess.TimeoutExpired:
                raise
            except Exception as e:
                logger.warning(f"Katana execution with {format_name} failed: {e}")
                continue

        # All formats failed - return empty result
        return [], subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="All formats failed"), "none"

    def _parse_output(self, stdout: str, format_name: str) -> List[str]:
        """Parse katana output based on format."""
        urls = []
        for line in stdout.strip().split('\n'):
            if not line or line.startswith('['):  # Skip banner lines
                continue

            if format_name in ("json", "jsonl"):
                try:
                    data = json.loads(line)
                    url = data.get("request", {}).get("url") or data.get("url") or line
                    urls.append(url)
                except json.JSONDecodeError:
                    # Not JSON, treat as plain URL
                    if line.startswith("http"):
                        urls.append(line.strip())
            else:
                # Plain format - each line is a URL
                if line.startswith("http"):
                    urls.append(line.strip())

        return urls

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute katana crawl.

        Expected action_json:
        {
            "tool": "katana",
            "arguments": {"url": "https://example.com", "depth": 2},
            "target": "https://example.com"
        }
        """
        # Check if katana is installed
        if not shutil.which("katana"):
            return ToolResult(
                success=False,
                stdout="",
                stderr="katana is not installed in this container",
                exit_code=127,
                artifacts=[
                    self._create_artifact(
                        filename="katana_error.txt",
                        content="Tool unavailable: katana is not installed. Install from: https://github.com/projectdiscovery/katana",
                        mime_type="text/plain"
                    )
                ],
                execution_time_sec=0.0,
                error_message="katana not installed"
            )

        try:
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

            # Add optional arguments if provided
            args = action_json.get("arguments", {})
            depth = args.get("depth") or args.get("-d", 2)
            timeout_arg = args.get("timeout", 30)
            silent = args.get("silent") or args.get("-silent", False)

            import time
            start_time = time.time()

            # Try different output formats - some katana versions differ
            urls, result, json_format_used = self._execute_with_fallback(
                target_url, depth, timeout_arg, silent
            )

            # If HTTPS failed through proxy with tunnel error, try HTTP fallback
            if HTTP_PROXY and len(urls) == 0 and target_url.startswith("https://"):
                stderr_lower = result.stderr.lower() if result.stderr else ""
                if "tun_err" in stderr_lower or "timeout" in stderr_lower or "connection" in stderr_lower:
                    http_url = target_url.replace("https://", "http://", 1)
                    logger.info(f"HTTPS crawl failed through proxy, trying HTTP fallback: {http_url}")
                    urls, result, json_format_used = self._execute_with_fallback(
                        http_url, depth, timeout_arg, silent
                    )
                    target_url = http_url  # Update for output

            execution_time = time.time() - start_time

            output = f"""Katana Crawl Results
Target: {target_url}
URLs Discovered: {len(urls)}
Execution Time: {execution_time:.2f}s
Output Format: {json_format_used}

Discovered URLs (first 100):
{chr(10).join(urls[:100])}
"""

            artifacts = [
                self._create_artifact(
                    filename="katana_results.json",
                    content=json.dumps({"target": target_url, "urls": urls, "count": len(urls)}, indent=2),
                    mime_type="application/json"
                ),
                self._create_artifact(
                    filename="katana_urls.txt",
                    content="\n".join(urls),
                    mime_type="text/plain"
                )
            ]

            return ToolResult(
                success=result.returncode == 0,
                stdout=self._cap_output(output),
                stderr=self._cap_output(result.stderr),
                exit_code=result.returncode,
                artifacts=artifacts,
                execution_time_sec=execution_time
            )

        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"katana timed out after {self.max_runtime_sec} seconds",
                exit_code=124,
                artifacts=[],
                execution_time_sec=self.max_runtime_sec,
                error_message="Timeout"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"Error executing katana: {str(e)}",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message=str(e)
            )
