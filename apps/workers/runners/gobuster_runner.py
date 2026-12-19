"""
Gobuster directory/file bruteforce runner.

SAFE FLAGS: Rate limited, standard wordlists only.
"""
import os
import subprocess
import shutil
import time
import logging
import re
from typing import Dict, Any
from .base import BaseRunner, ToolResult

logger = logging.getLogger(__name__)


class GobusterRunner(BaseRunner):
    """Gobuster directory/file brute forcer."""

    def __init__(self):
        super().__init__(
            tool_name="gobuster",
            max_runtime_sec=300,  # 5 min timeout (SPA wordlists can hang)
            output_cap_kb=500
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute gobuster directory scan.

        Expected action_json:
        {
            "tool": "gobuster",
            "arguments": {
                "target": "https://example.com",
                "wordlist": "/usr/share/wordlists/dirb/common.txt",
                "mode": "dir"
            },
            "target": "https://example.com"
        }
        """
        gobuster_bin = shutil.which("gobuster")
        if not gobuster_bin:
            # Fallback: check common install locations
            for path in ["/usr/local/bin/gobuster", "/root/go/bin/gobuster", "/go/bin/gobuster"]:
                if os.path.isfile(path) and os.access(path, os.X_OK):
                    gobuster_bin = path
                    break
        if not gobuster_bin:
            return ToolResult(
                success=False,
                stdout="",
                stderr="gobuster is not installed in this container",
                exit_code=127,
                artifacts=[],
                execution_time_sec=0.0,
                error_message="gobuster not installed"
            )

        try:
            target = action_json.get("target") or action_json.get("arguments", {}).get("target")
            if not target:
                return ToolResult(
                    success=False,
                    stdout="",
                    stderr="No target provided",
                    exit_code=1,
                    artifacts=[],
                    execution_time_sec=0.0,
                    error_message="Missing target"
                )

            args = action_json.get("arguments", {})
            mode = args.get("mode", "dir")
            wordlist = args.get("wordlist", "/usr/share/wordlists/dirb/common.txt")

            # Build gobuster command
            cmd = [
                gobuster_bin, mode,
                "-u", target,
                "-w", wordlist,
                "-t", "10",  # Threads
                "-q",  # Quiet mode
                "--timeout", "10s",
                "--no-error",
            ]

            # Add extensions for dir mode
            if mode == "dir":
                extensions = args.get("extensions", "php,html,js,txt")
                cmd.extend(["-x", extensions])

            # Add exclude-length if provided (critical for SPAs like Juice Shop)
            exclude_length = args.get("exclude_length")
            if exclude_length:
                cmd.extend(["--exclude-length", str(exclude_length)])

            from .base import get_subprocess_env
            env = get_subprocess_env(target)

            start_time = time.time()

            # First attempt — if SPA wildcard detected, retry with exclude-length
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.effective_timeout,
                env=env
            )

            # SPA detection: gobuster exits with "status code that matches" error
            # Auto-retry with the wildcard response length excluded
            if result.returncode != 0 and ("status code that matches" in result.stderr
                                          or "exclude the response length" in result.stderr):
                m = re.search(r'Length:\s*(\d+)', result.stderr)
                if m:
                    spa_length = m.group(1)
                    logger.info("SPA detected (wildcard length=%s), retrying with --exclude-length", spa_length)
                    cmd_retry = cmd + ["--exclude-length", spa_length]
                    result = subprocess.run(
                        cmd_retry,
                        capture_output=True,
                        text=True,
                        timeout=self.effective_timeout,
                        env=env
                    )

            execution_time = time.time() - start_time

            # Parse discovered paths
            paths = [line.strip() for line in result.stdout.strip().split("\n") if line.strip()]

            summary = f"""Gobuster Results
Target: {target}
Mode: {mode}
Wordlist: {wordlist}
Discovered Paths: {len(paths)}
Command: {' '.join(cmd)}
Execution Time: {execution_time:.2f}s
Exit Code: {result.returncode}

Discovered:
{chr(10).join(paths[:100])}
{"[...truncated]" if len(paths) > 100 else ""}
"""

            artifacts = [
                self._create_artifact(
                    filename="gobuster_results.txt",
                    content=result.stdout,
                    mime_type="text/plain"
                ),
                self._create_artifact(
                    filename="gobuster_summary.txt",
                    content=summary,
                    mime_type="text/plain"
                )
            ]

            return ToolResult(
                success=result.returncode == 0,
                stdout=self._cap_output(result.stdout),
                stderr=self._cap_output(result.stderr),
                exit_code=result.returncode,
                artifacts=artifacts,
                execution_time_sec=execution_time
            )

        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"gobuster timed out after {self.max_runtime_sec} seconds",
                exit_code=124,
                artifacts=[],
                execution_time_sec=self.max_runtime_sec,
                error_message="Timeout"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"Error executing gobuster: {str(e)}",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message=str(e)
            )
