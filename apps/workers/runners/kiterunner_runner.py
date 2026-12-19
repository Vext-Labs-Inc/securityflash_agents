"""
Kiterunner API endpoint brute-forcing runner.

Discovers API endpoints using context-aware wordlists.
Uses Popen with deadline for timeout safety.
"""
import subprocess
import shutil
import time
import logging
from typing import Dict, Any
from .base import BaseRunner, ToolResult

logger = logging.getLogger(__name__)


class KiterunnerRunner(BaseRunner):
    """Kiterunner API route brute-forcer."""

    def __init__(self):
        super().__init__(
            tool_name="kiterunner",
            max_runtime_sec=0,  # Unlimited
            output_cap_kb=500
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        if not shutil.which("kr"):
            return ToolResult(
                success=False, stdout="", stderr="kiterunner (kr) not installed",
                exit_code=127, artifacts=[], execution_time_sec=0.0,
                error_message="kiterunner not installed"
            )

        try:
            target = action_json.get("target") or action_json.get("arguments", {}).get("target")
            if not target:
                return ToolResult(
                    success=False, stdout="", stderr="No target",
                    exit_code=1, artifacts=[], execution_time_sec=0.0,
                    error_message="Missing target"
                )

            args = action_json.get("arguments", {})
            wordlist = args.get("wordlist", "/usr/share/wordlists/dirb/common.txt")

            cmd = [
                "kr", "brute", target,
                "-w", wordlist,
                "-x", "5",   # max connections
                "--fail-status-codes", "404,429",
                "-q",
            ]

            start_time = time.time()
            deadline = start_time + self.max_runtime_sec if self.max_runtime_sec > 0 else None

            # Use Popen for streaming capture — subprocess.run loses stdout on timeout
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )

            stdout_lines = []
            stderr_text = ""
            timed_out = False
            try:
                while True:
                    if deadline and time.time() >= deadline:
                        logger.warning(
                            "Kiterunner deadline reached (%ds), killing. Captured %d lines.",
                            self.max_runtime_sec, len(stdout_lines),
                        )
                        proc.kill()
                        timed_out = True
                        break

                    if proc.poll() is not None:
                        break

                    line = proc.stdout.readline()
                    if line:
                        stdout_lines.append(line.rstrip('\n'))

                if not timed_out:
                    remaining = proc.stdout.read()
                    if remaining:
                        for line in remaining.strip().split('\n'):
                            if line:
                                stdout_lines.append(line)

                stderr_text = proc.stderr.read() or ""

            except Exception:
                proc.kill()
                stderr_text = proc.stderr.read() or ""

            execution_time = time.time() - start_time
            stdout_text = "\n".join(stdout_lines)

            artifacts = [
                self._create_artifact("kiterunner_results.txt", stdout_text, "text/plain"),
            ]

            return ToolResult(
                success=True,
                stdout=self._cap_output(stdout_text),
                stderr=self._cap_output(stderr_text),
                exit_code=proc.returncode if proc.returncode is not None else 124,
                artifacts=artifacts,
                execution_time_sec=execution_time
            )

        except Exception as e:
            return ToolResult(
                success=False, stdout="", stderr=str(e),
                exit_code=1, artifacts=[], execution_time_sec=0.0,
                error_message=str(e)
            )
