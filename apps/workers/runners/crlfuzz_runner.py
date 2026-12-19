"""
CRLFuzz CRLF injection scanner runner.

Tests for HTTP header injection / CRLF injection vulnerabilities.
Captures response headers as evidence for each vulnerable URL.
"""
import subprocess
import shutil
import time
import logging
from typing import Dict, Any, List
from .base import BaseRunner, ToolResult

logger = logging.getLogger(__name__)


class CrlfuzzRunner(BaseRunner):
    """CRLFuzz CRLF injection scanner."""

    def __init__(self):
        super().__init__(
            tool_name="crlfuzz",
            max_runtime_sec=0,
            output_cap_kb=500
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        if not shutil.which("crlfuzz"):
            return ToolResult(
                success=False, stdout="", stderr="crlfuzz not installed",
                exit_code=127, artifacts=[], execution_time_sec=0.0,
                error_message="crlfuzz not installed"
            )

        try:
            target = action_json.get("target") or action_json.get("arguments", {}).get("target")
            if not target:
                return ToolResult(
                    success=False, stdout="", stderr="No target",
                    exit_code=1, artifacts=[], execution_time_sec=0.0,
                    error_message="Missing target"
                )

            cmd = [
                "crlfuzz",
                "-u", target,
                "-s",
                "-c", "10",
            ]

            from .base import get_subprocess_env
            env = get_subprocess_env(target)

            start_time = time.time()
            result = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=self.effective_timeout,
                env=env
            )
            execution_time = time.time() - start_time

            # Parse vulnerable URLs and capture response headers as evidence
            parsed_findings = []
            for line in result.stdout.splitlines():
                line = line.strip()
                if not line.startswith("http"):
                    continue

                exploit_ev = {
                    "tool_used": "crlfuzz",
                    "confirmation_type": "reflected",
                    "http_request": {"method": "GET", "url": line},
                    "tool_raw_output": line[:2000],
                    "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }

                # Follow up: fetch the URL to capture injected headers
                try:
                    import urllib.request
                    import ssl
                    ctx = ssl.create_default_context()
                    ctx.check_hostname = False
                    ctx.verify_mode = ssl.CERT_NONE
                    req = urllib.request.Request(line, headers={"User-Agent": "VextValidator/1.0"})
                    with urllib.request.urlopen(req, timeout=10, context=ctx) as resp:
                        headers_dict = dict(resp.headers)
                        body = resp.read(4000).decode("utf-8", errors="replace")
                        exploit_ev["http_response"] = {
                            "status_code": resp.status,
                            "headers": headers_dict,
                            "body_excerpt": body[:2000],
                            "body_length": len(body),
                        }
                except Exception as e:
                    logger.debug("CRLFuzz follow-up fetch failed for %s: %s", line[:100], e)

                parsed_findings.append({
                    "title": "CRLF Injection",
                    "type": "crlf",
                    "severity": "MEDIUM",
                    "url": line,
                    "exploit_evidence": exploit_ev,
                })

            artifacts = [
                self._create_artifact("crlfuzz_results.txt", result.stdout, "text/plain"),
            ]

            return ToolResult(
                success=result.returncode == 0,
                stdout=self._cap_output(result.stdout),
                stderr=self._cap_output(result.stderr),
                exit_code=result.returncode,
                artifacts=artifacts,
                execution_time_sec=execution_time,
                parsed_findings=parsed_findings if parsed_findings else None,
            )

        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False, stdout="", stderr="crlfuzz timed out",
                exit_code=124, artifacts=[], execution_time_sec=0.0,
                error_message="Timeout"
            )
        except Exception as e:
            return ToolResult(
                success=False, stdout="", stderr=str(e),
                exit_code=1, artifacts=[], execution_time_sec=0.0,
                error_message=str(e)
            )
