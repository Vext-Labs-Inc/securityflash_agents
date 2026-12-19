"""
Dalfox XSS scanner runner.

Finds reflected, stored, and DOM-based XSS vulnerabilities.
Captures structured HTTP evidence for each finding.
Supports blind XSS via interactsh OOB callback URL.
"""
import json
import os
import subprocess
import shutil
import time
import logging
from typing import Dict, Any, List, Optional
from .base import BaseRunner, ToolResult

logger = logging.getLogger(__name__)


class DalfoxRunner(BaseRunner):
    """Dalfox XSS vulnerability scanner."""

    def __init__(self):
        super().__init__(
            tool_name="dalfox",
            max_runtime_sec=0,
            output_cap_kb=500
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        if not shutil.which("dalfox"):
            return ToolResult(
                success=False, stdout="", stderr="dalfox not installed",
                exit_code=127, artifacts=[], execution_time_sec=0.0,
                error_message="dalfox not installed"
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
            cmd = [
                "dalfox", "url", target,
                "--silence",
                "--no-color",
                "--format", "json",
                "--timeout", "10",
                "--worker", "5",
            ]

            # Blind XSS: use explicit blind_url, or auto-inject from interactsh
            blind_url = args.get("blind_url") or ""
            if not blind_url:
                callback_domain = os.getenv("INTERACTSH_CALLBACK_DOMAIN", "")
                if callback_domain:
                    blind_url = f"https://dalfox-bxss.{callback_domain}"
            if blind_url:
                cmd.extend(["--blind", blind_url])
                logger.info("Dalfox blind XSS callback: %s", blind_url)

            from .base import get_subprocess_env
            env = get_subprocess_env(target)

            start_time = time.time()
            result = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=self.effective_timeout,
                env=env
            )
            execution_time = time.time() - start_time

            # Parse JSON findings and build structured evidence
            parsed_findings = []
            for line in result.stdout.splitlines():
                line = line.strip()
                if not line or not line.startswith("{"):
                    continue
                try:
                    data = json.loads(line)
                    poc_url = data.get("poc", data.get("url", ""))
                    xss_type = data.get("type", "reflected")
                    param = data.get("param", "unknown")
                    payload = data.get("payload", "")

                    exploit_ev = {
                        "tool_used": "dalfox",
                        "confirmation_type": "reflected",
                        "payload": {
                            "raw": payload[:500],
                            "delivery_method": f"URL parameter '{param}'",
                        },
                        "http_request": {
                            "method": "GET",
                            "url": poc_url,
                        },
                        "tool_raw_output": line[:4000],
                        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    }

                    # Follow up: fetch the PoC URL to capture the response
                    # showing the reflected XSS payload
                    if poc_url:
                        try:
                            import urllib.request
                            import ssl
                            ctx = ssl.create_default_context()
                            ctx.check_hostname = False
                            ctx.verify_mode = ssl.CERT_NONE
                            req = urllib.request.Request(poc_url, headers={"User-Agent": "VextValidator/1.0"})
                            with urllib.request.urlopen(req, timeout=10, context=ctx) as resp:
                                body = resp.read(8000).decode("utf-8", errors="replace")
                                exploit_ev["http_response"] = {
                                    "status_code": resp.status,
                                    "body_excerpt": body[:4000],
                                    "body_length": len(body),
                                }
                                # Check if payload appears unescaped in response
                                if payload and payload in body:
                                    exploit_ev["confirmation_type"] = "reflected"
                        except Exception as e:
                            logger.debug("Dalfox PoC fetch failed for %s: %s", poc_url[:100], e)

                    parsed_findings.append({
                        "title": f"XSS ({xss_type}): {param} param",
                        "type": f"xss_{xss_type}",
                        "severity": "HIGH",
                        "url": poc_url,
                        "exploit_evidence": exploit_ev,
                    })
                except (json.JSONDecodeError, Exception):
                    continue

            artifacts = [
                self._create_artifact("dalfox_results.json", result.stdout, "application/json"),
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
                success=False, stdout="", stderr="dalfox timed out",
                exit_code=124, artifacts=[], execution_time_sec=0.0,
                error_message="Timeout"
            )
        except Exception as e:
            return ToolResult(
                success=False, stdout="", stderr=str(e),
                exit_code=1, artifacts=[], execution_time_sec=0.0,
                error_message=str(e)
            )
