"""
Naabu port scanner runner.

SAFE: Rate limited, SYN scan.

NOTE: Port scanning requires direct TCP connections and cannot work through
HTTP proxies. When HTTP_PROXY is set, external targets will be skipped with
an informative message. Internal targets (matching NO_PROXY) will still be scanned.
"""
import os
import subprocess
import shutil
import json
import time
import logging
from typing import Dict, Any
from urllib.parse import urlparse
from .base import BaseRunner, ToolResult, is_internal_target

logger = logging.getLogger(__name__)

# Proxy configuration - port scanning can't use HTTP proxy
HTTP_PROXY = os.getenv("HTTP_PROXY") or os.getenv("HTTPS_PROXY")


class NaabuRunner(BaseRunner):
    """Naabu port scanner."""

    def __init__(self):
        super().__init__(
            tool_name="naabu",
            max_runtime_sec=0,  # Unlimited
            output_cap_kb=300
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute naabu port scan.

        Expected action_json:
        {
            "tool": "naabu",
            "arguments": {
                "target": "example.com",
                "ports": "top-100"
            },
            "target": "example.com"
        }
        """
        if not shutil.which("naabu"):
            return ToolResult(
                success=False,
                stdout="",
                stderr="naabu is not installed in this container",
                exit_code=127,
                artifacts=[],
                execution_time_sec=0.0,
                error_message="naabu not installed"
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
            ports = args.get("ports", "top-100")

            # Check if we're trying to scan an external target through proxy
            # Port scanning requires direct TCP access - can't work through HTTP proxy
            if HTTP_PROXY and not is_internal_target(target):
                logger.info(f"Skipping port scan for external target {target} - cannot scan through HTTP proxy")
                return ToolResult(
                    success=True,  # Not a failure, just not applicable
                    stdout=f"Port scan skipped for {target}: Cannot scan external targets through HTTP proxy.\n"
                           f"Port scanning requires direct TCP connections which cannot traverse HTTP proxies.\n"
                           f"For external targets, use alternative reconnaissance methods.",
                    stderr="",
                    exit_code=0,
                    artifacts=[
                        self._create_artifact(
                            filename="naabu_skipped.json",
                            content=json.dumps({
                                "target": target,
                                "status": "skipped",
                                "reason": "Cannot port scan through HTTP proxy",
                                "recommendation": "Use web-based recon tools instead"
                            }, indent=2),
                            mime_type="application/json"
                        )
                    ],
                    execution_time_sec=0.0
                )

            # Build naabu command
            cmd = [
                "naabu",
                "-host", target,
                "-rate", "500",  # Rate limit
                "-timeout", "5000",  # 5 second timeout
                "-retries", "2",
                "-json",
                "-silent"
            ]

            # Add ports specification
            if ports == "top-100":
                cmd.extend(["-top-ports", "100"])
            elif ports == "top-1000":
                cmd.extend(["-top-ports", "1000"])
            else:
                cmd.extend(["-p", ports])

            start_time = time.time()

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.effective_timeout
            )

            execution_time = time.time() - start_time

            # Parse JSON output
            open_ports = []
            for line in result.stdout.strip().split("\n"):
                if line:
                    try:
                        data = json.loads(line)
                        open_ports.append({
                            "host": data.get("host", data.get("ip", "")),
                            "port": data.get("port", "")
                        })
                    except json.JSONDecodeError:
                        pass

            summary = f"""Naabu Port Scan Results
Target: {target}
Ports: {ports}
Open Ports Found: {len(open_ports)}
Command: {' '.join(cmd)}
Execution Time: {execution_time:.2f}s
Exit Code: {result.returncode}

Open Ports:
{chr(10).join([f"{p['host']}:{p['port']}" for p in open_ports]) if open_ports else "None found"}
"""

            artifacts = [
                self._create_artifact(
                    filename="naabu_results.json",
                    content=json.dumps(open_ports, indent=2),
                    mime_type="application/json"
                ),
                self._create_artifact(
                    filename="naabu_summary.txt",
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
                stderr=f"naabu timed out after {self.max_runtime_sec} seconds",
                exit_code=124,
                artifacts=[],
                execution_time_sec=self.max_runtime_sec,
                error_message="Timeout"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"Error executing naabu: {str(e)}",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message=str(e)
            )
