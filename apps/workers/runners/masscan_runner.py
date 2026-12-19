"""
Masscan fast port scanner runner.

REQUIRES APPROVAL - Very fast scanner, can trigger alerts.
SAFE FLAGS: Rate limited, common ports only.
"""
import subprocess
import shutil
import time
import socket
import re
from typing import Dict, Any, Optional
from .base import BaseRunner, ToolResult


def resolve_to_ip(target: str) -> Optional[str]:
    """Resolve domain name to IP address. Returns None if target is already an IP."""
    # Check if already an IP address or CIDR
    ip_pattern = r'^(\d{1,3}\.){3}\d{1,3}(/\d{1,2})?$'
    if re.match(ip_pattern, target):
        return target

    # Try to resolve domain to IP
    try:
        ip = socket.gethostbyname(target)
        return ip
    except socket.gaierror:
        return None


class MasscanRunner(BaseRunner):
    """Masscan fast port scanner with safety constraints."""

    def __init__(self):
        super().__init__(
            tool_name="masscan",
            max_runtime_sec=0,  # Unlimited
            output_cap_kb=500
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute masscan port scan with SAFE flags.

        Expected action_json:
        {
            "tool": "masscan",
            "arguments": {
                "target": "192.168.1.0/24",
                "ports": "80,443,8080",
                "rate": 1000
            },
            "target": "192.168.1.0/24"
        }
        """
        if not shutil.which("masscan"):
            return ToolResult(
                success=False,
                stdout="",
                stderr="masscan is not installed in this container",
                exit_code=127,
                artifacts=[],
                execution_time_sec=0.0,
                error_message="masscan not installed"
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

            # Resolve domain to IP if needed (masscan only accepts IP addresses)
            original_target = target
            resolved_ip = resolve_to_ip(target)
            if not resolved_ip:
                return ToolResult(
                    success=False,
                    stdout="",
                    stderr=f"Could not resolve domain '{target}' to IP address",
                    exit_code=1,
                    artifacts=[],
                    execution_time_sec=0.0,
                    error_message=f"DNS resolution failed for {target}"
                )
            target = resolved_ip

            args = action_json.get("arguments", {})
            ports = args.get("ports", "80,443,8080,8443,22,21,25,110,143")
            rate = min(args.get("rate", 1000), 10000)  # Cap rate at 10k pps for safety

            # Build masscan command with SAFE defaults
            cmd = [
                "masscan",
                target,
                "-p", ports,
                "--rate", str(rate),
                "--wait", "3",  # Wait 3 seconds for responses
                "-oL", "/dev/stdout"  # List output to stdout
            ]

            start_time = time.time()

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.effective_timeout
            )

            execution_time = time.time() - start_time

            # Parse open ports from output
            open_ports = []
            for line in result.stdout.strip().split("\n"):
                if line.startswith("open"):
                    parts = line.split()
                    if len(parts) >= 4:
                        open_ports.append({
                            "protocol": parts[1],
                            "port": parts[2],
                            "ip": parts[3]
                        })

            # Build summary with resolution info
            resolution_info = f" (resolved from {original_target})" if original_target != target else ""
            summary = f"""Masscan Port Scan Results
Target: {target}{resolution_info}
Ports: {ports}
Rate: {rate} pps
Open Ports Found: {len(open_ports)}
Command: {' '.join(cmd)}
Execution Time: {execution_time:.2f}s
Exit Code: {result.returncode}

Open Ports:
{chr(10).join([f"{p['ip']}:{p['port']} ({p['protocol']})" for p in open_ports]) if open_ports else "None found"}

Raw Output:
{result.stdout}
"""

            artifacts = [
                self._create_artifact(
                    filename="masscan_results.txt",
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
                stderr=f"masscan timed out after {self.max_runtime_sec} seconds",
                exit_code=124,
                artifacts=[],
                execution_time_sec=self.max_runtime_sec,
                error_message="Timeout"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"Error executing masscan: {str(e)}",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message=str(e)
            )
