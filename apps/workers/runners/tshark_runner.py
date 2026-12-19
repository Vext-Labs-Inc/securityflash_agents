"""
tshark CLI runner for network traffic capture and analysis.

Captures packets for a limited duration to provide evidence-grade
HTTP request/response logs. Only available on Kali-image agents.
"""
import shutil
import subprocess
import time
from typing import Dict, Any, List

from .base import BaseRunner, ToolResult, get_subprocess_env

import logging

logger = logging.getLogger(__name__)


class TsharkRunner(BaseRunner):
    """tshark CLI runner for packet capture and protocol analysis."""

    def __init__(self):
        super().__init__(
            tool_name="tshark",
            max_runtime_sec=0,  # Unlimited (effective_timeout → None)
            output_cap_kb=200,
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute tshark capture against a target.

        Expected action_json:
        {
            "target": "10.0.1.50",
            "arguments": {
                "duration": 30,
                "packet_count": 100,
                "filter": "http",
                "interface": "any"
            }
        }
        """
        if not shutil.which("tshark"):
            return ToolResult(
                success=False,
                stdout="",
                stderr="tshark is not installed in this container (requires Kali image)",
                exit_code=127,
                artifacts=[],
                execution_time_sec=0.0,
                error_message="tshark not installed",
            )

        target = action_json.get("target", "")
        args = action_json.get("arguments", {})
        duration = min(int(args.get("duration", 30)), 60)  # Cap at 60s
        packet_count = min(int(args.get("packet_count", 100)), 500)  # Cap at 500 packets
        capture_filter = args.get("filter", "")
        interface = args.get("interface", "any")

        # Build capture filter: combine user filter with target host filter
        filters = []
        if target:
            # Extract hostname for BPF filter
            host = target.split("://")[-1].split("/")[0].split(":")[0]
            filters.append(f"host {host}")
        if capture_filter:
            filters.append(capture_filter)

        bpf_filter = " and ".join(filters) if filters else ""

        cmd = [
            "tshark",
            "-i", interface,
            "-c", str(packet_count),
            "-a", f"duration:{duration}",
            "-T", "fields",
            "-e", "frame.number",
            "-e", "frame.time",
            "-e", "ip.src",
            "-e", "ip.dst",
            "-e", "tcp.srcport",
            "-e", "tcp.dstport",
            "-e", "http.request.method",
            "-e", "http.request.uri",
            "-e", "http.response.code",
            "-e", "http.content_type",
            "-E", "header=y",
            "-E", "separator=|",
        ]

        if bpf_filter:
            cmd.extend(["-f", bpf_filter])

        logger.info("tshark: capturing %d packets (max %ds) for %s", packet_count, duration, target)

        try:
            start_time = time.time()
            env = get_subprocess_env(target)

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=duration + 10,  # Slightly longer than capture duration
                env=env,
            )

            execution_time = time.time() - start_time
            stdout = self._cap_output(result.stdout)
            stderr = self._cap_output(result.stderr)

            # Count captured packets
            lines = [l for l in stdout.strip().splitlines() if l.strip() and not l.startswith("frame")]
            packet_count_actual = len(lines)

            artifacts = [
                self._create_artifact(
                    filename="tshark_capture.txt",
                    content=f"Target: {target}\nFilter: {bpf_filter}\n"
                            f"Duration: {duration}s\nPackets captured: {packet_count_actual}\n"
                            f"Execution Time: {execution_time:.2f}s\n\n{stdout}",
                    mime_type="text/plain",
                )
            ]

            # tshark exit code 0 = success, 1 = no packets (not necessarily error)
            success = result.returncode in (0, 1)

            return ToolResult(
                success=success,
                stdout=stdout,
                stderr=stderr,
                exit_code=result.returncode,
                artifacts=artifacts,
                execution_time_sec=execution_time,
            )

        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"tshark capture timed out after {duration + 10}s",
                exit_code=124,
                artifacts=[],
                execution_time_sec=float(duration + 10),
                error_message="Timeout",
            )
        except Exception as e:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"Error executing tshark: {e}",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message=str(e),
            )
