"""
FFuF runner for web fuzzing (safe recon mode only).

Gracefully fails if ffuf CLI not installed.
"""
import subprocess
import shutil
import json
from typing import Dict, Any
from .base import BaseRunner, ToolResult


class FfufRunner(BaseRunner):
    """FFuF for web fuzzing in safe recon mode."""

    def __init__(self):
        super().__init__(
            tool_name="ffuf",
            max_runtime_sec=0,  # Unlimited
            output_cap_kb=500
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute ffuf fuzzing (safe recon mode only).

        Expected action_json:
        {
            "tool": "ffuf",
            "arguments": {"url": "https://example.com/FUZZ", "wordlist": "/path/to/wordlist"},
            "target": "https://example.com/FUZZ"
        }
        """
        # Check if ffuf is installed
        if not shutil.which("ffuf"):
            return ToolResult(
                success=False,
                stdout="",
                stderr="ffuf is not installed in this container",
                exit_code=127,
                artifacts=[
                    self._create_artifact(
                        filename="ffuf_error.txt",
                        content="Tool unavailable: ffuf is not installed. Install from: https://github.com/ffuf/ffuf",
                        mime_type="text/plain"
                    )
                ],
                execution_time_sec=0.0,
                error_message="ffuf not installed"
            )

        try:
            target_url = action_json.get("target") or action_json.get("arguments", {}).get("url")
            if not target_url:
                return ToolResult(
                    success=False,
                    stdout="",
                    stderr="No target URL provided",
                    exit_code=1,
                    artifacts=[],
                    execution_time_sec=0.0,
                    error_message="Missing target URL"
                )

            # Build command - safe recon flags only
            cmd = ["ffuf", "-u", target_url, "-json"]
            
            # Add optional arguments if provided
            args = action_json.get("arguments", {})
            if args.get("wordlist") or args.get("-w"):
                wordlist = args.get("wordlist") or args.get("-w")
                cmd.extend(["-w", wordlist])
            if args.get("match_code") or args.get("-mc"):
                match_code = args.get("match_code") or args.get("-mc")
                cmd.extend(["-mc", str(match_code)])
            if args.get("filter_code") or args.get("-fc"):
                filter_code = args.get("filter_code") or args.get("-fc")
                cmd.extend(["-fc", str(filter_code)])
            if args.get("filter_size") or args.get("-fs"):
                filter_size = args.get("filter_size") or args.get("-fs")
                cmd.extend(["-fs", str(filter_size)])
            if args.get("threads") or args.get("-t"):
                threads = args.get("threads") or args.get("-t", 10)
                cmd.extend(["-t", str(threads)])
            if args.get("timeout"):
                cmd.extend(["-timeout", str(args["timeout"])])

            import time
            start_time = time.time()

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.effective_timeout
            )

            execution_time = time.time() - start_time

            # Parse fuzzing results
            findings = []
            for line in result.stdout.strip().split('\n'):
                if line:
                    try:
                        data = json.loads(line)
                        if data.get("result"):
                            findings.append(data["result"])
                    except:
                        pass

            output = f"""FFuF Fuzzing Results
Target: {target_url}
Findings: {len(findings)}
Execution Time: {execution_time:.2f}s

Findings (first 50):
{chr(10).join([json.dumps(f) if isinstance(f, dict) else str(f) for f in findings[:50]])}
"""

            artifacts = [
                self._create_artifact(
                    filename="ffuf_results.json",
                    content=json.dumps({"target": target_url, "findings": findings, "count": len(findings)}, indent=2),
                    mime_type="application/json"
                ),
                self._create_artifact(
                    filename="ffuf_findings.txt",
                    content="\n".join([json.dumps(f) if isinstance(f, dict) else str(f) for f in findings]),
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
                stderr=f"ffuf timed out after {self.max_runtime_sec} seconds",
                exit_code=124,
                artifacts=[],
                execution_time_sec=self.max_runtime_sec,
                error_message="Timeout"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"Error executing ffuf: {str(e)}",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message=str(e)
            )
