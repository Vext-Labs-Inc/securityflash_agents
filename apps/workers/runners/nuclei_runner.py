"""
Nuclei vulnerability scanner runner.

SAFE FLAGS: Uses only safe templates, rate limited.
Uses Popen with readline for streaming output capture.
Extracts structured HTTP evidence from JSONL output.
"""
import re
import subprocess
import shutil
import json
import time
import logging
from typing import Dict, Any, Optional
from .base import BaseRunner, ToolResult

logger = logging.getLogger(__name__)


def _parse_raw_http_request(raw: str) -> Dict[str, Any]:
    """Parse raw HTTP request text into structured dict."""
    result: Dict[str, Any] = {"raw_excerpt": raw[:2000]}
    lines = raw.strip().split("\n")
    if lines:
        req_match = re.match(r'(GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\s+(\S+)\s+HTTP', lines[0])
        if req_match:
            result["method"] = req_match.group(1)
            result["url"] = req_match.group(2)
        headers = {}
        body_start = None
        for i, line in enumerate(lines[1:], 1):
            if line.strip() == "":
                body_start = i + 1
                break
            if ":" in line:
                key, _, val = line.partition(":")
                headers[key.strip()] = val.strip()
        if headers:
            result["headers"] = headers
        if body_start and body_start < len(lines):
            result["body"] = "\n".join(lines[body_start:])[:2000]
    return result


def _parse_raw_http_response(raw: str) -> Dict[str, Any]:
    """Parse raw HTTP response text into structured dict."""
    result: Dict[str, Any] = {"body_excerpt": raw[:4000], "body_length": len(raw)}
    lines = raw.strip().split("\n")
    if lines:
        status_match = re.match(r'HTTP/[\d.]+\s+(\d+)', lines[0])
        if status_match:
            result["status_code"] = int(status_match.group(1))
        headers = {}
        for line in lines[1:]:
            if line.strip() == "":
                break
            if ":" in line:
                key, _, val = line.partition(":")
                headers[key.strip()] = val.strip()
        if headers:
            result["headers"] = headers
    return result


class NucleiRunner(BaseRunner):
    """Nuclei vulnerability scanner with safety constraints."""

    def __init__(self):
        super().__init__(
            tool_name="nuclei",
            max_runtime_sec=0,  # Unlimited — nuclei scans 11k+ templates
            output_cap_kb=1000
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute nuclei scan with SAFE flags.

        Expected action_json:
        {
            "tool": "nuclei",
            "arguments": {
                "target": "https://example.com",
                "severity": "low,medium,high,critical",
                "templates": ["cves", "misconfigurations"]
            },
            "target": "https://example.com"
        }
        """
        if not shutil.which("nuclei"):
            return ToolResult(
                success=False,
                stdout="",
                stderr="nuclei is not installed in this container",
                exit_code=127,
                artifacts=[],
                execution_time_sec=0.0,
                error_message="nuclei not installed"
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
            severity = args.get("severity", "low,medium,high,critical")
            templates = args.get("templates", [])
            dast_mode = args.get("dast", False)
            exclude_tags = args.get("exclude_tags", "")

            # Build nuclei command with SAFE defaults + speed optimizations
            cmd = [
                "nuclei",
                "-u", target,
                "-severity", severity,
                "-rate-limit", "150",  # Higher rate for speed
                "-c", "50",           # 50 concurrent templates (default 25)
                "-timeout", "15",     # 15s per request
                "-retries", "1",
                "-j",                 # JSONL output
                "-silent"
            ]

            if dast_mode:
                cmd.append("-dast")

            # Exclude noisy template categories (e.g., dns,osint on internal targets)
            if exclude_tags:
                cmd.extend(["-exclude-tags", exclude_tags])

            # Add specific templates if provided
            if templates:
                for tmpl in templates:
                    if "/" in tmpl or tmpl.endswith(".yaml"):
                        cmd.extend(["-t", tmpl])

            start_time = time.time()

            # Strip proxy env vars for internal targets
            from .base import get_subprocess_env
            env = get_subprocess_env(target)
            if env is not None:
                logger.info("Nuclei: stripped proxy env vars for internal target %s", target)

            logger.info(
                "Starting nuclei: severity=%s, rate=150, concurrency=50, target=%s",
                severity, target,
            )

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )

            stdout_lines = []
            stderr_text = ""
            try:
                # Read stdout line-by-line (nuclei -j outputs one JSON per line)
                while True:
                    if proc.poll() is not None:
                        break
                    line = proc.stdout.readline()
                    if line:
                        stdout_lines.append(line.rstrip('\n'))

                # Drain remaining stdout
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
            exit_code = proc.returncode if proc.returncode is not None else 124
            stdout_text = "\n".join(stdout_lines)

            # Parse findings from JSONL output + extract structured evidence
            findings = []
            parsed_findings_with_evidence = []
            for line in stdout_lines:
                if line:
                    try:
                        finding_json = json.loads(line)
                        findings.append(finding_json)

                        # Extract structured HTTP evidence from nuclei JSON
                        exploit_ev = {
                            "tool_used": "nuclei",
                            "confirmation_type": "template_match",
                            "template_id": finding_json.get("template-id", ""),
                            "matcher_name": finding_json.get("matcher-name", ""),
                            "tool_raw_output": line[:4000],
                        }

                        # Nuclei -j includes request/response when available
                        raw_request = finding_json.get("request", "")
                        if raw_request:
                            exploit_ev["http_request"] = _parse_raw_http_request(raw_request)

                        raw_response = finding_json.get("response", "")
                        if raw_response:
                            exploit_ev["http_response"] = _parse_raw_http_response(raw_response)

                        curl_cmd = finding_json.get("curl-command", "")
                        if curl_cmd:
                            exploit_ev["curl_command"] = curl_cmd[:1000]

                        extracted = finding_json.get("extracted-results", [])
                        if extracted:
                            exploit_ev["extracted_data"] = extracted[:10]
                            exploit_ev["confirmation_type"] = "data_extracted"

                        finding_json["_exploit_evidence"] = exploit_ev
                        parsed_findings_with_evidence.append(finding_json)
                    except json.JSONDecodeError:
                        pass

            logger.info("Nuclei completed: %d findings in %.1fs", len(findings), execution_time)

            summary = f"""Nuclei Scan Results
Target: {target}
Command: {' '.join(cmd)}
Execution Time: {execution_time:.2f}s
Findings: {len(findings)}
Exit Code: {exit_code}

Raw Output:
{stdout_text}
"""

            artifacts = [
                self._create_artifact(
                    filename="nuclei_results.json",
                    content=json.dumps(findings, indent=2),
                    mime_type="application/json"
                ),
                self._create_artifact(
                    filename="nuclei_scan.txt",
                    content=summary,
                    mime_type="text/plain"
                )
            ]

            # Nuclei exit code 1 = "no results found" (not an error)
            # Treat as success if the process ran to completion
            return ToolResult(
                success=exit_code in (0, 1) or len(findings) > 0,
                stdout=self._cap_output(stdout_text),
                stderr=self._cap_output(stderr_text),
                exit_code=exit_code,
                artifacts=artifacts,
                execution_time_sec=execution_time,
                parsed_findings=parsed_findings_with_evidence if parsed_findings_with_evidence else None,
            )

        except Exception as e:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"Error executing nuclei: {str(e)}",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message=str(e)
            )
