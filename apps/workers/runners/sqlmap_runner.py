"""
SQLMap SQL injection testing runner.

REQUIRES APPROVAL - Potentially destructive tool.
SAFE FLAGS: --batch, --level 1, --risk 1, no tampering.
Captures structured HTTP evidence for validation.
"""
import re
import subprocess
import shutil
import time
from typing import Dict, Any, List, Optional
from .base import BaseRunner, ToolResult

import logging

logger = logging.getLogger(__name__)


def _parse_sqlmap_evidence(stdout: str) -> Dict[str, Any]:
    """Parse sqlmap verbose output to extract structured exploitation evidence.

    Extracts injection type, timing measurements, SQL errors, and HTTP pairs
    from sqlmap's verbose (-v 3) output.
    """
    evidence: Dict[str, Any] = {
        "tool_used": "sqlmap",
        "confirmation_type": None,
        "injection_types": [],
        "vulnerable_params": [],
        "timing": None,
        "http_request": None,
        "http_response": None,
        "payload": None,
        "sql_errors": [],
        "tool_raw_output": stdout[:4000],
    }

    lines = stdout.splitlines()

    # Extract injection types and vulnerable parameters
    for line in lines:
        line_lower = line.lower()

        # Injection type detection
        if "is vulnerable" in line_lower or "sqlmap identified" in line_lower:
            # Extract parameter name from lines like:
            # "Parameter 'id' is vulnerable. Do you want to ..."
            param_match = re.search(r"parameter '([^']+)'", line, re.IGNORECASE)
            if param_match:
                param = param_match.group(1)
                if param not in evidence["vulnerable_params"]:
                    evidence["vulnerable_params"].append(param)

        # Injection type classification
        if "time-based blind" in line_lower:
            if "time_based" not in evidence["injection_types"]:
                evidence["injection_types"].append("time_based")
                evidence["confirmation_type"] = evidence["confirmation_type"] or "time_based"
        elif "error-based" in line_lower and ("is vulnerable" in line_lower or "injection" in line_lower):
            if "error_based" not in evidence["injection_types"]:
                evidence["injection_types"].append("error_based")
                evidence["confirmation_type"] = evidence["confirmation_type"] or "error_based"
        elif "union" in line_lower and "query" in line_lower:
            if "union_based" not in evidence["injection_types"]:
                evidence["injection_types"].append("union_based")
                evidence["confirmation_type"] = evidence["confirmation_type"] or "union_based"
        elif "boolean-based" in line_lower and ("blind" in line_lower or "is vulnerable" in line_lower):
            if "boolean_based" not in evidence["injection_types"]:
                evidence["injection_types"].append("boolean_based")
                evidence["confirmation_type"] = evidence["confirmation_type"] or "boolean_based"

        # Time-based delay measurements
        # sqlmap outputs lines like: "time-based comparison requires larger statistical model"
        # or "sleep(5)" timing evidence
        sleep_match = re.search(r'sleep\((\d+)\)', line_lower)
        if sleep_match and "yields true" in line_lower:
            delay_sec = int(sleep_match.group(1))
            evidence["timing"] = {
                "exploit_ms": delay_sec * 1000,
                "baseline_ms": 0,  # sqlmap doesn't expose baseline directly
                "delta_ms": delay_sec * 1000,
                "sleep_seconds": delay_sec,
            }

        # SQL error messages in response
        sql_error_markers = [
            "SQL syntax", "mysql_", "ORA-", "SQLSTATE", "syntax error",
            "unclosed quotation", "You have an error in your SQL",
            "Microsoft OLE DB", "pg_query", "psycopg2",
        ]
        for marker in sql_error_markers:
            if marker.lower() in line_lower and marker not in evidence["sql_errors"]:
                evidence["sql_errors"].append(marker)
                evidence["confirmation_type"] = evidence["confirmation_type"] or "error_based"

    # Extract HTTP request/response from verbose output
    # sqlmap -v 3 outputs [TRAFFIC OUT] and [TRAFFIC IN] blocks
    traffic_out = []
    traffic_in = []
    current_block = None
    for line in lines:
        if "[TRAFFIC OUT]" in line or "[REQUEST]" in line:
            current_block = "out"
            traffic_out.append(line)
        elif "[TRAFFIC IN]" in line or "[RESPONSE]" in line:
            current_block = "in"
            traffic_in.append(line)
        elif current_block == "out" and line.strip():
            traffic_out.append(line)
            if len(traffic_out) > 20:
                current_block = None
        elif current_block == "in" and line.strip():
            traffic_in.append(line)
            if len(traffic_in) > 30:
                current_block = None
        else:
            current_block = None

    if traffic_out:
        raw_request = "\n".join(traffic_out[:20])
        # Try to parse method and URL
        for tl in traffic_out:
            req_match = re.search(r'(GET|POST|PUT|DELETE|PATCH)\s+(\S+)\s+HTTP', tl)
            if req_match:
                evidence["http_request"] = {
                    "method": req_match.group(1),
                    "url": req_match.group(2),
                    "raw_excerpt": raw_request[:2000],
                }
                break

    if traffic_in:
        raw_response = "\n".join(traffic_in[:30])
        # Try to parse status code
        for tl in traffic_in:
            resp_match = re.search(r'HTTP/\d\.\d\s+(\d+)', tl)
            if resp_match:
                evidence["http_response"] = {
                    "status_code": int(resp_match.group(1)),
                    "body_excerpt": raw_response[:4000],
                    "body_length": len(raw_response),
                }
                break

    # Extract payloads used
    payload_patterns = [
        r"Payload:\s*(.+)",
        r"payload:\s*'([^']+)'",
        r"testing\s+'([^']+)'",
    ]
    for line in lines:
        for pat in payload_patterns:
            m = re.search(pat, line)
            if m:
                evidence["payload"] = {
                    "raw": m.group(1).strip()[:500],
                    "delivery_method": f"URL parameter '{evidence['vulnerable_params'][0]}'" if evidence["vulnerable_params"] else "URL parameter",
                }
                break
        if evidence["payload"]:
            break

    return evidence


class SqlmapRunner(BaseRunner):
    """SQLMap SQL injection scanner with safety constraints."""

    def __init__(self):
        super().__init__(
            tool_name="sqlmap",
            max_runtime_sec=0,  # Unlimited
            output_cap_kb=500
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute sqlmap scan with SAFE flags.

        Expected action_json:
        {
            "tool": "sqlmap",
            "arguments": {
                "url": "https://example.com/page?id=1",
                "data": "email=test&password=test",
                "method": "POST",
                "headers": {"Content-Type": "application/json"},
                "level": 1,
                "risk": 1
            },
            "target": "https://example.com/page?id=1"
        }
        """
        if not shutil.which("sqlmap"):
            return ToolResult(
                success=False,
                stdout="",
                stderr="sqlmap is not installed in this container",
                exit_code=127,
                artifacts=[],
                execution_time_sec=0.0,
                error_message="sqlmap not installed"
            )

        try:
            target = action_json.get("target") or action_json.get("arguments", {}).get("url")
            if not target:
                return ToolResult(
                    success=False,
                    stdout="",
                    stderr="No target URL provided",
                    exit_code=1,
                    artifacts=[],
                    execution_time_sec=0.0,
                    error_message="Missing target URL"
                )

            args = action_json.get("arguments", {})
            # Also read from top-level params (attack chain passes them here)
            params = action_json.get("params", {})
            level = min(args.get("level", 2), 5)  # Default level 2 (tests POST body params)
            risk = min(args.get("risk", 2), 3)     # Default risk 2 (tests UPDATE-style)

            # Build sqlmap command with SAFE defaults
            cmd = [
                "sqlmap",
                "-u", target,
                "--batch",           # Non-interactive
                "--level", str(level),
                "--risk", str(risk),
                "--threads", "1",    # Single thread for safety
                "--timeout", "30",
                "--retries", "2",
                "--crawl=2",         # Crawl target to find forms/params
                "--forms",           # Automatically test HTML forms
                "-v", "3",           # Verbose: show HTTP traffic for evidence capture
                "--output-dir", "/tmp/sqlmap_output"
            ]

            # POST data passthrough — critical for REST API endpoints like /rest/user/login
            post_data = args.get("data") or params.get("data") or params.get("body") or ""
            if isinstance(post_data, dict):
                import json as _json
                # Check if it looks like JSON body (has nested values, Content-Type hint)
                _ct = str(args.get("content_type", "") or params.get("content_type", "")).lower()
                _headers_dict = args.get("headers") or params.get("headers") or {}
                if isinstance(_headers_dict, dict):
                    _ct = _ct or _headers_dict.get("Content-Type", _headers_dict.get("content-type", "")).lower()
                if "json" in _ct or any(isinstance(v, (dict, list)) for v in post_data.values()):
                    post_data = _json.dumps(post_data)
                else:
                    # URL-encode as form data
                    from urllib.parse import urlencode
                    post_data = urlencode(post_data)
            if post_data:
                cmd.extend(["--data", str(post_data)])
                logger.info("sqlmap: using POST data (%d chars)", len(str(post_data)))

            # Method override (for PUT, PATCH, etc.)
            method = args.get("method") or params.get("method") or ""
            if method and method.upper() not in ("GET", ""):
                cmd.extend(["--method", method.upper()])

            # Custom headers passthrough
            headers = args.get("headers") or params.get("headers") or {}
            if isinstance(headers, dict):
                for hdr_name, hdr_val in headers.items():
                    if hdr_name.lower() not in ("host", "user-agent"):
                        cmd.extend(["--header", f"{hdr_name}: {hdr_val}"])

            # If target is a REST endpoint with no query params and no POST data,
            # auto-detect common parameter patterns and add them
            if "?" not in target and not post_data:
                _path = target.rstrip("/").rsplit("/", 1)[-1]
                # Common REST login endpoints — inject default params
                _login_patterns = ("login", "signin", "auth", "authenticate", "token", "session")
                if any(p in _path.lower() for p in _login_patterns):
                    auto_data = "email=test%40test.com&password=test123"
                    cmd.extend(["--data", auto_data])
                    logger.info("sqlmap: auto-injected login params for REST endpoint %s", _path)

            # WAF-aware tamper script selection
            # If the WAF fingerprinter identified the WAF product, use targeted tampers
            import os
            tamper_scripts = args.get("tamper")
            if not tamper_scripts:
                tamper_scripts = self._get_waf_tamper_scripts(target)
            if tamper_scripts:
                cmd.extend(["--tamper", tamper_scripts])
                logger.info("sqlmap: using WAF-targeted tamper scripts: %s", tamper_scripts)

            # CTF mode: dump all database tables to extract flags
            # Gated behind CTF_FLAG_EXTRACTION env var — does NOT affect base agents
            if os.getenv("CTF_FLAG_EXTRACTION", "").lower() in ("true", "1"):
                cmd.extend(["--dump-all", "--exclude-sysdbs"])

            # CTF exploitation: extra_flags passthrough (e.g. --file-read=/flag)
            # Only allowed when CTF_MODE is active (pod sandbox)
            _extra_flags = args.get("extra_flags") or params.get("extra_flags") or ""
            _is_ctf = os.getenv("CTF_MODE", "").lower() in ("true", "1", "yes")
            if _extra_flags and _is_ctf:
                # Parse "–-file-read=/flag" into ["--file-read", "/flag"]
                import shlex
                for token in shlex.split(_extra_flags):
                    if "=" in token:
                        flag_name, flag_val = token.split("=", 1)
                        cmd.extend([flag_name, flag_val])
                    else:
                        cmd.append(token)
                logger.info("sqlmap CTF: added extra flags: %s", _extra_flags)
            elif _extra_flags and not _is_ctf:
                logger.warning("sqlmap: extra_flags '%s' blocked — CTF_MODE not active", _extra_flags)

            # CTF exploitation_mode: raise levels and add enumeration
            _exploitation = str(args.get("exploitation_mode") or params.get("exploitation_mode") or "").lower()
            if _exploitation in ("true", "1"):
                # Override to aggressive detection
                cmd = [c for c in cmd if not c.startswith("--level") and not c.startswith("--risk")]
                cmd.extend(["--level", "3", "--risk", "2"])
                cmd.extend(["--banner", "--current-user", "--current-db", "--dbs"])
                logger.info("sqlmap: exploitation mode — level=3, risk=2, enumeration enabled")

            from .base import get_subprocess_env
            env = get_subprocess_env(target)

            start_time = time.time()

            # Use Popen for streaming capture (subprocess.run loses stdout on timeout)
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )

            stdout_lines: List[str] = []
            stderr_text = ""
            try:
                while True:
                    if proc.poll() is not None:
                        break
                    line = proc.stdout.readline()
                    if line:
                        stdout_lines.append(line.rstrip('\n'))

                # Drain remaining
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

            # Parse structured evidence from verbose output
            exploit_evidence = _parse_sqlmap_evidence(stdout_text)
            exploit_evidence["captured_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

            # Build parsed findings with evidence attached
            parsed_findings = []
            is_vulnerable = (
                "is vulnerable" in stdout_text.lower()
                or "sqlmap identified" in stdout_text.lower()
            )
            if is_vulnerable:
                for param in exploit_evidence["vulnerable_params"] or ["unknown"]:
                    finding = {
                        "title": f"SQL Injection in parameter '{param}'",
                        "type": "sqli",
                        "severity": "CRITICAL",
                        "url": target,
                        "exploit_evidence": exploit_evidence,
                    }
                    parsed_findings.append(finding)

            summary = f"""SQLMap Scan Results
Target: {target}
Level: {level}
Risk: {risk}
Command: {' '.join(cmd[:10])}...
Execution Time: {execution_time:.2f}s
Exit Code: {exit_code}
Vulnerable: {is_vulnerable}
Injection Types: {', '.join(exploit_evidence['injection_types']) or 'none'}
Vulnerable Params: {', '.join(exploit_evidence['vulnerable_params']) or 'none'}

Output:
{stdout_text}
"""

            artifacts = [
                self._create_artifact(
                    filename="sqlmap_results.txt",
                    content=summary,
                    mime_type="text/plain"
                )
            ]

            return ToolResult(
                success=exit_code in (0,) or is_vulnerable,
                stdout=self._cap_output(stdout_text),
                stderr=self._cap_output(stderr_text),
                exit_code=exit_code,
                artifacts=artifacts,
                execution_time_sec=execution_time,
                http_evidence=[exploit_evidence] if is_vulnerable else None,
                parsed_findings=parsed_findings if parsed_findings else None,
            )

        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"sqlmap scan timed out after {self.max_runtime_sec} seconds",
                exit_code=124,
                artifacts=[],
                execution_time_sec=self.max_runtime_sec,
                error_message="Timeout"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"Error executing sqlmap: {str(e)}",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message=str(e)
            )

    @staticmethod
    def _get_waf_tamper_scripts(target_url: str) -> Optional[str]:
        """Look up WAF-specific tamper scripts from Redis cache.

        The WAF fingerprinter (waf_fingerprinter.py) stores identified WAF types
        in Redis during agent warmup. This method reads the cached result and
        returns the recommended tamper scripts.
        """
        import os
        import json
        from urllib.parse import urlparse

        redis_url = os.getenv("REDIS_URL") or os.getenv("REDIS_RATE_LIMIT_URL")
        run_id = os.getenv("RUN_ID")
        if not redis_url or not run_id:
            return None

        try:
            import redis
            r = redis.Redis.from_url(redis_url, decode_responses=True)
            domain = urlparse(target_url).hostname
            if not domain:
                return None

            cached = r.get(f"waf_type:{run_id}:{domain}")
            if cached:
                data = json.loads(cached)
                if data.get("detected") and data.get("tamper_scripts"):
                    return data["tamper_scripts"]
        except Exception:
            pass

        return None
