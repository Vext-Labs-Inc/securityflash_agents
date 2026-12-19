"""
DNSx runner for DNS resolution and enumeration.

Uses Python socket/dns fallback if dnsx CLI not installed.
"""
import subprocess
import shutil
import socket
import json
import time
from typing import Dict, Any, List, Tuple
from .base import BaseRunner, ToolResult


def resolve_dns_python(domain: str) -> Tuple[List[Dict[str, Any]], str]:
    """
    Resolve DNS using Python's socket module as fallback.

    Returns:
        Tuple of (records list, error string)
    """
    records = []
    errors = []

    # Strip any protocol prefix
    if domain.startswith("http://"):
        domain = domain[7:]
    elif domain.startswith("https://"):
        domain = domain[8:]

    # Remove path and port if present
    domain = domain.split("/")[0].split(":")[0]

    # A record (IPv4)
    try:
        ipv4_addresses = socket.gethostbyname_ex(domain)[2]
        for ip in ipv4_addresses:
            records.append({"host": domain, "type": "A", "address": ip})
    except socket.gaierror as e:
        errors.append(f"A record: {e}")
    except Exception as e:
        errors.append(f"A record error: {e}")

    # AAAA record (IPv6) - try to resolve
    try:
        info = socket.getaddrinfo(domain, None, socket.AF_INET6)
        ipv6_addresses = list(set([addr[4][0] for addr in info]))
        for ip in ipv6_addresses:
            records.append({"host": domain, "type": "AAAA", "address": ip})
    except socket.gaierror:
        pass  # IPv6 not available is common
    except Exception:
        pass

    # CNAME - try to get canonical name
    try:
        cname = socket.gethostbyname_ex(domain)[0]
        if cname != domain:
            records.append({"host": domain, "type": "CNAME", "target": cname})
    except Exception:
        pass

    error_str = "; ".join(errors) if errors else ""
    return records, error_str


class DnsxRunner(BaseRunner):
    """DNSx for DNS resolution and enumeration."""

    def __init__(self):
        super().__init__(
            tool_name="dnsx",
            max_runtime_sec=0,  # Unlimited
            output_cap_kb=100
        )

    def _run_python_fallback(self, domain: str, start_time: float) -> ToolResult:
        """Run DNS resolution using Python's socket module as fallback."""
        records, error_str = resolve_dns_python(domain)
        execution_time = time.time() - start_time

        if not records and error_str:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"DNS resolution failed: {error_str}",
                exit_code=1,
                artifacts=[],
                execution_time_sec=execution_time,
                error_message=f"DNS resolution failed: {error_str}"
            )

        output = f"""DNS Resolution Results (Python fallback)
Domain: {domain}
Records Found: {len(records)}
Execution Time: {execution_time:.2f}s

Records:
{chr(10).join([json.dumps(r) for r in records[:50]])}
"""

        artifacts = [
            self._create_artifact(
                filename="dnsx_results.json",
                content=json.dumps({"domain": domain, "records": records, "count": len(records), "method": "python_fallback"}, indent=2),
                mime_type="application/json"
            ),
            self._create_artifact(
                filename="dnsx_records.txt",
                content="\n".join([json.dumps(r) for r in records]),
                mime_type="text/plain"
            )
        ]

        return ToolResult(
            success=len(records) > 0,
            stdout=self._cap_output(output),
            stderr=error_str,
            exit_code=0 if records else 1,
            artifacts=artifacts,
            execution_time_sec=execution_time
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute dnsx.

        Expected action_json:
        {
            "tool": "dnsx",
            "arguments": {"domain": "example.com"},
            "target": "example.com"
        }
        """
        start_time = time.time()

        # Get domain early so we can use Python fallback
        domain = action_json.get("target") or action_json.get("arguments", {}).get("domain")
        if not domain:
            return ToolResult(
                success=False,
                stdout="",
                stderr="No domain provided",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message="Missing domain"
            )

        # Check if dnsx is installed - if not, use Python fallback
        if not shutil.which("dnsx"):
            return self._run_python_fallback(domain, start_time)

        try:
            # Build command - pipe domain via stdin (dnsx -d requires -w wordlist)
            cmd = ["dnsx", "-json"]

            # Add optional arguments if provided
            args = action_json.get("arguments", {})
            if args.get("recursive") or args.get("-r"):
                cmd.append("-r")
            if args.get("timeout"):
                cmd.extend(["-timeout", str(args["timeout"])])

            # Strip protocol/path from domain for DNS resolution
            clean_domain = domain
            if clean_domain.startswith("http://"):
                clean_domain = clean_domain[7:]
            elif clean_domain.startswith("https://"):
                clean_domain = clean_domain[8:]
            clean_domain = clean_domain.split("/")[0].split(":")[0]

            result = subprocess.run(
                cmd,
                input=clean_domain + "\n",
                capture_output=True,
                text=True,
                timeout=self.effective_timeout
            )

            execution_time = time.time() - start_time

            # Parse DNS records
            records = []
            for line in result.stdout.strip().split('\n'):
                if line:
                    try:
                        data = json.loads(line)
                        records.append(data)
                    except:
                        # If not JSON, treat as plain text
                        records.append({"host": line})

            output = f"""DNSx Results
Domain: {domain}
Records Found: {len(records)}
Execution Time: {execution_time:.2f}s

Records:
{chr(10).join([json.dumps(r) if isinstance(r, dict) else str(r) for r in records[:50]])}  # Cap at 50
"""

            artifacts = [
                self._create_artifact(
                    filename="dnsx_results.json",
                    content=json.dumps({"domain": domain, "records": records, "count": len(records)}, indent=2),
                    mime_type="application/json"
                ),
                self._create_artifact(
                    filename="dnsx_records.txt",
                    content="\n".join([json.dumps(r) if isinstance(r, dict) else str(r) for r in records]),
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
                stderr=f"dnsx timed out after {self.max_runtime_sec} seconds",
                exit_code=124,
                artifacts=[],
                execution_time_sec=self.max_runtime_sec,
                error_message="Timeout"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                stdout="",
                stderr=f"Error executing dnsx: {str(e)}",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message=str(e)
            )
