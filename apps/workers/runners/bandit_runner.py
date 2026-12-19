"""
Bandit SAST runner — Python-specific static analysis.

Scans Python source code for common security issues: SQL injection,
subprocess injection, hardcoded passwords, weak cryptography,
insecure deserialization, and more.
"""
import json
import subprocess
import shutil
import time
from typing import Dict, Any, List
from .base import BaseRunner, ToolResult


# Map Bandit severity to VEXT severity
SEVERITY_MAP = {
    "HIGH": "HIGH",
    "MEDIUM": "MEDIUM",
    "LOW": "LOW",
}

# Map Bandit confidence to validation confidence
CONFIDENCE_MAP = {
    "HIGH": "0.90",
    "MEDIUM": "0.70",
    "LOW": "0.40",
}

# Map Bandit test IDs to CWE IDs
BANDIT_CWE_MAP = {
    "B101": ["CWE-703"],    # assert_used
    "B102": ["CWE-78"],     # exec_used
    "B103": ["CWE-276"],    # set_bad_file_permissions
    "B104": ["CWE-1188"],   # hardcoded_bind_all_interfaces
    "B105": ["CWE-259"],    # hardcoded_password_string
    "B106": ["CWE-259"],    # hardcoded_password_funcarg
    "B107": ["CWE-259"],    # hardcoded_password_default
    "B108": ["CWE-377"],    # hardcoded_tmp_directory
    "B110": ["CWE-390"],    # try_except_pass
    "B112": ["CWE-390"],    # try_except_continue
    "B201": ["CWE-94"],     # flask_debug_true
    "B301": ["CWE-502"],    # pickle
    "B302": ["CWE-502"],    # marshal
    "B303": ["CWE-328"],    # md5/sha1
    "B304": ["CWE-327"],    # des
    "B305": ["CWE-327"],    # cipher
    "B306": ["CWE-377"],    # mktemp
    "B307": ["CWE-78"],     # eval
    "B308": ["CWE-94"],     # mark_safe
    "B310": ["CWE-22"],     # urllib_urlopen
    "B311": ["CWE-330"],    # random
    "B312": ["CWE-295"],    # telnetlib
    "B313": ["CWE-611"],    # xml_bad_cElementTree
    "B314": ["CWE-611"],    # xml_bad_ElementTree
    "B315": ["CWE-611"],    # xml_bad_expat
    "B316": ["CWE-611"],    # xml_bad_minidom
    "B317": ["CWE-611"],    # xml_bad_pulldom
    "B318": ["CWE-611"],    # xml_bad_sax
    "B320": ["CWE-611"],    # xml_bad_etree
    "B321": ["CWE-319"],    # ftp_related
    "B322": ["CWE-78"],     # input
    "B323": ["CWE-295"],    # unverified_context
    "B324": ["CWE-328"],    # hashlib_new_insecure_functions
    "B325": ["CWE-377"],    # tempnam
    "B401": ["CWE-319"],    # import_telnetlib
    "B402": ["CWE-319"],    # import_ftplib
    "B403": ["CWE-502"],    # import_pickle
    "B404": ["CWE-78"],     # import_subprocess
    "B405": ["CWE-611"],    # import_xml_etree
    "B406": ["CWE-611"],    # import_xml_sax
    "B407": ["CWE-611"],    # import_xml_expat
    "B408": ["CWE-611"],    # import_xml_minidom
    "B409": ["CWE-611"],    # import_xml_pulldom
    "B410": ["CWE-611"],    # import_lxml
    "B411": ["CWE-611"],    # import_xmlrpclib
    "B412": ["CWE-295"],    # import_httpoxy
    "B413": ["CWE-327"],    # import_pycrypto
    "B501": ["CWE-295"],    # request_with_no_cert_validation
    "B502": ["CWE-295"],    # ssl_with_bad_version
    "B503": ["CWE-295"],    # ssl_with_bad_defaults
    "B504": ["CWE-295"],    # ssl_with_no_version
    "B505": ["CWE-327"],    # weak_cryptographic_key
    "B506": ["CWE-918"],    # yaml_load
    "B507": ["CWE-295"],    # ssh_no_host_key_verification
    "B601": ["CWE-78"],     # paramiko_calls
    "B602": ["CWE-78"],     # subprocess_popen_with_shell
    "B603": ["CWE-78"],     # subprocess_without_shell_equals_true
    "B604": ["CWE-78"],     # any_other_function_with_shell_equals_true
    "B605": ["CWE-78"],     # start_process_with_a_shell
    "B606": ["CWE-78"],     # start_process_with_no_shell
    "B607": ["CWE-78"],     # start_process_with_partial_path
    "B608": ["CWE-89"],     # hardcoded_sql_expressions
    "B609": ["CWE-78"],     # linux_commands_wildcard_injection
    "B610": ["CWE-78"],     # django_extra_used
    "B611": ["CWE-78"],     # django_rawsql_used
    "B701": ["CWE-94"],     # jinja2_autoescape_false
    "B702": ["CWE-79"],     # use_of_mako_templates
    "B703": ["CWE-79"],     # django_mark_safe
}

# Map Bandit test IDs to VEXT categories
BANDIT_CATEGORY_MAP = {
    "B105": "EXPOSURE", "B106": "EXPOSURE", "B107": "EXPOSURE",
    "B301": "INJECTION", "B302": "INJECTION",
    "B303": "CRYPTO", "B304": "CRYPTO", "B305": "CRYPTO", "B324": "CRYPTO",
    "B307": "INJECTION", "B322": "INJECTION",
    "B501": "CRYPTO", "B502": "CRYPTO", "B503": "CRYPTO", "B504": "CRYPTO", "B505": "CRYPTO",
    "B601": "INJECTION", "B602": "INJECTION", "B603": "INJECTION",
    "B604": "INJECTION", "B605": "INJECTION", "B606": "INJECTION",
    "B608": "INJECTION", "B609": "INJECTION", "B610": "INJECTION", "B611": "INJECTION",
    "B701": "INJECTION", "B702": "INJECTION", "B703": "INJECTION",
    "B313": "CONFIG", "B314": "CONFIG", "B315": "CONFIG", "B316": "CONFIG",
    "B317": "CONFIG", "B318": "CONFIG", "B320": "CONFIG",
    "B103": "CONFIG", "B104": "CONFIG",
    "B311": "CRYPTO",
}


def _parse_bandit_findings(stdout: str) -> List[Dict[str, Any]]:
    """Parse Bandit JSON output into structured findings."""
    findings = []
    try:
        data = json.loads(stdout)
        results = data.get("results", [])

        for result in results:
            test_id = result.get("test_id", "")
            test_name = result.get("test_name", "")
            severity = result.get("issue_severity", "MEDIUM")
            confidence = result.get("issue_confidence", "MEDIUM")
            filename = result.get("filename", "")
            line_number = result.get("line_number", 0)
            line_range = result.get("line_range", [line_number])
            code = result.get("code", "")
            issue_text = result.get("issue_text", "")
            more_info = result.get("more_info", "")

            # Build description
            desc_parts = [
                f"**Rule:** `{test_id}` ({test_name})\n",
                f"{issue_text}\n",
            ]
            if code:
                desc_parts.append(f"**Vulnerable code:**\n```python\n{code.strip()}\n```\n")
            desc_parts.append(f"**Location:** `{filename}` line {line_number}\n")
            desc_parts.append(f"**Confidence:** {confidence}\n")
            if more_info:
                desc_parts.append(f"**Reference:** {more_info}")

            cwe_ids = BANDIT_CWE_MAP.get(test_id, [])
            category = BANDIT_CATEGORY_MAP.get(test_id, "OTHER")

            finding = {
                "title": f"[SAST] {test_id}: {issue_text[:120]}",
                "severity": SEVERITY_MAP.get(severity, "MEDIUM"),
                "category": category,
                "finding_type": f"bandit.{test_id.lower()}",
                "affected_target": f"{filename}:{line_number}",
                "description_md": "\n".join(desc_parts),
                "source": "sast",
                "source_file": filename,
                "source_line": line_number,
                "sast_rule_id": test_id,
                "cwe_ids": cwe_ids,
                "exploit_evidence": {
                    "tool_used": "bandit",
                    "confirmation_type": "static_analysis",
                    "source_file": filename,
                    "line_range": line_range,
                    "code_snippet": code,
                    "rule_id": test_id,
                    "rule_name": test_name,
                    "rule_url": more_info,
                    "cwe_ids": cwe_ids,
                    "confidence": CONFIDENCE_MAP.get(confidence, "0.50"),
                    "bandit_severity": severity,
                    "bandit_confidence": confidence,
                },
            }

            findings.append(finding)

    except (json.JSONDecodeError, KeyError, TypeError):
        pass

    return findings


class BanditRunner(BaseRunner):
    """Bandit Python SAST scanner."""

    def __init__(self):
        super().__init__(
            tool_name="bandit",
            max_runtime_sec=600,
            output_cap_kb=1000
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        if not shutil.which("bandit"):
            return ToolResult(
                success=False, stdout="", stderr="bandit not installed",
                exit_code=127, artifacts=[], execution_time_sec=0.0,
                error_message="bandit not installed"
            )

        try:
            target = action_json.get("target") or action_json.get("arguments", {}).get("target")
            if not target:
                return ToolResult(
                    success=False, stdout="", stderr="No target path",
                    exit_code=1, artifacts=[], execution_time_sec=0.0,
                    error_message="Missing target"
                )

            args = action_json.get("arguments", {})

            # Build command: recursive scan, JSON output, medium+ severity
            cmd = [
                "bandit",
                "-r", target,
                "-f", "json",
                "-ll",  # Medium and higher severity only
            ]

            # Exclude common non-source directories
            exclude_dirs = args.get("exclude", "node_modules,.git,vendor,build,dist,__pycache__,.venv,venv,tests,test")
            if exclude_dirs:
                cmd.extend(["--exclude", exclude_dirs])

            # Optional: specific tests
            if args.get("tests"):
                cmd.extend(["-t", args["tests"]])

            start_time = time.time()
            result = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=self.effective_timeout
            )
            execution_time = time.time() - start_time

            # Parse structured findings
            parsed_findings = _parse_bandit_findings(result.stdout)

            artifacts = [
                self._create_artifact("bandit_results.json", result.stdout, "application/json"),
            ]

            # Bandit returns exit code 1 when findings are found (not an error)
            success = result.returncode in (0, 1)

            return ToolResult(
                success=success,
                stdout=self._cap_output(result.stdout),
                stderr=self._cap_output(result.stderr),
                exit_code=result.returncode,
                artifacts=artifacts,
                execution_time_sec=execution_time,
                parsed_findings=parsed_findings if parsed_findings else None,
            )

        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False, stdout="", stderr="bandit timed out",
                exit_code=124, artifacts=[], execution_time_sec=0.0,
                error_message="Timeout"
            )
        except Exception as e:
            return ToolResult(
                success=False, stdout="", stderr=str(e),
                exit_code=1, artifacts=[], execution_time_sec=0.0,
                error_message=str(e)
            )
