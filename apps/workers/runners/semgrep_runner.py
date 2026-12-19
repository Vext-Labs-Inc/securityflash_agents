"""
Semgrep SAST runner — Enhanced with structured finding parsing.

Static Application Security Testing — scans source code for vulnerabilities,
misconfigurations, and code quality issues using pattern-based rules.
Auto-detects languages from repo contents and applies appropriate rule packs.
"""
import json
import os
import subprocess
import shutil
import time
from typing import Dict, Any, List, Optional
from .base import BaseRunner, ToolResult


# Map Semgrep severity to VEXT severity
SEVERITY_MAP = {
    "ERROR": "HIGH",
    "WARNING": "MEDIUM",
    "INFO": "LOW",
}

# Map common Semgrep check_id prefixes to VEXT finding categories
CATEGORY_MAP = {
    "sql": "INJECTION",
    "sqli": "INJECTION",
    "injection": "INJECTION",
    "xss": "INJECTION",
    "command": "INJECTION",
    "ldap": "INJECTION",
    "xpath": "INJECTION",
    "nosql": "INJECTION",
    "deserialization": "INJECTION",
    "crypto": "CRYPTO",
    "hash": "CRYPTO",
    "ssl": "CRYPTO",
    "tls": "CRYPTO",
    "auth": "AUTHZ",
    "session": "AUTHZ",
    "jwt": "AUTHZ",
    "csrf": "AUTHZ",
    "password": "EXPOSURE",
    "secret": "EXPOSURE",
    "key": "EXPOSURE",
    "token": "EXPOSURE",
    "credential": "EXPOSURE",
    "hardcoded": "EXPOSURE",
    "config": "CONFIG",
    "cors": "CONFIG",
    "header": "CONFIG",
    "permission": "CONFIG",
    "ssrf": "NETWORK",
    "redirect": "NETWORK",
    "path-traversal": "INJECTION",
    # Solidity / smart contract categories
    "reentrancy": "REENTRANCY",
    "reentrant": "REENTRANCY",
    "delegatecall": "INJECTION",
    "selfdestruct": "DESTRUCTIVE",
    "suicide": "DESTRUCTIVE",
    "unchecked": "ARITHMETIC",
    "overflow": "ARITHMETIC",
    "underflow": "ARITHMETIC",
    "oracle": "DEFI",
    "flash": "DEFI",
    "proxy": "UPGRADE",
    "initializ": "UPGRADE",
    "uninitialized": "UPGRADE",
    "tx.origin": "AUTHZ",
    "onlyowner": "AUTHZ",
}

# Language detection: extension → semgrep config pack
LANG_CONFIG_MAP = {
    ".py": "p/python",
    ".js": "p/javascript",
    ".ts": "p/typescript",
    ".jsx": "p/javascript",
    ".tsx": "p/typescript",
    ".java": "p/java",
    ".go": "p/golang",
    ".rb": "p/ruby",
    ".php": "p/php",
    ".rs": "p/rust",
    ".c": "p/c",
    ".cpp": "p/c",
    ".cs": "p/csharp",
    ".kt": "p/kotlin",
    ".swift": "p/swift",
    ".scala": "p/scala",
    ".sol": "p/solidity",
}


def _detect_languages(target_path: str) -> List[str]:
    """Detect languages present in the target directory."""
    configs = set()
    try:
        for root, dirs, files in os.walk(target_path):
            # Skip common non-source dirs
            dirs[:] = [d for d in dirs if d not in {
                "node_modules", ".git", "vendor", "build", "dist",
                "__pycache__", ".venv", "venv", ".tox", "target",
                ".next", ".nuxt", "coverage",
            }]
            for f in files:
                ext = os.path.splitext(f)[1].lower()
                if ext in LANG_CONFIG_MAP:
                    configs.add(LANG_CONFIG_MAP[ext])
            if len(configs) >= 5:
                break  # Enough languages detected
    except Exception:
        pass
    return list(configs) if configs else ["auto"]


def _infer_category(check_id: str) -> str:
    """Infer VEXT finding category from Semgrep check_id."""
    check_lower = check_id.lower()
    for keyword, category in CATEGORY_MAP.items():
        if keyword in check_lower:
            return category
    return "OTHER"


def _build_description(result: Dict[str, Any]) -> str:
    """Build markdown description from Semgrep result."""
    extra = result.get("extra", {})
    metadata = extra.get("metadata", {})

    parts = []
    parts.append(f"**Rule:** `{result.get('check_id', 'unknown')}`\n")

    message = extra.get("message", "")
    if message:
        parts.append(f"{message}\n")

    # Code snippet
    lines = extra.get("lines", "")
    if lines:
        parts.append(f"**Vulnerable code:**\n```\n{lines.strip()}\n```\n")

    # Location
    start = result.get("start", {})
    end = result.get("end", {})
    path = result.get("path", "")
    if path and start:
        parts.append(f"**Location:** `{path}` lines {start.get('line', '?')}-{end.get('line', '?')}\n")

    # Fix recommendation
    fix = extra.get("fix", "")
    if fix:
        parts.append(f"**Suggested fix:**\n```\n{fix}\n```\n")

    # References
    refs = metadata.get("references", [])
    if refs:
        parts.append("**References:**")
        for ref in refs[:5]:  # Cap at 5 refs
            parts.append(f"- {ref}")

    return "\n".join(parts)


def _parse_semgrep_findings(stdout: str) -> List[Dict[str, Any]]:
    """Parse Semgrep JSON output into structured findings."""
    findings = []
    try:
        data = json.loads(stdout)
        results = data.get("results", [])

        for result in results:
            extra = result.get("extra", {})
            metadata = extra.get("metadata", {})
            severity_raw = extra.get("severity", "WARNING")
            check_id = result.get("check_id", "unknown")
            start = result.get("start", {})
            end = result.get("end", {})
            path = result.get("path", "")

            finding = {
                "title": f"[SAST] {check_id}: {extra.get('message', 'Code vulnerability detected')[:120]}",
                "severity": SEVERITY_MAP.get(severity_raw, "MEDIUM"),
                "category": _infer_category(check_id),
                "finding_type": check_id,
                "affected_target": f"{path}:{start.get('line', 0)}",
                "description_md": _build_description(result),
                "source": "sast",
                "source_file": path,
                "source_line": start.get("line"),
                "sast_rule_id": check_id,
                "exploit_evidence": {
                    "tool_used": "semgrep",
                    "confirmation_type": "static_analysis",
                    "source_file": path,
                    "line_range": [start.get("line", 0), end.get("line", 0)],
                    "code_snippet": extra.get("lines", ""),
                    "rule_id": check_id,
                    "rule_url": metadata.get("source", ""),
                    "cwe_ids": metadata.get("cwe", []),
                    "owasp": metadata.get("owasp", []),
                    "confidence": metadata.get("confidence", ""),
                    "fix_suggestion": extra.get("fix", ""),
                },
            }

            # Add CWE IDs at top level for direct mapping
            cwe_ids = metadata.get("cwe", [])
            if cwe_ids:
                finding["cwe_ids"] = cwe_ids

            findings.append(finding)

    except (json.JSONDecodeError, KeyError, TypeError):
        pass

    return findings


class SemgrepRunner(BaseRunner):
    """Semgrep static analysis scanner — enhanced with structured finding parsing."""

    def __init__(self):
        super().__init__(
            tool_name="semgrep",
            max_runtime_sec=0,
            output_cap_kb=2000
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        if not shutil.which("semgrep"):
            return ToolResult(
                success=False, stdout="", stderr="semgrep not installed",
                exit_code=127, artifacts=[], execution_time_sec=0.0,
                error_message="semgrep not installed"
            )

        try:
            target = action_json.get("target") or action_json.get("arguments", {}).get("target")
            if not target:
                return ToolResult(
                    success=False, stdout="", stderr="No target path/repo",
                    exit_code=1, artifacts=[], execution_time_sec=0.0,
                    error_message="Missing target"
                )

            args = action_json.get("arguments", {})
            config = args.get("config")

            # Auto-detect languages if no config specified
            if not config and os.path.isdir(target):
                detected_configs = _detect_languages(target)
                config = detected_configs  # Will be expanded to multiple --config flags
            else:
                config = config or "auto"

            # Build command
            cmd = ["semgrep", "scan", "--json", "--quiet", "--max-target-bytes", "1000000"]

            # Add config flags (single or multiple)
            if isinstance(config, list):
                for c in config:
                    cmd.extend(["--config", c])
            else:
                cmd.extend(["--config", config])

            if args.get("severity"):
                cmd.extend(["--severity", args["severity"]])

            # Exclude common non-source directories
            exclude_patterns = args.get("exclude", [
                "node_modules", ".git", "vendor", "build", "dist",
                "__pycache__", ".venv", "venv", "coverage", ".next",
            ])
            for pattern in exclude_patterns:
                cmd.extend(["--exclude", pattern])

            cmd.append(target)

            start_time = time.time()
            result = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=self.effective_timeout
            )
            execution_time = time.time() - start_time

            # Parse structured findings from JSON output
            parsed_findings = _parse_semgrep_findings(result.stdout)

            artifacts = [
                self._create_artifact("semgrep_results.json", result.stdout, "application/json"),
            ]

            return ToolResult(
                success=True,
                stdout=self._cap_output(result.stdout),
                stderr=self._cap_output(result.stderr),
                exit_code=result.returncode,
                artifacts=artifacts,
                execution_time_sec=execution_time,
                parsed_findings=parsed_findings if parsed_findings else None,
            )

        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False, stdout="", stderr="semgrep timed out",
                exit_code=124, artifacts=[], execution_time_sec=0.0,
                error_message="Timeout"
            )
        except Exception as e:
            return ToolResult(
                success=False, stdout="", stderr=str(e),
                exit_code=1, artifacts=[], execution_time_sec=0.0,
                error_message=str(e)
            )
