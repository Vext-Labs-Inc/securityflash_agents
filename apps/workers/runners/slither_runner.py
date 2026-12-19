"""
Slither SAST runner — Solidity smart contract static analysis.

Detects reentrancy, access control flaws, arithmetic issues, upgrade proxy
vulnerabilities, and other EVM-specific security patterns.
Requires: pip install slither-analyzer solc-select
"""
import json
import os
import re
import subprocess
import shutil
import time
from typing import Dict, Any, List
from .base import BaseRunner, ToolResult

logger = __import__("logging").getLogger(__name__)

# Map Slither detector IDs to (VEXT category, severity)
DETECTOR_MAP = {
    # Critical / High
    "reentrancy-eth": ("REENTRANCY", "CRITICAL"),
    "reentrancy-no-eth": ("REENTRANCY", "HIGH"),
    "controlled-delegatecall": ("INJECTION", "CRITICAL"),
    "arbitrary-send-erc20": ("AUTHZ", "CRITICAL"),
    "arbitrary-send-erc20-permit": ("AUTHZ", "CRITICAL"),
    "arbitrary-send-eth": ("AUTHZ", "CRITICAL"),
    "suicidal": ("DESTRUCTIVE", "CRITICAL"),
    "uninitialized-state": ("UPGRADE", "HIGH"),
    "uninitialized-storage": ("UPGRADE", "HIGH"),
    "unprotected-upgrade": ("UPGRADE", "CRITICAL"),
    "codex": ("OTHER", "HIGH"),
    # Medium
    "reentrancy-benign": ("REENTRANCY", "LOW"),
    "reentrancy-events": ("REENTRANCY", "LOW"),
    "unchecked-transfer": ("DEFI", "MEDIUM"),
    "unchecked-lowlevel": ("DEFI", "MEDIUM"),
    "unchecked-send": ("DEFI", "MEDIUM"),
    "divide-before-multiply": ("ARITHMETIC", "MEDIUM"),
    "tx-origin": ("AUTHZ", "MEDIUM"),
    "locked-ether": ("DEFI", "MEDIUM"),
    "incorrect-equality": ("ARITHMETIC", "MEDIUM"),
    "boolean-cst": ("OTHER", "MEDIUM"),
    "shadowing-state": ("OTHER", "MEDIUM"),
    "shadowing-abstract": ("OTHER", "LOW"),
    "missing-zero-check": ("AUTHZ", "LOW"),
    "calls-loop": ("DEFI", "MEDIUM"),
    "low-level-calls": ("OTHER", "LOW"),
    "encode-packed-collision": ("CRYPTO", "MEDIUM"),
    "weak-prng": ("CRYPTO", "HIGH"),
    "domain-separator-collision": ("CRYPTO", "MEDIUM"),
    "delegatecall-loop": ("INJECTION", "HIGH"),
    "msg-value-loop": ("ARITHMETIC", "HIGH"),
    "storage-array": ("OTHER", "HIGH"),
    "controlled-array-length": ("OTHER", "HIGH"),
}

# Default severity for unknown detectors based on Slither impact
IMPACT_SEVERITY = {
    "High": "HIGH",
    "Medium": "MEDIUM",
    "Low": "LOW",
    "Informational": "LOW",
    "Optimization": "LOW",
}


def _detect_solc_version(target_path: str) -> str:
    """Scan .sol files for pragma directives and return the best solc version."""
    versions = set()
    try:
        for root, dirs, files in os.walk(target_path):
            dirs[:] = [d for d in dirs if d not in {
                "node_modules", ".git", "lib", "cache", "out", "artifacts",
            }]
            for f in files:
                if not f.endswith(".sol"):
                    continue
                try:
                    with open(os.path.join(root, f), "r", errors="replace") as fh:
                        for line in fh:
                            m = re.search(r"pragma\s+solidity\s+[\^>=<]*\s*(0\.\d+\.\d+)", line)
                            if m:
                                versions.add(m.group(1))
                                break
                except Exception:
                    continue
            if len(versions) >= 5:
                break
    except Exception:
        pass

    if not versions:
        return "0.8.20"

    # Pick the highest version
    try:
        return sorted(versions, key=lambda v: [int(x) for x in v.split(".")])[-1]
    except Exception:
        return "0.8.20"


def _ensure_solc(version: str) -> bool:
    """Ensure the correct solc version is installed and selected."""
    try:
        subprocess.run(
            ["solc-select", "install", version],
            capture_output=True, text=True, timeout=120,
        )
        subprocess.run(
            ["solc-select", "use", version],
            capture_output=True, text=True, timeout=10,
        )
        return True
    except Exception as e:
        logger.warning("solc-select failed for %s: %s", version, e)
        return False


def _parse_slither_findings(stdout: str) -> List[Dict[str, Any]]:
    """Parse Slither JSON output into structured findings."""
    findings = []
    try:
        data = json.loads(stdout)
        if not data.get("success", True):
            logger.warning("Slither reported compilation error")
            return []

        detectors = data.get("results", {}).get("detectors", [])
        for det in detectors:
            detector_id = det.get("check", "unknown")
            impact = det.get("impact", "Medium")
            confidence = det.get("confidence", "Medium")

            # Skip low-confidence informational findings
            if impact == "Informational" and confidence == "Low":
                continue

            # Map to VEXT category and severity
            if detector_id in DETECTOR_MAP:
                category, severity = DETECTOR_MAP[detector_id]
            else:
                category = "OTHER"
                severity = IMPACT_SEVERITY.get(impact, "MEDIUM")

            # Extract source locations
            elements = det.get("elements", [])
            source_file = ""
            source_line = 0
            contract_name = ""
            function_name = ""
            code_snippet = ""

            for elem in elements:
                src = elem.get("source_mapping", {})
                if not source_file and src.get("filename_relative"):
                    source_file = src["filename_relative"]
                    source_line = src.get("lines", [0])[0] if src.get("lines") else 0
                if elem.get("type") == "contract":
                    contract_name = elem.get("name", "")
                if elem.get("type") == "function":
                    function_name = elem.get("name", "")
                    # Use function's source mapping if available
                    if src.get("filename_relative"):
                        source_file = src["filename_relative"]
                        source_line = src.get("lines", [0])[0] if src.get("lines") else 0

            description = det.get("description", "").strip()
            # Truncate long descriptions
            if len(description) > 500:
                description = description[:500] + "..."

            title_parts = []
            if contract_name:
                title_parts.append(contract_name)
            if function_name:
                title_parts.append(f".{function_name}()")
            title_ctx = "".join(title_parts) if title_parts else source_file
            title = f"[SAST] {detector_id}: {title_ctx}"

            finding = {
                "title": title[:200],
                "severity": severity,
                "category": category,
                "finding_type": detector_id,
                "affected_target": f"{source_file}:{source_line}",
                "description_md": (
                    f"**Detector:** `{detector_id}` (impact: {impact}, confidence: {confidence})\n\n"
                    f"{description}\n\n"
                    f"**Contract:** `{contract_name}`\n"
                    f"**Function:** `{function_name}`\n"
                    f"**Location:** `{source_file}` line {source_line}\n"
                ),
                "source": "sast",
                "source_file": source_file,
                "source_line": source_line,
                "sast_rule_id": detector_id,
                "exploit_evidence": {
                    "tool_used": "slither",
                    "confirmation_type": "static_analysis",
                    "source_file": source_file,
                    "line_range": [source_line, source_line],
                    "detector_id": detector_id,
                    "impact": impact,
                    "confidence": confidence,
                    "contract": contract_name,
                    "function": function_name,
                },
            }
            findings.append(finding)

    except (json.JSONDecodeError, KeyError, TypeError) as e:
        logger.warning("Failed to parse Slither output: %s", e)

    return findings


class SlitherRunner(BaseRunner):
    """Slither smart contract static analysis scanner."""

    def __init__(self):
        super().__init__(
            tool_name="slither",
            max_runtime_sec=0,
            output_cap_kb=2000,
        )

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        if not shutil.which("slither"):
            return ToolResult(
                success=False, stdout="", stderr="slither not installed",
                exit_code=127, artifacts=[], execution_time_sec=0.0,
                error_message="slither not installed",
            )

        try:
            target = action_json.get("target") or action_json.get("arguments", {}).get("target")
            if not target:
                return ToolResult(
                    success=False, stdout="", stderr="No target path",
                    exit_code=1, artifacts=[], execution_time_sec=0.0,
                    error_message="Missing target",
                )

            # Detect and install correct solc version
            solc_version = (
                action_json.get("arguments", {}).get("solc_version")
                or _detect_solc_version(target)
            )
            logger.info("Slither: using solc version %s for %s", solc_version, target)
            _ensure_solc(solc_version)

            # Try Foundry build first if foundry.toml exists
            foundry_toml = os.path.join(target, "foundry.toml")
            if os.path.exists(foundry_toml) and shutil.which("forge"):
                logger.info("Slither: detected Foundry project, running forge build first")
                subprocess.run(
                    ["forge", "build"],
                    cwd=target, capture_output=True, text=True, timeout=300,
                )

            # Build Slither command
            cmd = ["slither", target, "--json", "-"]

            # Exclude test/script directories
            exclude_paths = action_json.get("arguments", {}).get("exclude_paths", [
                "test", "tests", "script", "scripts", "mocks",
            ])
            for ep in exclude_paths:
                cmd.extend(["--filter-paths", ep])

            start_time = time.time()
            result = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=self.effective_timeout or 600,
                cwd=target,
            )
            execution_time = time.time() - start_time

            # Parse findings from JSON output
            parsed_findings = _parse_slither_findings(result.stdout)

            logger.info(
                "Slither: completed in %.1fs, exit=%d, findings=%d",
                execution_time, result.returncode, len(parsed_findings),
            )

            artifacts = [
                self._create_artifact("slither_results.json", result.stdout, "application/json"),
            ]

            # Slither returns non-zero when it finds issues — that's success for us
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
                success=False, stdout="", stderr="slither timed out",
                exit_code=124, artifacts=[], execution_time_sec=0.0,
                error_message="Timeout",
            )
        except Exception as e:
            return ToolResult(
                success=False, stdout="", stderr=str(e),
                exit_code=1, artifacts=[], execution_time_sec=0.0,
                error_message=str(e),
            )
