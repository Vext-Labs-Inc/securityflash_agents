"""
Prowler Cloud Security Scanner — Cloud infrastructure auditing for VEXT security agents.

Runs Prowler (https://github.com/prowler-cloud/prowler) against AWS, GCP, and Azure
environments to audit against CIS benchmarks, PCI-DSS, HIPAA, SOC2, GDPR, and
NIST-800-53 compliance frameworks.

Entry points for agent integration:
  - Programmatic: instantiate ``ProwlerScanner`` and call methods directly.
  - Tool definitions: ``TOOL_DEFINITIONS`` list at module level provides
    OpenAI function-calling compatible schemas for LLM-driven invocation.

Feature flag: VEXT_PROWLER_ENABLED (default false).

Safety:
  - All subprocess calls have hard timeouts (600s default for scans).
  - Results capped and paginated for large accounts.
  - JSON output parsed and normalized into a consistent schema.
  - No credentials stored — relies on ambient cloud provider auth (IAM roles, service accounts).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROWLER_ENABLED = os.getenv(
    "VEXT_PROWLER_ENABLED", "false"
).lower() in ("true", "1", "yes")

_SCAN_TIMEOUT_S = int(os.getenv("VEXT_PROWLER_SCAN_TIMEOUT", "600"))
_MAX_FINDINGS = int(os.getenv("VEXT_PROWLER_MAX_FINDINGS", "5000"))
_PAGE_SIZE = int(os.getenv("VEXT_PROWLER_PAGE_SIZE", "100"))

# Prowler binary — expected via pip install or PATH
_PROWLER_BIN = os.getenv("PROWLER_BIN", "prowler")

# Supported compliance frameworks
SUPPORTED_FRAMEWORKS = frozenset({
    "cis_1.4",
    "cis_1.5",
    "cis_2.0",
    "cis_3.0",
    "pci_3.2.1",
    "hipaa",
    "soc2",
    "gdpr",
    "nist_800_53_rev5",
})

# Supported cloud providers
SUPPORTED_PROVIDERS = frozenset({"aws", "gcp", "azure"})


# ---------------------------------------------------------------------------
# Severity enum
# ---------------------------------------------------------------------------


class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFORMATIONAL = "informational"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class ProwlerFinding:
    """A single Prowler check finding."""
    check_id: str
    check_title: str
    service: str
    severity: str
    status: str  # PASS, FAIL, MANUAL
    region: str
    resource_arn: str
    description: str
    risk: str
    remediation: str
    remediation_url: str
    compliance_frameworks: List[str] = field(default_factory=list)
    resource_id: str = ""
    resource_type: str = ""
    account_id: str = ""
    provider: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ScanResult:
    """Aggregated result of a Prowler scan."""
    scan_id: str
    provider: str
    target: str  # account ID, project ID, or subscription ID
    compliance: str
    started_at: float
    finished_at: float
    duration_s: float
    total_checks: int
    passed: int
    failed: int
    manual: int
    findings: List[Dict[str, Any]] = field(default_factory=list)
    findings_by_severity: Dict[str, int] = field(default_factory=dict)
    findings_by_service: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ComplianceReport:
    """A compliance-specific report derived from scan results."""
    scan_id: str
    framework: str
    provider: str
    total_requirements: int
    passed: int
    failed: int
    pass_rate: float
    sections: List[Dict[str, Any]] = field(default_factory=list)
    critical_gaps: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ScanDiff:
    """Drift detection between two scans."""
    scan_id_a: str
    scan_id_b: str
    new_failures: List[Dict[str, Any]] = field(default_factory=list)
    resolved: List[Dict[str, Any]] = field(default_factory=list)
    unchanged_failures: int = 0
    unchanged_passes: int = 0
    regression_count: int = 0
    improvement_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Helper: run subprocess
# ---------------------------------------------------------------------------


def _run_subprocess_sync(
    cmd: List[str],
    timeout: int = _SCAN_TIMEOUT_S,
    cwd: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
) -> tuple[int, str, str]:
    """Run a subprocess with timeout. Returns (exit_code, stdout, stderr)."""
    merged_env = {**os.environ, **(env or {})}
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
            env=merged_env,
        )
        return result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return -1, "", f"Command timed out after {timeout}s"
    except FileNotFoundError:
        return -1, "", f"Binary not found: {cmd[0]}"
    except Exception as exc:
        return -1, "", f"Subprocess error: {exc}"


def _ensure_prowler_installed() -> bool:
    """Check if prowler is installed. If not, attempt pip install."""
    if shutil.which(_PROWLER_BIN):
        return True

    logger.info("Prowler not found in PATH, attempting pip install...")
    code, stdout, stderr = _run_subprocess_sync(
        ["pip", "install", "prowler"], timeout=120
    )
    if code != 0:
        logger.error("Failed to install prowler: %s", stderr[:500])
        return False

    return shutil.which(_PROWLER_BIN) is not None


def _generate_scan_id(provider: str, target: str, compliance: str) -> str:
    """Generate a deterministic-ish scan ID from inputs + timestamp."""
    raw = f"{provider}:{target}:{compliance}:{time.time()}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Core: parse Prowler JSON output
# ---------------------------------------------------------------------------


def _parse_prowler_jsonl(raw_output: str) -> List[ProwlerFinding]:
    """Parse Prowler JSON-OCSF output lines into ProwlerFinding objects."""
    findings: List[ProwlerFinding] = []

    for line in raw_output.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue

        # Prowler v4 OCSF format
        finding = ProwlerFinding(
            check_id=item.get("finding_info", {}).get("uid", item.get("check_id", "")),
            check_title=item.get("finding_info", {}).get("title", item.get("check_title", "")),
            service=item.get("resources", [{}])[0].get("group", {}).get("name", "")
            if item.get("resources")
            else item.get("service_name", ""),
            severity=_normalize_severity(
                item.get("severity_id", item.get("severity", "informational"))
            ),
            status=_extract_status(item),
            region=item.get("resources", [{}])[0].get("region", "")
            if item.get("resources")
            else item.get("region", ""),
            resource_arn=item.get("resources", [{}])[0].get("uid", "")
            if item.get("resources")
            else item.get("resource_arn", ""),
            description=item.get("status_detail", item.get("description", "")),
            risk=item.get("risk_details", item.get("risk", "")),
            remediation=item.get("remediation", {}).get("desc", "")
            if isinstance(item.get("remediation"), dict)
            else str(item.get("remediation", "")),
            remediation_url=item.get("remediation", {}).get("url", "")
            if isinstance(item.get("remediation"), dict)
            else "",
            compliance_frameworks=_extract_compliance(item),
            resource_id=item.get("resources", [{}])[0].get("name", "")
            if item.get("resources")
            else item.get("resource_id", ""),
            resource_type=item.get("resources", [{}])[0].get("type", "")
            if item.get("resources")
            else item.get("resource_type", ""),
            account_id=item.get("cloud", {}).get("account", {}).get("uid", "")
            or item.get("account_id", ""),
            provider=item.get("cloud", {}).get("provider", "")
            or item.get("provider", ""),
        )

        findings.append(finding)

    return findings


def _normalize_severity(raw: Any) -> str:
    """Normalize severity from OCSF severity_id or string."""
    if isinstance(raw, int):
        mapping = {0: "informational", 1: "low", 2: "medium", 3: "high", 4: "critical"}
        return mapping.get(raw, "informational")
    raw_str = str(raw).lower().strip()
    if raw_str in ("critical", "high", "medium", "low", "informational"):
        return raw_str
    return "informational"


def _extract_status(item: Dict[str, Any]) -> str:
    """Extract PASS/FAIL/MANUAL from Prowler output."""
    # OCSF format: status_id or status
    status_id = item.get("status_id")
    if status_id is not None:
        return {0: "PASS", 1: "FAIL", 2: "MANUAL"}.get(status_id, "MANUAL")
    status = str(item.get("status", "")).upper()
    if status in ("PASS", "FAIL", "MANUAL"):
        return status
    return "MANUAL"


def _extract_compliance(item: Dict[str, Any]) -> List[str]:
    """Extract compliance framework tags from a finding."""
    frameworks = []
    # OCSF: compliance field
    compliance_data = item.get("compliance", {})
    if isinstance(compliance_data, dict):
        for key in compliance_data:
            frameworks.append(key)
    elif isinstance(compliance_data, list):
        for entry in compliance_data:
            if isinstance(entry, dict):
                frameworks.append(entry.get("name", str(entry)))
            else:
                frameworks.append(str(entry))
    return frameworks


# ---------------------------------------------------------------------------
# ProwlerScanner class
# ---------------------------------------------------------------------------


class ProwlerScanner:
    """Cloud security scanner powered by Prowler for VEXT security agents.

    Audits AWS, GCP, and Azure environments against compliance frameworks
    (CIS, PCI-DSS, HIPAA, SOC2, GDPR, NIST-800-53).

    Usage::

        scanner = ProwlerScanner()
        result = await scanner.scan_aws(profile="default", regions=["us-east-1"])
        critical = await scanner.get_critical_findings(result["scan_id"])

    All methods are async-safe.
    """

    def __init__(self) -> None:
        # Cache: scan_id -> ScanResult
        self._scan_cache: Dict[str, ScanResult] = {}

    # ------------------------------------------------------------------
    # Internal: run Prowler CLI
    # ------------------------------------------------------------------

    async def _run_prowler(
        self,
        provider: str,
        extra_args: List[str],
        compliance: str,
        target_label: str,
    ) -> ScanResult:
        """Execute prowler CLI and parse results.

        Returns a ScanResult with all findings parsed and aggregated.
        """
        if not PROWLER_ENABLED:
            raise RuntimeError(
                "Prowler integration is disabled. Set VEXT_PROWLER_ENABLED=true to enable."
            )

        if not _ensure_prowler_installed():
            raise RuntimeError(
                "Prowler is not installed and automatic installation failed. "
                "Install manually: pip install prowler"
            )

        scan_id = _generate_scan_id(provider, target_label, compliance)
        output_dir = tempfile.mkdtemp(prefix=f"vext_prowler_{scan_id}_")

        try:
            cmd = [
                _PROWLER_BIN,
                provider,
                "--output-formats", "json-ocsf",
                "--output-directory", output_dir,
                "--compliance", compliance,
            ] + extra_args

            logger.info(
                "Prowler: starting %s scan (target=%s, compliance=%s, scan_id=%s)",
                provider, target_label, compliance, scan_id,
            )

            started_at = time.time()
            code, stdout, stderr = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: _run_subprocess_sync(cmd, timeout=_SCAN_TIMEOUT_S, cwd=output_dir),
            )
            finished_at = time.time()

            if code not in (0, 2):
                # Exit code 2 = some checks failed (expected). Other codes = error.
                raise RuntimeError(
                    f"Prowler scan failed (exit {code}): {stderr[:1000]}"
                )

            # Find JSON output file(s) in output directory
            findings = self._collect_findings_from_dir(output_dir, stdout)

            # Cap findings
            if len(findings) > _MAX_FINDINGS:
                logger.warning(
                    "Prowler: capping findings from %d to %d", len(findings), _MAX_FINDINGS
                )
                findings = findings[:_MAX_FINDINGS]

            # Build aggregated result
            result = self._build_scan_result(
                scan_id=scan_id,
                provider=provider,
                target=target_label,
                compliance=compliance,
                started_at=started_at,
                finished_at=finished_at,
                findings=findings,
            )

            # Cache for later retrieval
            self._scan_cache[scan_id] = result

            logger.info(
                "Prowler: scan %s complete — %d checks (%d passed, %d failed) in %.1fs",
                scan_id, result.total_checks, result.passed, result.failed, result.duration_s,
            )

            return result

        finally:
            # Clean up temp output directory
            shutil.rmtree(output_dir, ignore_errors=True)

    def _collect_findings_from_dir(
        self, output_dir: str, stdout: str
    ) -> List[ProwlerFinding]:
        """Collect findings from Prowler output directory or stdout."""
        findings: List[ProwlerFinding] = []

        # Try to read JSON files from the output directory
        for root, _dirs, files in os.walk(output_dir):
            for fname in files:
                if fname.endswith(".json") or fname.endswith(".ocsf.json"):
                    fpath = os.path.join(root, fname)
                    try:
                        with open(fpath, "r") as f:
                            content = f.read()
                        # Could be JSONL or a JSON array
                        if content.strip().startswith("["):
                            items = json.loads(content)
                            for item in items:
                                findings.extend(
                                    _parse_prowler_jsonl(json.dumps(item))
                                )
                        else:
                            findings.extend(_parse_prowler_jsonl(content))
                    except Exception as exc:
                        logger.warning("Failed to parse %s: %s", fpath, exc)

        # Fallback: parse stdout if no files found
        if not findings and stdout.strip():
            findings = _parse_prowler_jsonl(stdout)

        return findings

    def _build_scan_result(
        self,
        scan_id: str,
        provider: str,
        target: str,
        compliance: str,
        started_at: float,
        finished_at: float,
        findings: List[ProwlerFinding],
    ) -> ScanResult:
        """Build an aggregated ScanResult from raw findings."""
        findings_dicts = [f.to_dict() for f in findings]

        passed = sum(1 for f in findings if f.status == "PASS")
        failed = sum(1 for f in findings if f.status == "FAIL")
        manual = sum(1 for f in findings if f.status == "MANUAL")

        # Group by severity
        by_severity: Dict[str, int] = {}
        for f in findings:
            if f.status == "FAIL":
                by_severity[f.severity] = by_severity.get(f.severity, 0) + 1

        # Group by service
        by_service: Dict[str, List[Dict[str, Any]]] = {}
        for f in findings:
            if f.status == "FAIL":
                svc = f.service or "unknown"
                by_service.setdefault(svc, []).append(f.to_dict())

        return ScanResult(
            scan_id=scan_id,
            provider=provider,
            target=target,
            compliance=compliance,
            started_at=started_at,
            finished_at=finished_at,
            duration_s=round(finished_at - started_at, 2),
            total_checks=len(findings),
            passed=passed,
            failed=failed,
            manual=manual,
            findings=findings_dicts,
            findings_by_severity=by_severity,
            findings_by_service=by_service,
        )

    # ------------------------------------------------------------------
    # Public API: scan_aws
    # ------------------------------------------------------------------

    async def scan_aws(
        self,
        profile: str = "default",
        regions: Optional[List[str]] = None,
        compliance: str = "cis_2.0",
    ) -> Dict[str, Any]:
        """Run Prowler against an AWS account.

        Args:
            profile: AWS CLI profile name.
            regions: List of AWS regions to scan. If None, scans all regions.
            compliance: Compliance framework to audit against.

        Returns:
            Dict with scan_id, summary stats, and findings grouped by service
            and severity.
        """
        extra_args = ["--profile", profile]
        if regions:
            extra_args.extend(["--filter-region"] + regions)

        result = await self._run_prowler(
            provider="aws",
            extra_args=extra_args,
            compliance=compliance,
            target_label=f"aws:{profile}",
        )
        return result.to_dict()

    # ------------------------------------------------------------------
    # Public API: scan_gcp
    # ------------------------------------------------------------------

    async def scan_gcp(
        self,
        project_id: str,
        compliance: str = "cis_2.0",
    ) -> Dict[str, Any]:
        """Run Prowler against a GCP project.

        Args:
            project_id: GCP project ID to audit.
            compliance: Compliance framework to audit against.

        Returns:
            Dict with scan_id, summary stats, and findings grouped by service
            and severity.
        """
        extra_args = ["--project-id", project_id]

        result = await self._run_prowler(
            provider="gcp",
            extra_args=extra_args,
            compliance=compliance,
            target_label=f"gcp:{project_id}",
        )
        return result.to_dict()

    # ------------------------------------------------------------------
    # Public API: scan_azure
    # ------------------------------------------------------------------

    async def scan_azure(
        self,
        subscription_id: str,
        compliance: str = "cis_2.0",
    ) -> Dict[str, Any]:
        """Run Prowler against an Azure subscription.

        Args:
            subscription_id: Azure subscription ID to audit.
            compliance: Compliance framework to audit against.

        Returns:
            Dict with scan_id, summary stats, and findings grouped by service
            and severity.
        """
        extra_args = ["--subscription-ids", subscription_id]

        result = await self._run_prowler(
            provider="azure",
            extra_args=extra_args,
            compliance=compliance,
            target_label=f"azure:{subscription_id}",
        )
        return result.to_dict()

    # ------------------------------------------------------------------
    # Public API: get_compliance_report
    # ------------------------------------------------------------------

    async def get_compliance_report(
        self,
        scan_id: str,
        framework: str,
    ) -> Dict[str, Any]:
        """Generate a compliance report for a specific framework from cached scan results.

        Args:
            scan_id: ID of a previously completed scan.
            framework: Compliance framework (cis_2.0, pci_3.2.1, hipaa, soc2, gdpr, nist_800_53_rev5).

        Returns:
            Dict with pass rate, section breakdown, and critical compliance gaps.
        """
        scan = self._scan_cache.get(scan_id)
        if scan is None:
            return {"error": f"Scan {scan_id} not found in cache. Run a scan first."}

        if framework not in SUPPORTED_FRAMEWORKS:
            return {
                "error": f"Unsupported framework: {framework}. "
                f"Supported: {sorted(SUPPORTED_FRAMEWORKS)}"
            }

        # Filter findings relevant to the requested framework
        relevant: List[ProwlerFinding] = []
        all_findings: List[ProwlerFinding] = []
        for fd in scan.findings:
            pf = ProwlerFinding(**fd) if isinstance(fd, dict) else fd
            all_findings.append(pf)
            # Include if the framework tag is in the finding's compliance list,
            # or if the scan was run with the same compliance target
            if framework in pf.compliance_frameworks or framework == scan.compliance:
                relevant.append(pf)

        # If no framework-specific filtering matched, use all findings
        if not relevant:
            relevant = all_findings

        passed = sum(1 for f in relevant if f.status == "PASS")
        failed = sum(1 for f in relevant if f.status == "FAIL")
        total = passed + failed if (passed + failed) > 0 else 1

        # Group failures by service as "sections"
        sections: Dict[str, Dict[str, Any]] = {}
        for f in relevant:
            svc = f.service or "general"
            if svc not in sections:
                sections[svc] = {"service": svc, "passed": 0, "failed": 0, "checks": []}
            if f.status == "PASS":
                sections[svc]["passed"] += 1
            elif f.status == "FAIL":
                sections[svc]["failed"] += 1
                sections[svc]["checks"].append({
                    "check_id": f.check_id,
                    "check_title": f.check_title,
                    "severity": f.severity,
                    "resource_arn": f.resource_arn,
                    "remediation": f.remediation,
                })

        # Critical gaps = FAIL findings with critical or high severity
        critical_gaps = [
            f.to_dict() for f in relevant
            if f.status == "FAIL" and f.severity in ("critical", "high")
        ]

        report = ComplianceReport(
            scan_id=scan_id,
            framework=framework,
            provider=scan.provider,
            total_requirements=len(relevant),
            passed=passed,
            failed=failed,
            pass_rate=round((passed / total) * 100, 2),
            sections=list(sections.values()),
            critical_gaps=critical_gaps[:_PAGE_SIZE],
        )

        return report.to_dict()

    # ------------------------------------------------------------------
    # Public API: get_critical_findings
    # ------------------------------------------------------------------

    async def get_critical_findings(
        self,
        scan_id: str,
        page: int = 1,
    ) -> List[Dict[str, Any]]:
        """Extract CRITICAL and HIGH severity FAIL findings with remediation steps.

        Args:
            scan_id: ID of a previously completed scan.
            page: Page number for pagination (1-indexed).

        Returns:
            List of critical/high findings with remediation guidance.
        """
        scan = self._scan_cache.get(scan_id)
        if scan is None:
            return [{"error": f"Scan {scan_id} not found in cache. Run a scan first."}]

        critical_findings = []
        for fd in scan.findings:
            f = fd if isinstance(fd, dict) else fd.to_dict()
            if f.get("status") == "FAIL" and f.get("severity") in ("critical", "high"):
                critical_findings.append({
                    "check_id": f.get("check_id"),
                    "check_title": f.get("check_title"),
                    "service": f.get("service"),
                    "severity": f.get("severity"),
                    "region": f.get("region"),
                    "resource_arn": f.get("resource_arn"),
                    "resource_id": f.get("resource_id"),
                    "description": f.get("description"),
                    "risk": f.get("risk"),
                    "remediation": f.get("remediation"),
                    "remediation_url": f.get("remediation_url"),
                    "compliance_frameworks": f.get("compliance_frameworks", []),
                })

        # Sort: critical first, then high
        severity_order = {"critical": 0, "high": 1}
        critical_findings.sort(key=lambda x: severity_order.get(x.get("severity", ""), 2))

        # Paginate
        start = (page - 1) * _PAGE_SIZE
        end = start + _PAGE_SIZE
        return critical_findings[start:end]

    # ------------------------------------------------------------------
    # Public API: compare_scans
    # ------------------------------------------------------------------

    async def compare_scans(
        self,
        scan_id_a: str,
        scan_id_b: str,
    ) -> Dict[str, Any]:
        """Drift detection between two scans.

        Compares scan A (baseline) with scan B (current) to find new failures,
        resolved issues, and unchanged items.

        Args:
            scan_id_a: Baseline scan ID.
            scan_id_b: Current scan ID.

        Returns:
            Dict with new_failures, resolved, unchanged counts, regression
            and improvement counts.
        """
        scan_a = self._scan_cache.get(scan_id_a)
        scan_b = self._scan_cache.get(scan_id_b)

        if scan_a is None:
            return {"error": f"Scan {scan_id_a} not found in cache."}
        if scan_b is None:
            return {"error": f"Scan {scan_id_b} not found in cache."}

        def _finding_key(f: Dict[str, Any]) -> str:
            """Unique key for a finding: check_id + resource_arn + region."""
            return f"{f.get('check_id', '')}|{f.get('resource_arn', '')}|{f.get('region', '')}"

        # Build sets of failed check keys
        fails_a: Dict[str, Dict[str, Any]] = {}
        passes_a: set[str] = set()
        for fd in scan_a.findings:
            f = fd if isinstance(fd, dict) else fd.to_dict()
            key = _finding_key(f)
            if f.get("status") == "FAIL":
                fails_a[key] = f
            elif f.get("status") == "PASS":
                passes_a.add(key)

        fails_b: Dict[str, Dict[str, Any]] = {}
        passes_b: set[str] = set()
        for fd in scan_b.findings:
            f = fd if isinstance(fd, dict) else fd.to_dict()
            key = _finding_key(f)
            if f.get("status") == "FAIL":
                fails_b[key] = f
            elif f.get("status") == "PASS":
                passes_b.add(key)

        # New failures: in B but not in A
        new_failure_keys = set(fails_b.keys()) - set(fails_a.keys())
        new_failures = [fails_b[k] for k in new_failure_keys]

        # Resolved: failed in A but passing or absent in B
        resolved_keys = set(fails_a.keys()) - set(fails_b.keys())
        resolved = [fails_a[k] for k in resolved_keys]

        # Unchanged
        unchanged_fail_keys = set(fails_a.keys()) & set(fails_b.keys())
        unchanged_pass_keys = passes_a & passes_b

        diff = ScanDiff(
            scan_id_a=scan_id_a,
            scan_id_b=scan_id_b,
            new_failures=new_failures[:_PAGE_SIZE],
            resolved=resolved[:_PAGE_SIZE],
            unchanged_failures=len(unchanged_fail_keys),
            unchanged_passes=len(unchanged_pass_keys),
            regression_count=len(new_failure_keys),
            improvement_count=len(resolved_keys),
        )

        return diff.to_dict()


# ---------------------------------------------------------------------------
# OpenAI function-calling compatible tool definitions
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "prowler_scan_aws",
            "description": (
                "Run Prowler cloud security audit against an AWS account. "
                "Checks against CIS benchmarks, PCI-DSS, HIPAA, SOC2, and other "
                "compliance frameworks. Returns findings grouped by service and severity."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "profile": {
                        "type": "string",
                        "description": "AWS CLI profile name to use for authentication.",
                        "default": "default",
                    },
                    "regions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "List of AWS regions to scan (e.g. ['us-east-1', 'eu-west-1']). "
                            "If omitted, scans all regions."
                        ),
                    },
                    "compliance": {
                        "type": "string",
                        "enum": sorted(SUPPORTED_FRAMEWORKS),
                        "description": "Compliance framework to audit against.",
                        "default": "cis_2.0",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "prowler_scan_gcp",
            "description": (
                "Run Prowler cloud security audit against a GCP project. "
                "Checks against CIS benchmarks and other compliance frameworks. "
                "Returns findings grouped by service and severity."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "project_id": {
                        "type": "string",
                        "description": "GCP project ID to audit.",
                    },
                    "compliance": {
                        "type": "string",
                        "enum": sorted(SUPPORTED_FRAMEWORKS),
                        "description": "Compliance framework to audit against.",
                        "default": "cis_2.0",
                    },
                },
                "required": ["project_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "prowler_scan_azure",
            "description": (
                "Run Prowler cloud security audit against an Azure subscription. "
                "Checks against CIS benchmarks and other compliance frameworks. "
                "Returns findings grouped by service and severity."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "subscription_id": {
                        "type": "string",
                        "description": "Azure subscription ID to audit.",
                    },
                    "compliance": {
                        "type": "string",
                        "enum": sorted(SUPPORTED_FRAMEWORKS),
                        "description": "Compliance framework to audit against.",
                        "default": "cis_2.0",
                    },
                },
                "required": ["subscription_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "prowler_compliance_report",
            "description": (
                "Generate a compliance report for a specific framework from a "
                "previously completed Prowler scan. Shows pass rate, section "
                "breakdown by service, and critical compliance gaps. "
                "Requires a scan_id from a prior scan."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "scan_id": {
                        "type": "string",
                        "description": "ID of a previously completed Prowler scan.",
                    },
                    "framework": {
                        "type": "string",
                        "enum": sorted(SUPPORTED_FRAMEWORKS),
                        "description": (
                            "Compliance framework for the report "
                            "(e.g. cis_2.0, pci_3.2.1, hipaa, soc2, gdpr, nist_800_53_rev5)."
                        ),
                    },
                },
                "required": ["scan_id", "framework"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "prowler_critical_findings",
            "description": (
                "Extract CRITICAL and HIGH severity findings from a Prowler scan. "
                "Returns failed checks with remediation steps, sorted by severity. "
                "Paginated — use the page parameter for large result sets."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "scan_id": {
                        "type": "string",
                        "description": "ID of a previously completed Prowler scan.",
                    },
                    "page": {
                        "type": "integer",
                        "description": "Page number (1-indexed) for paginated results.",
                        "default": 1,
                    },
                },
                "required": ["scan_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "prowler_compare_scans",
            "description": (
                "Drift detection between two Prowler scans. Compares a baseline "
                "scan (A) with a current scan (B) to find new failures (regressions), "
                "resolved issues (improvements), and unchanged items. "
                "Useful for tracking security posture changes over time."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "scan_id_a": {
                        "type": "string",
                        "description": "Baseline scan ID (the older scan).",
                    },
                    "scan_id_b": {
                        "type": "string",
                        "description": "Current scan ID (the newer scan).",
                    },
                },
                "required": ["scan_id_a", "scan_id_b"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Convenience: dispatch tool call by name
# ---------------------------------------------------------------------------


async def dispatch_tool_call(
    scanner: ProwlerScanner,
    tool_name: str,
    arguments: Dict[str, Any],
) -> Any:
    """Dispatch an OpenAI function-calling tool invocation to the scanner.

    This bridges the gap between LLM tool-call JSON and the scanner methods,
    so the agent runtime can call::

        result = await dispatch_tool_call(scanner, "prowler_scan_aws", {"profile": "prod"})

    Returns the method's result (dict or list of dicts).
    """
    dispatch_map = {
        "prowler_scan_aws": lambda a: scanner.scan_aws(
            profile=a.get("profile", "default"),
            regions=a.get("regions"),
            compliance=a.get("compliance", "cis_2.0"),
        ),
        "prowler_scan_gcp": lambda a: scanner.scan_gcp(
            project_id=a["project_id"],
            compliance=a.get("compliance", "cis_2.0"),
        ),
        "prowler_scan_azure": lambda a: scanner.scan_azure(
            subscription_id=a["subscription_id"],
            compliance=a.get("compliance", "cis_2.0"),
        ),
        "prowler_compliance_report": lambda a: scanner.get_compliance_report(
            scan_id=a["scan_id"],
            framework=a["framework"],
        ),
        "prowler_critical_findings": lambda a: scanner.get_critical_findings(
            scan_id=a["scan_id"],
            page=a.get("page", 1),
        ),
        "prowler_compare_scans": lambda a: scanner.compare_scans(
            scan_id_a=a["scan_id_a"],
            scan_id_b=a["scan_id_b"],
        ),
    }

    handler = dispatch_map.get(tool_name)
    if handler is None:
        return {"error": f"Unknown tool: {tool_name}. Available: {list(dispatch_map.keys())}"}

    try:
        return await handler(arguments)
    except Exception as exc:
        logger.exception("Prowler tool %s failed", tool_name)
        return {"error": f"{tool_name} failed: {exc}"}
