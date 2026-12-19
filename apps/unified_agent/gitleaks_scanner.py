"""
Gitleaks Scanner -- Secret detection integration for VEXT security agents.

Wraps the Gitleaks CLI (https://github.com/gitleaks/gitleaks) to detect
hardcoded secrets (API keys, passwords, tokens, private keys) in git
repositories.  Supports scanning working directories, full git history,
secret classification, remediation planning, and combined analysis with
GitNexus for blast-radius tracing.

Entry points for agent integration:
  - Programmatic: instantiate ``GitleaksScanner`` and call methods directly.
  - Tool definitions: ``TOOL_DEFINITIONS`` list at module level provides
    OpenAI function-calling compatible schemas for LLM-driven invocation.

Feature flag: VEXT_GITLEAKS_ENABLED (default false).

Safety:
  - Repos cloned into ephemeral temp directories, cleaned up after analysis.
  - Maximum clone size enforced (500 MB default).
  - All subprocess calls have hard timeouts.
  - **Secret values are NEVER logged** -- only the secret type and location.
  - No code from the cloned repository is executed.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import platform
import re
import shutil
import stat
import tempfile
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

GITLEAKS_ENABLED = os.getenv(
    "VEXT_GITLEAKS_ENABLED", "false"
).lower() in ("true", "1", "yes")

_MAX_REPO_SIZE_MB = int(os.getenv("VEXT_GITLEAKS_MAX_REPO_MB", "500"))
_CLONE_TIMEOUT_S = int(os.getenv("VEXT_GITLEAKS_CLONE_TIMEOUT", "120"))
_SCAN_TIMEOUT_S = int(os.getenv("VEXT_GITLEAKS_SCAN_TIMEOUT", "300"))
_HISTORY_SCAN_TIMEOUT_S = int(os.getenv("VEXT_GITLEAKS_HISTORY_TIMEOUT", "600"))
_GIT_DEPTH = int(os.getenv("VEXT_GITLEAKS_GIT_DEPTH", "1"))
_HISTORY_DEPTH = int(os.getenv("VEXT_GITLEAKS_HISTORY_DEPTH", "100"))

_GITLEAKS_BIN = os.getenv("GITLEAKS_BIN", "gitleaks")

# Gitleaks release version to auto-install if binary is missing
_GITLEAKS_VERSION = os.getenv("VEXT_GITLEAKS_VERSION", "8.18.4")

# ---------------------------------------------------------------------------
# Severity classification
# ---------------------------------------------------------------------------


class SecretSeverity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


class SecretStatus(str, Enum):
    ACTIVE = "active"
    POTENTIALLY_ROTATED = "potentially_rotated"
    TEST_VALUE = "test_value"
    UNKNOWN = "unknown"


# Map Gitleaks rule IDs / descriptions to severity + category
_SECRET_SEVERITY_MAP: Dict[str, SecretSeverity] = {
    # Critical -- immediate account/infra compromise
    "aws-access-key-id": SecretSeverity.CRITICAL,
    "aws-secret-access-key": SecretSeverity.CRITICAL,
    "gcp-service-account": SecretSeverity.CRITICAL,
    "gcp-api-key": SecretSeverity.CRITICAL,
    "azure-storage-key": SecretSeverity.CRITICAL,
    "private-key": SecretSeverity.CRITICAL,
    "github-pat": SecretSeverity.CRITICAL,
    "github-fine-grained-pat": SecretSeverity.CRITICAL,
    "github-oauth": SecretSeverity.CRITICAL,
    "gitlab-pat": SecretSeverity.CRITICAL,
    "stripe-secret-key": SecretSeverity.CRITICAL,
    "stripe-api-key": SecretSeverity.CRITICAL,
    "twilio-api-key": SecretSeverity.CRITICAL,
    "sendgrid-api-key": SecretSeverity.CRITICAL,
    "slack-bot-token": SecretSeverity.CRITICAL,
    "slack-webhook": SecretSeverity.CRITICAL,
    "heroku-api-key": SecretSeverity.CRITICAL,
    "shopify-access-token": SecretSeverity.CRITICAL,
    "databricks-api-token": SecretSeverity.CRITICAL,

    # High -- service access / data exposure
    "generic-api-key": SecretSeverity.HIGH,
    "jwt": SecretSeverity.HIGH,
    "openai-api-key": SecretSeverity.HIGH,
    "database-url": SecretSeverity.HIGH,
    "postgres-uri": SecretSeverity.HIGH,
    "mysql-uri": SecretSeverity.HIGH,
    "mongodb-uri": SecretSeverity.HIGH,
    "redis-url": SecretSeverity.HIGH,
    "npm-access-token": SecretSeverity.HIGH,
    "pypi-upload-token": SecretSeverity.HIGH,
    "docker-hub-token": SecretSeverity.HIGH,
    "mailchimp-api-key": SecretSeverity.HIGH,
    "algolia-api-key": SecretSeverity.HIGH,
    "cloudflare-api-key": SecretSeverity.HIGH,

    # Medium -- limited blast radius
    "password-in-url": SecretSeverity.MEDIUM,
    "hardcoded-password": SecretSeverity.MEDIUM,
    "basic-auth": SecretSeverity.MEDIUM,
    "bearer-token": SecretSeverity.MEDIUM,

    # Low -- likely test values or limited scope
    "test-api-key": SecretSeverity.LOW,
    "example-key": SecretSeverity.LOW,
}

_TEST_VALUE_PATTERNS = [
    re.compile(r"(?:test|fake|dummy|example|sample|placeholder|xxx|changeme|TODO)", re.IGNORECASE),
    re.compile(r"^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$"),  # UUIDs often test
    re.compile(r"^(?:password|secret|key|token|api.?key)$", re.IGNORECASE),
    re.compile(r"(?:your[_-]?(?:api[_-]?)?key|insert[_-]?here|replace[_-]?me)", re.IGNORECASE),
]

# Paths that indicate test/example context
_TEST_PATH_PATTERNS = [
    re.compile(r"(?:test|spec|mock|fixture|example|sample|demo|__test__|__spec__)", re.IGNORECASE),
    re.compile(r"(?:\.env\.example|\.env\.sample|\.env\.template)"),
    re.compile(r"(?:README|CONTRIBUTING|docs/)", re.IGNORECASE),
]

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class SecretFinding:
    """A detected secret with location and classification."""
    rule_id: str
    description: str
    file_path: str
    line: int
    severity: str
    status: str  # active, potentially_rotated, test_value, unknown
    secret_type: str  # human-friendly type name
    redacted_match: str  # first 4 chars + "****" + last 2 chars
    commit: str = ""
    author: str = ""
    date: str = ""
    entropy: float = 0.0
    start_column: int = 0
    end_column: int = 0
    fingerprint: str = ""  # gitleaks fingerprint for dedup

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ClassificationResult:
    """Categorized scan findings."""
    total: int = 0
    critical: int = 0
    high: int = 0
    medium: int = 0
    low: int = 0
    info: int = 0
    active_secrets: List[Dict[str, Any]] = field(default_factory=list)
    potentially_rotated: List[Dict[str, Any]] = field(default_factory=list)
    test_values: List[Dict[str, Any]] = field(default_factory=list)
    by_type: Dict[str, int] = field(default_factory=dict)
    blast_radius_summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RemediationItem:
    """A single remediation action for a leaked secret."""
    priority: int  # 1 = highest
    secret_type: str
    file_path: str
    action: str  # what to do
    rotation_steps: List[str] = field(default_factory=list)
    affected_services: List[str] = field(default_factory=list)
    estimated_impact: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Helper: run subprocess with timeout
# ---------------------------------------------------------------------------


async def _run_subprocess(
    cmd: List[str],
    timeout: int,
    cwd: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
) -> Tuple[int, str, str]:
    """Run a subprocess asynchronously with a hard timeout.

    Returns (exit_code, stdout, stderr).  On timeout returns (-1, "", error_msg).
    """
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
            env=env,
        )
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(), timeout=timeout,
        )
        return (
            proc.returncode or 0,
            stdout_bytes.decode("utf-8", errors="replace")[:500_000],
            stderr_bytes.decode("utf-8", errors="replace")[:100_000],
        )
    except asyncio.TimeoutError:
        try:
            proc.kill()  # type: ignore[union-attr]
        except Exception:
            pass
        return -1, "", f"Subprocess timed out after {timeout}s"
    except FileNotFoundError:
        return -1, "", f"Command not found: {cmd[0]}"
    except Exception as exc:
        return -1, "", f"Subprocess error: {exc}"


def _run_subprocess_sync(
    cmd: List[str],
    timeout: int,
    cwd: Optional[str] = None,
) -> Tuple[int, str, str]:
    """Synchronous subprocess helper."""
    import subprocess
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
        )
        return (
            proc.returncode,
            proc.stdout[:500_000],
            proc.stderr[:100_000],
        )
    except subprocess.TimeoutExpired:
        return -1, "", f"Subprocess timed out after {timeout}s"
    except FileNotFoundError:
        return -1, "", f"Command not found: {cmd[0]}"
    except Exception as exc:
        return -1, "", f"Subprocess error: {exc}"


# ---------------------------------------------------------------------------
# Gitleaks binary management
# ---------------------------------------------------------------------------


def _detect_platform() -> Tuple[str, str]:
    """Detect OS and architecture for Gitleaks download."""
    system = platform.system().lower()
    machine = platform.machine().lower()

    os_name = {"linux": "linux", "darwin": "darwin", "windows": "windows"}.get(
        system, "linux"
    )

    if machine in ("x86_64", "amd64"):
        arch = "x64"
    elif machine in ("aarch64", "arm64"):
        arch = "arm64"
    elif machine in ("armv7l", "armv6l"):
        arch = "armv7"
    else:
        arch = "x64"

    return os_name, arch


def _gitleaks_download_url(version: str) -> str:
    """Build the Gitleaks GitHub release download URL."""
    os_name, arch = _detect_platform()
    ext = "zip" if os_name == "windows" else "tar.gz"
    return (
        f"https://github.com/gitleaks/gitleaks/releases/download/"
        f"v{version}/gitleaks_{version}_{os_name}_{arch}.{ext}"
    )


def _install_gitleaks(install_dir: Optional[str] = None) -> str:
    """Download and install gitleaks binary. Returns path to binary."""
    import subprocess
    import urllib.request

    if install_dir is None:
        install_dir = os.path.join(tempfile.gettempdir(), "vext_gitleaks")

    os.makedirs(install_dir, exist_ok=True)
    bin_name = "gitleaks.exe" if platform.system().lower() == "windows" else "gitleaks"
    bin_path = os.path.join(install_dir, bin_name)

    if os.path.isfile(bin_path):
        # Already installed
        return bin_path

    url = _gitleaks_download_url(_GITLEAKS_VERSION)
    archive_path = os.path.join(install_dir, "gitleaks_archive")

    logger.info("Gitleaks: downloading %s", url)
    try:
        urllib.request.urlretrieve(url, archive_path)
    except Exception as exc:
        raise RuntimeError(f"Failed to download gitleaks from {url}: {exc}") from exc

    # Extract
    os_name, _ = _detect_platform()
    if os_name == "windows":
        import zipfile
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extract(bin_name, install_dir)
    else:
        code, _, stderr = _run_subprocess_sync(
            ["tar", "xzf", archive_path, "-C", install_dir],
            timeout=30,
        )
        if code != 0:
            raise RuntimeError(f"Failed to extract gitleaks: {stderr}")

    # Make executable
    if os_name != "windows":
        st = os.stat(bin_path)
        os.chmod(bin_path, st.st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)

    # Cleanup archive
    try:
        os.remove(archive_path)
    except OSError:
        pass

    logger.info("Gitleaks: installed to %s", bin_path)
    return bin_path


# ---------------------------------------------------------------------------
# Secret redaction helper
# ---------------------------------------------------------------------------


def _redact_secret(value: str) -> str:
    """Redact a secret value for safe logging. Shows first 4 and last 2 chars."""
    if not value:
        return "****"
    if len(value) <= 8:
        return value[:2] + "****"
    return value[:4] + "****" + value[-2:]


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class GitleaksScanner:
    """Secret detection scanner for VEXT security agents.

    Wraps the Gitleaks CLI to scan repositories for hardcoded secrets,
    classify findings by severity and status, generate remediation plans,
    and optionally integrate with GitNexusAnalyzer for blast-radius tracing.

    Usage::

        scanner = GitleaksScanner()
        results = await scanner.scan_repository("https://github.com/org/repo")
        classified = await scanner.classify_secrets(results["findings"])
        plan = await scanner.generate_remediation_plan(results["findings"])

    All methods are async-safe and clean up temp directories after use.
    """

    def __init__(self, work_dir: Optional[str] = None) -> None:
        self._work_dir = work_dir
        self._bin_path: Optional[str] = None
        self._repo_cache: Dict[str, str] = {}  # repo_url -> repo_dir

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def cleanup(self) -> None:
        """Remove all cached temp directories."""
        for repo_url, repo_dir in list(self._repo_cache.items()):
            try:
                if repo_dir.startswith(tempfile.gettempdir()):
                    shutil.rmtree(repo_dir, ignore_errors=True)
            except Exception:
                pass
        self._repo_cache.clear()

    def __del__(self) -> None:
        self.cleanup()

    # ------------------------------------------------------------------
    # Binary management
    # ------------------------------------------------------------------

    def _ensure_binary(self) -> str:
        """Ensure gitleaks binary is available. Auto-installs if needed."""
        if self._bin_path and os.path.isfile(self._bin_path):
            return self._bin_path

        # Check if already on PATH
        code, stdout, _ = _run_subprocess_sync(
            [_GITLEAKS_BIN, "version"], timeout=10,
        )
        if code == 0:
            self._bin_path = _GITLEAKS_BIN
            logger.info("Gitleaks: found on PATH (version: %s)", stdout.strip())
            return self._bin_path

        # Auto-install
        logger.info("Gitleaks: not found on PATH, attempting auto-install")
        self._bin_path = _install_gitleaks()
        return self._bin_path

    # ------------------------------------------------------------------
    # Clone
    # ------------------------------------------------------------------

    async def _clone_repo(
        self,
        repo_url: str,
        depth: Optional[int] = None,
    ) -> str:
        """Clone a repository into a temp directory. Returns path."""
        if repo_url in self._repo_cache:
            existing = self._repo_cache[repo_url]
            if os.path.isdir(os.path.join(existing, ".git")):
                return existing

        base = self._work_dir or tempfile.mkdtemp(prefix="vext_gitleaks_")
        parsed = urlparse(repo_url)
        repo_name = Path(parsed.path).stem or "repo"
        dest = os.path.join(base, repo_name)

        if os.path.isdir(os.path.join(dest, ".git")):
            self._repo_cache[repo_url] = dest
            return dest

        os.makedirs(base, exist_ok=True)

        clone_depth = depth or _GIT_DEPTH
        cmd = [
            "git", "clone",
            "--depth", str(clone_depth),
            "--single-branch",
            "--no-tags",
            repo_url,
            dest,
        ]

        logger.info("Gitleaks: cloning %s (depth=%d)", repo_url, clone_depth)
        code, _, stderr = _run_subprocess_sync(cmd, timeout=_CLONE_TIMEOUT_S)

        if code != 0:
            raise RuntimeError(f"git clone failed (exit {code}): {stderr[:500]}")

        # Size check
        repo_size_mb = self._dir_size_mb(dest)
        if repo_size_mb > _MAX_REPO_SIZE_MB:
            shutil.rmtree(dest, ignore_errors=True)
            raise RuntimeError(
                f"Repository too large: {repo_size_mb:.0f} MB "
                f"(limit: {_MAX_REPO_SIZE_MB} MB)"
            )

        logger.info("Gitleaks: cloned %s (%.1f MB)", repo_url, repo_size_mb)
        self._repo_cache[repo_url] = dest
        return dest

    async def _clone_repo_full_history(
        self,
        repo_url: str,
        depth: int = 100,
    ) -> str:
        """Clone a repository with history for deep scanning."""
        base = self._work_dir or tempfile.mkdtemp(prefix="vext_gitleaks_hist_")
        parsed = urlparse(repo_url)
        repo_name = (Path(parsed.path).stem or "repo") + "_history"
        dest = os.path.join(base, repo_name)

        if os.path.isdir(os.path.join(dest, ".git")):
            return dest

        os.makedirs(base, exist_ok=True)

        cmd = [
            "git", "clone",
            "--depth", str(depth),
            "--single-branch",
            repo_url,
            dest,
        ]

        logger.info("Gitleaks: cloning %s with history (depth=%d)", repo_url, depth)
        code, _, stderr = _run_subprocess_sync(cmd, timeout=_CLONE_TIMEOUT_S)

        if code != 0:
            raise RuntimeError(f"git clone failed (exit {code}): {stderr[:500]}")

        repo_size_mb = self._dir_size_mb(dest)
        if repo_size_mb > _MAX_REPO_SIZE_MB:
            shutil.rmtree(dest, ignore_errors=True)
            raise RuntimeError(
                f"Repository too large: {repo_size_mb:.0f} MB "
                f"(limit: {_MAX_REPO_SIZE_MB} MB)"
            )

        return dest

    # ------------------------------------------------------------------
    # Core scanning
    # ------------------------------------------------------------------

    async def scan_repository(self, repo_url: str) -> Dict[str, Any]:
        """Clone and scan a repository for secrets.

        Returns dict with: findings (list), total_secrets, scan_duration_s,
        repo_url, scanner_version.
        """
        start = time.monotonic()
        gitleaks_bin = self._ensure_binary()
        repo_dir = await self._clone_repo(repo_url)

        findings = await self._run_gitleaks_scan(gitleaks_bin, repo_dir)

        duration = round(time.monotonic() - start, 2)
        logger.info(
            "Gitleaks: scanned %s -- %d secrets found (%.1fs)",
            repo_url, len(findings), duration,
        )

        return {
            "repo_url": repo_url,
            "total_secrets": len(findings),
            "findings": [f.to_dict() for f in findings],
            "scan_duration_s": duration,
            "scan_type": "directory",
        }

    async def scan_directory(self, path: str) -> Dict[str, Any]:
        """Scan a local directory for secrets.

        Useful for repos already cloned by GitNexus or other tools.

        Returns dict with: findings (list), total_secrets, scan_duration_s, path.
        """
        start = time.monotonic()

        if not os.path.isdir(path):
            return {"error": f"Directory not found: {path}", "findings": [], "total_secrets": 0}

        # Size check
        size_mb = self._dir_size_mb(path)
        if size_mb > _MAX_REPO_SIZE_MB:
            return {
                "error": f"Directory too large: {size_mb:.0f} MB (limit: {_MAX_REPO_SIZE_MB} MB)",
                "findings": [],
                "total_secrets": 0,
            }

        gitleaks_bin = self._ensure_binary()
        findings = await self._run_gitleaks_scan(gitleaks_bin, path)

        duration = round(time.monotonic() - start, 2)
        logger.info(
            "Gitleaks: scanned directory %s -- %d secrets found (%.1fs)",
            path, len(findings), duration,
        )

        return {
            "path": path,
            "total_secrets": len(findings),
            "findings": [f.to_dict() for f in findings],
            "scan_duration_s": duration,
            "scan_type": "directory",
        }

    async def scan_git_history(
        self,
        repo_url: str,
        depth: int = 100,
    ) -> Dict[str, Any]:
        """Deep scan through git history for secrets committed then removed.

        Args:
            repo_url: Git repository URL.
            depth: Number of commits to scan back through (default 100).

        Returns dict with: findings (list), total_secrets, commits_scanned,
        scan_duration_s, secrets_in_current (still present), secrets_removed
        (were committed then deleted -- often the most dangerous).
        """
        start = time.monotonic()
        effective_depth = min(depth, _HISTORY_DEPTH)

        gitleaks_bin = self._ensure_binary()
        repo_dir = await self._clone_repo_full_history(repo_url, depth=effective_depth)

        # Run gitleaks in git log scan mode
        report_file = os.path.join(
            tempfile.gettempdir(),
            f"gitleaks_history_{int(time.time())}.json",
        )

        cmd = [
            gitleaks_bin,
            "detect",
            "--source", repo_dir,
            "--report-format", "json",
            "--report-path", report_file,
            "--log-opts", f"--max-count={effective_depth}",
            "--no-banner",
        ]

        code, _, stderr = await _run_subprocess(
            cmd, timeout=_HISTORY_SCAN_TIMEOUT_S,
        )

        findings = self._parse_report(report_file)

        # Separate current vs removed secrets
        current_findings = []
        removed_findings = []
        for f in findings:
            if f.commit and f.commit != "HEAD" and f.commit != "":
                # Check if file still exists at HEAD with the secret
                file_check = os.path.join(repo_dir, f.file_path)
                if os.path.isfile(file_check):
                    current_findings.append(f)
                else:
                    removed_findings.append(f)
            else:
                current_findings.append(f)

        duration = round(time.monotonic() - start, 2)
        logger.info(
            "Gitleaks: history scan %s -- %d secrets (%d current, %d removed) (%.1fs)",
            repo_url, len(findings), len(current_findings),
            len(removed_findings), duration,
        )

        # Cleanup history clone
        try:
            shutil.rmtree(repo_dir, ignore_errors=True)
        except Exception:
            pass

        return {
            "repo_url": repo_url,
            "total_secrets": len(findings),
            "secrets_in_current": len(current_findings),
            "secrets_removed": len(removed_findings),
            "commits_scanned": effective_depth,
            "findings": [f.to_dict() for f in findings],
            "current_findings": [f.to_dict() for f in current_findings],
            "removed_findings": [f.to_dict() for f in removed_findings],
            "scan_duration_s": duration,
            "scan_type": "git_history",
        }

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------

    async def classify_secrets(
        self,
        findings: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Categorize findings by severity, status, and type.

        Args:
            findings: List of finding dicts (from scan_repository output).

        Returns ClassificationResult dict with counts by severity, lists
        of active/rotated/test secrets, and per-type breakdown.
        """
        result = ClassificationResult()
        result.total = len(findings)

        for f in findings:
            severity = f.get("severity", "medium").lower()
            status = f.get("status", "unknown").lower()
            secret_type = f.get("secret_type", f.get("rule_id", "unknown"))

            # Count by severity
            if severity == "critical":
                result.critical += 1
            elif severity == "high":
                result.high += 1
            elif severity == "medium":
                result.medium += 1
            elif severity == "low":
                result.low += 1
            else:
                result.info += 1

            # Count by type
            result.by_type[secret_type] = result.by_type.get(secret_type, 0) + 1

            # Categorize by status
            if status == SecretStatus.ACTIVE:
                result.active_secrets.append(f)
            elif status == SecretStatus.POTENTIALLY_ROTATED:
                result.potentially_rotated.append(f)
            elif status == SecretStatus.TEST_VALUE:
                result.test_values.append(f)
            else:
                # Default to active for unknowns (safer assumption)
                result.active_secrets.append(f)

        # Generate summary
        parts = []
        if result.critical > 0:
            parts.append(f"{result.critical} CRITICAL")
        if result.high > 0:
            parts.append(f"{result.high} HIGH")
        if result.medium > 0:
            parts.append(f"{result.medium} MEDIUM")
        if result.low > 0:
            parts.append(f"{result.low} LOW")
        result.blast_radius_summary = (
            f"{result.total} secrets found: {', '.join(parts) or 'none'}. "
            f"{len(result.active_secrets)} potentially active, "
            f"{len(result.test_values)} test values."
        )

        return result.to_dict()

    # ------------------------------------------------------------------
    # Remediation planning
    # ------------------------------------------------------------------

    async def generate_remediation_plan(
        self,
        findings: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Generate a prioritized remediation plan for leaked secrets.

        Args:
            findings: List of finding dicts (from scan_repository output).

        Returns dict with: plan (list of RemediationItem), total_items,
        immediate_actions (critical/high), estimated_effort.
        """
        items: List[RemediationItem] = []
        seen_fingerprints: set = set()

        # Sort by severity priority
        severity_order = {
            "critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4,
        }

        sorted_findings = sorted(
            findings,
            key=lambda f: severity_order.get(f.get("severity", "medium"), 2),
        )

        priority = 0
        for f in sorted_findings:
            fp = f.get("fingerprint", "")
            if fp and fp in seen_fingerprints:
                continue
            if fp:
                seen_fingerprints.add(fp)

            # Skip test values
            if f.get("status") == SecretStatus.TEST_VALUE:
                continue

            priority += 1
            secret_type = f.get("secret_type", f.get("rule_id", "unknown"))
            severity = f.get("severity", "medium")

            rotation_steps = self._get_rotation_steps(secret_type)
            affected_services = self._infer_affected_services(secret_type, f.get("file_path", ""))
            action = self._get_remediation_action(secret_type, severity)
            impact = self._estimate_impact(secret_type, severity)

            items.append(RemediationItem(
                priority=priority,
                secret_type=secret_type,
                file_path=f.get("file_path", ""),
                action=action,
                rotation_steps=rotation_steps,
                affected_services=affected_services,
                estimated_impact=impact,
            ))

        immediate = [i for i in items if i.priority <= sum(
            1 for f in findings if f.get("severity") in ("critical", "high")
            and f.get("status") != SecretStatus.TEST_VALUE
        )]

        return {
            "plan": [i.to_dict() for i in items],
            "total_items": len(items),
            "immediate_actions": len(immediate),
            "estimated_effort": self._estimate_total_effort(items),
        }

    # ------------------------------------------------------------------
    # Combined scan with GitNexus
    # ------------------------------------------------------------------

    async def scan_with_gitnexus(self, repo_url: str) -> Dict[str, Any]:
        """Combined scan: find secrets, then trace each through the codebase.

        Uses Gitleaks for secret detection, then GitNexusAnalyzer to trace
        where each secret is used (imported, referenced, passed to functions)
        to determine true blast radius.

        Returns dict with: secrets (list), blast_radius (per-secret usage map),
        total_secrets, high_risk_secrets (actively used in code paths).
        """
        start = time.monotonic()

        # Step 1: Scan for secrets
        scan_result = await self.scan_repository(repo_url)
        findings = scan_result.get("findings", [])

        if not findings:
            return {
                "repo_url": repo_url,
                "total_secrets": 0,
                "secrets": [],
                "blast_radius": {},
                "high_risk_secrets": [],
                "scan_duration_s": round(time.monotonic() - start, 2),
            }

        # Step 2: Try to import and use GitNexusAnalyzer
        blast_radius: Dict[str, Any] = {}
        high_risk: List[Dict[str, Any]] = []

        try:
            from .gitnexus_analyzer import GitNexusAnalyzer, GITNEXUS_ENABLED

            if GITNEXUS_ENABLED:
                analyzer = GitNexusAnalyzer()
                try:
                    await analyzer.analyze_repository(repo_url)

                    for f in findings:
                        secret_type = f.get("secret_type", f.get("rule_id", "unknown"))
                        file_path = f.get("file_path", "")
                        key = f"{secret_type}:{file_path}:{f.get('line', 0)}"

                        # Trace references to the file containing the secret
                        if file_path:
                            # Find what imports/references this file
                            module_name = Path(file_path).stem
                            trace = await analyzer.trace_data_flow(
                                symbol=module_name,
                                direction="callers",
                                repo_url=repo_url,
                            )

                            blast_radius[key] = {
                                "secret_type": secret_type,
                                "file": file_path,
                                "line": f.get("line", 0),
                                "callers": trace if not isinstance(trace, list) or not trace or "error" not in trace[0] else [],
                                "caller_count": len(trace) if isinstance(trace, list) and trace and "error" not in trace[0] else 0,
                            }

                            if blast_radius[key]["caller_count"] > 0:
                                high_risk.append({
                                    **f,
                                    "blast_radius": blast_radius[key],
                                })
                finally:
                    analyzer.cleanup()
            else:
                logger.info("Gitleaks: GitNexus not enabled, skipping blast radius tracing")
        except ImportError:
            logger.info("Gitleaks: GitNexusAnalyzer not available, skipping blast radius tracing")

        duration = round(time.monotonic() - start, 2)
        logger.info(
            "Gitleaks+GitNexus: %s -- %d secrets, %d high-risk (%.1fs)",
            repo_url, len(findings), len(high_risk), duration,
        )

        return {
            "repo_url": repo_url,
            "total_secrets": len(findings),
            "secrets": findings,
            "blast_radius": blast_radius,
            "high_risk_secrets": high_risk,
            "scan_duration_s": duration,
        }

    # ------------------------------------------------------------------
    # Internal: run gitleaks scan
    # ------------------------------------------------------------------

    async def _run_gitleaks_scan(
        self,
        gitleaks_bin: str,
        target_dir: str,
    ) -> List[SecretFinding]:
        """Execute gitleaks detect on a directory and parse results."""
        report_file = os.path.join(
            tempfile.gettempdir(),
            f"gitleaks_report_{int(time.time())}.json",
        )

        cmd = [
            gitleaks_bin,
            "detect",
            "--source", target_dir,
            "--report-format", "json",
            "--report-path", report_file,
            "--no-banner",
            "--no-git",  # scan files only (not git log)
        ]

        code, _, stderr = await _run_subprocess(
            cmd, timeout=_SCAN_TIMEOUT_S,
        )

        # Gitleaks exit code 1 means "leaks found" (not error)
        if code not in (0, 1):
            logger.warning("Gitleaks scan failed (exit %d): %s", code, stderr[:300])
            return []

        return self._parse_report(report_file)

    def _parse_report(self, report_path: str) -> List[SecretFinding]:
        """Parse a gitleaks JSON report file into SecretFinding objects."""
        if not os.path.isfile(report_path):
            return []

        try:
            with open(report_path, "r") as fh:
                raw = fh.read()
        except Exception as exc:
            logger.warning("Gitleaks: failed to read report %s: %s", report_path, exc)
            return []
        finally:
            # Always cleanup report file
            try:
                os.remove(report_path)
            except OSError:
                pass

        if not raw.strip():
            return []

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            logger.warning("Gitleaks: failed to parse report JSON: %s", exc)
            return []

        if not isinstance(data, list):
            data = [data] if isinstance(data, dict) else []

        findings: List[SecretFinding] = []
        seen_fingerprints: set = set()

        for item in data:
            fingerprint = item.get("Fingerprint", "")
            if fingerprint and fingerprint in seen_fingerprints:
                continue
            if fingerprint:
                seen_fingerprints.add(fingerprint)

            rule_id = item.get("RuleID", item.get("ruleID", "unknown"))
            description = item.get("Description", item.get("description", ""))
            file_path = item.get("File", item.get("file", ""))
            line = item.get("StartLine", item.get("startLine", 0))
            secret_raw = item.get("Secret", item.get("secret", ""))
            commit = item.get("Commit", item.get("commit", ""))
            author = item.get("Author", item.get("author", ""))
            date = item.get("Date", item.get("date", ""))
            entropy = item.get("Entropy", item.get("entropy", 0.0))
            start_col = item.get("StartColumn", item.get("startColumn", 0))
            end_col = item.get("EndColumn", item.get("endColumn", 0))

            # Classify
            severity = self._classify_severity(rule_id, description)
            status = self._classify_status(secret_raw, file_path)
            secret_type = self._friendly_type_name(rule_id, description)

            findings.append(SecretFinding(
                rule_id=rule_id,
                description=description,
                file_path=file_path,
                line=line,
                severity=severity,
                status=status,
                secret_type=secret_type,
                redacted_match=_redact_secret(secret_raw),
                commit=commit,
                author=author,
                date=date,
                entropy=entropy,
                start_column=start_col,
                end_column=end_col,
                fingerprint=fingerprint,
            ))

        return findings

    # ------------------------------------------------------------------
    # Internal: classification helpers
    # ------------------------------------------------------------------

    def _classify_severity(self, rule_id: str, description: str) -> str:
        """Determine severity from the gitleaks rule ID."""
        # Normalize rule_id
        normalized = rule_id.lower().replace("_", "-").replace(" ", "-")

        if normalized in _SECRET_SEVERITY_MAP:
            return _SECRET_SEVERITY_MAP[normalized].value

        # Try partial matching on description
        desc_lower = description.lower()
        if any(kw in desc_lower for kw in ("aws", "private key", "gcp", "azure")):
            return SecretSeverity.CRITICAL.value
        if any(kw in desc_lower for kw in ("api key", "token", "password", "secret")):
            return SecretSeverity.HIGH.value
        if any(kw in desc_lower for kw in ("bearer", "auth", "credential")):
            return SecretSeverity.MEDIUM.value

        return SecretSeverity.MEDIUM.value

    def _classify_status(self, secret_value: str, file_path: str) -> str:
        """Determine if a secret appears active, rotated, or is a test value."""
        # Check for test value patterns
        for pat in _TEST_VALUE_PATTERNS:
            if pat.search(secret_value):
                return SecretStatus.TEST_VALUE.value

        # Check for test file paths
        for pat in _TEST_PATH_PATTERNS:
            if pat.search(file_path):
                return SecretStatus.TEST_VALUE.value

        # Check for common placeholder patterns in the value
        if secret_value and len(set(secret_value)) <= 3:
            # Very low entropy (e.g., "aaaaaaa", "xxxxxxx")
            return SecretStatus.TEST_VALUE.value

        return SecretStatus.ACTIVE.value

    def _friendly_type_name(self, rule_id: str, description: str) -> str:
        """Convert a gitleaks rule ID to a human-friendly type name."""
        type_map = {
            "aws-access-key-id": "AWS Access Key",
            "aws-secret-access-key": "AWS Secret Key",
            "gcp-service-account": "GCP Service Account Key",
            "gcp-api-key": "GCP API Key",
            "azure-storage-key": "Azure Storage Key",
            "private-key": "Private Key",
            "github-pat": "GitHub Personal Access Token",
            "github-fine-grained-pat": "GitHub Fine-Grained PAT",
            "github-oauth": "GitHub OAuth Token",
            "gitlab-pat": "GitLab Personal Access Token",
            "stripe-secret-key": "Stripe Secret Key",
            "stripe-api-key": "Stripe API Key",
            "generic-api-key": "API Key",
            "jwt": "JSON Web Token",
            "openai-api-key": "OpenAI API Key",
            "slack-bot-token": "Slack Bot Token",
            "slack-webhook": "Slack Webhook URL",
            "twilio-api-key": "Twilio API Key",
            "sendgrid-api-key": "SendGrid API Key",
            "heroku-api-key": "Heroku API Key",
            "database-url": "Database Connection String",
            "hardcoded-password": "Hardcoded Password",
            "password-in-url": "Password in URL",
            "basic-auth": "Basic Auth Credentials",
            "bearer-token": "Bearer Token",
            "npm-access-token": "npm Access Token",
            "pypi-upload-token": "PyPI Upload Token",
        }
        normalized = rule_id.lower().replace("_", "-").replace(" ", "-")
        if normalized in type_map:
            return type_map[normalized]
        # Fallback: humanize the rule_id
        return description or rule_id.replace("-", " ").replace("_", " ").title()

    # ------------------------------------------------------------------
    # Internal: remediation helpers
    # ------------------------------------------------------------------

    def _get_rotation_steps(self, secret_type: str) -> List[str]:
        """Get rotation instructions for a secret type."""
        rotation_map: Dict[str, List[str]] = {
            "AWS Access Key": [
                "1. Go to AWS IAM Console > Users > Security credentials",
                "2. Create a new access key pair",
                "3. Update all services using the old key",
                "4. Deactivate the old access key",
                "5. After confirming no failures, delete the old key",
            ],
            "AWS Secret Key": [
                "1. Rotate via AWS IAM Console (same steps as access key)",
                "2. Both access key ID and secret must be rotated together",
            ],
            "GitHub Personal Access Token": [
                "1. Go to GitHub > Settings > Developer settings > Personal access tokens",
                "2. Revoke the compromised token immediately",
                "3. Generate a new token with minimum required scopes",
                "4. Update all integrations using the token",
            ],
            "Private Key": [
                "1. Generate a new key pair immediately",
                "2. Revoke the compromised certificate/key from your CA",
                "3. Update all services using the old key",
                "4. Check for any unauthorized access using the old key",
            ],
            "Stripe Secret Key": [
                "1. Go to Stripe Dashboard > Developers > API keys",
                "2. Roll the secret key (Stripe supports rolling keys)",
                "3. Update your server-side integration",
                "4. Monitor for any unauthorized charges",
            ],
            "OpenAI API Key": [
                "1. Go to platform.openai.com > API keys",
                "2. Delete the compromised key",
                "3. Create a new API key",
                "4. Update all services using the key",
            ],
            "Database Connection String": [
                "1. Change the database password immediately",
                "2. Update all application connection strings",
                "3. Review database access logs for unauthorized queries",
                "4. Consider restricting database access by IP",
            ],
            "Hardcoded Password": [
                "1. Change the password on the target service",
                "2. Remove the hardcoded password from code",
                "3. Move to environment variables or a secrets manager",
                "4. Review access logs for unauthorized use",
            ],
        }

        return rotation_map.get(secret_type, [
            "1. Revoke/rotate the compromised credential immediately",
            "2. Generate a new credential with minimum required permissions",
            "3. Update all services that depend on this credential",
            "4. Move secret to a secrets manager (e.g., AWS Secrets Manager, HashiCorp Vault)",
            "5. Monitor for unauthorized access using the old credential",
        ])

    def _infer_affected_services(
        self, secret_type: str, file_path: str,
    ) -> List[str]:
        """Infer which services might be affected based on secret type and location."""
        services: List[str] = []

        # From secret type
        type_services: Dict[str, List[str]] = {
            "AWS Access Key": ["AWS IAM", "AWS S3", "AWS EC2", "AWS Lambda"],
            "AWS Secret Key": ["AWS IAM", "All AWS services"],
            "Stripe Secret Key": ["Stripe Payments", "Billing system"],
            "Database Connection String": ["Database", "API backend"],
            "Slack Bot Token": ["Slack integration", "Notification system"],
            "OpenAI API Key": ["AI/ML services", "LLM integration"],
            "GitHub Personal Access Token": ["CI/CD pipeline", "Code repositories"],
        }
        services.extend(type_services.get(secret_type, []))

        # From file path context
        path_lower = file_path.lower()
        if "docker" in path_lower or "compose" in path_lower:
            services.append("Container infrastructure")
        if "ci" in path_lower or "github/workflows" in path_lower or "jenkins" in path_lower:
            services.append("CI/CD pipeline")
        if "deploy" in path_lower or "terraform" in path_lower or "k8s" in path_lower:
            services.append("Infrastructure/deployment")
        if "config" in path_lower or "settings" in path_lower:
            services.append("Application configuration")

        return list(set(services)) or ["Unknown -- manual review required"]

    def _get_remediation_action(self, secret_type: str, severity: str) -> str:
        """Get the primary remediation action."""
        if severity in ("critical", "high"):
            return (
                f"IMMEDIATE: Rotate {secret_type} and revoke the exposed credential. "
                f"Remove from source code and move to secrets manager."
            )
        if severity == "medium":
            return (
                f"Rotate {secret_type} and remove from code. "
                f"Move to environment variables or secrets manager."
            )
        return (
            f"Review {secret_type} -- verify if this is a test/placeholder value. "
            f"If real, rotate and move to secrets manager."
        )

    def _estimate_impact(self, secret_type: str, severity: str) -> str:
        """Estimate the impact of a leaked secret."""
        if severity == "critical":
            return "Full account/infrastructure compromise possible"
        if severity == "high":
            return "Service access and potential data exposure"
        if severity == "medium":
            return "Limited access -- single service or credential"
        return "Minimal impact -- likely test value or limited scope"

    def _estimate_total_effort(self, items: List[RemediationItem]) -> str:
        """Estimate total remediation effort."""
        if not items:
            return "No remediation needed"
        critical = sum(1 for i in items if "IMMEDIATE" in i.action)
        if critical > 5:
            return f"High -- {critical} critical items require immediate rotation"
        if critical > 0:
            return f"Medium -- {critical} critical items, {len(items)} total"
        return f"Low -- {len(items)} items, no critical secrets"

    # ------------------------------------------------------------------
    # Internal: utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _dir_size_mb(path: str) -> float:
        """Calculate directory size in megabytes."""
        total = 0
        try:
            for dirpath, _dirnames, filenames in os.walk(path):
                for fname in filenames:
                    fpath = os.path.join(dirpath, fname)
                    try:
                        total += os.path.getsize(fpath)
                    except OSError:
                        pass
        except OSError:
            pass
        return total / (1024 * 1024)


# ---------------------------------------------------------------------------
# OpenAI function-calling compatible tool definitions
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "gitleaks_scan_repository",
            "description": (
                "Clone a git repository and scan for hardcoded secrets (API keys, "
                "passwords, tokens, private keys). Returns a list of findings with "
                "file path, line number, secret type, severity, and redacted match. "
                "Use this as the primary secret scanning tool."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "repo_url": {
                        "type": "string",
                        "description": "Git repository URL to scan (HTTPS or SSH).",
                    },
                },
                "required": ["repo_url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gitleaks_scan_directory",
            "description": (
                "Scan a local directory for hardcoded secrets. Useful for repositories "
                "already cloned by GitNexus or other tools. Returns findings with "
                "file path, line number, secret type, and severity."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute path to the local directory to scan.",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gitleaks_scan_git_history",
            "description": (
                "Deep scan through a repository's git history to find secrets that "
                "were committed and then removed. These are often the most dangerous "
                "because developers assume deletion equals security. Returns both "
                "current and historically-removed secrets with commit info."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "repo_url": {
                        "type": "string",
                        "description": "Git repository URL to scan.",
                    },
                    "depth": {
                        "type": "integer",
                        "description": "Number of commits to scan back through (default 100, max controlled by VEXT_GITLEAKS_HISTORY_DEPTH).",
                        "default": 100,
                    },
                },
                "required": ["repo_url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gitleaks_classify_secrets",
            "description": (
                "Categorize scan findings into severity levels (critical/high/medium/low), "
                "status (active, potentially rotated, test value), and type breakdown. "
                "Pass the 'findings' array from a scan result."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "findings": {
                        "type": "array",
                        "description": "List of finding objects from a gitleaks scan result.",
                        "items": {"type": "object"},
                    },
                },
                "required": ["findings"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gitleaks_generate_remediation_plan",
            "description": (
                "Generate a prioritized remediation plan for leaked secrets. "
                "For each secret: what to rotate, step-by-step rotation instructions, "
                "affected services, and priority order. Critical secrets first."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "findings": {
                        "type": "array",
                        "description": "List of finding objects from a gitleaks scan result.",
                        "items": {"type": "object"},
                    },
                },
                "required": ["findings"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gitleaks_scan_with_gitnexus",
            "description": (
                "COMBO: Find secrets with Gitleaks, then trace each one through "
                "the codebase with GitNexus to determine blast radius. Shows which "
                "code paths reference the file containing each secret, how many "
                "callers depend on it, and which secrets are highest risk. "
                "Requires VEXT_GITNEXUS_ENABLED=true for blast radius tracing."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "repo_url": {
                        "type": "string",
                        "description": "Git repository URL to analyze.",
                    },
                },
                "required": ["repo_url"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Convenience: dispatch tool call by name
# ---------------------------------------------------------------------------


async def dispatch_tool_call(
    scanner: GitleaksScanner,
    tool_name: str,
    arguments: Dict[str, Any],
) -> Any:
    """Dispatch an OpenAI function-calling tool invocation to the scanner.

    This bridges the gap between LLM tool-call JSON and the scanner methods,
    so the agent runtime can call::

        result = await dispatch_tool_call(scanner, "gitleaks_scan_repository", {"repo_url": "..."})

    Returns the method's result (dict or list of dicts).
    """
    dispatch_map = {
        "gitleaks_scan_repository": lambda a: scanner.scan_repository(a["repo_url"]),
        "gitleaks_scan_directory": lambda a: scanner.scan_directory(a["path"]),
        "gitleaks_scan_git_history": lambda a: scanner.scan_git_history(
            repo_url=a["repo_url"],
            depth=a.get("depth", 100),
        ),
        "gitleaks_classify_secrets": lambda a: scanner.classify_secrets(a["findings"]),
        "gitleaks_generate_remediation_plan": lambda a: scanner.generate_remediation_plan(a["findings"]),
        "gitleaks_scan_with_gitnexus": lambda a: scanner.scan_with_gitnexus(a["repo_url"]),
    }

    handler = dispatch_map.get(tool_name)
    if handler is None:
        return {"error": f"Unknown tool: {tool_name}. Available: {list(dispatch_map.keys())}"}

    try:
        return await handler(arguments)
    except Exception as exc:
        logger.exception("Gitleaks tool %s failed", tool_name)
        return {"error": f"{tool_name} failed: {exc}"}
