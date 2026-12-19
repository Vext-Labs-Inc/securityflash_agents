"""
Grype Scanner — Container image and dependency vulnerability scanning for VEXT agents.

Wraps the Anchore Grype CLI to scan Docker/OCI images, local filesystems, and
SBOMs for known CVEs in dependencies. Provides exploitability filtering via
CISA KEV cross-referencing, transitive dependency analysis, and upgrade planning.

Entry points for agent integration:
  - Programmatic: instantiate ``GrypeScanner`` and call methods directly.
  - Tool definitions: ``TOOL_DEFINITIONS`` list at module level provides
    OpenAI function-calling compatible schemas for LLM-driven invocation.

Feature flag: VEXT_GRYPE_ENABLED (default false).

Safety:
  - All subprocess calls have hard timeouts (300s default).
  - Grype binary auto-installed if missing.
  - JSON output parsed for structured findings.
  - No code from scanned targets is executed.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import platform
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

GRYPE_ENABLED = os.getenv(
    "VEXT_GRYPE_ENABLED", "false"
).lower() in ("true", "1", "yes")

_SCAN_TIMEOUT_S = int(os.getenv("VEXT_GRYPE_SCAN_TIMEOUT", "300"))
_INSTALL_TIMEOUT_S = int(os.getenv("VEXT_GRYPE_INSTALL_TIMEOUT", "120"))
_DB_UPDATE_TIMEOUT_S = int(os.getenv("VEXT_GRYPE_DB_UPDATE_TIMEOUT", "120"))

_GRYPE_BIN = os.getenv("GRYPE_BIN", "grype")

# CISA Known Exploited Vulnerabilities catalog URL
_CISA_KEV_URL = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
_KEV_CACHE_TTL_S = 3600  # re-fetch every hour


# ---------------------------------------------------------------------------
# Subprocess helpers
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


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class VulnMatch:
    """A single vulnerability match from Grype output."""
    cve_id: str
    severity: str  # Critical, High, Medium, Low, Negligible
    cvss_score: float
    package_name: str
    package_type: str  # e.g. python, npm, go-module, java-archive, deb
    installed_version: str
    fixed_version: str  # empty string if no fix available
    description: str
    data_source: str  # e.g. nvd, github, osv
    is_exploitable: bool = False  # set by KEV cross-reference
    exploit_references: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ScanResult:
    """Aggregate scan result with CVEs grouped by severity."""
    target: str  # image name or directory path
    target_type: str  # image, directory, sbom
    total_vulnerabilities: int = 0
    critical: List[Dict[str, Any]] = field(default_factory=list)
    high: List[Dict[str, Any]] = field(default_factory=list)
    medium: List[Dict[str, Any]] = field(default_factory=list)
    low: List[Dict[str, Any]] = field(default_factory=list)
    negligible: List[Dict[str, Any]] = field(default_factory=list)
    scan_duration_s: float = 0.0
    grype_version: str = ""
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DependencyNode:
    """A node in the dependency tree showing transitive vuln paths."""
    package_name: str
    installed_version: str
    is_direct: bool
    vulnerability_count: int = 0
    vulnerabilities: List[str] = field(default_factory=list)  # CVE IDs
    depends_on: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class UpgradePlan:
    """Upgrade recommendation for a vulnerable package."""
    package_name: str
    package_type: str
    current_version: str
    minimum_fix_version: str
    latest_version: str
    cves_fixed: List[str] = field(default_factory=list)
    highest_severity: str = ""
    breaking_change_risk: str = "unknown"  # low, medium, high, unknown
    priority: str = "medium"  # critical, high, medium, low

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# CISA KEV cache
# ---------------------------------------------------------------------------


class _KEVCache:
    """In-memory cache of CISA Known Exploited Vulnerabilities catalog."""

    def __init__(self) -> None:
        self._cve_ids: set[str] = set()
        self._last_fetch: float = 0.0

    async def fetch(self) -> None:
        """Fetch or refresh the KEV catalog."""
        import time

        now = time.time()
        if self._cve_ids and (now - self._last_fetch) < _KEV_CACHE_TTL_S:
            return

        try:
            exit_code, stdout, stderr = await _run_subprocess(
                ["curl", "-sSfL", "--max-time", "30", _CISA_KEV_URL],
                timeout=60,
            )
            if exit_code != 0:
                logger.warning("Failed to fetch CISA KEV catalog: %s", stderr)
                return

            data = json.loads(stdout)
            vulns = data.get("vulnerabilities", [])
            self._cve_ids = {v.get("cveID", "") for v in vulns if v.get("cveID")}
            self._last_fetch = now
            logger.info("Loaded %d CVEs from CISA KEV catalog", len(self._cve_ids))
        except Exception as exc:
            logger.warning("Error fetching CISA KEV catalog: %s", exc)

    def is_known_exploited(self, cve_id: str) -> bool:
        """Check if a CVE is in the CISA KEV catalog."""
        return cve_id in self._cve_ids


_kev_cache = _KEVCache()


# ---------------------------------------------------------------------------
# Core scanner class
# ---------------------------------------------------------------------------


class GrypeScanner:
    """Grype-based vulnerability scanner for VEXT security agents.

    Scans container images, local filesystems, and SBOMs for known CVEs.
    Cross-references results with CISA KEV for exploitability assessment.

    Usage::

        scanner = GrypeScanner()
        result = await scanner.scan_image("nginx:latest")
        exploitable = await scanner.get_exploitable_vulns(result)

    All methods are async-safe.
    """

    def __init__(self) -> None:
        self._grype_bin: str = _GRYPE_BIN
        self._installed: bool = False
        self._grype_version: str = ""

    # ------------------------------------------------------------------
    # Binary management
    # ------------------------------------------------------------------

    async def _ensure_grype(self) -> bool:
        """Ensure grype binary is available, installing if necessary.

        Returns True if grype is ready, False otherwise.
        """
        if self._installed:
            return True

        # Check if already on PATH
        if shutil.which(self._grype_bin):
            self._installed = True
            await self._get_version()
            return True

        # Try to install via official installer
        logger.info("Grype not found, attempting installation...")
        install_dir = os.path.join(tempfile.gettempdir(), "grype-bin")
        os.makedirs(install_dir, exist_ok=True)

        exit_code, stdout, stderr = await _run_subprocess(
            [
                "sh", "-c",
                f"curl -sSfL https://raw.githubusercontent.com/anchore/grype/main/install.sh | sh -s -- -b {install_dir}",
            ],
            timeout=_INSTALL_TIMEOUT_S,
        )

        if exit_code != 0:
            logger.error("Failed to install grype: %s", stderr)
            return False

        grype_path = os.path.join(install_dir, "grype")
        if os.path.isfile(grype_path):
            self._grype_bin = grype_path
            self._installed = True
            await self._get_version()
            logger.info("Grype installed successfully: %s", self._grype_version)
            return True

        logger.error("Grype binary not found after installation at %s", grype_path)
        return False

    async def _get_version(self) -> str:
        """Get the installed grype version string."""
        if self._grype_version:
            return self._grype_version

        exit_code, stdout, stderr = await _run_subprocess(
            [self._grype_bin, "version", "-o", "json"],
            timeout=10,
        )
        if exit_code == 0:
            try:
                version_data = json.loads(stdout)
                self._grype_version = version_data.get("version", stdout.strip()[:50])
            except json.JSONDecodeError:
                self._grype_version = stdout.strip()[:50]
        else:
            # Fallback: try plain version output
            exit_code2, stdout2, _ = await _run_subprocess(
                [self._grype_bin, "version"],
                timeout=10,
            )
            if exit_code2 == 0:
                self._grype_version = stdout2.strip()[:50]

        return self._grype_version

    # ------------------------------------------------------------------
    # Core scanning
    # ------------------------------------------------------------------

    async def _run_grype(
        self,
        target: str,
        extra_args: Optional[List[str]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        """Run grype with JSON output against a target.

        Returns (exit_code, parsed_json).  On error, parsed_json has an
        "error" key.
        """
        if not await self._ensure_grype():
            return -1, {"error": "Grype binary not available and installation failed"}

        cmd = [
            self._grype_bin,
            target,
            "-o", "json",
            "--quiet",
        ]
        if extra_args:
            cmd.extend(extra_args)

        exit_code, stdout, stderr = await _run_subprocess(
            cmd,
            timeout=_SCAN_TIMEOUT_S,
        )

        if exit_code == -1:
            return -1, {"error": stderr}

        # Grype exit code 0 = no vulns, 1 = vulns found (both are success)
        if exit_code not in (0, 1):
            return exit_code, {"error": f"Grype exited with code {exit_code}: {stderr[:500]}"}

        try:
            parsed = json.loads(stdout)
            return exit_code, parsed
        except json.JSONDecodeError as exc:
            return exit_code, {"error": f"Failed to parse grype JSON output: {exc}"}

    def _parse_matches(self, grype_output: Dict[str, Any]) -> List[VulnMatch]:
        """Parse grype JSON output into structured VulnMatch objects."""
        matches_raw = grype_output.get("matches", [])
        results: List[VulnMatch] = []

        for match in matches_raw:
            vuln = match.get("vulnerability", {})
            artifact = match.get("artifact", {})
            related = match.get("relatedVulnerabilities", [])

            # Extract CVSS score — prefer from main vuln, then related
            cvss_score = 0.0
            for cvss in vuln.get("cvss", []):
                metrics = cvss.get("metrics", {})
                score = metrics.get("baseScore", 0.0)
                if score > cvss_score:
                    cvss_score = score
            if cvss_score == 0.0:
                for rv in related:
                    for cvss in rv.get("cvss", []):
                        metrics = cvss.get("metrics", {})
                        score = metrics.get("baseScore", 0.0)
                        if score > cvss_score:
                            cvss_score = score

            # Extract description
            description = vuln.get("description", "")
            if not description:
                for rv in related:
                    description = rv.get("description", "")
                    if description:
                        break

            # Extract fixed version
            fixed_version = ""
            fix_versions = vuln.get("fix", {}).get("versions", [])
            if fix_versions:
                fixed_version = fix_versions[0]

            # Exploit references
            exploit_refs: List[str] = []
            for url_entry in vuln.get("urls", []):
                if isinstance(url_entry, str) and any(
                    kw in url_entry.lower()
                    for kw in ("exploit", "poc", "attack", "exploit-db", "packetstorm")
                ):
                    exploit_refs.append(url_entry)

            severity = vuln.get("severity", "Unknown")
            # Normalize severity
            severity_map = {
                "critical": "Critical",
                "high": "High",
                "medium": "Medium",
                "low": "Low",
                "negligible": "Negligible",
                "unknown": "Unknown",
            }
            severity = severity_map.get(severity.lower(), severity)

            vm = VulnMatch(
                cve_id=vuln.get("id", ""),
                severity=severity,
                cvss_score=cvss_score,
                package_name=artifact.get("name", ""),
                package_type=artifact.get("type", ""),
                installed_version=artifact.get("version", ""),
                fixed_version=fixed_version,
                description=description[:500],
                data_source=vuln.get("dataSource", ""),
                exploit_references=exploit_refs,
            )
            results.append(vm)

        return results

    def _group_by_severity(self, matches: List[VulnMatch]) -> ScanResult:
        """Group matches into a ScanResult by severity."""
        result = ScanResult(target="", target_type="")
        for m in matches:
            d = m.to_dict()
            sev = m.severity.lower()
            if sev == "critical":
                result.critical.append(d)
            elif sev == "high":
                result.high.append(d)
            elif sev == "medium":
                result.medium.append(d)
            elif sev == "low":
                result.low.append(d)
            else:
                result.negligible.append(d)

        result.total_vulnerabilities = (
            len(result.critical)
            + len(result.high)
            + len(result.medium)
            + len(result.low)
            + len(result.negligible)
        )
        return result

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    async def scan_image(self, image: str) -> Dict[str, Any]:
        """Scan a Docker/OCI image for known vulnerabilities.

        Args:
            image: Image reference (e.g. "nginx:latest", "alpine:3.18",
                   "123456789012.dkr.ecr.us-east-1.amazonaws.com/vext/api:v25").

        Returns:
            Dict with CVEs grouped by severity, totals, and scan metadata.
        """
        import time

        if not GRYPE_ENABLED:
            return {"error": "Grype scanning is disabled. Set VEXT_GRYPE_ENABLED=true to enable."}

        start = time.time()
        exit_code, grype_output = await self._run_grype(image)
        elapsed = time.time() - start

        if "error" in grype_output:
            return {"error": grype_output["error"], "target": image, "target_type": "image"}

        matches = self._parse_matches(grype_output)
        result = self._group_by_severity(matches)
        result.target = image
        result.target_type = "image"
        result.scan_duration_s = round(elapsed, 2)
        result.grype_version = self._grype_version

        logger.info(
            "Grype image scan complete: %s — %d vulns (C:%d H:%d M:%d L:%d) in %.1fs",
            image,
            result.total_vulnerabilities,
            len(result.critical),
            len(result.high),
            len(result.medium),
            len(result.low),
            elapsed,
        )
        return result.to_dict()

    async def scan_directory(self, path: str) -> Dict[str, Any]:
        """Scan a local filesystem/repo directory for dependency vulnerabilities.

        Grype detects package manifests automatically: package.json,
        requirements.txt, go.mod, pom.xml, Gemfile.lock, Cargo.lock, etc.

        Args:
            path: Absolute path to directory to scan.

        Returns:
            Dict with CVEs grouped by severity, totals, and scan metadata.
        """
        import time

        if not GRYPE_ENABLED:
            return {"error": "Grype scanning is disabled. Set VEXT_GRYPE_ENABLED=true to enable."}

        if not os.path.isdir(path):
            return {"error": f"Directory not found: {path}", "target": path, "target_type": "directory"}

        start = time.time()
        # dir: prefix tells grype to scan a directory
        exit_code, grype_output = await self._run_grype(f"dir:{path}")
        elapsed = time.time() - start

        if "error" in grype_output:
            return {"error": grype_output["error"], "target": path, "target_type": "directory"}

        matches = self._parse_matches(grype_output)
        result = self._group_by_severity(matches)
        result.target = path
        result.target_type = "directory"
        result.scan_duration_s = round(elapsed, 2)
        result.grype_version = self._grype_version

        logger.info(
            "Grype directory scan complete: %s — %d vulns (C:%d H:%d M:%d L:%d) in %.1fs",
            path,
            result.total_vulnerabilities,
            len(result.critical),
            len(result.high),
            len(result.medium),
            len(result.low),
            elapsed,
        )
        return result.to_dict()

    async def scan_sbom(self, sbom_path: str) -> Dict[str, Any]:
        """Scan an existing SBOM file for known vulnerabilities.

        Supports CycloneDX and SPDX formats (JSON and XML).

        Args:
            sbom_path: Absolute path to the SBOM file.

        Returns:
            Dict with CVEs grouped by severity, totals, and scan metadata.
        """
        import time

        if not GRYPE_ENABLED:
            return {"error": "Grype scanning is disabled. Set VEXT_GRYPE_ENABLED=true to enable."}

        if not os.path.isfile(sbom_path):
            return {"error": f"SBOM file not found: {sbom_path}", "target": sbom_path, "target_type": "sbom"}

        start = time.time()
        # sbom: prefix tells grype to treat input as an SBOM
        exit_code, grype_output = await self._run_grype(f"sbom:{sbom_path}")
        elapsed = time.time() - start

        if "error" in grype_output:
            return {"error": grype_output["error"], "target": sbom_path, "target_type": "sbom"}

        matches = self._parse_matches(grype_output)
        result = self._group_by_severity(matches)
        result.target = sbom_path
        result.target_type = "sbom"
        result.scan_duration_s = round(elapsed, 2)
        result.grype_version = self._grype_version

        logger.info(
            "Grype SBOM scan complete: %s — %d vulns in %.1fs",
            sbom_path,
            result.total_vulnerabilities,
            elapsed,
        )
        return result.to_dict()

    async def get_exploitable_vulns(self, scan_results: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Filter scan results to only CVEs with known exploits.

        Cross-references against CISA Known Exploited Vulnerabilities (KEV)
        catalog and checks for ExploitDB/PoC references in vulnerability URLs.

        Args:
            scan_results: Output from scan_image, scan_directory, or scan_sbom.

        Returns:
            List of VulnMatch dicts that are known-exploitable, sorted by
            CVSS score descending.
        """
        if not GRYPE_ENABLED:
            return [{"error": "Grype scanning is disabled. Set VEXT_GRYPE_ENABLED=true to enable."}]

        # Refresh KEV cache
        await _kev_cache.fetch()

        exploitable: List[Dict[str, Any]] = []

        # Collect all vulns from all severity buckets
        all_vulns: List[Dict[str, Any]] = []
        for sev_key in ("critical", "high", "medium", "low", "negligible"):
            all_vulns.extend(scan_results.get(sev_key, []))

        for vuln in all_vulns:
            cve_id = vuln.get("cve_id", "")
            exploit_refs = vuln.get("exploit_references", [])
            is_kev = _kev_cache.is_known_exploited(cve_id)

            if is_kev or exploit_refs:
                vuln_copy = dict(vuln)
                vuln_copy["is_exploitable"] = True
                if is_kev:
                    vuln_copy["exploit_references"] = list(
                        set(exploit_refs + [f"CISA KEV: {cve_id}"])
                    )
                exploitable.append(vuln_copy)

        # Sort by CVSS score descending
        exploitable.sort(key=lambda v: v.get("cvss_score", 0.0), reverse=True)

        logger.info(
            "Found %d exploitable vulns out of %d total",
            len(exploitable),
            len(all_vulns),
        )
        return exploitable

    async def dependency_tree_analysis(self, path: str) -> Dict[str, Any]:
        """Show which top-level dependencies pull in vulnerable transitive deps.

        Combines grype scan results with manifest parsing to build a dependency
        tree annotated with vulnerability counts.

        Args:
            path: Absolute path to directory to analyze.

        Returns:
            Dict with direct_dependencies (list of DependencyNode dicts),
            total counts, and the most vulnerable dependency chains.
        """
        if not GRYPE_ENABLED:
            return {"error": "Grype scanning is disabled. Set VEXT_GRYPE_ENABLED=true to enable."}

        if not os.path.isdir(path):
            return {"error": f"Directory not found: {path}"}

        # First, scan the directory for vulns
        scan_result = await self.scan_directory(path)
        if "error" in scan_result and not scan_result.get("total_vulnerabilities"):
            return scan_result

        # Collect all vulnerable packages
        vuln_packages: Dict[str, List[str]] = {}  # pkg_name -> [cve_ids]
        for sev_key in ("critical", "high", "medium", "low", "negligible"):
            for vuln in scan_result.get(sev_key, []):
                pkg = vuln.get("package_name", "")
                cve = vuln.get("cve_id", "")
                if pkg:
                    vuln_packages.setdefault(pkg, []).append(cve)

        # Detect direct dependencies from manifest files
        direct_deps = await self._detect_direct_dependencies(path)

        # Build dependency nodes
        dep_nodes: List[Dict[str, Any]] = []
        for dep_name, dep_version in direct_deps:
            cves = vuln_packages.get(dep_name, [])
            node = DependencyNode(
                package_name=dep_name,
                installed_version=dep_version,
                is_direct=True,
                vulnerability_count=len(cves),
                vulnerabilities=cves,
            )
            dep_nodes.append(node.to_dict())

        # Also include vulnerable packages not in direct deps (transitive)
        direct_names = {d[0] for d in direct_deps}
        transitive_vuln_nodes: List[Dict[str, Any]] = []
        for pkg_name, cves in vuln_packages.items():
            if pkg_name not in direct_names:
                node = DependencyNode(
                    package_name=pkg_name,
                    installed_version="",
                    is_direct=False,
                    vulnerability_count=len(cves),
                    vulnerabilities=cves,
                )
                transitive_vuln_nodes.append(node.to_dict())

        # Sort by vulnerability count descending
        dep_nodes.sort(key=lambda n: n["vulnerability_count"], reverse=True)
        transitive_vuln_nodes.sort(key=lambda n: n["vulnerability_count"], reverse=True)

        return {
            "path": path,
            "direct_dependencies": dep_nodes,
            "transitive_vulnerable_packages": transitive_vuln_nodes,
            "total_direct_deps": len(direct_deps),
            "total_vulnerable_packages": len(vuln_packages),
            "total_vulnerabilities": scan_result.get("total_vulnerabilities", 0),
        }

    async def generate_upgrade_plan(self, scan_results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate prioritized upgrade recommendations for vulnerable packages.

        For each vulnerable package: minimum fix version, breaking change risk
        estimate, and priority based on severity and exploitability.

        Args:
            scan_results: Output from scan_image, scan_directory, or scan_sbom.

        Returns:
            Dict with upgrade_plans (list) and summary statistics.
        """
        if not GRYPE_ENABLED:
            return {"error": "Grype scanning is disabled. Set VEXT_GRYPE_ENABLED=true to enable."}

        # Refresh KEV cache for exploitability assessment
        await _kev_cache.fetch()

        # Group vulns by package
        pkg_vulns: Dict[str, List[Dict[str, Any]]] = {}
        for sev_key in ("critical", "high", "medium", "low", "negligible"):
            for vuln in scan_results.get(sev_key, []):
                pkg_key = f"{vuln.get('package_name', '')}|{vuln.get('package_type', '')}"
                pkg_vulns.setdefault(pkg_key, []).append(vuln)

        plans: List[Dict[str, Any]] = []
        for pkg_key, vulns in pkg_vulns.items():
            pkg_name, pkg_type = pkg_key.split("|", 1)

            # Find the highest severity and CVSS
            severity_order = {"critical": 4, "high": 3, "medium": 2, "low": 1, "negligible": 0}
            highest_sev = "Negligible"
            highest_sev_rank = 0
            max_cvss = 0.0
            cves: List[str] = []
            fix_versions: List[str] = []
            any_exploitable = False

            for v in vulns:
                sev = v.get("severity", "Unknown").lower()
                rank = severity_order.get(sev, 0)
                if rank > highest_sev_rank:
                    highest_sev_rank = rank
                    highest_sev = v.get("severity", "Unknown")
                cvss = v.get("cvss_score", 0.0)
                if cvss > max_cvss:
                    max_cvss = cvss
                cve_id = v.get("cve_id", "")
                if cve_id:
                    cves.append(cve_id)
                fv = v.get("fixed_version", "")
                if fv:
                    fix_versions.append(fv)
                if _kev_cache.is_known_exploited(cve_id):
                    any_exploitable = True

            # Determine minimum fix version (pick the highest among fix versions)
            min_fix = ""
            if fix_versions:
                # Simple heuristic: sort and pick last (assumes semver-ish ordering)
                fix_versions_sorted = sorted(set(fix_versions))
                min_fix = fix_versions_sorted[-1]

            # Estimate breaking change risk based on version distance
            current_version = vulns[0].get("installed_version", "") if vulns else ""
            breaking_risk = self._estimate_breaking_risk(current_version, min_fix)

            # Determine priority
            priority = self._determine_priority(
                highest_sev_rank, max_cvss, any_exploitable, len(cves),
            )

            plan = UpgradePlan(
                package_name=pkg_name,
                package_type=pkg_type,
                current_version=current_version,
                minimum_fix_version=min_fix or "no fix available",
                latest_version="",  # would need registry lookup
                cves_fixed=list(set(cves)),
                highest_severity=highest_sev,
                breaking_change_risk=breaking_risk,
                priority=priority,
            )
            plans.append(plan.to_dict())

        # Sort by priority
        priority_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        plans.sort(key=lambda p: priority_order.get(p["priority"], 99))

        # Summary
        fixable = sum(1 for p in plans if p["minimum_fix_version"] != "no fix available")

        return {
            "upgrade_plans": plans,
            "total_packages": len(plans),
            "fixable_packages": fixable,
            "unfixable_packages": len(plans) - fixable,
            "critical_priority": sum(1 for p in plans if p["priority"] == "critical"),
            "high_priority": sum(1 for p in plans if p["priority"] == "high"),
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _estimate_breaking_risk(current: str, fix: str) -> str:
        """Rough estimate of breaking change risk from version jump."""
        if not current or not fix or fix == "no fix available":
            return "unknown"

        try:
            cur_parts = current.split(".")
            fix_parts = fix.split(".")
            if len(cur_parts) >= 1 and len(fix_parts) >= 1:
                cur_major = int(cur_parts[0].lstrip("v"))
                fix_major = int(fix_parts[0].lstrip("v"))
                if fix_major > cur_major:
                    return "high"
                if len(cur_parts) >= 2 and len(fix_parts) >= 2:
                    cur_minor = int(cur_parts[1])
                    fix_minor = int(fix_parts[1])
                    if fix_minor > cur_minor + 5:
                        return "medium"
                return "low"
        except (ValueError, IndexError):
            return "unknown"

        return "unknown"

    @staticmethod
    def _determine_priority(
        severity_rank: int,
        max_cvss: float,
        is_exploitable: bool,
        num_cves: int,
    ) -> str:
        """Determine upgrade priority from severity, CVSS, and exploitability."""
        if is_exploitable and severity_rank >= 3:
            return "critical"
        if severity_rank >= 4 or max_cvss >= 9.0:
            return "critical"
        if severity_rank >= 3 or max_cvss >= 7.0:
            return "high"
        if severity_rank >= 2 or num_cves >= 5:
            return "medium"
        return "low"

    async def _detect_direct_dependencies(
        self, path: str,
    ) -> List[Tuple[str, str]]:
        """Parse manifest files to find direct (top-level) dependencies.

        Returns list of (package_name, version) tuples.
        """
        deps: List[Tuple[str, str]] = []
        p = Path(path)

        # package.json (npm/yarn)
        pkg_json = p / "package.json"
        if pkg_json.is_file():
            try:
                data = json.loads(pkg_json.read_text(encoding="utf-8"))
                for dep_name, ver in data.get("dependencies", {}).items():
                    deps.append((dep_name, ver.lstrip("^~><=!")))
                for dep_name, ver in data.get("devDependencies", {}).items():
                    deps.append((dep_name, ver.lstrip("^~><=!")))
            except Exception:
                pass

        # requirements.txt (Python)
        req_txt = p / "requirements.txt"
        if req_txt.is_file():
            try:
                for line in req_txt.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or line.startswith("-"):
                        continue
                    # Handle name==version, name>=version, name~=version
                    for sep in ("==", ">=", "~=", "<=", "!=", ">", "<"):
                        if sep in line:
                            name, ver = line.split(sep, 1)
                            deps.append((name.strip(), ver.strip()))
                            break
                    else:
                        deps.append((line.split("[")[0].strip(), ""))
            except Exception:
                pass

        # go.mod (Go)
        go_mod = p / "go.mod"
        if go_mod.is_file():
            try:
                in_require = False
                for line in go_mod.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line.startswith("require ("):
                        in_require = True
                        continue
                    if in_require and line == ")":
                        in_require = False
                        continue
                    if in_require and line:
                        parts = line.split()
                        if len(parts) >= 2:
                            deps.append((parts[0], parts[1]))
            except Exception:
                pass

        # pom.xml (Maven) — very basic extraction
        pom_xml = p / "pom.xml"
        if pom_xml.is_file():
            try:
                import re
                content = pom_xml.read_text(encoding="utf-8")
                # Simple regex for <dependency> blocks
                dep_blocks = re.findall(
                    r"<dependency>\s*(.*?)\s*</dependency>",
                    content,
                    re.DOTALL,
                )
                for block in dep_blocks:
                    group = re.search(r"<groupId>(.*?)</groupId>", block)
                    artifact = re.search(r"<artifactId>(.*?)</artifactId>", block)
                    version = re.search(r"<version>(.*?)</version>", block)
                    if artifact:
                        name = artifact.group(1)
                        if group:
                            name = f"{group.group(1)}:{name}"
                        ver = version.group(1) if version else ""
                        deps.append((name, ver))
            except Exception:
                pass

        # Gemfile (Ruby) — basic parsing
        gemfile = p / "Gemfile"
        if gemfile.is_file():
            try:
                import re
                for line in gemfile.read_text(encoding="utf-8").splitlines():
                    match = re.match(
                        r"""^\s*gem\s+['"]([^'"]+)['"]\s*(?:,\s*['"]([^'"]*)['"]\s*)?""",
                        line,
                    )
                    if match:
                        deps.append((match.group(1), match.group(2) or ""))
            except Exception:
                pass

        return deps


# ---------------------------------------------------------------------------
# OpenAI function-calling compatible tool definitions
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "grype_scan_image",
            "description": (
                "Scan a Docker/OCI container image for known CVE vulnerabilities "
                "in its dependencies. Returns vulnerabilities grouped by severity "
                "(Critical, High, Medium, Low) with CVE IDs, CVSS scores, affected "
                "packages, installed versions, and available fix versions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "image": {
                        "type": "string",
                        "description": (
                            "Container image reference to scan. Examples: "
                            "'nginx:latest', 'alpine:3.18', "
                            "'ghcr.io/org/app:v1.2.3', or a full ECR URI."
                        ),
                    },
                },
                "required": ["image"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grype_scan_directory",
            "description": (
                "Scan a local directory or repository for dependency vulnerabilities. "
                "Automatically detects package manifests (package.json, requirements.txt, "
                "go.mod, pom.xml, Gemfile.lock, Cargo.lock, etc.) and reports known "
                "CVEs in declared dependencies."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute path to the directory to scan.",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grype_scan_sbom",
            "description": (
                "Scan an existing Software Bill of Materials (SBOM) file for "
                "known vulnerabilities. Supports CycloneDX and SPDX formats "
                "in JSON or XML."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sbom_path": {
                        "type": "string",
                        "description": "Absolute path to the SBOM file (CycloneDX or SPDX format).",
                    },
                },
                "required": ["sbom_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grype_get_exploitable_vulns",
            "description": (
                "Filter vulnerability scan results to only CVEs with known "
                "real-world exploits. Cross-references the CISA Known Exploited "
                "Vulnerabilities (KEV) catalog and checks for ExploitDB/PoC "
                "references. Use this after a scan to prioritize the most "
                "dangerous findings."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "scan_results": {
                        "type": "object",
                        "description": (
                            "The full scan result dict returned by grype_scan_image, "
                            "grype_scan_directory, or grype_scan_sbom."
                        ),
                    },
                },
                "required": ["scan_results"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grype_dependency_tree_analysis",
            "description": (
                "Analyze which top-level dependencies pull in vulnerable "
                "transitive dependencies. Shows direct vs transitive vulnerability "
                "chains so you can decide whether to upgrade a top-level package "
                "or find an alternative."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute path to the directory to analyze.",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grype_generate_upgrade_plan",
            "description": (
                "Generate a prioritized upgrade plan for vulnerable packages. "
                "For each package: minimum version that fixes known CVEs, "
                "estimated breaking change risk (low/medium/high), and priority "
                "(critical/high/medium/low) based on severity and exploitability."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "scan_results": {
                        "type": "object",
                        "description": (
                            "The full scan result dict returned by grype_scan_image, "
                            "grype_scan_directory, or grype_scan_sbom."
                        ),
                    },
                },
                "required": ["scan_results"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Convenience: dispatch tool call by name
# ---------------------------------------------------------------------------


async def dispatch_tool_call(
    scanner: GrypeScanner,
    tool_name: str,
    arguments: Dict[str, Any],
) -> Any:
    """Dispatch an OpenAI function-calling tool invocation to the scanner.

    This bridges the gap between LLM tool-call JSON and the scanner methods,
    so the agent runtime can call::

        result = await dispatch_tool_call(scanner, "grype_scan_image", {"image": "nginx:latest"})

    Returns the method's result (dict or list of dicts).
    """
    dispatch_map = {
        "grype_scan_image": lambda a: scanner.scan_image(a["image"]),
        "grype_scan_directory": lambda a: scanner.scan_directory(a["path"]),
        "grype_scan_sbom": lambda a: scanner.scan_sbom(a["sbom_path"]),
        "grype_get_exploitable_vulns": lambda a: scanner.get_exploitable_vulns(a["scan_results"]),
        "grype_dependency_tree_analysis": lambda a: scanner.dependency_tree_analysis(a["path"]),
        "grype_generate_upgrade_plan": lambda a: scanner.generate_upgrade_plan(a["scan_results"]),
    }

    handler = dispatch_map.get(tool_name)
    if handler is None:
        return {"error": f"Unknown tool: {tool_name}. Available: {list(dispatch_map.keys())}"}

    try:
        return await handler(arguments)
    except Exception as exc:
        logger.exception("Grype tool %s failed", tool_name)
        return {"error": f"{tool_name} failed: {exc}"}
