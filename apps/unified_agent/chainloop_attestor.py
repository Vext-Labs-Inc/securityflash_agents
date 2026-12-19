"""
Chainloop Attestor — Supply-chain attestation verification for VEXT security agents.

Integrates with Chainloop (https://github.com/chainloop-dev/chainloop) to verify
the integrity and provenance of software artifacts through the build and deployment
pipeline.  Supports OCI image references (registry/image@sha256:...) and file paths.

Entry points for agent integration:
  - Programmatic: instantiate ``ChainloopAttestor`` and call methods directly.
  - Tool definitions: ``TOOL_DEFINITIONS`` list at module level provides
    OpenAI function-calling compatible schemas for LLM-driven invocation.

Feature flag: VEXT_CHAINLOOP_ENABLED (default false).

Safety:
  - All subprocess calls have hard timeouts.
  - Temporary files created for attestation output are cleaned up.
  - No artifact content is executed — only metadata is inspected.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CHAINLOOP_ENABLED = os.getenv(
    "VEXT_CHAINLOOP_ENABLED", "false"
).lower() in ("true", "1", "yes")

_CMD_TIMEOUT_S = int(os.getenv("VEXT_CHAINLOOP_CMD_TIMEOUT", "120"))
_COSIGN_TIMEOUT_S = int(os.getenv("VEXT_CHAINLOOP_COSIGN_TIMEOUT", "60"))

# CLI binary paths
_CHAINLOOP_BIN = os.getenv("CHAINLOOP_BIN", "chainloop")
_COSIGN_BIN = os.getenv("COSIGN_BIN", "cosign")
_CRANE_BIN = os.getenv("CRANE_BIN", "crane")

# Chainloop API / auth (optional — CLI reads from config if unset)
_CHAINLOOP_API_URL = os.getenv("CHAINLOOP_API_URL", "")
_CHAINLOOP_API_TOKEN = os.getenv("CHAINLOOP_API_TOKEN", "")


# ---------------------------------------------------------------------------
# Enums and data structures
# ---------------------------------------------------------------------------


class AttestationStatus(str, Enum):
    VERIFIED = "verified"
    FAILED = "failed"
    MISSING = "missing"
    UNKNOWN = "unknown"


class SignatureStatus(str, Enum):
    VALID = "valid"
    INVALID = "invalid"
    MISSING = "missing"
    EXPIRED = "expired"
    UNKNOWN = "unknown"


class PolicyVerdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    WARN = "warn"
    ERROR = "error"


@dataclass
class ArtifactProvenance:
    """Provenance metadata for a software artifact."""
    artifact_ref: str
    attestation_status: str = AttestationStatus.UNKNOWN
    builder: str = ""
    build_type: str = ""
    source_repo: str = ""
    source_commit: str = ""
    source_branch: str = ""
    build_timestamp: str = ""
    materials: List[Dict[str, Any]] = field(default_factory=list)
    signature_status: str = SignatureStatus.UNKNOWN
    signer_identity: str = ""
    transparency_log_entry: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SBOMResult:
    """SBOM validation result for an artifact."""
    artifact_ref: str
    sbom_format: str = ""  # spdx, cyclonedx
    sbom_version: str = ""
    total_packages: int = 0
    total_vulnerabilities: int = 0
    critical_vulns: int = 0
    high_vulns: int = 0
    medium_vulns: int = 0
    low_vulns: int = 0
    packages: List[Dict[str, Any]] = field(default_factory=list)
    vulnerabilities: List[Dict[str, Any]] = field(default_factory=list)
    completeness_score: float = 0.0  # 0.0 to 1.0
    attached: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PipelineAuditResult:
    """Audit result for a CI/CD pipeline attestation chain."""
    workflow_id: str
    total_steps: int = 0
    signed_steps: int = 0
    unsigned_steps: int = 0
    provenance_gaps: List[Dict[str, Any]] = field(default_factory=list)
    policy_violations: List[Dict[str, Any]] = field(default_factory=list)
    attestations: List[Dict[str, Any]] = field(default_factory=list)
    chain_complete: bool = False
    audit_timestamp: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SignatureVerification:
    """Signature verification result for an artifact."""
    artifact_ref: str
    signature_status: str = SignatureStatus.UNKNOWN
    signatures: List[Dict[str, Any]] = field(default_factory=list)
    certificate_chain: List[Dict[str, Any]] = field(default_factory=list)
    transparency_log_verified: bool = False
    signer_identity: str = ""
    issuer: str = ""
    timestamp: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PolicyComplianceResult:
    """Policy compliance check result for an artifact."""
    artifact_ref: str
    policy: str = "default"
    verdict: str = PolicyVerdict.ERROR
    checks: List[Dict[str, Any]] = field(default_factory=list)
    violations: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SupplyChainReport:
    """Comprehensive supply chain security report."""
    artifacts: List[Dict[str, Any]] = field(default_factory=list)
    total_artifacts: int = 0
    verified_count: int = 0
    failed_count: int = 0
    missing_attestation_count: int = 0
    sbom_coverage: float = 0.0  # 0.0 to 1.0
    total_vulnerabilities: int = 0
    policy_compliant: bool = False
    report_timestamp: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Helpers: CLI execution
# ---------------------------------------------------------------------------


def _cli_available(binary: str) -> bool:
    """Check whether a CLI binary is available on PATH."""
    return shutil.which(binary) is not None


async def _run_cmd(
    cmd: List[str],
    timeout: int = _CMD_TIMEOUT_S,
    env_extra: Optional[Dict[str, str]] = None,
) -> Tuple[int, str, str]:
    """Run a subprocess asynchronously with a hard timeout.

    Returns (returncode, stdout, stderr).
    """
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(), timeout=timeout,
        )
        return (
            proc.returncode or 0,
            (stdout_bytes or b"").decode("utf-8", errors="replace"),
            (stderr_bytes or b"").decode("utf-8", errors="replace"),
        )
    except asyncio.TimeoutError:
        try:
            proc.kill()  # type: ignore[union-attr]
        except Exception:
            pass
        return (-1, "", f"Command timed out after {timeout}s: {' '.join(cmd)}")
    except FileNotFoundError:
        return (-1, "", f"Binary not found: {cmd[0]}")
    except Exception as exc:
        return (-1, "", f"Command execution error: {exc}")


def _parse_json_output(raw: str) -> Any:
    """Try to parse JSON from CLI output, stripping non-JSON preamble."""
    raw = raw.strip()
    if not raw:
        return {}
    # Some CLIs prefix with status text before JSON
    for start_char in ("{", "["):
        idx = raw.find(start_char)
        if idx >= 0:
            candidate = raw[idx:]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass
    # Fall back — try the whole string
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"raw_output": raw}


def _is_oci_reference(ref: str) -> bool:
    """Determine if the reference is an OCI image reference vs a file path."""
    # OCI refs contain a registry host (with dots) or an @ for digests
    if "@sha256:" in ref:
        return True
    if "/" in ref and ("." in ref.split("/")[0] or ":" in ref):
        return True
    return False


def _normalize_artifact_ref(ref: str) -> str:
    """Normalize an artifact reference for consistent processing."""
    ref = ref.strip()
    # Remove docker:// or oci:// protocol prefixes
    for prefix in ("docker://", "oci://"):
        if ref.startswith(prefix):
            ref = ref[len(prefix):]
    return ref


# ---------------------------------------------------------------------------
# Core class: ChainloopAttestor
# ---------------------------------------------------------------------------


class ChainloopAttestor:
    """Supply-chain attestation verifier for VEXT security agents.

    Integrates with Chainloop CLI and cosign to verify artifact provenance,
    SBOM completeness, signature validity, and supply-chain policy compliance.

    Usage::

        attestor = ChainloopAttestor()
        provenance = await attestor.verify_artifact("registry.io/app@sha256:abc123...")
        sbom = await attestor.check_sbom("registry.io/app@sha256:abc123...")
        audit = await attestor.audit_pipeline("workflow-uuid-here")
        sigs = await attestor.verify_signatures("registry.io/app@sha256:abc123...")
        compliance = await attestor.check_policy_compliance("registry.io/app@sha256:abc123...")
        report = await attestor.generate_supply_chain_report(["img1@sha256:...", "img2@sha256:..."])

    All methods are async-safe and clean up temporary files after use.
    """

    def __init__(self) -> None:
        self._chainloop_available = _cli_available(_CHAINLOOP_BIN)
        self._cosign_available = _cli_available(_COSIGN_BIN)
        self._crane_available = _cli_available(_CRANE_BIN)

        if not self._chainloop_available:
            logger.warning(
                "Chainloop CLI (%s) not found on PATH — "
                "attestation verification will use fallback methods",
                _CHAINLOOP_BIN,
            )
        if not self._cosign_available:
            logger.warning(
                "cosign CLI (%s) not found on PATH — "
                "signature verification will be limited",
                _COSIGN_BIN,
            )

    # ------------------------------------------------------------------
    # Internal: Chainloop CLI helpers
    # ------------------------------------------------------------------

    def _chainloop_env(self) -> Dict[str, str]:
        """Build extra env vars for Chainloop CLI calls."""
        extra: Dict[str, str] = {}
        if _CHAINLOOP_API_URL:
            extra["CHAINLOOP_API_URL"] = _CHAINLOOP_API_URL
        if _CHAINLOOP_API_TOKEN:
            extra["CHAINLOOP_TOKEN"] = _CHAINLOOP_API_TOKEN
        return extra

    async def _chainloop_cmd(
        self,
        subcommand: List[str],
        timeout: int = _CMD_TIMEOUT_S,
    ) -> Tuple[int, str, str]:
        """Run a chainloop CLI subcommand."""
        cmd = [_CHAINLOOP_BIN] + subcommand + ["--output", "json"]
        return await _run_cmd(cmd, timeout=timeout, env_extra=self._chainloop_env())

    async def _cosign_cmd(
        self,
        subcommand: List[str],
        timeout: int = _COSIGN_TIMEOUT_S,
    ) -> Tuple[int, str, str]:
        """Run a cosign CLI subcommand."""
        cmd = [_COSIGN_BIN] + subcommand
        return await _run_cmd(cmd, timeout=timeout)

    # ------------------------------------------------------------------
    # Internal: attestation retrieval
    # ------------------------------------------------------------------

    async def _get_attestation_via_chainloop(
        self, artifact_ref: str,
    ) -> Optional[Dict[str, Any]]:
        """Retrieve attestation metadata for an artifact via Chainloop CLI."""
        if not self._chainloop_available:
            return None

        rc, stdout, stderr = await self._chainloop_cmd(
            ["artifact", "describe", "--name", artifact_ref],
        )
        if rc != 0:
            logger.debug("Chainloop describe failed (rc=%d): %s", rc, stderr)
            return None

        return _parse_json_output(stdout)

    async def _get_attestation_via_cosign(
        self, artifact_ref: str,
    ) -> Optional[Dict[str, Any]]:
        """Retrieve in-toto attestation via cosign verify-attestation."""
        if not self._cosign_available or not _is_oci_reference(artifact_ref):
            return None

        rc, stdout, stderr = await self._cosign_cmd([
            "verify-attestation",
            "--type", "slsaprovenance",
            "--certificate-identity-regexp", ".*",
            "--certificate-oidc-issuer-regexp", ".*",
            artifact_ref,
        ])
        if rc != 0:
            logger.debug("cosign verify-attestation failed (rc=%d): %s", rc, stderr)
            return None

        return _parse_json_output(stdout)

    async def _get_sbom_via_cosign(
        self, artifact_ref: str,
    ) -> Optional[Dict[str, Any]]:
        """Retrieve SBOM attestation attached to an OCI image via cosign."""
        if not self._cosign_available or not _is_oci_reference(artifact_ref):
            return None

        # Try CycloneDX first, then SPDX
        for sbom_type in ("cyclonedx", "spdxjson"):
            rc, stdout, stderr = await self._cosign_cmd([
                "verify-attestation",
                "--type", sbom_type,
                "--certificate-identity-regexp", ".*",
                "--certificate-oidc-issuer-regexp", ".*",
                artifact_ref,
            ])
            if rc == 0 and stdout.strip():
                parsed = _parse_json_output(stdout)
                if parsed and not isinstance(parsed, dict) or parsed.get("raw_output") is None:
                    return {"format": sbom_type, "data": parsed}

        return None

    # ------------------------------------------------------------------
    # Internal: in-toto parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_intoto_provenance(attestation: Dict[str, Any]) -> Dict[str, Any]:
        """Extract provenance fields from an in-toto attestation envelope."""
        result: Dict[str, Any] = {}

        # Handle both raw statement and wrapped envelope
        payload = attestation
        if "payload" in attestation:
            try:
                import base64
                raw = base64.b64decode(attestation["payload"])
                payload = json.loads(raw)
            except Exception:
                payload = attestation

        predicate = payload.get("predicate", {})
        predicate_type = payload.get("predicateType", "")

        # SLSA provenance v0.2 / v1.0
        if "slsa" in predicate_type.lower() or "buildDefinition" in predicate:
            build_def = predicate.get("buildDefinition", predicate)
            run_details = predicate.get("runDetails", {})
            builder_info = predicate.get("builder", run_details.get("builder", {}))
            metadata = predicate.get("metadata", run_details.get("metadata", {}))
            materials = predicate.get("materials", build_def.get("resolvedDependencies", []))

            result["builder"] = builder_info.get("id", "")
            result["build_type"] = build_def.get("buildType", predicate_type)
            result["build_timestamp"] = metadata.get(
                "buildStartedOn",
                metadata.get("buildFinishedOn", ""),
            )
            result["materials"] = materials if isinstance(materials, list) else []

            # Extract source info from materials / resolved dependencies
            for mat in result["materials"]:
                uri = mat.get("uri", mat.get("name", ""))
                if "git" in uri or "github" in uri or "gitlab" in uri:
                    result["source_repo"] = uri
                    digest = mat.get("digest", {})
                    result["source_commit"] = digest.get("sha1", digest.get("gitCommit", ""))
                    break

        # Chainloop-specific extensions
        chainloop_meta = predicate.get("chainloop", attestation.get("chainloop", {}))
        if chainloop_meta:
            result["workflow_id"] = chainloop_meta.get("workflow", {}).get("id", "")
            result["workflow_name"] = chainloop_meta.get("workflow", {}).get("name", "")
            result["workflow_run_id"] = chainloop_meta.get("workflowRun", {}).get("id", "")

        return result

    @staticmethod
    def _parse_sbom_packages(sbom_data: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], str, str]:
        """Extract packages from an SBOM (CycloneDX or SPDX).

        Returns (packages_list, format_name, version).
        """
        packages: List[Dict[str, Any]] = []

        # CycloneDX
        if "bomFormat" in sbom_data or "components" in sbom_data:
            fmt = "cyclonedx"
            version = sbom_data.get("specVersion", sbom_data.get("version", ""))
            for comp in sbom_data.get("components", []):
                packages.append({
                    "name": comp.get("name", ""),
                    "version": comp.get("version", ""),
                    "purl": comp.get("purl", ""),
                    "type": comp.get("type", ""),
                    "license": _extract_license(comp),
                })
            return packages, fmt, version

        # SPDX
        if "spdxVersion" in sbom_data or "packages" in sbom_data:
            fmt = "spdx"
            version = sbom_data.get("spdxVersion", "")
            for pkg in sbom_data.get("packages", []):
                packages.append({
                    "name": pkg.get("name", ""),
                    "version": pkg.get("versionInfo", ""),
                    "purl": _extract_purl_from_spdx(pkg),
                    "type": "library",
                    "license": pkg.get("licenseDeclared", ""),
                })
            return packages, fmt, version

        return packages, "unknown", ""

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    async def verify_artifact(self, artifact_ref: str) -> Dict[str, Any]:
        """Verify the attestation of a software artifact.

        Retrieves provenance metadata, build information, and signature status
        for the given artifact reference (OCI image digest or file hash).

        Args:
            artifact_ref: OCI image reference (registry/image@sha256:...) or file path.

        Returns:
            Dict with provenance, build metadata, and signature status.
        """
        artifact_ref = _normalize_artifact_ref(artifact_ref)
        provenance = ArtifactProvenance(artifact_ref=artifact_ref)
        start = time.monotonic()

        # Try Chainloop first
        attestation = await self._get_attestation_via_chainloop(artifact_ref)
        if attestation:
            prov_fields = self._parse_intoto_provenance(attestation)
            provenance.attestation_status = AttestationStatus.VERIFIED
            provenance.builder = prov_fields.get("builder", "")
            provenance.build_type = prov_fields.get("build_type", "")
            provenance.source_repo = prov_fields.get("source_repo", "")
            provenance.source_commit = prov_fields.get("source_commit", "")
            provenance.build_timestamp = prov_fields.get("build_timestamp", "")
            provenance.materials = prov_fields.get("materials", [])
            provenance.metadata = attestation
        else:
            # Fallback to cosign for OCI images
            attestation = await self._get_attestation_via_cosign(artifact_ref)
            if attestation:
                prov_fields = self._parse_intoto_provenance(attestation)
                provenance.attestation_status = AttestationStatus.VERIFIED
                provenance.builder = prov_fields.get("builder", "")
                provenance.build_type = prov_fields.get("build_type", "")
                provenance.source_repo = prov_fields.get("source_repo", "")
                provenance.source_commit = prov_fields.get("source_commit", "")
                provenance.build_timestamp = prov_fields.get("build_timestamp", "")
                provenance.materials = prov_fields.get("materials", [])
                provenance.metadata = attestation
            else:
                provenance.attestation_status = AttestationStatus.MISSING

        # Verify signatures if artifact has attestation
        if provenance.attestation_status == AttestationStatus.VERIFIED:
            sig_result = await self._verify_cosign_signature(artifact_ref)
            provenance.signature_status = sig_result.get("status", SignatureStatus.UNKNOWN)
            provenance.signer_identity = sig_result.get("signer", "")
            provenance.transparency_log_entry = sig_result.get("tlog_entry", "")

        elapsed = time.monotonic() - start
        result = provenance.to_dict()
        result["verification_duration_s"] = round(elapsed, 2)
        return result

    async def check_sbom(self, artifact_ref: str) -> Dict[str, Any]:
        """Retrieve and validate the SBOM attached to an artifact.

        Args:
            artifact_ref: OCI image reference or file path.

        Returns:
            Dict with SBOM format, package list, vulnerability counts,
            and completeness score.
        """
        artifact_ref = _normalize_artifact_ref(artifact_ref)
        sbom_result = SBOMResult(artifact_ref=artifact_ref)
        start = time.monotonic()

        # Try Chainloop for SBOM retrieval
        sbom_data = None
        if self._chainloop_available:
            rc, stdout, stderr = await self._chainloop_cmd(
                ["artifact", "download", "--name", artifact_ref, "--type", "sbom"],
            )
            if rc == 0 and stdout.strip():
                sbom_data = _parse_json_output(stdout)
                sbom_result.attached = True

        # Fallback: cosign SBOM attestation on OCI images
        if sbom_data is None and _is_oci_reference(artifact_ref):
            cosign_sbom = await self._get_sbom_via_cosign(artifact_ref)
            if cosign_sbom:
                sbom_data = cosign_sbom.get("data", {})
                sbom_result.attached = True

        if sbom_data is None:
            sbom_result.attached = False
            elapsed = time.monotonic() - start
            result = sbom_result.to_dict()
            result["check_duration_s"] = round(elapsed, 2)
            result["message"] = "No SBOM found attached to artifact"
            return result

        # Parse SBOM
        packages, fmt, version = self._parse_sbom_packages(sbom_data)
        sbom_result.sbom_format = fmt
        sbom_result.sbom_version = version
        sbom_result.total_packages = len(packages)
        sbom_result.packages = packages[:100]  # Cap for context window

        # Estimate completeness: check for name, version, purl presence
        if packages:
            fields_present = sum(
                1 for p in packages
                if p.get("name") and p.get("version")
            )
            sbom_result.completeness_score = round(fields_present / len(packages), 2)

        # Extract vulnerabilities if present in SBOM (CycloneDX vulnerabilities section)
        vulns = sbom_data.get("vulnerabilities", [])
        sbom_result.total_vulnerabilities = len(vulns)
        for v in vulns:
            severity = ""
            for rating in v.get("ratings", []):
                severity = rating.get("severity", "").lower()
                break
            if severity == "critical":
                sbom_result.critical_vulns += 1
            elif severity == "high":
                sbom_result.high_vulns += 1
            elif severity == "medium":
                sbom_result.medium_vulns += 1
            elif severity == "low":
                sbom_result.low_vulns += 1
        sbom_result.vulnerabilities = vulns[:50]  # Cap for context window

        elapsed = time.monotonic() - start
        result = sbom_result.to_dict()
        result["check_duration_s"] = round(elapsed, 2)
        return result

    async def audit_pipeline(self, workflow_id: str) -> Dict[str, Any]:
        """Audit a CI/CD pipeline's attestation chain.

        Checks whether all build steps were signed, identifies gaps in
        provenance, and reports policy violations.

        Args:
            workflow_id: Chainloop workflow ID or CI pipeline identifier.

        Returns:
            Dict with step counts, provenance gaps, policy violations,
            and chain completeness status.
        """
        audit = PipelineAuditResult(workflow_id=workflow_id)
        audit.audit_timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        start = time.monotonic()

        if not self._chainloop_available:
            elapsed = time.monotonic() - start
            result = audit.to_dict()
            result["audit_duration_s"] = round(elapsed, 2)
            result["error"] = (
                "Chainloop CLI not available. Install via: "
                "curl -sfL https://docs.chainloop.dev/install.sh | bash"
            )
            return result

        # List workflow runs for this workflow
        rc, stdout, stderr = await self._chainloop_cmd(
            ["workflow", "run", "list", "--workflow", workflow_id],
        )
        if rc != 0:
            elapsed = time.monotonic() - start
            result = audit.to_dict()
            result["audit_duration_s"] = round(elapsed, 2)
            result["error"] = f"Failed to list workflow runs: {stderr}"
            return result

        runs = _parse_json_output(stdout)
        if isinstance(runs, dict):
            runs = runs.get("result", runs.get("items", [runs]))
        if not isinstance(runs, list):
            runs = [runs]

        # Analyze each run for attestation completeness
        for run_entry in runs:
            run_id = run_entry.get("id", run_entry.get("runId", ""))
            state = run_entry.get("state", "")
            finished_at = run_entry.get("finishedAt", "")

            attestation_entry: Dict[str, Any] = {
                "run_id": run_id,
                "state": state,
                "finished_at": finished_at,
                "signed": False,
                "has_attestation": False,
            }

            # Describe the specific run to get attestation detail
            if run_id:
                desc_rc, desc_out, desc_err = await self._chainloop_cmd(
                    ["workflow", "run", "describe", "--id", str(run_id)],
                )
                if desc_rc == 0:
                    run_detail = _parse_json_output(desc_out)
                    attestation_entry["has_attestation"] = bool(
                        run_detail.get("attestation")
                        or run_detail.get("statement")
                    )
                    attestation_entry["signed"] = bool(
                        run_detail.get("attestation", {}).get("signed", False)
                    )
                    attestation_entry["materials"] = run_detail.get(
                        "attestation", {},
                    ).get("materials", [])

            audit.attestations.append(attestation_entry)
            audit.total_steps += 1

            if attestation_entry["signed"]:
                audit.signed_steps += 1
            else:
                audit.unsigned_steps += 1

            if not attestation_entry["has_attestation"]:
                audit.provenance_gaps.append({
                    "run_id": run_id,
                    "state": state,
                    "issue": "Missing attestation for workflow run",
                })

        # Determine chain completeness
        audit.chain_complete = (
            audit.total_steps > 0
            and audit.unsigned_steps == 0
            and len(audit.provenance_gaps) == 0
        )

        elapsed = time.monotonic() - start
        result = audit.to_dict()
        result["audit_duration_s"] = round(elapsed, 2)
        return result

    async def verify_signatures(self, artifact_ref: str) -> Dict[str, Any]:
        """Verify cryptographic signatures (Sigstore/cosign) on an artifact.

        Args:
            artifact_ref: OCI image reference or file path.

        Returns:
            Dict with signature status, certificate chain, transparency
            log verification, and signer identity.
        """
        artifact_ref = _normalize_artifact_ref(artifact_ref)
        sig_verify = SignatureVerification(artifact_ref=artifact_ref)
        start = time.monotonic()

        if _is_oci_reference(artifact_ref):
            # Use cosign for OCI image signature verification
            cosign_result = await self._verify_cosign_signature(artifact_ref)
            sig_verify.signature_status = cosign_result.get("status", SignatureStatus.UNKNOWN)
            sig_verify.signatures = cosign_result.get("signatures", [])
            sig_verify.certificate_chain = cosign_result.get("certificate_chain", [])
            sig_verify.transparency_log_verified = cosign_result.get("tlog_verified", False)
            sig_verify.signer_identity = cosign_result.get("signer", "")
            sig_verify.issuer = cosign_result.get("issuer", "")
            sig_verify.timestamp = cosign_result.get("timestamp", "")

            # Also check via Chainloop if available
            if self._chainloop_available:
                cl_result = await self._verify_via_chainloop(artifact_ref)
                if cl_result:
                    # Merge Chainloop verification data
                    sig_verify.signatures.extend(cl_result.get("signatures", []))
                    if cl_result.get("status") == SignatureStatus.VALID:
                        sig_verify.signature_status = SignatureStatus.VALID
        else:
            # File-based artifact — check for .sig or .bundle sidecar
            sig_verify = await self._verify_file_signature(artifact_ref, sig_verify)

        elapsed = time.monotonic() - start
        result = sig_verify.to_dict()
        result["verification_duration_s"] = round(elapsed, 2)
        return result

    async def check_policy_compliance(
        self,
        artifact_ref: str,
        policy: str = "default",
    ) -> Dict[str, Any]:
        """Check an artifact against supply-chain security policies.

        Policies enforce: allowed registries, required attestations, minimum
        SBOM completeness, and signing requirements.

        Args:
            artifact_ref: OCI image reference or file path.
            policy: Policy name or identifier. "default" applies standard checks.

        Returns:
            Dict with verdict, individual check results, violations, and warnings.
        """
        artifact_ref = _normalize_artifact_ref(artifact_ref)
        compliance = PolicyComplianceResult(
            artifact_ref=artifact_ref,
            policy=policy,
        )
        start = time.monotonic()

        # Run built-in policy checks
        checks: List[Dict[str, Any]] = []
        violations: List[Dict[str, Any]] = []
        warnings: List[Dict[str, Any]] = []

        # Check 1: Attestation exists
        attestation = await self._get_attestation_via_chainloop(artifact_ref)
        if attestation is None:
            attestation = await self._get_attestation_via_cosign(artifact_ref)
        has_attestation = attestation is not None
        checks.append({
            "name": "attestation_present",
            "passed": has_attestation,
            "detail": "Artifact has supply chain attestation" if has_attestation
                      else "No attestation found for artifact",
        })
        if not has_attestation:
            violations.append({
                "policy": "require_attestation",
                "severity": "high",
                "message": "Artifact lacks supply chain attestation",
            })

        # Check 2: Signature verification
        if _is_oci_reference(artifact_ref):
            sig_result = await self._verify_cosign_signature(artifact_ref)
            sig_valid = sig_result.get("status") == SignatureStatus.VALID
            checks.append({
                "name": "signature_valid",
                "passed": sig_valid,
                "detail": "Signature verified" if sig_valid
                          else f"Signature check: {sig_result.get('status', 'unknown')}",
            })
            if not sig_valid:
                violations.append({
                    "policy": "require_signature",
                    "severity": "high",
                    "message": f"Artifact signature not valid: {sig_result.get('status', 'unknown')}",
                })
        else:
            checks.append({
                "name": "signature_valid",
                "passed": False,
                "detail": "Signature verification skipped for non-OCI artifact",
            })
            warnings.append({
                "policy": "require_signature",
                "severity": "medium",
                "message": "Cannot verify signature on non-OCI artifact",
            })

        # Check 3: SBOM attached
        sbom = await self.check_sbom(artifact_ref)
        has_sbom = sbom.get("attached", False)
        checks.append({
            "name": "sbom_attached",
            "passed": has_sbom,
            "detail": f"SBOM attached ({sbom.get('sbom_format', 'unknown')} format, "
                      f"{sbom.get('total_packages', 0)} packages)"
                      if has_sbom else "No SBOM attached to artifact",
        })
        if not has_sbom:
            warnings.append({
                "policy": "require_sbom",
                "severity": "medium",
                "message": "No SBOM found attached to artifact",
            })

        # Check 4: SBOM completeness (if present)
        if has_sbom:
            completeness = sbom.get("completeness_score", 0.0)
            min_completeness = 0.8  # Default policy: 80% completeness
            complete_enough = completeness >= min_completeness
            checks.append({
                "name": "sbom_completeness",
                "passed": complete_enough,
                "detail": f"SBOM completeness: {completeness:.0%} "
                          f"(minimum: {min_completeness:.0%})",
            })
            if not complete_enough:
                warnings.append({
                    "policy": "sbom_completeness",
                    "severity": "low",
                    "message": f"SBOM completeness {completeness:.0%} below "
                               f"threshold {min_completeness:.0%}",
                })

        # Check 5: Allowed registries (for OCI images)
        if _is_oci_reference(artifact_ref):
            # Default policy: only specific trusted registries
            allowed_registries = _get_allowed_registries(policy)
            registry = artifact_ref.split("/")[0] if "/" in artifact_ref else ""
            registry_allowed = (
                not allowed_registries  # No restriction if empty
                or any(registry.endswith(r) for r in allowed_registries)
            )
            checks.append({
                "name": "allowed_registry",
                "passed": registry_allowed,
                "detail": f"Registry '{registry}' is allowed"
                          if registry_allowed
                          else f"Registry '{registry}' not in allowed list",
            })
            if not registry_allowed:
                violations.append({
                    "policy": "allowed_registries",
                    "severity": "high",
                    "message": f"Image from disallowed registry: {registry}",
                })

        # Check 6: No critical vulnerabilities (if SBOM has vuln data)
        if has_sbom and sbom.get("critical_vulns", 0) > 0:
            checks.append({
                "name": "no_critical_vulns",
                "passed": False,
                "detail": f"{sbom['critical_vulns']} critical vulnerabilities found",
            })
            violations.append({
                "policy": "no_critical_vulns",
                "severity": "critical",
                "message": f"Artifact has {sbom['critical_vulns']} critical vulnerabilities",
            })
        elif has_sbom:
            checks.append({
                "name": "no_critical_vulns",
                "passed": True,
                "detail": "No critical vulnerabilities found in SBOM",
            })

        # Also run Chainloop policy check if available
        if self._chainloop_available and policy != "default":
            cl_rc, cl_out, cl_err = await self._chainloop_cmd(
                ["attestation", "verify", "--policy", policy, "--name", artifact_ref],
            )
            if cl_rc == 0:
                cl_result = _parse_json_output(cl_out)
                cl_violations = cl_result.get("violations", [])
                for v in cl_violations:
                    violations.append({
                        "policy": v.get("rule", policy),
                        "severity": v.get("severity", "medium"),
                        "message": v.get("message", "Policy violation"),
                    })

        # Determine overall verdict
        compliance.checks = checks
        compliance.violations = violations
        compliance.warnings = warnings

        if violations:
            has_critical = any(v.get("severity") == "critical" for v in violations)
            has_high = any(v.get("severity") == "high" for v in violations)
            if has_critical or has_high:
                compliance.verdict = PolicyVerdict.FAIL
            else:
                compliance.verdict = PolicyVerdict.WARN
        elif warnings:
            compliance.verdict = PolicyVerdict.WARN
        else:
            compliance.verdict = PolicyVerdict.PASS

        elapsed = time.monotonic() - start
        result = compliance.to_dict()
        result["check_duration_s"] = round(elapsed, 2)
        return result

    async def generate_supply_chain_report(
        self,
        artifacts: List[str],
    ) -> Dict[str, Any]:
        """Generate a full supply chain security report for multiple artifacts.

        Args:
            artifacts: List of OCI image references or file paths.

        Returns:
            Dict with per-artifact analysis, aggregate statistics, SBOM
            coverage, vulnerability summary, and overall compliance status.
        """
        report = SupplyChainReport()
        report.total_artifacts = len(artifacts)
        report.report_timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        start = time.monotonic()

        total_with_sbom = 0
        all_compliant = True

        for ref in artifacts:
            ref = _normalize_artifact_ref(ref)
            artifact_report: Dict[str, Any] = {"artifact_ref": ref}

            # Verify provenance
            provenance = await self.verify_artifact(ref)
            artifact_report["provenance"] = provenance
            status = provenance.get("attestation_status", AttestationStatus.UNKNOWN)

            if status == AttestationStatus.VERIFIED:
                report.verified_count += 1
            elif status == AttestationStatus.FAILED:
                report.failed_count += 1
            else:
                report.missing_attestation_count += 1

            # Check SBOM
            sbom = await self.check_sbom(ref)
            artifact_report["sbom"] = sbom
            if sbom.get("attached", False):
                total_with_sbom += 1
            report.total_vulnerabilities += sbom.get("total_vulnerabilities", 0)

            # Verify signatures
            sigs = await self.verify_signatures(ref)
            artifact_report["signatures"] = sigs

            # Policy compliance
            compliance = await self.check_policy_compliance(ref)
            artifact_report["compliance"] = compliance
            if compliance.get("verdict") == PolicyVerdict.FAIL:
                all_compliant = False

            report.artifacts.append(artifact_report)

        # Aggregate stats
        if report.total_artifacts > 0:
            report.sbom_coverage = round(total_with_sbom / report.total_artifacts, 2)
        report.policy_compliant = all_compliant

        elapsed = time.monotonic() - start
        result = report.to_dict()
        result["report_duration_s"] = round(elapsed, 2)
        return result

    # ------------------------------------------------------------------
    # Internal: signature verification helpers
    # ------------------------------------------------------------------

    async def _verify_cosign_signature(
        self, artifact_ref: str,
    ) -> Dict[str, Any]:
        """Verify cosign signatures on an OCI image.

        Returns dict with status, signatures, certificate_chain, signer, etc.
        """
        result: Dict[str, Any] = {
            "status": SignatureStatus.UNKNOWN,
            "signatures": [],
            "certificate_chain": [],
            "tlog_verified": False,
            "signer": "",
            "issuer": "",
            "timestamp": "",
        }

        if not self._cosign_available or not _is_oci_reference(artifact_ref):
            result["status"] = SignatureStatus.MISSING
            return result

        # cosign verify with keyless (Sigstore)
        rc, stdout, stderr = await self._cosign_cmd([
            "verify",
            "--certificate-identity-regexp", ".*",
            "--certificate-oidc-issuer-regexp", ".*",
            artifact_ref,
        ])

        if rc == 0:
            result["status"] = SignatureStatus.VALID
            parsed = _parse_json_output(stdout)
            if isinstance(parsed, list):
                for entry in parsed:
                    sig_info: Dict[str, Any] = {}
                    optional = entry.get("optional", {})
                    sig_info["signer"] = optional.get(
                        "Subject", optional.get("subject", ""),
                    )
                    sig_info["issuer"] = optional.get(
                        "Issuer", optional.get("issuer", ""),
                    )
                    sig_info["timestamp"] = optional.get(
                        "Bundle", {},
                    ).get("Payload", {}).get("integratedTime", "")
                    result["signatures"].append(sig_info)

                    # Extract signer / issuer from first signature
                    if not result["signer"] and sig_info.get("signer"):
                        result["signer"] = sig_info["signer"]
                    if not result["issuer"] and sig_info.get("issuer"):
                        result["issuer"] = sig_info["issuer"]

            # Check transparency log
            result["tlog_verified"] = "tlog entry verified" in stderr.lower() or rc == 0
        elif "no matching signatures" in stderr.lower() or "no signatures found" in stderr.lower():
            result["status"] = SignatureStatus.MISSING
        elif "expired" in stderr.lower():
            result["status"] = SignatureStatus.EXPIRED
        else:
            result["status"] = SignatureStatus.INVALID
            result["error"] = stderr[:500]

        return result

    async def _verify_via_chainloop(
        self, artifact_ref: str,
    ) -> Optional[Dict[str, Any]]:
        """Verify artifact signatures via Chainloop CLI."""
        if not self._chainloop_available:
            return None

        rc, stdout, stderr = await self._chainloop_cmd(
            ["artifact", "verify", "--name", artifact_ref],
        )
        if rc != 0:
            return None

        parsed = _parse_json_output(stdout)
        result: Dict[str, Any] = {
            "status": SignatureStatus.VALID if rc == 0 else SignatureStatus.INVALID,
            "signatures": [],
        }

        if isinstance(parsed, dict):
            result["signatures"] = parsed.get("signatures", [])

        return result

    async def _verify_file_signature(
        self,
        file_path: str,
        sig_verify: SignatureVerification,
    ) -> SignatureVerification:
        """Verify signatures for file-based artifacts (not OCI images)."""
        path = Path(file_path)

        # Look for cosign signature sidecars
        sig_file = path.with_suffix(path.suffix + ".sig")
        bundle_file = path.with_suffix(path.suffix + ".bundle")

        if self._cosign_available and bundle_file.exists():
            rc, stdout, stderr = await self._cosign_cmd([
                "verify-blob",
                "--bundle", str(bundle_file),
                "--certificate-identity-regexp", ".*",
                "--certificate-oidc-issuer-regexp", ".*",
                str(path),
            ])
            if rc == 0:
                sig_verify.signature_status = SignatureStatus.VALID
                sig_verify.transparency_log_verified = True
            else:
                sig_verify.signature_status = SignatureStatus.INVALID
        elif self._cosign_available and sig_file.exists():
            rc, stdout, stderr = await self._cosign_cmd([
                "verify-blob",
                "--signature", str(sig_file),
                "--certificate-identity-regexp", ".*",
                "--certificate-oidc-issuer-regexp", ".*",
                str(path),
            ])
            if rc == 0:
                sig_verify.signature_status = SignatureStatus.VALID
            else:
                sig_verify.signature_status = SignatureStatus.INVALID
        else:
            sig_verify.signature_status = SignatureStatus.MISSING

        return sig_verify


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _extract_license(component: Dict[str, Any]) -> str:
    """Extract license string from a CycloneDX component."""
    licenses = component.get("licenses", [])
    if not licenses:
        return ""
    first = licenses[0]
    if isinstance(first, dict):
        lic = first.get("license", first)
        if isinstance(lic, dict):
            return lic.get("id", lic.get("name", ""))
        return str(lic)
    return str(first)


def _extract_purl_from_spdx(package: Dict[str, Any]) -> str:
    """Extract PURL from an SPDX package's external references."""
    for ref in package.get("externalRefs", []):
        if ref.get("referenceType") == "purl":
            return ref.get("referenceLocator", "")
    return ""


def _get_allowed_registries(policy: str) -> List[str]:
    """Return allowed registry suffixes for a given policy.

    The default policy allows common trusted registries. Custom policies
    can be loaded from Chainloop or environment variables.
    """
    env_registries = os.getenv("VEXT_CHAINLOOP_ALLOWED_REGISTRIES", "")
    if env_registries:
        return [r.strip() for r in env_registries.split(",") if r.strip()]

    if policy == "default":
        # Default: no restriction (return empty list)
        return []

    return []


# ---------------------------------------------------------------------------
# OpenAI function-calling compatible tool definitions
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "chainloop_verify_artifact",
            "description": (
                "Verify the supply-chain attestation of a software artifact "
                "(container image digest or binary hash). Returns provenance, "
                "build metadata, source commit, and signature status. Use this "
                "to check whether a build artifact has a verifiable origin."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "artifact_ref": {
                        "type": "string",
                        "description": (
                            "Artifact reference: OCI image "
                            "(e.g. 'registry.io/app@sha256:abc123...') "
                            "or file path."
                        ),
                    },
                },
                "required": ["artifact_ref"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "chainloop_check_sbom",
            "description": (
                "Retrieve and validate the SBOM (Software Bill of Materials) "
                "attached to an artifact. Returns package list, vulnerability "
                "counts by severity, format (CycloneDX/SPDX), and a "
                "completeness score. Use this to assess dependency risk."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "artifact_ref": {
                        "type": "string",
                        "description": (
                            "Artifact reference: OCI image "
                            "(e.g. 'registry.io/app@sha256:abc123...') "
                            "or file path."
                        ),
                    },
                },
                "required": ["artifact_ref"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "chainloop_audit_pipeline",
            "description": (
                "Audit a CI/CD pipeline's attestation chain via Chainloop. "
                "Checks whether all build steps were cryptographically signed, "
                "identifies provenance gaps, and reports policy violations. "
                "Requires Chainloop CLI and a valid workflow ID."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "workflow_id": {
                        "type": "string",
                        "description": "Chainloop workflow ID or CI pipeline identifier.",
                    },
                },
                "required": ["workflow_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "chainloop_verify_signatures",
            "description": (
                "Verify cryptographic signatures (Sigstore/cosign) on a "
                "container image or file artifact. Returns signature status, "
                "certificate chain, transparency log verification, and signer "
                "identity. Use this to validate artifact integrity."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "artifact_ref": {
                        "type": "string",
                        "description": (
                            "Artifact reference: OCI image "
                            "(e.g. 'registry.io/app@sha256:abc123...') "
                            "or file path."
                        ),
                    },
                },
                "required": ["artifact_ref"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "chainloop_check_policy_compliance",
            "description": (
                "Check an artifact against supply-chain security policies. "
                "Evaluates: allowed registries, required attestations, minimum "
                "SBOM completeness, signing requirements, and absence of "
                "critical vulnerabilities. Returns pass/fail/warn verdict."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "artifact_ref": {
                        "type": "string",
                        "description": (
                            "Artifact reference: OCI image "
                            "(e.g. 'registry.io/app@sha256:abc123...') "
                            "or file path."
                        ),
                    },
                    "policy": {
                        "type": "string",
                        "description": (
                            "Policy name or identifier. Use 'default' for "
                            "standard supply-chain checks."
                        ),
                        "default": "default",
                    },
                },
                "required": ["artifact_ref"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "chainloop_generate_supply_chain_report",
            "description": (
                "Generate a comprehensive supply-chain security report for "
                "one or more artifacts. Covers: provenance verification, "
                "signature validation, SBOM coverage, vulnerability summary, "
                "and policy compliance for each artifact. Use this for a "
                "complete supply-chain audit."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "artifacts": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "List of artifact references: OCI images "
                            "(e.g. 'registry.io/app@sha256:abc123...') "
                            "and/or file paths."
                        ),
                    },
                },
                "required": ["artifacts"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Convenience: dispatch tool call by name
# ---------------------------------------------------------------------------


async def dispatch_tool_call(
    attestor: ChainloopAttestor,
    tool_name: str,
    arguments: Dict[str, Any],
) -> Any:
    """Dispatch an OpenAI function-calling tool invocation to the attestor.

    This bridges the gap between LLM tool-call JSON and the attestor methods,
    so the agent runtime can call::

        result = await dispatch_tool_call(attestor, "chainloop_verify_artifact", {"artifact_ref": "..."})

    Returns the method's result (dict).
    """
    dispatch_map = {
        "chainloop_verify_artifact": lambda a: attestor.verify_artifact(
            a["artifact_ref"],
        ),
        "chainloop_check_sbom": lambda a: attestor.check_sbom(
            a["artifact_ref"],
        ),
        "chainloop_audit_pipeline": lambda a: attestor.audit_pipeline(
            a["workflow_id"],
        ),
        "chainloop_verify_signatures": lambda a: attestor.verify_signatures(
            a["artifact_ref"],
        ),
        "chainloop_check_policy_compliance": lambda a: attestor.check_policy_compliance(
            artifact_ref=a["artifact_ref"],
            policy=a.get("policy", "default"),
        ),
        "chainloop_generate_supply_chain_report": lambda a: attestor.generate_supply_chain_report(
            artifacts=a["artifacts"],
        ),
    }

    handler = dispatch_map.get(tool_name)
    if handler is None:
        return {"error": f"Unknown tool: {tool_name}. Available: {list(dispatch_map.keys())}"}

    try:
        return await handler(arguments)
    except Exception as exc:
        logger.exception("Chainloop tool %s failed", tool_name)
        return {"error": f"{tool_name} failed: {exc}"}
