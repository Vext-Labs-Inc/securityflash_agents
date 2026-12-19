"""
AutoSubmit — Automated bug bounty submission pipeline.

Submits VALIDATED findings (severity >= MEDIUM) to HackerOne, Bugcrowd,
and Immunefi via their respective APIs.

Uses AutoReportGenerator for report content, then formats and submits
to the target platform. Tracks submission status, deduplicates against
prior submissions, and records bounty outcomes.

Integration:
    submitter = BountySubmitter(db_url=os.getenv("DATABASE_URL"))
    result = await submitter.submit(finding_id, platform="hackerone")

Environment variables:
    HACKERONE_API_USERNAME  — HackerOne API identifier
    HACKERONE_API_TOKEN     — HackerOne API token
    BUGCROWD_API_TOKEN      — Bugcrowd Bearer token
    IMMUNEFI_API_TOKEN      — Immunefi API key
    VEXT_API_URL            — Internal API base (default: http://vext-api.vext.svc.cluster.local:8000)
    INTERNAL_SERVICE_TOKEN  — X-Internal-Token for API calls
"""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field

import httpx

logger = logging.getLogger(__name__)

# Minimum severity for auto-submission (ordinal: CRITICAL=4, HIGH=3, MEDIUM=2, LOW=1, INFO=0)
_SEVERITY_ORDINAL = {
    "CRITICAL": 4,
    "HIGH": 3,
    "MEDIUM": 2,
    "LOW": 1,
    "INFO": 0,
}
_MIN_SUBMIT_SEVERITY = 2  # MEDIUM

# Platform API bases
_HACKERONE_API = "https://api.hackerone.com/v1"
_BUGCROWD_API = "https://api.bugcrowd.com"
_IMMUNEFI_API = "https://api.immunefi.com/v1"

# Bugcrowd severity mapping (their P1-P5 scale, inverted)
_SEVERITY_TO_BUGCROWD = {
    "CRITICAL": 5,  # P1
    "HIGH": 4,      # P2
    "MEDIUM": 3,    # P3
    "LOW": 2,       # P4
    "INFO": 1,      # P5
}

# HackerOne severity rating values
_SEVERITY_TO_HACKERONE = {
    "CRITICAL": "critical",
    "HIGH": "high",
    "MEDIUM": "medium",
    "LOW": "low",
    "INFO": "none",
}


@dataclass
class SubmissionResult:
    """Result of a platform submission attempt."""
    success: bool
    platform: str
    finding_id: str
    submission_id: Optional[str] = None
    submission_url: Optional[str] = None
    error: Optional[str] = None
    submitted_at: Optional[datetime] = None


class BountySubmitter:
    """
    Automated bounty submission engine.

    Generates reports via AutoReportGenerator, checks deduplication,
    submits to the target platform, and records the result via the
    internal API.
    """

    def __init__(
        self,
        api_url: Optional[str] = None,
        internal_token: Optional[str] = None,
    ):
        self._api_url = (
            api_url
            or os.getenv("VEXT_API_URL", "http://vext-api.vext.svc.cluster.local:8000")
        ).rstrip("/")
        self._internal_token = internal_token or os.getenv("INTERNAL_SERVICE_TOKEN", "")
        self._http = httpx.AsyncClient(timeout=30)

    # ── Public API ──────────────────────────────────────────────────────

    async def submit(
        self,
        finding_id: str,
        platform: str,
        program_handle: Optional[str] = None,
        dry_run: bool = False,
    ) -> SubmissionResult:
        """Submit a validated finding to a bug bounty platform.

        Parameters
        ----------
        finding_id : str
            UUID of the finding to submit.
        platform : str
            One of "hackerone", "bugcrowd", "immunefi".
        program_handle : str, optional
            Platform-specific program identifier. If None, resolved from
            the finding's associated bug_bounty_program.
        dry_run : bool
            If True, generate the report but do not actually submit.

        Returns
        -------
        SubmissionResult with submission details or error.
        """
        platform = platform.lower().strip()
        if platform not in ("hackerone", "bugcrowd", "immunefi"):
            return SubmissionResult(
                success=False,
                platform=platform,
                finding_id=finding_id,
                error=f"Unsupported platform: {platform}",
            )

        # 1. Fetch finding from API
        finding = await self._fetch_finding(finding_id)
        if finding is None:
            return SubmissionResult(
                success=False, platform=platform, finding_id=finding_id,
                error="Finding not found",
            )

        # 2. Validate eligibility
        error = self._check_eligibility(finding)
        if error:
            return SubmissionResult(
                success=False, platform=platform, finding_id=finding_id,
                error=error,
            )

        # 3. Check deduplication
        if await self._already_submitted(finding_id, platform):
            return SubmissionResult(
                success=False, platform=platform, finding_id=finding_id,
                error=f"Finding already submitted to {platform}",
            )

        # 4. Generate report content
        report = await self._generate_report(finding, platform)
        if report is None:
            return SubmissionResult(
                success=False, platform=platform, finding_id=finding_id,
                error="Report generation failed",
            )

        if dry_run:
            logger.info("DRY RUN: would submit finding %s to %s", finding_id, platform)
            return SubmissionResult(
                success=True, platform=platform, finding_id=finding_id,
                submission_id="dry-run",
                submitted_at=datetime.now(timezone.utc),
            )

        # 5. Submit to platform
        if platform == "hackerone":
            result = await self.submit_to_hackerone(finding, report, program_handle)
        elif platform == "bugcrowd":
            result = await self.submit_to_bugcrowd(finding, report, program_handle)
        elif platform == "immunefi":
            result = await self.submit_to_immunefi(finding, report, program_handle)
        else:
            result = SubmissionResult(
                success=False, platform=platform, finding_id=finding_id,
                error=f"Unsupported platform: {platform}",
            )

        # 6. Record submission in API
        if result.success:
            await self._record_submission(finding_id, result)

        return result

    async def submit_batch(
        self,
        finding_ids: List[str],
        platform: str,
        program_handle: Optional[str] = None,
    ) -> List[SubmissionResult]:
        """Submit multiple findings. Stops on first permanent error."""
        results = []
        for fid in finding_ids:
            result = await self.submit(fid, platform, program_handle)
            results.append(result)
            if not result.success and "already submitted" not in (result.error or ""):
                logger.warning("Batch submit halted at finding %s: %s", fid, result.error)
                break
        return results

    # ── Platform Submitters ─────────────────────────────────────────────

    async def submit_to_hackerone(
        self,
        finding: Dict[str, Any],
        report: Dict[str, Any],
        program_handle: Optional[str] = None,
    ) -> SubmissionResult:
        """Submit to HackerOne via REST API (POST /v1/reporters/reports).

        Authentication: HTTP Basic with HACKERONE_API_USERNAME / HACKERONE_API_TOKEN.
        """
        finding_id = str(finding.get("id", ""))
        username = os.getenv("HACKERONE_API_USERNAME", "")
        token = os.getenv("HACKERONE_API_TOKEN", "")
        if not username or not token:
            return SubmissionResult(
                success=False, platform="hackerone", finding_id=finding_id,
                error="HACKERONE_API_USERNAME and HACKERONE_API_TOKEN env vars required",
            )

        handle = program_handle or finding.get("program_handle", "")
        if not handle:
            return SubmissionResult(
                success=False, platform="hackerone", finding_id=finding_id,
                error="No HackerOne program handle provided",
            )

        severity = (finding.get("severity") or "MEDIUM").upper()
        payload = {
            "data": {
                "type": "report",
                "attributes": {
                    "team_handle": handle,
                    "title": report.get("title", finding.get("title", "")),
                    "vulnerability_information": report.get("description", ""),
                    "impact": report.get("impact", ""),
                    "severity_rating": _SEVERITY_TO_HACKERONE.get(severity, "medium"),
                },
            }
        }

        # Add weakness (CWE) if available
        cwe_ids = report.get("cwe_ids") or finding.get("cwe_ids") or []
        if cwe_ids:
            cwe_num = cwe_ids[0].replace("CWE-", "") if isinstance(cwe_ids[0], str) else str(cwe_ids[0])
            payload["data"]["relationships"] = {
                "weakness": {
                    "data": {"type": "weakness", "id": cwe_num}
                }
            }

        try:
            resp = await self._http.post(
                f"{_HACKERONE_API}/reporters/reports",
                json=payload,
                auth=(username, token),
                headers={"Accept": "application/json"},
            )
            resp.raise_for_status()
            data = resp.json()
            report_id = data.get("data", {}).get("id", "")
            return SubmissionResult(
                success=True,
                platform="hackerone",
                finding_id=finding_id,
                submission_id=report_id,
                submission_url=f"https://hackerone.com/reports/{report_id}",
                submitted_at=datetime.now(timezone.utc),
            )
        except httpx.HTTPStatusError as exc:
            body = exc.response.text[:500]
            logger.error("HackerOne submission failed (%d): %s", exc.response.status_code, body)
            return SubmissionResult(
                success=False, platform="hackerone", finding_id=finding_id,
                error=f"HackerOne API error {exc.response.status_code}: {body}",
            )
        except Exception as exc:
            logger.error("HackerOne submission error: %s", exc)
            return SubmissionResult(
                success=False, platform="hackerone", finding_id=finding_id,
                error=str(exc),
            )

    async def submit_to_bugcrowd(
        self,
        finding: Dict[str, Any],
        report: Dict[str, Any],
        program_handle: Optional[str] = None,
    ) -> SubmissionResult:
        """Submit to Bugcrowd via REST API (POST /submissions).

        Authentication: Bearer token via BUGCROWD_API_TOKEN.
        """
        finding_id = str(finding.get("id", ""))
        token = os.getenv("BUGCROWD_API_TOKEN", "")
        if not token:
            return SubmissionResult(
                success=False, platform="bugcrowd", finding_id=finding_id,
                error="BUGCROWD_API_TOKEN env var required",
            )

        program_code = program_handle or finding.get("program_handle", "")
        if not program_code:
            return SubmissionResult(
                success=False, platform="bugcrowd", finding_id=finding_id,
                error="No Bugcrowd program code provided",
            )

        severity = (finding.get("severity") or "MEDIUM").upper()
        payload = {
            "data": {
                "type": "submission",
                "attributes": {
                    "title": report.get("title", finding.get("title", "")),
                    "description": report.get("description", ""),
                    "severity": _SEVERITY_TO_BUGCROWD.get(severity, 3),
                    "vrt_id": report.get("vrt_id", ""),
                },
                "relationships": {
                    "program": {
                        "data": {"type": "program", "id": program_code}
                    }
                },
            }
        }

        try:
            resp = await self._http.post(
                f"{_BUGCROWD_API}/submissions",
                json=payload,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/vnd.bugcrowd+json",
                    "Bugcrowd-Version": "2024-01-01",
                },
            )
            resp.raise_for_status()
            data = resp.json()
            sub_id = data.get("data", {}).get("id", "")
            return SubmissionResult(
                success=True,
                platform="bugcrowd",
                finding_id=finding_id,
                submission_id=sub_id,
                submission_url=f"https://bugcrowd.com/submissions/{sub_id}",
                submitted_at=datetime.now(timezone.utc),
            )
        except httpx.HTTPStatusError as exc:
            body = exc.response.text[:500]
            logger.error("Bugcrowd submission failed (%d): %s", exc.response.status_code, body)
            return SubmissionResult(
                success=False, platform="bugcrowd", finding_id=finding_id,
                error=f"Bugcrowd API error {exc.response.status_code}: {body}",
            )
        except Exception as exc:
            logger.error("Bugcrowd submission error: %s", exc)
            return SubmissionResult(
                success=False, platform="bugcrowd", finding_id=finding_id,
                error=str(exc),
            )

    async def submit_to_immunefi(
        self,
        finding: Dict[str, Any],
        report: Dict[str, Any],
        program_handle: Optional[str] = None,
    ) -> SubmissionResult:
        """Submit to Immunefi via REST API.

        Authentication: Bearer token via IMMUNEFI_API_TOKEN.
        Immunefi focuses on web3/blockchain bounties — maps severity to
        their impact classification (Critical/High/Medium/Low).
        """
        finding_id = str(finding.get("id", ""))
        token = os.getenv("IMMUNEFI_API_TOKEN", "")
        if not token:
            return SubmissionResult(
                success=False, platform="immunefi", finding_id=finding_id,
                error="IMMUNEFI_API_TOKEN env var required",
            )

        project_id = program_handle or finding.get("program_handle", "")
        if not project_id:
            return SubmissionResult(
                success=False, platform="immunefi", finding_id=finding_id,
                error="No Immunefi project ID provided",
            )

        severity = (finding.get("severity") or "MEDIUM").upper()
        payload = {
            "projectId": project_id,
            "title": report.get("title", finding.get("title", "")),
            "description": report.get("description", ""),
            "impact": report.get("impact", ""),
            "severity": severity.lower(),
            "proofOfConcept": report.get("proof_of_concept", ""),
            "references": report.get("references", []),
        }

        # Add CVSS if available
        cvss_vector = report.get("cvss_vector") or finding.get("cvss_v3_1_vector")
        if cvss_vector:
            payload["cvssVector"] = cvss_vector

        try:
            resp = await self._http.post(
                f"{_IMMUNEFI_API}/bugs",
                json=payload,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                },
            )
            resp.raise_for_status()
            data = resp.json()
            bug_id = data.get("id", data.get("bugId", ""))
            return SubmissionResult(
                success=True,
                platform="immunefi",
                finding_id=finding_id,
                submission_id=str(bug_id),
                submission_url=f"https://immunefi.com/bounty/{project_id}/report/{bug_id}",
                submitted_at=datetime.now(timezone.utc),
            )
        except httpx.HTTPStatusError as exc:
            body = exc.response.text[:500]
            logger.error("Immunefi submission failed (%d): %s", exc.response.status_code, body)
            return SubmissionResult(
                success=False, platform="immunefi", finding_id=finding_id,
                error=f"Immunefi API error {exc.response.status_code}: {body}",
            )
        except Exception as exc:
            logger.error("Immunefi submission error: %s", exc)
            return SubmissionResult(
                success=False, platform="immunefi", finding_id=finding_id,
                error=str(exc),
            )

    # ── Internal Helpers ────────────────────────────────────────────────

    def _check_eligibility(self, finding: Dict[str, Any]) -> Optional[str]:
        """Return error string if finding is not eligible for submission, else None."""
        validation_status = (finding.get("validation_status") or "").upper()
        if validation_status != "VALIDATED":
            return f"Finding validation_status is '{validation_status}', must be VALIDATED"

        severity = (finding.get("severity") or "INFO").upper()
        if _SEVERITY_ORDINAL.get(severity, 0) < _MIN_SUBMIT_SEVERITY:
            return f"Severity '{severity}' is below minimum (MEDIUM)"

        submission_state = (finding.get("submission_state") or "").upper()
        if submission_state == "SUBMITTED":
            return "Finding already in SUBMITTED state"

        return None

    async def _fetch_finding(self, finding_id: str) -> Optional[Dict[str, Any]]:
        """Fetch finding details from internal API."""
        try:
            resp = await self._http.get(
                f"{self._api_url}/api/v1/internal/findings/{finding_id}",
                headers={"X-Internal-Token": self._internal_token},
            )
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            logger.error("Failed to fetch finding %s: %s", finding_id, exc)
            return None

    async def _already_submitted(self, finding_id: str, platform: str) -> bool:
        """Check if this finding was already submitted to the platform."""
        try:
            resp = await self._http.get(
                f"{self._api_url}/api/v1/findings/{finding_id}/submissions",
                headers={"X-Internal-Token": self._internal_token},
                params={"platform": platform},
            )
            if resp.status_code == 200:
                data = resp.json()
                submissions = data if isinstance(data, list) else data.get("submissions", [])
                return len(submissions) > 0
        except Exception as exc:
            logger.warning("Dedup check failed for %s/%s: %s", finding_id, platform, exc)
        return False

    async def _generate_report(
        self,
        finding: Dict[str, Any],
        platform: str,
    ) -> Optional[Dict[str, Any]]:
        """Generate submission-quality report using AutoReportGenerator."""
        try:
            from apps.unified_agent.auto_report import AutoReportGenerator

            generator = AutoReportGenerator(llm_provider=None, run_id=finding.get("run_id"))
            report = await generator.generate_report(
                finding=finding,
                evidence=finding.get("evidence", []),
                platform=platform,
            )
            formatted = generator.format_for_platform(report, platform)
            return formatted
        except ImportError:
            logger.warning("AutoReportGenerator not available, using raw finding data")
            return {
                "title": finding.get("title", "Security Finding"),
                "description": finding.get("description_md") or finding.get("description", ""),
                "impact": finding.get("impact", ""),
                "proof_of_concept": finding.get("reproduction_steps", ""),
                "cwe_ids": finding.get("cwe_ids", []),
                "cvss_vector": finding.get("cvss_v3_1_vector", ""),
                "references": [],
            }
        except Exception as exc:
            logger.error("Report generation failed: %s", exc)
            return None

    async def _record_submission(self, finding_id: str, result: SubmissionResult) -> None:
        """Record successful submission via internal API."""
        try:
            await self._http.post(
                f"{self._api_url}/api/v1/internal/findings/{finding_id}/record-submission",
                headers={"X-Internal-Token": self._internal_token},
                json={
                    "platform": result.platform,
                    "submission_id": result.submission_id,
                    "submission_url": result.submission_url,
                    "submitted_at": result.submitted_at.isoformat() if result.submitted_at else None,
                },
            )
        except Exception as exc:
            logger.error("Failed to record submission for finding %s: %s", finding_id, exc)

    async def close(self) -> None:
        """Close HTTP client."""
        await self._http.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.close()
