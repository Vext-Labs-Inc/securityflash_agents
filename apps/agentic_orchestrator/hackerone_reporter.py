"""
HackerOne Auto-Reporter — Submit validated findings to HackerOne bug bounty programs.

Triggered during the REPORTING pipeline stage for validated findings above a severity threshold.
Uses the HackerOne API v1 to create report drafts.

Env vars:
  HACKERONE_API_TOKEN — API token (from Secrets Manager)
  HACKERONE_AUTO_REPORT — "true" to enable (default "false")
  HACKERONE_AUTO_REPORT_MIN_SEVERITY — minimum severity to auto-report (default "medium")
"""
import json
import logging
import os
from typing import Any, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)

# HackerOne API base URL
H1_API_BASE = "https://api.hackerone.com/v1"

# Severity ordering for filtering
SEVERITY_ORDER = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}

# Map project names to HackerOne program handles.
# Supply your own mapping as JSON in H1_PROGRAM_MAP (e.g. {"my program": "my_handle"}); there is no built-in list.
try:
    PROJECT_TO_H1_HANDLE = {str(k).lower(): str(v) for k, v in json.loads(os.getenv("H1_PROGRAM_MAP", "{}")).items()}
except (ValueError, AttributeError):
    PROJECT_TO_H1_HANDLE = {}


class HackerOneReporter:
    """Submits validated findings to HackerOne as bug bounty reports."""

    def __init__(self):
        self.api_token = os.getenv("HACKERONE_API_TOKEN", "")
        self.api_identifier = os.getenv("HACKERONE_API_IDENTIFIER", "")
        self.enabled = os.getenv("HACKERONE_AUTO_REPORT", "false").lower() == "true"
        self.min_severity = os.getenv("HACKERONE_AUTO_REPORT_MIN_SEVERITY", "medium").lower()
        self._min_severity_idx = SEVERITY_ORDER.get(self.min_severity, 2)

    def should_report(self, finding: Dict[str, Any]) -> bool:
        """Check if a finding meets the auto-report criteria."""
        if not self.enabled or not self.api_token:
            return False

        # Must be VALIDATED
        validation = (finding.get("validation_status") or "").upper()
        if validation != "VALIDATED":
            return False

        # Must meet minimum severity
        severity = (finding.get("severity") or "medium").lower()
        severity_idx = SEVERITY_ORDER.get(severity, 0)
        if severity_idx < self._min_severity_idx:
            return False

        # Must not already be reported
        if finding.get("h1_report_id"):
            return False

        return True

    def format_report(self, finding: Dict[str, Any], h1_handle: str, project_name: str = "") -> Dict[str, Any]:
        """Format a finding into a HackerOne report payload.

        H1 API v1 expects POST /v1/hackers/reports with team_handle in the body.
        """
        title = finding.get("title", "Untitled Finding")
        severity = (finding.get("severity") or "medium").lower()
        description = finding.get("description") or ""
        evidence = finding.get("evidence") or ""
        url = finding.get("url") or finding.get("affected_url") or ""
        category = finding.get("category") or ""

        # Build structured report body (vulnerability_information)
        body_parts = []

        # Summary
        body_parts.append(f"## Summary\n\n{description}")

        # Affected URL
        if url:
            body_parts.append(f"## Affected URL\n\n`{url}`")

        # Steps to reproduce
        steps = finding.get("steps_to_reproduce") or finding.get("reproduction_steps") or ""
        if steps:
            body_parts.append(f"## Steps to Reproduce\n\n{steps}")
        elif evidence:
            body_parts.append(f"## Evidence\n\n```\n{evidence[:3000]}\n```")

        body = "\n\n".join(body_parts)

        # Build impact statement (required field — plain string)
        impact = finding.get("impact") or ""
        if not impact:
            impact_map = {
                "SQL_INJECTION": "An attacker could extract, modify, or delete database contents, potentially compromising all user data.",
                "XSS": "An attacker could execute arbitrary JavaScript in other users' browsers, stealing session tokens or performing actions on their behalf.",
                "IDOR": "An attacker could access or modify other users' data by manipulating object references.",
                "SSRF": "An attacker could make the server issue requests to internal services, potentially accessing sensitive infrastructure.",
                "AUTH_BYPASS": "An attacker could bypass authentication controls to access restricted functionality.",
                "RCE": "An attacker could execute arbitrary commands on the server, fully compromising the system.",
                "COMMAND_INJECTION": "An attacker could execute arbitrary OS commands on the server, fully compromising the system.",
                "PATH_TRAVERSAL": "An attacker could read arbitrary files from the server, potentially exposing sensitive configuration and credentials.",
                "INFO_DISCLOSURE": "Sensitive information is exposed to unauthorized parties, which could aid further attacks.",
                "OPEN_REDIRECT": "An attacker could redirect users to malicious sites, enabling phishing attacks.",
                "CSRF": "An attacker could force authenticated users to perform unintended actions.",
            }
            impact = impact_map.get(category, f"This {severity}-severity {category} vulnerability could be exploited by an attacker to compromise application security.")

        # Map category to weakness (CWE)
        weakness_id = self._category_to_weakness(category)

        # H1 severity_rating is a plain string: "none", "low", "medium", "high", "critical"
        severity_rating = severity if severity in ("low", "medium", "high", "critical") else "medium"

        report = {
            "data": {
                "type": "report",
                "attributes": {
                    "team_handle": h1_handle,
                    "title": title[:255],
                    "vulnerability_information": body[:65535],
                    "impact": impact[:65535],
                    "severity_rating": severity_rating,
                },
            }
        }

        if weakness_id:
            report["data"]["relationships"] = {
                "weakness": {
                    "data": {"type": "weakness", "id": weakness_id}
                }
            }

        return report

    async def submit_report(
        self, finding: Dict[str, Any], h1_handle: str, project_name: str = ""
    ) -> Optional[str]:
        """Submit a finding to HackerOne. Returns the report ID if successful.

        Uses POST /v1/hackers/reports with team_handle in the body (NOT in the URL).
        """
        if not self.should_report(finding):
            return None

        report_payload = self.format_report(finding, h1_handle, project_name)

        try:
            # HackerOne API v1 uses HTTP Basic auth: identifier:token
            auth = None
            if self.api_identifier:
                auth = httpx.BasicAuth(self.api_identifier, self.api_token)

            async with httpx.AsyncClient(timeout=30.0, auth=auth) as client:
                headers = {
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                }
                # Fallback: if no identifier, try Bearer (some H1 integrations use it)
                if not auth:
                    headers["Authorization"] = f"Bearer {self.api_token}"

                resp = await client.post(
                    f"{H1_API_BASE}/hackers/reports",
                    json=report_payload,
                    headers=headers,
                )

                if resp.status_code in (200, 201):
                    data = resp.json()
                    report_id = data.get("data", {}).get("id")
                    logger.info(
                        "HackerOne report submitted: %s -> %s (finding: %s)",
                        h1_handle, report_id, finding.get("id", "?")[:8],
                    )
                    return report_id
                else:
                    logger.warning(
                        "HackerOne report failed (%d): %s -> %s",
                        resp.status_code, h1_handle, resp.text[:500],
                    )
                    return None

        except Exception as e:
            logger.warning("HackerOne submit error for %s: %s(%s)", h1_handle, type(e).__name__, e)
            return None

    def get_h1_handle(self, project_name: str) -> Optional[str]:
        """Look up the HackerOne program handle for a project."""
        name_lower = (project_name or "").lower().strip()
        return PROJECT_TO_H1_HANDLE.get(name_lower)

    def _category_to_weakness(self, category: str) -> Optional[int]:
        """Map finding category to HackerOne weakness (CWE) ID."""
        mapping = {
            "SQL_INJECTION": 89,       # CWE-89
            "XSS": 79,                 # CWE-79
            "IDOR": 639,               # CWE-639
            "SSRF": 918,               # CWE-918
            "CSRF": 352,               # CWE-352
            "RCE": 94,                 # CWE-94
            "LFI": 98,                 # CWE-98
            "XXE": 611,                # CWE-611
            "SSTI": 1336,              # CWE-1336
            "OPEN_REDIRECT": 601,      # CWE-601
            "AUTH_BYPASS": 287,        # CWE-287
            "COMMAND_INJECTION": 78,   # CWE-78
            "PATH_TRAVERSAL": 22,      # CWE-22
            "DESERIALIZATION": 502,    # CWE-502
            "FILE_UPLOAD": 434,        # CWE-434
            "PRIVILEGE_ESCALATION": 269,  # CWE-269
            "INFO_DISCLOSURE": 200,    # CWE-200
            "CORS": 942,              # CWE-942
        }
        return mapping.get((category or "").upper())
