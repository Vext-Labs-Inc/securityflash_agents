"""EvidenceCollector — structured evidence capture for VEXT impact prover.

Collects request/response pairs, screenshots, command outputs, and extracted
data during exploitation.  Evidence is stored in-memory and flushed to the
control-plane API when a finding is confirmed.

Each piece of evidence gets a short unique ID (uuid4 hex prefix) so it can be
referenced in reproduction reports without coupling to database PKs.
"""
from __future__ import annotations

import base64
import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import uuid4

import httpx

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Patterns considered sensitive in report output
# ---------------------------------------------------------------------------
_SENSITIVE_PATTERNS = re.compile(
    r"(?i)"
    r"(password|passwd|secret|token|api[_-]?key|authorization|cookie"
    r"|session[_-]?id|access[_-]?token|refresh[_-]?token|bearer)"
    r"\s*[:=]\s*\S+",
)

_BEARER_RE = re.compile(r"(?i)(Bearer\s+)\S+")


def _redact(text: str) -> str:
    """Replace sensitive values with [REDACTED]."""
    if not text:
        return text
    out = _SENSITIVE_PATTERNS.sub(lambda m: m.group(1) + ": [REDACTED]", text)
    out = _BEARER_RE.sub(r"\1[REDACTED]", out)
    return out


# ---------------------------------------------------------------------------
# Evidence dataclass
# ---------------------------------------------------------------------------

@dataclass
class Evidence:
    """Single unit of collected evidence."""

    evidence_id: str
    evidence_type: str  # request_response | screenshot | command_output | extracted_data
    description: str
    content: str
    timestamp: float
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# EvidenceCollector
# ---------------------------------------------------------------------------

class EvidenceCollector:
    """Captures and manages evidence artefacts for a single agent run."""

    def __init__(
        self,
        run_id: str,
        agent_id: str,
        api_base_url: Optional[str] = None,
    ) -> None:
        self.run_id = run_id
        self.agent_id = agent_id
        self._api_base_url = (
            api_base_url
            or os.getenv("CONTROL_PLANE_INTERNAL_URL", "")
        )
        self._internal_token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
        self._evidence: List[Evidence] = []

    # ------------------------------------------------------------------
    # ID helper
    # ------------------------------------------------------------------

    @staticmethod
    def _new_id() -> str:
        return uuid4().hex[:12]

    # ------------------------------------------------------------------
    # Capture helpers
    # ------------------------------------------------------------------

    def capture_request_response(
        self,
        method: str,
        url: str,
        request_headers: Dict[str, str],
        request_body: str,
        status: int,
        response_headers: Dict[str, str],
        response_body: str,
    ) -> str:
        """Record an HTTP request/response pair and return its evidence_id."""
        eid = self._new_id()
        content = (
            f"{method} {url} -> {status}\n\n"
            f"--- Request Headers ---\n{_format_headers(request_headers)}\n\n"
            f"--- Request Body ---\n{request_body or '(empty)'}\n\n"
            f"--- Response Headers ---\n{_format_headers(response_headers)}\n\n"
            f"--- Response Body (truncated) ---\n{_truncate(response_body, 4096)}"
        )
        ev = Evidence(
            evidence_id=eid,
            evidence_type="request_response",
            description=f"{method} {url} => {status}",
            content=content,
            timestamp=time.time(),
            metadata={
                "method": method,
                "url": url,
                "status": status,
            },
        )
        self._evidence.append(ev)
        logger.debug("Captured request_response evidence %s: %s %s", eid, method, url)
        return eid

    def capture_screenshot(self, page: Any, description: str = "") -> str:
        """Take a Playwright screenshot and store as base64. Returns evidence_id."""
        eid = self._new_id()
        try:
            png_bytes: bytes = page.screenshot(type="png", full_page=False)
            b64 = base64.b64encode(png_bytes).decode()
        except Exception as exc:
            logger.warning("Screenshot capture failed for %s: %s", eid, exc)
            b64 = ""

        page_url = ""
        try:
            page_url = page.url
        except Exception:
            pass

        ev = Evidence(
            evidence_id=eid,
            evidence_type="screenshot",
            description=description or f"Screenshot of {page_url}",
            content=b64,
            timestamp=time.time(),
            metadata={
                "url": page_url,
                "format": "png",
                "encoding": "base64",
            },
        )
        self._evidence.append(ev)
        logger.debug("Captured screenshot evidence %s (%d bytes)", eid, len(b64))
        return eid

    def capture_command_output(
        self,
        command: str,
        stdout: str,
        exit_code: int,
    ) -> str:
        """Record CLI tool output. Returns evidence_id."""
        eid = self._new_id()
        content = (
            f"$ {command}\n"
            f"Exit code: {exit_code}\n\n"
            f"{_truncate(stdout, 8192)}"
        )
        ev = Evidence(
            evidence_id=eid,
            evidence_type="command_output",
            description=f"Command: {command} (exit {exit_code})",
            content=content,
            timestamp=time.time(),
            metadata={
                "command": command,
                "exit_code": exit_code,
            },
        )
        self._evidence.append(ev)
        logger.debug("Captured command_output evidence %s: %s", eid, command)
        return eid

    def capture_extracted_data(
        self,
        data_type: str,
        content: str,
        source: str,
    ) -> str:
        """Record extracted credentials, PII, secrets, etc. Returns evidence_id."""
        eid = self._new_id()
        ev = Evidence(
            evidence_id=eid,
            evidence_type="extracted_data",
            description=f"Extracted {data_type} from {source}",
            content=_truncate(content, 4096),
            timestamp=time.time(),
            metadata={
                "data_type": data_type,
                "source": source,
            },
        )
        self._evidence.append(ev)
        logger.debug("Captured extracted_data evidence %s: %s", eid, data_type)
        return eid

    # ------------------------------------------------------------------
    # HAR builder
    # ------------------------------------------------------------------

    def build_har_entry(
        self,
        method: str,
        url: str,
        request_headers: Dict[str, str],
        request_body: str,
        status: int,
        response_headers: Dict[str, str],
        response_body: str,
    ) -> Dict[str, Any]:
        """Build a HAR 1.2 format entry dict for the given request/response."""
        started = datetime.now(timezone.utc).isoformat()
        return {
            "startedDateTime": started,
            "time": 0,
            "request": {
                "method": method,
                "url": url,
                "httpVersion": "HTTP/1.1",
                "headers": [{"name": k, "value": v} for k, v in request_headers.items()],
                "queryString": [],
                "cookies": [],
                "headersSize": -1,
                "bodySize": len(request_body) if request_body else 0,
                "postData": {
                    "mimeType": request_headers.get("Content-Type", ""),
                    "text": request_body or "",
                } if request_body else None,
            },
            "response": {
                "status": status,
                "statusText": "",
                "httpVersion": "HTTP/1.1",
                "headers": [{"name": k, "value": v} for k, v in response_headers.items()],
                "cookies": [],
                "content": {
                    "size": len(response_body) if response_body else 0,
                    "mimeType": response_headers.get("Content-Type", ""),
                    "text": response_body or "",
                },
                "redirectURL": response_headers.get("Location", ""),
                "headersSize": -1,
                "bodySize": len(response_body) if response_body else 0,
            },
            "cache": {},
            "timings": {"send": 0, "wait": 0, "receive": 0},
        }

    # ------------------------------------------------------------------
    # Report builder
    # ------------------------------------------------------------------

    def build_reproduction_report(
        self,
        evidence_ids: List[str],
        finding_summary: str,
    ) -> str:
        """Build a Markdown reproduction report referencing collected evidence."""
        lookup = {e.evidence_id: e for e in self._evidence}
        selected = [lookup[eid] for eid in evidence_ids if eid in lookup]
        if not selected:
            return f"# Reproduction Report\n\n{finding_summary}\n\n_No evidence collected._\n"

        lines: List[str] = [
            "# Reproduction Report",
            "",
            f"**Run**: `{self.run_id}`  ",
            f"**Agent**: `{self.agent_id}`  ",
            f"**Generated**: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
            "",
            "## Summary",
            "",
            finding_summary,
            "",
            "## Evidence",
            "",
        ]

        for idx, ev in enumerate(selected, 1):
            lines.append(f"### Step {idx} — {ev.description}")
            lines.append("")
            lines.append(f"_Type_: `{ev.evidence_type}` | _ID_: `{ev.evidence_id}`  ")
            lines.append(f"_Timestamp_: {datetime.fromtimestamp(ev.timestamp, tz=timezone.utc).strftime('%H:%M:%S UTC')}")
            lines.append("")

            if ev.evidence_type == "screenshot":
                lines.append("_(screenshot binary omitted — see attached artefact)_")
            else:
                sanitized = _redact(ev.content)
                lines.append("```")
                lines.append(sanitized)
                lines.append("```")
            lines.append("")

        lines.append("---")
        lines.append(f"_Total evidence items: {len(selected)}_")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # API flush
    # ------------------------------------------------------------------

    def flush_to_api(self, finding_id: str) -> None:
        """Upload all collected evidence to the control-plane API."""
        if not self._api_base_url:
            logger.warning("Cannot flush evidence: CONTROL_PLANE_INTERNAL_URL not set")
            return
        if not self._internal_token:
            logger.warning("Cannot flush evidence: INTERNAL_SERVICE_TOKEN not set")
            return
        if not self._evidence:
            logger.debug("No evidence to flush for finding %s", finding_id)
            return

        url = (
            f"{self._api_base_url.rstrip('/')}"
            f"/api/v1/internal/runs/{self.run_id}/findings/{finding_id}/evidence"
        )
        headers = {"X-Internal-Token": self._internal_token}
        uploaded = 0

        for ev in self._evidence:
            payload = {
                "evidence_id": ev.evidence_id,
                "evidence_type": ev.evidence_type,
                "description": ev.description,
                "content": ev.content,
                "timestamp": ev.timestamp,
                "metadata": ev.metadata,
                "agent_id": self.agent_id,
            }
            try:
                resp = httpx.post(url, json=payload, headers=headers, timeout=15.0)
                if resp.status_code < 300:
                    uploaded += 1
                else:
                    logger.warning(
                        "Evidence upload failed for %s: %d %s",
                        ev.evidence_id,
                        resp.status_code,
                        resp.text[:200],
                    )
            except Exception as exc:
                logger.error("Evidence upload error for %s: %s", ev.evidence_id, exc)

        logger.info(
            "Flushed %d/%d evidence items for finding %s",
            uploaded,
            len(self._evidence),
            finding_id,
        )

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def evidence_count(self) -> int:
        return len(self._evidence)

    def get_evidence(self, evidence_id: str) -> Optional[Evidence]:
        for ev in self._evidence:
            if ev.evidence_id == evidence_id:
                return ev
        return None

    def all_evidence_ids(self) -> List[str]:
        return [ev.evidence_id for ev in self._evidence]


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _format_headers(headers: Dict[str, str]) -> str:
    if not headers:
        return "(none)"
    return "\n".join(f"{k}: {v}" for k, v in headers.items())


def _truncate(text: str, max_len: int = 4096) -> str:
    if not text:
        return "(empty)"
    if len(text) <= max_len:
        return text
    return text[:max_len] + f"\n... [truncated, {len(text) - max_len} bytes omitted]"
