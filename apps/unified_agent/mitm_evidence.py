"""MitmEvidenceCollector — reads mitmproxy traffic capture for finding evidence.

The mitmproxy sidecar writes structured JSONL to /mitm-data/traffic.jsonl.
This module reads that file and provides methods to correlate captured traffic
with findings, building structured exploit_evidence dicts.

Unlike Playwright's NetworkCapture (which only sees browser traffic), this
captures ALL HTTP traffic: CLI tools (nuclei, sqlmap, gobuster), Python
requests/httpx calls, and browser traffic — giving complete HTTP evidence.
"""
import json
import logging
import os
import re
from typing import Optional

logger = logging.getLogger(__name__)

TRAFFIC_PATH = os.getenv("MITM_TRAFFIC_PATH", "/mitm-data/traffic.jsonl")


class MitmEvidenceCollector:
    """Reads mitmproxy JSONL traffic capture for evidence enrichment."""

    def __init__(self, traffic_path: str = TRAFFIC_PATH):
        self._traffic_path = traffic_path
        self._last_offset = 0

    @property
    def available(self) -> bool:
        return os.path.exists(self._traffic_path)

    def get_entries_since(self, timestamp: float) -> list[dict]:
        """Get all traffic entries captured after the given timestamp."""
        if not self.available:
            return []
        entries = []
        try:
            with open(self._traffic_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                        if entry.get("timestamp", 0) >= timestamp:
                            entries.append(entry)
                    except json.JSONDecodeError:
                        continue
        except OSError as e:
            logger.debug("Failed to read traffic file: %s", e)
        return entries

    def get_entries_for_url(self, url_pattern: str, since: float = 0) -> list[dict]:
        """Get traffic entries matching a URL pattern (substring or regex)."""
        all_entries = self.get_entries_since(since)
        matched = []
        try:
            regex = re.compile(url_pattern, re.IGNORECASE)
            for entry in all_entries:
                url = entry.get("url", "")
                if regex.search(url):
                    matched.append(entry)
        except re.error:
            # Fall back to substring match
            for entry in all_entries:
                if url_pattern.lower() in entry.get("url", "").lower():
                    matched.append(entry)
        return matched

    def get_entries_for_domain(self, domain: str, since: float = 0) -> list[dict]:
        """Get traffic entries for a specific domain."""
        return self.get_entries_for_url(rf"https?://[^/]*{re.escape(domain)}", since)

    def get_recent_entries(self, count: int = 50) -> list[dict]:
        """Get the most recent N traffic entries."""
        if not self.available:
            return []
        entries = []
        try:
            with open(self._traffic_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        except OSError:
            return []
        return entries[-count:]

    def build_exploit_evidence(
        self,
        finding_url: str,
        since: float = 0,
        max_entries: int = 5,
    ) -> dict:
        """Build structured exploit_evidence dict from mitmproxy captures.

        Returns a dict suitable for merging into a finding's exploit_evidence field.
        Includes the most relevant request/response pairs for the finding URL.
        """
        entries = self.get_entries_for_url(re.escape(finding_url), since)
        if not entries:
            return {}

        # Take the most recent entries (likely the exploit/confirm requests)
        relevant = entries[-max_entries:]

        http_exchanges = []
        for entry in relevant:
            exchange = {
                "method": entry.get("method"),
                "url": entry.get("url"),
                "status_code": entry.get("status_code"),
                "duration_ms": entry.get("duration_ms"),
                "request_headers": entry.get("request_headers", {}),
                "request_body": entry.get("request_body", ""),
                "response_body": entry.get("response_body", "")[:4000],
                "response_length": entry.get("response_length", 0),
                "captured_at": entry.get("timestamp"),
            }
            http_exchanges.append(exchange)

        return {
            "mitm_captured": True,
            "http_exchanges": http_exchanges,
            "capture_count": len(entries),
        }

    def find_injection_evidence(
        self,
        payload: str,
        since: float = 0,
    ) -> Optional[dict]:
        """Search traffic for a specific injection payload in requests or responses.

        Useful for confirming reflected XSS, error-based SQLi, etc.
        """
        if not payload:
            return None
        entries = self.get_entries_since(since)
        for entry in entries:
            req_body = entry.get("request_body", "")
            resp_body = entry.get("response_body", "")
            url = entry.get("url", "")
            if payload in req_body or payload in resp_body or payload in url:
                return {
                    "payload_found_in": (
                        "request" if (payload in req_body or payload in url) else "response"
                    ),
                    "url": url,
                    "method": entry.get("method"),
                    "status_code": entry.get("status_code"),
                    "request_body_excerpt": req_body[:500] if payload in req_body else "",
                    "response_body_excerpt": resp_body[:500] if payload in resp_body else "",
                    "captured_at": entry.get("timestamp"),
                }
        return None

    def get_error_responses(self, since: float = 0) -> list[dict]:
        """Get all 4xx/5xx responses — useful for finding server errors from fuzzing."""
        entries = self.get_entries_since(since)
        return [e for e in entries if e.get("status_code", 0) >= 400]

    def get_stats(self) -> dict:
        """Get summary statistics of captured traffic."""
        if not self.available:
            return {"available": False, "total_entries": 0}
        entries = self.get_entries_since(0)
        status_counts: dict[int, int] = {}
        for e in entries:
            sc = e.get("status_code", 0)
            status_counts[sc] = status_counts.get(sc, 0) + 1
        return {
            "available": True,
            "total_entries": len(entries),
            "status_codes": status_counts,
        }
