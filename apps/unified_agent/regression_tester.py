"""
RegressionTester v100 — Automated re-testing of previously found vulnerabilities.

After a finding is validated and reported, it may be patched at any time.
This module re-executes the exact exploit chain that originally discovered the
vulnerability and classifies the result into one of four states:

  STILL_VULNERABLE   — nothing has changed; the bug is live
  PATCHED            — endpoint hardened; original payload no longer works
  PARTIALLY_PATCHED  — some payloads blocked, others still work
  BEHAVIOR_CHANGED   — same endpoint, different response pattern

When a partial patch is detected, the module calls CreativityEngine to attempt
a bypass. A successful bypass is surfaced as a NEW finding (patch bypass is
often triaged at higher severity than the original).

All results are stored in the `regression_results` table and VAULT (Redis
client_memory) is updated so future agents know the current exploitability
status of every known endpoint.

Redis keys:
  regression_schedule:{project_id}           — Hash: finding_id → next_run_ts
  regression_result:{finding_id}:{timestamp} — Latest result snapshot
  TTL: 48 hours for results, 7 days for schedules
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

_API_URL     = os.getenv("CONTROL_PLANE_INTERNAL_URL", "http://vext-api.vext.svc.cluster.local:8000").rstrip("/")
_INT_TOKEN   = os.getenv("INTERNAL_SERVICE_TOKEN", "")
_REDIS_TTL   = 172800   # 48 hours for results
_SCHED_TTL   = 604800   # 7 days for schedules
_HTTP_TIMEOUT = 15.0
_RETEST_TIMEOUT = 20.0  # per individual HTTP probe


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class PatchStatus(str, Enum):
    STILL_VULNERABLE  = "still_vulnerable"
    PATCHED           = "patched"
    PARTIALLY_PATCHED = "partially_patched"
    BEHAVIOR_CHANGED  = "behavior_changed"
    INCONCLUSIVE      = "inconclusive"


@dataclass
class RegressionResult:
    finding_id: str
    status: PatchStatus
    still_vulnerable: bool
    was_patched: bool
    behavior_changed: bool
    new_evidence: List[Dict[str, Any]] = field(default_factory=list)
    bypass_payloads: List[str] = field(default_factory=list)
    bypass_finding: Optional[Dict[str, Any]] = None   # new finding if bypass succeeded
    response_diff: str = ""
    checked_at: float = field(default_factory=time.time)
    duration_s: float = 0.0
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d


@dataclass
class RegressionSummary:
    project_id: str
    total: int
    still_vulnerable: int
    patched: int
    partially_patched: int
    behavior_changed: int
    inconclusive: int
    bypass_found: int
    results: List[RegressionResult] = field(default_factory=list)
    duration_s: float = 0.0


# ---------------------------------------------------------------------------
# Patch diff helpers
# ---------------------------------------------------------------------------

def _response_fingerprint(response_body: str, status_code: int) -> str:
    """Stable short hash of a response for change detection."""
    text = f"{status_code}|{response_body[:4096]}"
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _detect_patch(
    original_response: Dict[str, Any],
    current_response: Dict[str, Any],
) -> Tuple[PatchStatus, str]:
    """
    Compare two HTTP response records and classify the patch status.

    Each record should have: status_code (int), body (str), headers (dict).
    Returns (PatchStatus, human-readable diff description).
    """
    orig_code   = original_response.get("status_code", 200)
    curr_code   = current_response.get("status_code", 200)
    orig_body   = (original_response.get("body") or "")[:8192]
    curr_body   = (current_response.get("body") or "")[:8192]
    orig_fp     = _response_fingerprint(orig_body, orig_code)
    curr_fp     = _response_fingerprint(curr_body, curr_code)

    notes = []

    # ---- Identical fingerprint → still vulnerable ----
    if orig_fp == curr_fp:
        return PatchStatus.STILL_VULNERABLE, "response fingerprint unchanged"

    # ---- Endpoint removed / redirected away ----
    if curr_code in (404, 410):
        return PatchStatus.PATCHED, f"endpoint removed (HTTP {curr_code})"

    # ---- WAF added — new 403/429 that wasn't there before ----
    if orig_code not in (403, 429, 503) and curr_code in (403, 429, 503):
        waf_signals = ["cloudflare", "aws waf", "modsecurity", "incapsula", "imperva",
                       "access denied", "forbidden", "blocked"]
        if any(s in curr_body.lower() for s in waf_signals):
            notes.append(f"WAF added (HTTP {curr_code})")
        else:
            notes.append(f"blocking response added (HTTP {curr_code})")
        return PatchStatus.PATCHED, "; ".join(notes)

    # ---- Error or exploit indicator gone from response ----
    exploit_indicators = [
        r"<script[^>]*>",          # XSS confirmed
        r"alert\s*\(",             # XSS confirmed
        r"root:x:0:0",             # LFI /etc/passwd
        r"sql syntax",             # SQLi error
        r"you have an error in your sql",
        r"ORA-\d{5}",              # Oracle SQLi
        r"sqlite_.*exception",
        r"pg::",                   # PostgreSQL error
        r"traceback \(most recent",# Python stack trace
        r"uid=\d+\(root\)",        # RCE id command
        r"windows_nt.*\d+\.\d+",  # SSRF IMDS
        r"ami-[a-z0-9]+",          # AWS IMDS
    ]
    orig_indicators = [p for p in exploit_indicators if re.search(p, orig_body, re.IGNORECASE)]
    curr_indicators = [p for p in exploit_indicators if re.search(p, curr_body, re.IGNORECASE)]

    if orig_indicators and not curr_indicators:
        return PatchStatus.PATCHED, f"exploit indicators removed: {orig_indicators[:2]}"

    # ---- Response structure changed significantly ----
    # Jaccard on word tokens
    def word_tokens(s: str) -> set:
        return set(re.findall(r"\b\w{4,}\b", s.lower()))

    orig_toks = word_tokens(orig_body)
    curr_toks = word_tokens(curr_body)
    if orig_toks or curr_toks:
        overlap = len(orig_toks & curr_toks)
        total   = len(orig_toks | curr_toks)
        similarity = overlap / total if total else 1.0
        if similarity < 0.3:
            return PatchStatus.BEHAVIOR_CHANGED, f"response structure changed (sim={similarity:.2f})"

    # ---- Status code changed but content similar — partial patch ----
    if orig_code != curr_code:
        notes.append(f"status code changed {orig_code} → {curr_code}")
        return PatchStatus.PARTIALLY_PATCHED, "; ".join(notes)

    return PatchStatus.INCONCLUSIVE, "minor differences, cannot classify"


# ---------------------------------------------------------------------------
# RegressionTester
# ---------------------------------------------------------------------------

class RegressionTester:
    """
    Re-test validated findings to detect patches, partial fixes, and new bypasses.

    Usage:
        tester = RegressionTester(run_id="abc123", project_id="proj-xyz")
        result = await tester.retest_finding(finding_dict)
        summary = await tester.retest_all_validated("proj-xyz")
    """

    def __init__(
        self,
        run_id: str = "",
        project_id: str = "",
        redis_url: str = "",
        api_url: str = "",
        internal_token: str = "",
        creativity_engine=None,    # optional CreativityEngine instance
        technique_graph=None,      # optional technique graph for VAULT update
    ):
        self._run_id   = run_id
        self._proj_id  = project_id
        self._redis_url = redis_url or os.getenv("REDIS_URL", "")
        self._api_url  = (api_url or _API_URL).rstrip("/")
        self._token    = internal_token or _INT_TOKEN
        self._creativity = creativity_engine
        self._tgraph   = technique_graph
        self._redis    = None
        self._client   = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def retest_finding(self, finding: Dict[str, Any]) -> RegressionResult:
        """
        Re-execute the exploit chain for a single finding and classify its status.
        Returns a RegressionResult with all evidence.
        """
        t0 = time.monotonic()
        finding_id = str(finding.get("id") or finding.get("finding_id") or "")

        logger.info("[regression] retesting finding %s (%s %s)",
                    finding_id, finding.get("severity"), finding.get("vuln_type"))

        # Load the original exploit chain
        chain = self._load_exploit_chain(finding)
        if not chain:
            logger.warning("[regression] no exploit chain found for %s", finding_id)
            return RegressionResult(
                finding_id=finding_id,
                status=PatchStatus.INCONCLUSIVE,
                still_vulnerable=False,
                was_patched=False,
                behavior_changed=False,
                notes="no exploit chain available for replay",
                duration_s=round(time.monotonic() - t0, 2),
            )

        # Replay each step of the chain
        step_results = []
        for step in chain:
            step_result = await self._replay_step(step)
            step_results.append(step_result)

        # Classify based on step results
        status, diff_notes = self._classify_from_steps(finding, step_results)

        # Build evidence list
        new_evidence = [s for s in step_results if s.get("interesting")]

        result = RegressionResult(
            finding_id=finding_id,
            status=status,
            still_vulnerable=(status == PatchStatus.STILL_VULNERABLE),
            was_patched=(status == PatchStatus.PATCHED),
            behavior_changed=(status == PatchStatus.BEHAVIOR_CHANGED),
            new_evidence=new_evidence,
            response_diff=diff_notes,
            duration_s=round(time.monotonic() - t0, 2),
        )

        # If partially patched → attempt bypass
        if status == PatchStatus.PARTIALLY_PATCHED and self._creativity:
            result = await self._attempt_bypass(finding, result, step_results)

        # Persist result
        await self._persist_result(result, finding)

        # Update VAULT knowledge
        await self._vault_update(finding_id, status, finding)

        logger.info("[regression] finding %s: %s (%.1fs)",
                    finding_id, status.value, result.duration_s)
        return result

    async def retest_all_validated(self, project_id: str) -> RegressionSummary:
        """
        Retest ALL validated findings for a project, CRITICAL first.
        Returns aggregated summary.
        """
        t0 = time.monotonic()
        findings = await self._fetch_validated_findings(project_id)

        # Sort by severity (CRITICAL first)
        sev_rank = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
        findings.sort(key=lambda f: sev_rank.get((f.get("severity") or "info").lower(), 4))

        logger.info("[regression] retesting %d validated findings for project %s",
                    len(findings), project_id)

        results = []
        for finding in findings:
            try:
                r = await self.retest_finding(finding)
                results.append(r)
            except Exception as exc:
                fid = str(finding.get("id") or "")
                logger.warning("[regression] error retesting %s: %s", fid, exc)
                results.append(RegressionResult(
                    finding_id=fid,
                    status=PatchStatus.INCONCLUSIVE,
                    still_vulnerable=False,
                    was_patched=False,
                    behavior_changed=False,
                    notes=f"retest error: {exc}",
                ))

        summary = RegressionSummary(
            project_id=project_id,
            total=len(results),
            still_vulnerable=sum(1 for r in results if r.still_vulnerable),
            patched=sum(1 for r in results if r.was_patched),
            partially_patched=sum(1 for r in results if r.status == PatchStatus.PARTIALLY_PATCHED),
            behavior_changed=sum(1 for r in results if r.behavior_changed),
            inconclusive=sum(1 for r in results if r.status == PatchStatus.INCONCLUSIVE),
            bypass_found=sum(1 for r in results if r.bypass_finding is not None),
            results=results,
            duration_s=round(time.monotonic() - t0, 2),
        )

        logger.info(
            "[regression] project %s: %d still-vuln, %d patched, %d partial, %d bypasses (%.1fs)",
            project_id, summary.still_vulnerable, summary.patched,
            summary.partially_patched, summary.bypass_found, summary.duration_s,
        )
        return summary

    async def schedule_regression(
        self,
        finding: Dict[str, Any],
        interval_hours: int = 24,
    ) -> bool:
        """
        Schedule a finding for recurring regression testing.
        Stores in Redis; a CronJob reads these and calls retest_finding().
        Returns True if scheduled successfully.
        """
        finding_id = str(finding.get("id") or finding.get("finding_id") or "")
        if not finding_id:
            return False

        next_run_ts = time.time() + (interval_hours * 3600)
        r = self._get_redis()
        if r is None:
            logger.warning("[regression] Redis unavailable — cannot schedule finding %s", finding_id)
            return False

        try:
            schedule_key = f"regression_schedule:{self._proj_id}"
            schedule_entry = json.dumps({
                "finding_id":     finding_id,
                "interval_hours": interval_hours,
                "next_run_ts":    next_run_ts,
                "project_id":     self._proj_id,
                "severity":       finding.get("severity", "medium"),
                "vuln_type":      finding.get("vuln_type") or finding.get("type", ""),
                "endpoint":       finding.get("endpoint") or finding.get("url", ""),
                "scheduled_at":   time.time(),
            })
            r.hset(schedule_key, finding_id, schedule_entry)
            r.expire(schedule_key, _SCHED_TTL)
            logger.info("[regression] scheduled finding %s every %dh", finding_id, interval_hours)
            return True
        except Exception as exc:
            logger.warning("[regression] schedule error: %s", exc)
            return False

    def detect_patch(
        self,
        original_response: Dict[str, Any],
        current_response: Dict[str, Any],
    ) -> Tuple[PatchStatus, str]:
        """
        Smart diff between an original and current HTTP response.
        Returns (PatchStatus, human-readable notes).

        Detects:
          - Full patch (endpoint removed, param sanitized, error gone)
          - Partial patch (some payloads blocked, others still work)
          - WAF added (new blocking behaviour, different error format)
          - Behaviour change (same endpoint, different response structure)
        """
        return _detect_patch(original_response, current_response)

    async def generate_bypass_for_patch(
        self,
        patch_type: PatchStatus,
        original_exploit: Dict[str, Any],
    ) -> List[str]:
        """
        When a finding is partially patched, use CreativityEngine to mutate
        the original payload and generate bypass candidates.
        Returns list of candidate payloads.
        """
        if self._creativity is None:
            return self._rule_bypass(patch_type, original_exploit)

        original_payload = (
            original_exploit.get("payload")
            or original_exploit.get("poc")
            or ""
        )
        if not original_payload:
            return []

        # Determine WAF type from finding context
        waf_type = original_exploit.get("waf_type") or original_exploit.get("waf") or "generic"

        try:
            # Use the creativity engine's payload mutator
            mutations = self._creativity.mutate_payload(
                blocked_payload=original_payload,
                waf_type=waf_type,
                count=15,
            )
            return mutations
        except Exception as exc:
            logger.debug("[regression] creativity engine error: %s", exc)
            return self._rule_bypass(patch_type, original_exploit)

    # ------------------------------------------------------------------
    # Internal — chain loading and replay
    # ------------------------------------------------------------------

    def _load_exploit_chain(self, finding: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Extract the original exploit chain from finding evidence or technique_graph.
        Returns a list of step dicts: {tool, params, target, payload, expected_response}.
        """
        chain = []

        # 1. Evidence-based chain (preferred)
        evidence = finding.get("evidence") or []
        for ev in evidence:
            if not isinstance(ev, dict):
                continue
            step = {
                "tool":              ev.get("tool") or "http_probe",
                "target":            ev.get("url") or ev.get("endpoint") or finding.get("endpoint", ""),
                "params":            ev.get("params") or {},
                "payload":           ev.get("payload") or "",
                "method":            ev.get("method") or "GET",
                "headers":           ev.get("headers") or {},
                "expected_indicator": ev.get("indicator") or ev.get("response_snippet") or "",
                "original_response": {
                    "status_code": ev.get("status_code") or 200,
                    "body":        ev.get("response_body") or ev.get("response") or "",
                    "headers":     ev.get("response_headers") or {},
                },
            }
            if step["target"]:
                chain.append(step)

        if chain:
            return chain

        # 2. Fallback: synthesize a single-step chain from the finding itself
        endpoint = finding.get("endpoint") or finding.get("url") or ""
        if endpoint:
            chain.append({
                "tool":               "http_probe",
                "target":             endpoint,
                "params":             {},
                "payload":            finding.get("payload") or finding.get("poc") or "",
                "method":             "GET",
                "headers":            {},
                "expected_indicator": finding.get("response_snippet") or "",
                "original_response":  {
                    "status_code": 200,
                    "body":        finding.get("response") or "",
                    "headers":     {},
                },
            })

        return chain

    async def _replay_step(self, step: Dict[str, Any]) -> Dict[str, Any]:
        """
        Replay a single exploit step via HTTP and return the response record.
        """
        target  = step.get("target", "")
        method  = (step.get("method") or "GET").upper()
        payload = step.get("payload") or ""
        headers = dict(step.get("headers") or {})
        params  = dict(step.get("params") or {})

        # Inject payload into the request
        if payload and "?" not in target and method == "GET":
            # Attempt to inject in a generic query parameter
            target = f"{target}?q={payload}"
        elif payload and method in ("POST", "PUT", "PATCH"):
            params["payload"] = payload

        result: Dict[str, Any] = {
            "target":       target,
            "method":       method,
            "payload":      payload,
            "status_code":  None,
            "body":         "",
            "headers":      {},
            "error":        None,
            "interesting":  False,
        }

        client = self._get_client()
        try:
            if method == "GET":
                resp = await client.get(target, headers=headers, timeout=_RETEST_TIMEOUT)
            elif method == "POST":
                resp = await client.post(target, data=params, headers=headers, timeout=_RETEST_TIMEOUT)
            else:
                resp = await client.request(method, target, headers=headers, timeout=_RETEST_TIMEOUT)

            result["status_code"] = resp.status_code
            result["headers"]     = dict(resp.headers)
            try:
                result["body"] = resp.text[:16384]
            except Exception:
                result["body"] = resp.content[:16384].decode("utf-8", errors="replace")

            # Mark as interesting if expected indicator appears
            expected = step.get("expected_indicator") or ""
            if expected and expected[:80] in result["body"]:
                result["interesting"] = True

        except Exception as exc:
            result["error"] = str(exc)
            logger.debug("[regression] replay step error for %s: %s", target, exc)

        return result

    def _classify_from_steps(
        self,
        finding: Dict[str, Any],
        step_results: List[Dict[str, Any]],
    ) -> Tuple[PatchStatus, str]:
        """
        Given all replayed step results, decide the overall patch status.
        """
        chain = self._load_exploit_chain(finding)
        if not chain or not step_results:
            return PatchStatus.INCONCLUSIVE, "no steps to evaluate"

        classifications = []
        for i, (step, result) in enumerate(zip(chain, step_results)):
            if result.get("error"):
                classifications.append((PatchStatus.INCONCLUSIVE, f"step {i} error: {result['error']}"))
                continue
            original_resp = step.get("original_response", {})
            current_resp  = {
                "status_code": result["status_code"],
                "body":        result["body"],
                "headers":     result["headers"],
            }
            status, notes = _detect_patch(original_resp, current_resp)
            classifications.append((status, notes))

        if not classifications:
            return PatchStatus.INCONCLUSIVE, "no classifications produced"

        # Aggregate: if any step is STILL_VULNERABLE the vuln is live
        statuses = [c[0] for c in classifications]
        if PatchStatus.STILL_VULNERABLE in statuses:
            notes = next(n for s, n in classifications if s == PatchStatus.STILL_VULNERABLE)
            return PatchStatus.STILL_VULNERABLE, notes

        # All patched → PATCHED
        if all(s == PatchStatus.PATCHED for s in statuses):
            return PatchStatus.PATCHED, "; ".join(set(n for _, n in classifications))

        # Mix of patched + inconclusive → PARTIALLY_PATCHED
        if PatchStatus.PATCHED in statuses:
            return PatchStatus.PARTIALLY_PATCHED, "some steps blocked, others inconclusive"

        # Behavior changed
        if PatchStatus.BEHAVIOR_CHANGED in statuses:
            return PatchStatus.BEHAVIOR_CHANGED, classifications[0][1]

        return PatchStatus.INCONCLUSIVE, "; ".join(set(n for _, n in classifications))

    # ------------------------------------------------------------------
    # Bypass generation
    # ------------------------------------------------------------------

    async def _attempt_bypass(
        self,
        finding: Dict[str, Any],
        result: RegressionResult,
        step_results: List[Dict[str, Any]],
    ) -> RegressionResult:
        """
        For a partially-patched finding, attempt to generate and test bypass payloads.
        If a bypass works, create a new finding dict and attach it to the result.
        """
        bypass_payloads = await self.generate_bypass_for_patch(
            PatchStatus.PARTIALLY_PATCHED, finding
        )
        result.bypass_payloads = bypass_payloads

        if not bypass_payloads:
            return result

        # Test each bypass payload
        target  = finding.get("endpoint") or finding.get("url") or ""
        method  = finding.get("method") or "GET"
        expected = finding.get("response_snippet") or ""

        for payload in bypass_payloads[:8]:  # cap at 8 probes
            step = {
                "target":             target,
                "method":             method,
                "payload":            payload,
                "headers":            {},
                "params":             {},
                "expected_indicator": expected,
                "original_response":  {},
            }
            bypass_result = await self._replay_step(step)

            if bypass_result.get("interesting") or (
                expected and expected[:60] in (bypass_result.get("body") or "")
            ):
                # Bypass succeeded — create a new finding
                result.bypass_finding = {
                    "parent_finding_id": result.finding_id,
                    "title":             f"Patch Bypass: {finding.get('title', 'Unknown')}",
                    "vuln_type":         finding.get("vuln_type") or finding.get("type", ""),
                    "severity":          self._escalate_severity(finding.get("severity", "medium")),
                    "endpoint":          target,
                    "payload":           payload,
                    "response_snippet":  (bypass_result.get("body") or "")[:500],
                    "status_code":       bypass_result.get("status_code"),
                    "description":       (
                        f"Original finding {result.finding_id} was partially patched but "
                        f"bypass payload was found: {payload}"
                    ),
                    "tags":              ["patch_bypass", "regression"],
                }
                logger.info("[regression] bypass found for %s: %s", result.finding_id, payload[:80])
                break

        return result

    def _rule_bypass(
        self,
        patch_type: PatchStatus,
        original_exploit: Dict[str, Any],
    ) -> List[str]:
        """Fallback rule-based bypass generation without CreativityEngine."""
        payload = original_exploit.get("payload") or original_exploit.get("poc") or ""
        if not payload:
            return []

        mutations = []
        # URL encoding variations
        import urllib.parse as up
        mutations.append(up.quote(payload))
        mutations.append(up.quote(up.quote(payload)))

        # Case variations
        mutations.append(payload.upper())
        mutations.append(payload.lower())

        # Null byte injection
        for char in ["<", "'", '"', " "]:
            if char in payload:
                mutations.append(payload.replace(char, f"%00{char}", 1))

        # Comment injection for SQL
        if any(k in payload.lower() for k in ["select", "union", "or ", "and "]):
            mutations.append(payload.replace(" ", "/**/"))
            mutations.append(payload.replace(" ", "%09"))

        return list(dict.fromkeys(mutations))[:10]  # deduplicate, cap at 10

    @staticmethod
    def _escalate_severity(severity: str) -> str:
        """Bypass findings are typically one severity level higher."""
        ladder = ["info", "low", "medium", "high", "critical"]
        idx = ladder.index(severity.lower()) if severity.lower() in ladder else 2
        return ladder[min(idx + 1, len(ladder) - 1)]

    # ------------------------------------------------------------------
    # VAULT / Redis updates
    # ------------------------------------------------------------------

    async def _vault_update(
        self,
        finding_id: str,
        status: PatchStatus,
        finding: Dict[str, Any],
    ) -> None:
        """
        Update the VAULT knowledge graph (client_memory) with current exploitability status.
        Agents use this to skip re-testing already-confirmed-patched endpoints.
        """
        r = self._get_redis()
        if r is None:
            return
        try:
            key = f"regression_result:{finding_id}"
            r.setex(key, _REDIS_TTL, json.dumps({
                "status":    status.value,
                "endpoint":  finding.get("endpoint") or finding.get("url", ""),
                "vuln_type": finding.get("vuln_type") or finding.get("type", ""),
                "severity":  finding.get("severity", ""),
                "updated_at": time.time(),
            }))
        except Exception as exc:
            logger.debug("[regression] vault update error: %s", exc)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    async def _persist_result(
        self,
        result: RegressionResult,
        finding: Dict[str, Any],
    ) -> None:
        """POST regression result to API."""
        client = self._get_client()
        headers = {"X-Internal-Token": self._token, "Content-Type": "application/json"}
        try:
            payload = {
                "finding_id":      result.finding_id,
                "project_id":      self._proj_id,
                "run_id":          self._run_id,
                "status":          result.status.value,
                "still_vulnerable": result.still_vulnerable,
                "was_patched":     result.was_patched,
                "behavior_changed": result.behavior_changed,
                "bypass_found":    result.bypass_finding is not None,
                "bypass_payloads": result.bypass_payloads,
                "bypass_finding":  result.bypass_finding,
                "new_evidence":    result.new_evidence,
                "response_diff":   result.response_diff,
                "notes":           result.notes,
                "checked_at":      result.checked_at,
                "duration_s":      result.duration_s,
            }
            resp = await client.post(
                f"{self._api_url}/api/v1/internal/regression-results",
                json=payload,
                headers=headers,
                timeout=10.0,
            )
            if resp.status_code >= 400:
                logger.debug("[regression] persist failed (%d): %s",
                             resp.status_code, resp.text[:200])
        except Exception as exc:
            logger.debug("[regression] persist error: %s", exc)

    async def _fetch_validated_findings(
        self,
        project_id: str,
    ) -> List[Dict[str, Any]]:
        """Fetch all VALIDATED findings for a project from the API."""
        client = self._get_client()
        headers = {"X-Internal-Token": self._token}
        try:
            resp = await client.get(
                f"{self._api_url}/api/v1/internal/projects/{project_id}/findings",
                params={"status": "VALIDATED", "limit": 500},
                headers=headers,
                timeout=15.0,
            )
            if resp.status_code == 200:
                data = resp.json()
                return data if isinstance(data, list) else data.get("findings", [])
        except Exception as exc:
            logger.warning("[regression] fetch validated findings error: %s", exc)
        return []

    # ------------------------------------------------------------------
    # Lazy-init helpers
    # ------------------------------------------------------------------

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=_HTTP_TIMEOUT,
                follow_redirects=True,
                verify=False,
            )
        return self._client

    def _get_redis(self):
        if self._redis is not None:
            return self._redis
        if not self._redis_url:
            return None
        try:
            from redis import Redis
            self._redis = Redis.from_url(self._redis_url, decode_responses=True)
        except Exception as exc:
            logger.debug("[regression] Redis unavailable: %s", exc)
        return self._redis

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
