"""
VEXT Vulnerability Propagation Module

When a finding is VALIDATED on one endpoint, propagates testing to all
analogous endpoints that share the same pattern.

Example: IDOR on /api/users/{id} -> auto-test /api/orders/{id}, /api/docs/{id}

Integration point: Called from SwarmManager._process_completed_tasks() or
from the learning_curator on finding validation.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse, urlunparse

logger = logging.getLogger(__name__)

# Feature flag — disabled by default until proven stable.
VULN_PROPAGATION_ENABLED = os.getenv(
    "VEXT_VULN_PROPAGATION_ENABLED", "false"
).lower() in ("true", "1", "yes")

# Maximum number of propagated tasks per finding to avoid task explosion.
_MAX_PROPAGATED_TASKS = 20

# Priority bump for propagated tasks (higher = sooner).  Propagated tasks
# are high-confidence since the technique already worked on a sibling.
_PROPAGATED_PRIORITY = 9

# Supported vuln types that benefit from endpoint-class propagation.
_PROPAGATABLE_VULN_TYPES: Set[str] = {
    "idor",
    "sqli",
    "xss",
    "auth_bypass",
    "ssrf",
    "path_traversal",
    "broken_access_control",
    "mass_assignment",
    "rate_limit_bypass",
    "info_disclosure",
}

# Regex patterns for segments that look like dynamic identifiers.
_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_NUMERIC_ID_RE = re.compile(r"^\d+$")
_HEX_ID_RE = re.compile(r"^[0-9a-fA-F]{16,}$")
_SLUG_WITH_DIGITS_RE = re.compile(r"^[a-zA-Z0-9]+-[a-zA-Z0-9-]+\d[a-zA-Z0-9-]*$")

# Redis key templates.
_TESTED_SET_KEY = "vuln_prop:tested:{run_id}"
_PROPAGATION_LOG_KEY = "vuln_prop:log:{run_id}"


class VulnPropagator:
    """Propagates validated findings to analogous untested endpoints."""

    def __init__(self, run_id: str, redis_url: str | None = None):
        self.run_id = run_id
        self._redis = None
        self._enabled = VULN_PROPAGATION_ENABLED

        if redis_url:
            try:
                import redis
                self._redis = redis.Redis.from_url(
                    redis_url, decode_responses=True, socket_timeout=5
                )
            except Exception:
                logger.warning(
                    "vuln_propagator: failed to connect to Redis at %s",
                    redis_url,
                )
        if not self._redis:
            self._enabled = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def propagate(self, finding: dict) -> List[dict]:
        """Given a validated finding, generate tasks for similar untested endpoints.

        Args:
            finding: {
                "url": str,               # Vulnerable endpoint
                "type": str,              # Vulnerability type (idor, sqli, xss, etc.)
                "technique": str,         # Tool/technique that found it
                "payload_used": str,      # Payload that worked
                "severity": str,          # Severity level
            }

        Returns:
            List of task dicts ready for swarm_manager dispatch:
            [{"endpoint": str, "vuln_type": str, "technique": str,
              "payload": str, "priority": int}]
        """
        if not self._enabled:
            return []

        url = finding.get("url", "")
        vuln_type = (finding.get("type") or "").lower().strip()
        technique = finding.get("technique", "")
        payload = finding.get("payload_used", "")
        severity = finding.get("severity", "MEDIUM")

        if not url:
            logger.debug("vuln_propagator: skipping finding with no URL")
            return []

        if vuln_type not in _PROPAGATABLE_VULN_TYPES:
            logger.debug(
                "vuln_propagator: vuln type %r not propagatable", vuln_type
            )
            return []

        # Mark the original endpoint as tested for this vuln type.
        self._mark_tested(url, vuln_type)

        try:
            pattern = self._extract_endpoint_pattern(url)
        except Exception:
            logger.exception(
                "vuln_propagator: pattern extraction failed for %s", url
            )
            return []

        analogous = self._find_analogous_endpoints(pattern, url)
        if not analogous:
            logger.debug(
                "vuln_propagator: no analogous endpoints for pattern %s",
                pattern,
            )
            return []

        untested = self._filter_already_tested(analogous, vuln_type)
        if not untested:
            logger.debug(
                "vuln_propagator: all analogous endpoints already tested "
                "for %s",
                vuln_type,
            )
            return []

        tasks = self._generate_tasks(untested, finding)

        # Log the propagation event.
        self._log_propagation(url, vuln_type, pattern, len(tasks))

        logger.info(
            "vuln_propagator: propagated %s on %s -> %d new tasks "
            "(pattern=%s)",
            vuln_type,
            url,
            len(tasks),
            pattern,
        )
        return tasks

    # ------------------------------------------------------------------
    # Pattern extraction
    # ------------------------------------------------------------------

    def _extract_endpoint_pattern(self, url: str) -> str:
        """Extract a generalised pattern from a URL.

        /api/v1/users/123/profile  -> /api/v1/{resource}/{id}/profile
        /api/v1/orders/abc-def-123 -> /api/v1/{resource}/{id}

        The pattern preserves the path skeleton and replaces dynamic
        segments with ``{id}`` or ``{resource}`` placeholders.  Only
        the *path* component is used for matching; scheme, host, query
        string and fragment are stripped.
        """
        parsed = urlparse(url)
        path = parsed.path.rstrip("/") or "/"
        segments = path.split("/")

        normalised: list[str] = []
        for i, seg in enumerate(segments):
            if not seg:
                normalised.append("")
                continue

            if self._is_dynamic_segment(seg):
                normalised.append("{id}")
            else:
                normalised.append(seg)

        return "/".join(normalised) or "/"

    @staticmethod
    def _is_dynamic_segment(segment: str) -> bool:
        """Return True if *segment* looks like a runtime-variable value."""
        if _UUID_RE.match(segment):
            return True
        if _NUMERIC_ID_RE.match(segment):
            return True
        if _HEX_ID_RE.match(segment):
            return True
        if _SLUG_WITH_DIGITS_RE.match(segment) and len(segment) > 8:
            return True
        # Base64-ish tokens (length >= 20, mixed alphanumeric).
        if len(segment) >= 20 and re.match(r"^[A-Za-z0-9_-]+$", segment):
            return True
        return False

    # ------------------------------------------------------------------
    # Endpoint matching
    # ------------------------------------------------------------------

    def _find_analogous_endpoints(
        self, pattern: str, original_url: str
    ) -> List[str]:
        """Find endpoints from the attack slate that match the same pattern.

        Two endpoints are *analogous* if they share the same generalised
        pattern but differ in at least one concrete segment.
        """
        slate_endpoints = self._read_slate_endpoints()
        if not slate_endpoints:
            return []

        original_parsed = urlparse(original_url)
        original_host = original_parsed.hostname or ""

        matches: list[str] = []
        for ep in slate_endpoints:
            ep_url = ep.get("url", "")
            if not ep_url:
                continue

            # Must be on the same host to be meaningfully analogous.
            ep_parsed = urlparse(ep_url)
            if (ep_parsed.hostname or "") != original_host:
                continue

            # Skip the exact original URL.
            if self._normalise_url(ep_url) == self._normalise_url(original_url):
                continue

            try:
                ep_pattern = self._extract_endpoint_pattern(ep_url)
            except Exception:
                continue

            if self._patterns_match(pattern, ep_pattern):
                matches.append(ep_url)

        return matches[:_MAX_PROPAGATED_TASKS]

    @staticmethod
    def _patterns_match(p1: str, p2: str) -> bool:
        """Check if two normalised patterns share the same skeleton.

        We compare segment-by-segment.  Two segments match if they are
        equal *or* at least one of them is ``{id}``.  This allows
        /api/{id}/orders to match /api/{id}/invoices — both share the
        /api/{id}/{resource} skeleton.

        For propagation we require that the *static* segments (i.e.
        those that are NOT ``{id}``) differ in at most one position.
        This prevents over-broad matching (e.g. /api/{id}/{id} matching
        literally everything).
        """
        segs1 = p1.split("/")
        segs2 = p2.split("/")

        if len(segs1) != len(segs2):
            return False

        static_diffs = 0
        for s1, s2 in zip(segs1, segs2):
            if s1 == s2:
                continue
            if s1 == "{id}" or s2 == "{id}":
                continue
            static_diffs += 1

        return static_diffs <= 1

    @staticmethod
    def _normalise_url(url: str) -> str:
        """Lowercase scheme+host, strip trailing slash, drop query/fragment."""
        parsed = urlparse(url)
        path = parsed.path.rstrip("/") or "/"
        return urlunparse(
            (parsed.scheme.lower(), (parsed.hostname or "").lower(), path, "", "", "")
        )

    # ------------------------------------------------------------------
    # Tested-set tracking
    # ------------------------------------------------------------------

    def _filter_already_tested(
        self, endpoints: List[str], vuln_type: str
    ) -> List[str]:
        """Filter out endpoints already tested for *vuln_type*."""
        if not self._redis:
            return endpoints

        key = _TESTED_SET_KEY.format(run_id=self.run_id)
        untested: list[str] = []
        try:
            pipe = self._redis.pipeline(transaction=False)
            members = [
                self._tested_member(ep, vuln_type) for ep in endpoints
            ]
            for m in members:
                pipe.sismember(key, m)
            results = pipe.execute()

            for ep, already in zip(endpoints, results):
                if not already:
                    untested.append(ep)
        except Exception:
            logger.warning(
                "vuln_propagator: Redis sismember pipeline failed, "
                "returning all endpoints unfiltered"
            )
            return endpoints

        return untested

    def _mark_tested(self, endpoint: str, vuln_type: str) -> None:
        """Record that *endpoint* has been tested for *vuln_type*."""
        if not self._redis:
            return
        key = _TESTED_SET_KEY.format(run_id=self.run_id)
        member = self._tested_member(endpoint, vuln_type)
        try:
            pipe = self._redis.pipeline(transaction=False)
            pipe.sadd(key, member)
            pipe.expire(key, 7200)  # 2h TTL — outlives most runs
            pipe.execute()
        except Exception:
            logger.debug("vuln_propagator: failed to mark tested: %s", member)

    def mark_batch_tested(
        self, endpoints: List[str], vuln_type: str
    ) -> None:
        """Bulk-mark multiple endpoints as tested (called by task executor)."""
        if not self._redis or not endpoints:
            return
        key = _TESTED_SET_KEY.format(run_id=self.run_id)
        try:
            pipe = self._redis.pipeline(transaction=False)
            for ep in endpoints:
                pipe.sadd(key, self._tested_member(ep, vuln_type))
            pipe.expire(key, 7200)
            pipe.execute()
        except Exception:
            logger.debug("vuln_propagator: batch mark_tested failed")

    @staticmethod
    def _tested_member(endpoint: str, vuln_type: str) -> str:
        parsed = urlparse(endpoint)
        path = parsed.path.rstrip("/") or "/"
        return f"{vuln_type}::{(parsed.hostname or '').lower()}::{path}"

    # ------------------------------------------------------------------
    # Task generation
    # ------------------------------------------------------------------

    def _generate_tasks(
        self, endpoints: List[str], finding: dict
    ) -> List[dict]:
        """Generate task dicts for untested endpoints.

        Each returned dict is designed to be consumed by the
        SwarmManager to insert a BROWSE_OPERATOR task into the
        ``swarm_tasks_v2`` table.
        """
        vuln_type = (finding.get("type") or "").lower().strip()
        technique = finding.get("technique", "")
        payload = finding.get("payload_used", "")
        severity = finding.get("severity", "MEDIUM")
        original_url = finding.get("url", "")

        tasks: list[dict] = []
        for ep in endpoints[: _MAX_PROPAGATED_TASKS]:
            goal = self._build_goal(ep, vuln_type, technique, payload, original_url)

            task = {
                "endpoint": ep,
                "vuln_type": vuln_type,
                "technique": technique,
                "payload": payload,
                "priority": _PROPAGATED_PRIORITY,
                "severity": severity,
                "source": "vuln_propagation",
                "original_finding_url": original_url,
                # Fields compatible with BROWSE_OPERATOR task creation:
                "task_type": "BROWSE_OPERATOR",
                "input_params": {
                    "start_url": ep,
                    "goal": goal,
                    "max_iterations": 25,
                    "propagated_from": original_url,
                    "propagated_vuln_type": vuln_type,
                    "propagated_technique": technique,
                    "propagated_payload": payload,
                },
            }
            tasks.append(task)

            # Pre-mark as tested so concurrent propagation calls
            # don't duplicate.
            self._mark_tested(ep, vuln_type)

        return tasks

    @staticmethod
    def _build_goal(
        endpoint: str,
        vuln_type: str,
        technique: str,
        payload: str,
        original_url: str,
    ) -> str:
        """Build a targeted testing goal for the browser agent."""
        vuln_label = vuln_type.upper().replace("_", " ")
        parts = [
            f"VULNERABILITY PROPAGATION: A {vuln_label} vulnerability was confirmed "
            f"on a sibling endpoint ({original_url}).",
            f"Test this endpoint ({endpoint}) for the same vulnerability class.",
        ]
        if technique:
            parts.append(f"The original was found using: {technique}.")
        if payload:
            # Truncate very long payloads to keep prompt size reasonable.
            safe_payload = payload[:500]
            parts.append(
                f"The payload that worked on the sibling: {safe_payload}"
            )
        parts.append(
            "Adapt the technique for this specific endpoint. "
            "Try variations if the exact payload does not work. "
            "Report any confirmed findings."
        )
        return "\n".join(parts)

    # ------------------------------------------------------------------
    # Attack slate access
    # ------------------------------------------------------------------

    def _read_slate_endpoints(self) -> List[dict]:
        """Read the ``endpoints`` field from the attack slate Redis hash."""
        if not self._redis:
            return []

        key = f"slate:{self.run_id}"
        try:
            raw = self._redis.hget(key, "endpoints")
            if not raw:
                return []
            endpoints = json.loads(raw)
            if not isinstance(endpoints, list):
                return []
            return endpoints
        except Exception:
            logger.warning(
                "vuln_propagator: failed to read attack slate for run %s",
                self.run_id,
            )
            return []

    # ------------------------------------------------------------------
    # Propagation logging
    # ------------------------------------------------------------------

    def _log_propagation(
        self,
        source_url: str,
        vuln_type: str,
        pattern: str,
        task_count: int,
    ) -> None:
        """Append a propagation event to the run's propagation log in Redis."""
        if not self._redis:
            return
        key = _PROPAGATION_LOG_KEY.format(run_id=self.run_id)
        entry = json.dumps({
            "source_url": source_url,
            "vuln_type": vuln_type,
            "pattern": pattern,
            "tasks_created": task_count,
        })
        try:
            pipe = self._redis.pipeline(transaction=False)
            pipe.rpush(key, entry)
            pipe.ltrim(key, -200, -1)  # Keep last 200 entries
            pipe.expire(key, 7200)
            pipe.execute()
        except Exception:
            logger.debug("vuln_propagator: failed to log propagation event")

    def get_propagation_stats(self) -> Dict[str, Any]:
        """Return summary stats for this run's propagation activity."""
        if not self._redis:
            return {"enabled": False}

        log_key = _PROPAGATION_LOG_KEY.format(run_id=self.run_id)
        tested_key = _TESTED_SET_KEY.format(run_id=self.run_id)
        try:
            pipe = self._redis.pipeline(transaction=False)
            pipe.llen(log_key)
            pipe.scard(tested_key)
            pipe.lrange(log_key, 0, -1)
            results = pipe.execute()

            events = results[0] or 0
            tested_count = results[1] or 0

            total_tasks = 0
            vuln_types_propagated: set[str] = set()
            for raw_entry in (results[2] or []):
                try:
                    entry = json.loads(raw_entry)
                    total_tasks += entry.get("tasks_created", 0)
                    vuln_types_propagated.add(entry.get("vuln_type", ""))
                except (json.JSONDecodeError, TypeError):
                    pass

            return {
                "enabled": True,
                "propagation_events": events,
                "total_tasks_created": total_tasks,
                "endpoints_tested": tested_count,
                "vuln_types_propagated": sorted(vuln_types_propagated - {""}),
            }
        except Exception:
            logger.debug("vuln_propagator: failed to read stats")
            return {"enabled": True, "error": "stats_unavailable"}
