"""
AttackSlate — shared orchestrator surface-awareness slate.

A single coherent Redis hash (`slate:{run_id}`) that the orchestrator compacts
every poll cycle and agents read each iteration.  Replaces fragmented Redis
stream consumption for surface awareness.

Hash fields:
  endpoints        — [{url, method, params, auth_required, discovered_by}]  (max 200)
  tech_stack       — {framework, server, language, ...}
  entry_points     — [{url, vuln_type, confidence, discovered_by}]          (max 50)
  findings_summary — [{severity, type, count}]
  coverage_map     — {endpoint: [technique_categories]}
  agent_status     — {agent_id: {specialty, endpoint, findings, last_seen}}
  waf_detected     — "true" / "false"
  waf_type         — string
  last_compacted   — ISO timestamp
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import text as sa_text

logger = logging.getLogger(__name__)

ATTACK_SLATE_ENABLED = os.getenv(
    "VEXT_ATTACK_SLATE_ENABLED", "false"
).lower() in ("true", "1", "yes")

_MAX_ENDPOINTS = 200
_MAX_ENTRY_POINTS = 50


class AttackSlate:
    """Compact, shared attack-surface slate backed by a Redis hash."""

    def __init__(self, run_id: str, redis_client=None):
        self.run_id = run_id
        self.redis = redis_client
        self.enabled = ATTACK_SLATE_ENABLED and self.redis is not None
        self._key = f"slate:{run_id}"
        self._last_endpoint_id = "0-0"
        self._last_vuln_id = "0-0"

    # ------------------------------------------------------------------
    # Orchestrator side — called every poll cycle
    # ------------------------------------------------------------------

    def compact(self, db) -> None:
        """Read discovery streams, merge into slate, update DB summaries."""
        if not self.enabled:
            return
        try:
            self._compact_inner(db)
        except Exception:
            logger.exception("attack_slate compact failed for run %s", self.run_id)

    def _compact_inner(self, db) -> None:
        # 1. Current slate from Redis (or empty)
        raw = self._hgetall()
        endpoints: List[dict] = json.loads(raw.get("endpoints", "[]"))
        tech_stack: dict = json.loads(raw.get("tech_stack", "{}"))
        entry_points: List[dict] = json.loads(raw.get("entry_points", "[]"))
        coverage_map: dict = json.loads(raw.get("coverage_map", "{}"))
        agent_status: dict = json.loads(raw.get("agent_status", "{}"))
        waf_detected: str = raw.get("waf_detected", "false")
        waf_type: str = raw.get("waf_type", "")

        # 2. Read endpoint discovery stream
        endpoints, tech_stack, waf_detected, waf_type = self._ingest_endpoints(
            endpoints, tech_stack, waf_detected, waf_type
        )

        # 3. Read vulnerability stream → entry points
        entry_points = self._ingest_vulnerabilities(entry_points)

        # 4. Heartbeats → agent_status
        agent_status = self._scan_heartbeats(agent_status)

        # 5. Findings summary from DB
        findings_summary = self._query_findings_summary(db)

        # 6. Build coverage map from endpoints + findings
        coverage_map = self._build_coverage_map(coverage_map, findings_summary)

        # 7. Cap lists
        endpoints = endpoints[:_MAX_ENDPOINTS]
        entry_points = entry_points[:_MAX_ENTRY_POINTS]

        # 8. Pipeline HSET via MULTI/EXEC
        now = datetime.now(timezone.utc).isoformat()
        mapping = {
            "endpoints": json.dumps(endpoints),
            "tech_stack": json.dumps(tech_stack),
            "entry_points": json.dumps(entry_points),
            "findings_summary": json.dumps(findings_summary),
            "coverage_map": json.dumps(coverage_map),
            "agent_status": json.dumps(agent_status),
            "waf_detected": waf_detected,
            "waf_type": waf_type,
            "last_compacted": now,
        }
        try:
            pipe = self.redis.pipeline(transaction=True)
            pipe.hset(self._key, mapping=mapping)
            pipe.expire(self._key, 3600)  # 1h TTL safety net
            pipe.execute()
        except Exception:
            logger.exception("attack_slate HSET pipeline failed")

    # ---- stream ingestion helpers ------------------------------------

    def _ingest_endpoints(
        self,
        endpoints: List[dict],
        tech_stack: dict,
        waf_detected: str,
        waf_type: str,
    ):
        stream_key = f"disc:{self.run_id}:endpoint"
        try:
            messages = self.redis.xrange(stream_key, min=self._last_endpoint_id, count=500)
        except Exception:
            logger.debug("xrange %s failed", stream_key)
            return endpoints, tech_stack, waf_detected, waf_type

        seen = {(ep.get("url"), ep.get("method")) for ep in endpoints}

        for msg_id, fields in messages:
            self._last_endpoint_id = msg_id
            data = self._decode_fields(fields)

            # endpoint record
            url = data.get("url", "")
            method = data.get("method", "GET")
            if url and (url, method) not in seen:
                seen.add((url, method))
                endpoints.append({
                    "url": url,
                    "method": method,
                    "params": data.get("params", ""),
                    "auth_required": data.get("auth_required", "false"),
                    "discovered_by": data.get("agent_id", ""),
                })

            # tech stack enrichment
            for key in ("framework", "server", "language", "os", "cdn"):
                val = data.get(key)
                if val and val not in ("", "unknown"):
                    tech_stack[key] = val

            # WAF detection
            if data.get("waf_detected") in ("true", "1"):
                waf_detected = "true"
                if data.get("waf_type"):
                    waf_type = data["waf_type"]

        return endpoints, tech_stack, waf_detected, waf_type

    def _ingest_vulnerabilities(self, entry_points: List[dict]) -> List[dict]:
        stream_key = f"disc:{self.run_id}:vulnerability"
        try:
            messages = self.redis.xrange(stream_key, min=self._last_vuln_id, count=200)
        except Exception:
            logger.debug("xrange %s failed", stream_key)
            return entry_points

        seen = {(ep.get("url"), ep.get("vuln_type")) for ep in entry_points}

        for msg_id, fields in messages:
            self._last_vuln_id = msg_id
            data = self._decode_fields(fields)
            url = data.get("url", "")
            vuln_type = data.get("vuln_type", data.get("type", ""))
            if url and vuln_type and (url, vuln_type) not in seen:
                seen.add((url, vuln_type))
                confidence = float(data.get("confidence", 0.5))
                entry_points.append({
                    "url": url,
                    "vuln_type": vuln_type,
                    "confidence": confidence,
                    "discovered_by": data.get("agent_id", ""),
                })

        # Sort by confidence descending
        entry_points.sort(key=lambda ep: ep.get("confidence", 0), reverse=True)
        return entry_points

    def _scan_heartbeats(self, agent_status: dict) -> dict:
        pattern = f"heartbeat:{self.run_id}:*"
        try:
            cursor = 0
            while True:
                cursor, keys = self.redis.scan(cursor=cursor, match=pattern, count=100)
                for key in keys:
                    key_str = key if isinstance(key, str) else key.decode("utf-8")
                    agent_id = key_str.rsplit(":", 1)[-1]
                    try:
                        hb = self.redis.hgetall(key_str)
                        hb = self._decode_fields(hb)
                        agent_status[agent_id] = {
                            "specialty": hb.get("specialty", ""),
                            "endpoint": hb.get("endpoint", ""),
                            "findings": int(hb.get("findings", 0)),
                            "last_seen": hb.get("last_seen", ""),
                        }
                    except Exception:
                        pass
                if cursor == 0:
                    break
        except Exception:
            logger.debug("heartbeat scan failed for run %s", self.run_id)
        return agent_status

    def _query_findings_summary(self, db) -> List[dict]:
        try:
            result = db.execute(
                sa_text(
                    "SELECT CAST(severity AS TEXT), CAST(category AS TEXT), COUNT(*) "
                    "FROM findings WHERE run_id = :rid "
                    "GROUP BY 1, 2"
                ),
                {"rid": self.run_id},
            )
            return [
                {"severity": row[0], "type": row[1], "count": row[2]}
                for row in result.fetchall()
            ]
        except Exception:
            logger.debug("findings summary query failed for run %s", self.run_id)
            db.rollback()
            return []

    def _build_coverage_map(
        self, coverage_map: dict, findings_summary: List[dict]
    ) -> dict:
        # Tally technique categories per finding type for rough coverage
        for f in findings_summary:
            ftype = f.get("type", "unknown")
            if ftype not in coverage_map:
                coverage_map[ftype] = []
            if ftype not in coverage_map[ftype]:
                coverage_map.setdefault(ftype, [])
        return coverage_map

    # ------------------------------------------------------------------
    # Agent side
    # ------------------------------------------------------------------

    def read(self) -> Dict:
        """HGETALL and parse each field from JSON. Returns {} if disabled."""
        if not self.enabled:
            return {}
        try:
            raw = self._hgetall()
            if not raw:
                return {}
            result: Dict[str, Any] = {}
            json_fields = (
                "endpoints", "tech_stack", "entry_points",
                "findings_summary", "coverage_map", "agent_status",
            )
            for field in json_fields:
                val = raw.get(field)
                if val:
                    try:
                        result[field] = json.loads(val)
                    except (json.JSONDecodeError, TypeError):
                        result[field] = val
            for field in ("waf_detected", "waf_type", "last_compacted"):
                if field in raw:
                    result[field] = raw[field]
            return result
        except Exception:
            logger.debug("attack_slate read failed for run %s", self.run_id)
            return {}

    def contribute(self, field: str, data: Any) -> None:
        """Agent writes a sub-field atomically via HSET. Merges list fields."""
        if not self.enabled:
            return
        try:
            list_fields = ("endpoints", "entry_points")
            if field in list_fields and isinstance(data, (list, dict)):
                existing_raw = self.redis.hget(self._key, field)
                existing = json.loads(existing_raw) if existing_raw else []
                if isinstance(data, list):
                    existing.extend(data)
                else:
                    existing.append(data)
                cap = _MAX_ENDPOINTS if field == "endpoints" else _MAX_ENTRY_POINTS
                existing = existing[:cap]
                self.redis.hset(self._key, field, json.dumps(existing))
            elif isinstance(data, (dict, list)):
                self.redis.hset(self._key, field, json.dumps(data))
            else:
                self.redis.hset(self._key, field, str(data))
        except Exception:
            logger.debug("attack_slate contribute(%s) failed", field)

    def cleanup(self) -> None:
        """Delete the slate key."""
        if not self.enabled:
            return
        try:
            self.redis.delete(self._key)
        except Exception:
            logger.debug("attack_slate cleanup failed for run %s", self.run_id)

    # ------------------------------------------------------------------
    # Prompt formatting
    # ------------------------------------------------------------------

    def format_for_prompt(self, max_chars: int = 2048) -> str:
        """Format slate as compact text for LLM context injection."""
        slate = self.read()
        if not slate:
            return ""

        endpoints = slate.get("endpoints", [])
        findings = slate.get("findings_summary", [])
        tech = slate.get("tech_stack", {})
        entry_pts = slate.get("entry_points", [])
        coverage = slate.get("coverage_map", {})
        waf = slate.get("waf_type", "") if slate.get("waf_detected") == "true" else "none"

        total_findings = sum(f.get("count", 0) for f in findings)

        lines: List[str] = []
        lines.append(
            f"ATTACK SURFACE ({len(endpoints)} endpoints, {total_findings} findings):"
        )

        # Tech + WAF
        tech_parts = [v for k, v in tech.items() if v]
        tech_str = ", ".join(tech_parts[:4]) if tech_parts else "unknown"
        lines.append(f"Tech: {tech_str}  WAF: {waf}")

        # Entry points (top 10)
        if entry_pts:
            ep_strs = []
            for ep in entry_pts[:10]:
                url = ep.get("url", "?")
                # Shorten URL to path only
                if "://" in url:
                    url = "/" + url.split("://", 1)[1].split("/", 1)[-1]
                vt = ep.get("vuln_type", "?")
                conf = ep.get("confidence", 0)
                ep_strs.append(f"{url} ({vt}, {conf:.1f})")
            lines.append("Entry points: " + ", ".join(ep_strs))

        # Coverage gaps — endpoints with 0 or 1 technique
        if coverage and endpoints:
            gaps = []
            for ep in endpoints[:50]:
                url = ep.get("url", "")
                path = url
                if "://" in url:
                    path = "/" + url.split("://", 1)[1].split("/", 1)[-1]
                techniques = coverage.get(path, [])
                if len(techniques) <= 1:
                    gaps.append(f"{path} ({len(techniques)} techniques)")
            if gaps:
                lines.append("Coverage gaps: " + ", ".join(gaps[:8]))

        # Findings breakdown
        if findings:
            f_strs = [
                f"{f['severity']}:{f['type']}({f['count']})"
                for f in sorted(findings, key=lambda x: x.get("count", 0), reverse=True)[:6]
            ]
            lines.append("Findings: " + ", ".join(f_strs))

        text = "\n".join(lines)
        if len(text) > max_chars:
            text = text[:max_chars - 3] + "..."
        return text

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _hgetall(self) -> Dict[str, str]:
        """Wrapper around HGETALL that decodes bytes keys/values."""
        raw = self.redis.hgetall(self._key)
        if not raw:
            return {}
        decoded: Dict[str, str] = {}
        for k, v in raw.items():
            key = k if isinstance(k, str) else k.decode("utf-8")
            val = v if isinstance(v, str) else v.decode("utf-8")
            decoded[key] = val
        return decoded

    @staticmethod
    def _decode_fields(fields: dict) -> dict:
        """Decode bytes in a Redis hash to str."""
        if not fields:
            return {}
        return {
            (k if isinstance(k, str) else k.decode("utf-8")):
            (v if isinstance(v, str) else v.decode("utf-8"))
            for k, v in fields.items()
        }
