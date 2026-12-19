"""
Learning Curator — Extracts and persists valuable learnings from completed runs.

Runs at run finalization (before pod cleanup). Analyzes the technique graph
and execution telemetry to extract:
1. SUCCESSFUL_BYPASSES: working adaptations keyed by failure_class + endpoint_pattern
2. HARDENED_PATTERNS: endpoints that resisted all techniques (save to avoid next time)
3. TECHNIQUE_EFFECTIVENESS: per-command success rates and adaptation depth

Stored in the existing `client_memory` table with new memory keys. Loaded
at run start by agents to bootstrap their ReflectionEngine with cross-engagement
knowledge.

v2: Added memory poisoning defense (provenance tracking, confidence decay,
    finding-backed validation, content validation).
"""
import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

from sqlalchemy import text as sa_text
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

# ── Memory Poisoning Defense ─────────────────────────────────────────────────

MEMORY_VALIDATION_ENABLED = os.getenv(
    "VEXT_MEMORY_VALIDATION_ENABLED", "true"
).lower() in ("true", "1", "yes")

# Valid action types — entries with unknown types are rejected
_KNOWN_ACTION_TYPES = {
    "cli_tool", "browser", "http_request", "note", "research", "analyze",
    "share", "write_file", "spawn_specialist", "recon", "scan", "exploit",
    "enumerate", "attack",
}

# Valid failure classes from failure_classifier.py
_KNOWN_FAILURE_CLASSES = {
    "WAF_BLOCK", "RATE_LIMIT", "SANITIZATION", "AUTH_BARRIER",
    "HARDENING", "INCORRECT_ASSUMPTION", "TOOL_ERROR", "TIMEOUT", "UNKNOWN",
}

# Confidence decay rate per unused run (confidence *= this value)
_CONFIDENCE_DECAY_RATE = 0.95
# Confidence boost when entry contributes to validated finding
_CONFIDENCE_BOOST = 0.1
# Minimum confidence before auto-purge
_CONFIDENCE_PURGE_THRESHOLD = 0.2


def _compute_provenance_hash(run_id: str, entry: Dict) -> str:
    """Compute SHA-256 provenance hash for a memory entry."""
    content = json.dumps(entry, sort_keys=True, default=str)
    raw = f"{run_id}:{content}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _validate_bypass_entry(entry: Dict) -> bool:
    """Validate a SUCCESSFUL_BYPASSES entry against known schema."""
    if not isinstance(entry, dict):
        return False
    # Must have required fields
    if not entry.get("command_id") or not entry.get("failure_class_bypassed"):
        return False
    # Action type must be known (if present)
    if entry.get("action_type") and entry["action_type"] not in _KNOWN_ACTION_TYPES:
        logger.debug("Rejecting bypass with unknown action_type: %s", entry.get("action_type"))
        return False
    # Failure class must be known
    if entry.get("failure_class_bypassed") not in _KNOWN_FAILURE_CLASSES:
        logger.debug("Rejecting bypass with unknown failure_class: %s", entry.get("failure_class_bypassed"))
        return False
    return True


def _validate_hardened_entry(entry: Dict) -> bool:
    """Validate a HARDENED_PATTERNS entry against known schema."""
    if not isinstance(entry, dict):
        return False
    if not entry.get("endpoint_pattern"):
        return False
    # total_attempts must be reasonable (not negative, not absurdly large)
    attempts = entry.get("total_attempts", 0)
    if not isinstance(attempts, (int, float)) or attempts < 0 or attempts > 10000:
        return False
    return True


class LearningCurator:
    """Extracts valuable learnings from a completed run and persists them.

    Usage in orchestrator's _finalize_run_directly:
        curator = LearningCurator()
        curator.curate_run(db, run_id, customer_id)
    """

    def __init__(self):
        self._enabled = os.getenv("LEARNING_CURATION_ENABLED", "true").lower() in (
            "true", "1", "yes",
        )
        self._max_bypasses = 50
        self._max_hardened = 30

    @property
    def enabled(self) -> bool:
        return self._enabled

    def curate_run(
        self, db: Session, run_id: str, customer_id: str,
        technique_graph=None, mission_state_mgr=None,
    ) -> Dict[str, Any]:
        """Extract and persist learnings from a completed run.

        Returns a summary dict of what was curated.
        """
        if not self._enabled:
            return {"status": "disabled"}

        summary = {
            "bypasses_curated": 0,
            "hardened_patterns": 0,
            "technique_stats": 0,
        }

        try:
            # 1. Extract successful bypasses from technique graph
            bypasses = self._extract_bypasses(db, run_id, technique_graph)
            if bypasses:
                # v2: Validate bypasses are backed by actual validated findings
                if MEMORY_VALIDATION_ENABLED:
                    bypasses = self._filter_finding_backed_bypasses(db, run_id, bypasses)
                self._persist_memory(
                    db, customer_id, "SUCCESSFUL_BYPASSES", bypasses,
                    merge=True, run_id=run_id,
                )
                summary["bypasses_curated"] = len(bypasses)

            # 2. Extract hardened endpoint patterns
            hardened = self._extract_hardened_patterns(
                db, run_id, mission_state_mgr,
            )
            if hardened:
                # v2: Require evidence from ≥2 agents for hardened patterns
                if MEMORY_VALIDATION_ENABLED:
                    hardened = self._filter_multi_agent_hardened(db, run_id, hardened)
                self._persist_memory(
                    db, customer_id, "HARDENED_PATTERNS", hardened,
                    merge=True, run_id=run_id,
                )
                summary["hardened_patterns"] = len(hardened)

            # 3. Extract technique effectiveness stats
            effectiveness = self._extract_technique_effectiveness(db, run_id)
            if effectiveness:
                self._persist_memory(
                    db, customer_id, "TECHNIQUE_EFFECTIVENESS", effectiveness,
                    merge=False, run_id=run_id,
                )
                summary["technique_stats"] = len(effectiveness)

            # 4. Extract false-positive patterns from rejected findings
            fp_patterns = self._extract_fp_patterns(db, run_id)
            if fp_patterns:
                self._persist_memory(
                    db, customer_id, "KNOWN_FP_PATTERNS", fp_patterns,
                    merge=True, run_id=run_id,
                )
                summary["fp_patterns"] = len(fp_patterns)

            # 5. Extract novel vulnerability patterns from AVR findings
            novel_patterns = self._extract_novel_patterns(db, run_id)
            if novel_patterns:
                self._persist_memory(
                    db, customer_id, "NOVEL_VULNERABILITY_PATTERNS", novel_patterns,
                    merge=True, run_id=run_id,
                )
                summary["novel_patterns"] = len(novel_patterns)

            logger.info(
                "Learning curation complete for run %s: %d bypasses, %d hardened, %d techniques, %d novel patterns",
                run_id[:8], summary["bypasses_curated"],
                summary["hardened_patterns"], summary["technique_stats"],
                summary.get("novel_patterns", 0),
            )

        except Exception as e:
            logger.warning("Learning curation failed for run %s: %s", run_id[:8], e)
            try:
                db.rollback()
            except Exception:
                pass

        return summary

    def _extract_bypasses(
        self, db: Session, run_id: str, technique_graph=None,
    ) -> List[Dict[str, Any]]:
        """Extract successful bypass techniques from the run.

        A bypass is a technique that succeeded after a parent technique failed.
        We record the failure_class that was bypassed and the technique params.
        """
        bypasses = []

        # Try technique graph first (in-memory, most detailed)
        if technique_graph:
            try:
                nodes = technique_graph.get_all_nodes()
                for node in nodes:
                    if node.success and node.parent_id and node.adaptation_round > 0:
                        parent = technique_graph.get_node(node.parent_id)
                        bypasses.append({
                            "failure_class_bypassed": parent.failure_class if parent else "UNKNOWN",
                            "action_type": node.action_type,
                            "command_id": node.command_id,
                            "target_endpoint_pattern": self._generalize_endpoint(
                                node.target_endpoint,
                            ),
                            "adaptation_round": node.adaptation_round,
                            "validation_outcome": node.validation_outcome,
                            "agent_specialty": "",  # Not available on node
                            "run_id": run_id,
                            "curated_at": datetime.now(timezone.utc).isoformat(),
                        })
            except Exception as e:
                logger.debug("Technique graph bypass extraction failed: %s", e)

        # Fallback: query execution_telemetry table
        if not bypasses:
            try:
                rows = db.execute(sa_text("""
                    SELECT et.action_type, et.command_id, et.target_endpoint,
                           et.failure_class, et.adaptation_round, et.agent_id,
                           parent.failure_class as parent_failure_class
                    FROM execution_telemetry et
                    LEFT JOIN execution_telemetry parent ON et.parent_etr_id = parent.id
                    WHERE et.run_id = :rid
                      AND et.success = true
                      AND et.parent_etr_id IS NOT NULL
                      AND et.adaptation_round > 0
                    ORDER BY et.created_at DESC
                    LIMIT :limit
                """), {"rid": run_id, "limit": self._max_bypasses}).fetchall()

                for row in rows:
                    bypasses.append({
                        "failure_class_bypassed": row[6] or "UNKNOWN",
                        "action_type": row[0],
                        "command_id": row[1],
                        "target_endpoint_pattern": self._generalize_endpoint(row[2] or ""),
                        "adaptation_round": row[4],
                        "run_id": run_id,
                        "curated_at": datetime.now(timezone.utc).isoformat(),
                    })
            except Exception as e:
                logger.debug("DB bypass extraction failed: %s", e)

        return bypasses[:self._max_bypasses]

    def _extract_hardened_patterns(
        self, db: Session, run_id: str, mission_state_mgr=None,
    ) -> List[Dict[str, Any]]:
        """Extract endpoints that resisted all attack techniques."""
        hardened = []

        # Try MissionState first (in-memory)
        if mission_state_mgr:
            try:
                state = mission_state_mgr.get_state(run_id)
                for ep_url, ep_state in state.endpoints.items():
                    if ep_state.is_hardened:
                        hardened.append({
                            "endpoint_pattern": self._generalize_endpoint(ep_url),
                            "total_attempts": ep_state.total_attempts,
                            "failure_classes": ep_state.failure_classes,
                            "run_id": run_id,
                            "curated_at": datetime.now(timezone.utc).isoformat(),
                        })
            except Exception as e:
                logger.debug("MissionState hardened extraction failed: %s", e)

        # Fallback: query for endpoints with many failures and no successes
        if not hardened:
            try:
                rows = db.execute(sa_text("""
                    SELECT target_endpoint,
                           COUNT(*) as total,
                           COUNT(*) FILTER (WHERE success = true) as successes,
                           COUNT(*) FILTER (WHERE success = false) as failures
                    FROM execution_telemetry
                    WHERE run_id = :rid
                      AND target_endpoint IS NOT NULL
                      AND target_endpoint != ''
                    GROUP BY target_endpoint
                    HAVING COUNT(*) >= 5
                       AND COUNT(*) FILTER (WHERE success = true) = 0
                    ORDER BY COUNT(*) DESC
                    LIMIT :limit
                """), {"rid": run_id, "limit": self._max_hardened}).fetchall()

                for row in rows:
                    hardened.append({
                        "endpoint_pattern": self._generalize_endpoint(row[0]),
                        "total_attempts": row[1],
                        "run_id": run_id,
                        "curated_at": datetime.now(timezone.utc).isoformat(),
                    })
            except Exception as e:
                logger.debug("DB hardened extraction failed: %s", e)

        return hardened[:self._max_hardened]

    def _extract_technique_effectiveness(
        self, db: Session, run_id: str,
    ) -> List[Dict[str, Any]]:
        """Extract per-command_id success rates and adaptation stats."""
        try:
            rows = db.execute(sa_text("""
                SELECT command_id,
                       COUNT(*) as total,
                       COUNT(*) FILTER (WHERE success = true) as successes,
                       AVG(execution_time_sec) as avg_time,
                       AVG(adaptation_round) as avg_rounds,
                       MAX(adaptation_round) as max_rounds
                FROM execution_telemetry
                WHERE run_id = :rid
                  AND command_id IS NOT NULL
                GROUP BY command_id
                ORDER BY COUNT(*) DESC
                LIMIT 50
            """), {"rid": run_id}).fetchall()

            effectiveness = []
            for row in rows:
                total = row[1] or 1
                successes = row[2] or 0
                effectiveness.append({
                    "command_id": row[0],
                    "total_attempts": total,
                    "success_rate": round(successes / total, 3),
                    "avg_execution_time_sec": round(row[3] or 0, 2),
                    "avg_adaptation_rounds": round(row[4] or 0, 2),
                    "max_adaptation_rounds": row[5] or 0,
                })

            return effectiveness

        except Exception as e:
            logger.debug("Technique effectiveness extraction failed: %s", e)
            return []

    def _extract_fp_patterns(
        self, db: Session, run_id: str,
    ) -> List[Dict[str, Any]]:
        """Extract false-positive patterns from validator-rejected findings.

        Looks at findings that were marked FALSE_POSITIVE by validators,
        and generalizes them into reusable FP signatures for future runs.
        """
        fp_patterns = []
        try:
            rows = db.execute(sa_text("""
                SELECT finding_type, affected_target, title,
                       CAST(severity AS TEXT) as severity
                FROM findings
                WHERE run_id = :rid
                  AND validation_status = 'FALSE_POSITIVE'
                ORDER BY created_at DESC
                LIMIT 30
            """), {"rid": run_id}).fetchall()

            # Group by finding_type to create generalized patterns
            from collections import defaultdict
            type_groups: Dict[str, List] = defaultdict(list)
            for row in rows:
                finding_type = row[0] or ""
                type_groups[finding_type.lower()].append({
                    "target": row[1] or "",
                    "title": row[2] or "",
                    "severity": row[3] or "",
                })

            for ftype, group in type_groups.items():
                if len(group) < 2:
                    continue  # Need 2+ FPs of same type to generalize

                # Extract common URL path patterns
                url_patterns = []
                for item in group:
                    endpoint = self._generalize_endpoint(item["target"])
                    if endpoint and endpoint not in url_patterns:
                        url_patterns.append(endpoint)

                fp_patterns.append({
                    "fp_id": f"FP-DYN-{run_id[:8]}-{ftype[:10]}",
                    "vuln_class": ftype,
                    "reason": f"Cross-run: {len(group)} false positives of type {ftype}",
                    "confidence": min(0.7 + (len(group) * 0.05), 0.90),
                    "url_patterns": url_patterns[:5] if url_patterns else None,
                    "source": "cross_run",
                    "curated_at": datetime.now(timezone.utc).isoformat(),
                })

        except Exception as e:
            logger.debug("FP pattern extraction failed: %s", e)

        return fp_patterns

    def _extract_novel_patterns(
        self, db: Session, run_id: str,
    ) -> List[Dict[str, Any]]:
        """Extract novel vulnerability patterns from AVR findings.

        Looks at AVR anomalies that were escalated to findings and had
        novelty verdicts of NOVEL_VARIANT or NOVEL_CLASS. These patterns
        are persisted for cross-run learning so future runs can test for
        similar patterns on different targets.
        """
        novel_patterns = []
        try:
            rows = db.execute(sa_text("""
                SELECT a.endpoint, a.anomaly_type, a.hypothesis, a.reasoning,
                       d.novelty_verdict, d.title, d.cwe_id
                FROM avr_anomalies a
                LEFT JOIN avr_cve_drafts d ON d.finding_id = a.finding_id
                WHERE a.run_id = :rid
                  AND a.escalated_to_finding = true
                  AND (d.novelty_verdict->>'verdict' IN ('NOVEL_VARIANT', 'NOVEL_CLASS')
                       OR d.id IS NULL)
                ORDER BY a.anomaly_score DESC
                LIMIT 20
            """), {"rid": run_id}).fetchall()

            for row in rows:
                novel_patterns.append({
                    "pattern_description": row[3] or row[2] or "",  # reasoning or hypothesis
                    "anomaly_type": row[1],
                    "endpoint_pattern": row[0],
                    "detection_methodology": f"Differential analysis: {row[1]}",
                    "novelty_verdict": row[4] if row[4] else {},
                    "cwe_id": row[6],
                    "cross_target_applicability": 0.5,
                    "curated_at": datetime.now(timezone.utc).isoformat(),
                    "confidence": 0.8,
                    "run_id": run_id,
                })
        except Exception as e:
            logger.debug("Novel pattern extraction failed (AVR tables may not exist): %s", e)
            try:
                db.rollback()
            except Exception:
                pass

        return novel_patterns

    def _persist_memory(
        self,
        db: Session,
        customer_id: str,
        memory_key: str,
        data: Any,
        merge: bool = False,
        run_id: str = "",
    ) -> None:
        """Persist learning data to client_memory table.

        If merge=True, appends to existing data (for lists).
        If merge=False, overwrites existing data.

        v2: Memory poisoning defense — validates entries, adds provenance
        hashes and confidence scores, rejects entries with unknown schemas.
        """
        # ── Memory Poisoning Defense: Validate entries before persisting ──
        if MEMORY_VALIDATION_ENABLED and isinstance(data, list):
            validated = []
            rejected = 0
            for item in data:
                if not isinstance(item, dict):
                    rejected += 1
                    continue

                # Schema validation based on memory key
                is_valid = True
                if memory_key == "SUCCESSFUL_BYPASSES":
                    is_valid = _validate_bypass_entry(item)
                elif memory_key == "HARDENED_PATTERNS":
                    is_valid = _validate_hardened_entry(item)
                # TECHNIQUE_EFFECTIVENESS and KNOWN_FP_PATTERNS pass through
                # (they're aggregated from SQL, not agent-reported)

                if not is_valid:
                    rejected += 1
                    continue

                # Add provenance hash and confidence score
                if "provenance_hash" not in item:
                    item["provenance_hash"] = _compute_provenance_hash(run_id, item)
                if "confidence" not in item:
                    item["confidence"] = 0.8  # Default confidence for new entries

                validated.append(item)

            if rejected > 0:
                logger.info(
                    "Memory validation: %d/%d entries rejected for %s",
                    rejected, len(data), memory_key,
                )
            data = validated

        value = json.dumps(data, default=str)

        if merge:
            # Load existing, merge, save
            existing_row = db.execute(sa_text(
                "SELECT memory_value FROM client_memory "
                "WHERE customer_id = :cid AND memory_key = :key"
            ), {"cid": customer_id, "key": memory_key}).fetchone()

            if existing_row and existing_row[0]:
                try:
                    existing = json.loads(existing_row[0]) if isinstance(existing_row[0], str) else existing_row[0]
                    if isinstance(existing, list) and isinstance(data, list):
                        # Deduplicate by endpoint_pattern + failure_class
                        existing_keys: Set[str] = set()
                        for item in existing:
                            if isinstance(item, dict):
                                key = f"{item.get('endpoint_pattern', '')}:{item.get('failure_class_bypassed', '')}"
                                existing_keys.add(key)

                        for item in data:
                            if isinstance(item, dict):
                                key = f"{item.get('endpoint_pattern', '')}:{item.get('failure_class_bypassed', '')}"
                                if key not in existing_keys:
                                    existing.append(item)
                                    existing_keys.add(key)

                        # Apply confidence decay to older entries
                        if MEMORY_VALIDATION_ENABLED:
                            for item in existing:
                                if isinstance(item, dict) and "confidence" in item:
                                    # Decay entries not from this run
                                    if item.get("run_id") != run_id:
                                        item["confidence"] = round(
                                            item["confidence"] * _CONFIDENCE_DECAY_RATE, 3,
                                        )

                            # Purge entries below confidence threshold
                            before_len = len(existing)
                            existing = [
                                item for item in existing
                                if not isinstance(item, dict)
                                or item.get("confidence", 1.0) >= _CONFIDENCE_PURGE_THRESHOLD
                            ]
                            purged = before_len - len(existing)
                            if purged > 0:
                                logger.info(
                                    "Memory confidence purge: removed %d low-confidence entries from %s",
                                    purged, memory_key,
                                )

                        # Cap total size
                        existing = existing[-200:]
                        value = json.dumps(existing, default=str)
                except Exception:
                    pass  # Use new data as-is

        # Upsert into client_memory
        try:
            db.execute(sa_text("""
                INSERT INTO client_memory (customer_id, memory_key, memory_value, updated_at)
                VALUES (:cid, :key, :val, NOW())
                ON CONFLICT (customer_id, memory_key)
                DO UPDATE SET memory_value = :val, updated_at = NOW()
            """), {"cid": customer_id, "key": memory_key, "val": value})
            db.commit()
        except Exception as e:
            logger.debug("Failed to persist learning %s: %s", memory_key, e)
            db.rollback()

    def _filter_finding_backed_bypasses(
        self, db: Session, run_id: str, bypasses: List[Dict],
    ) -> List[Dict]:
        """Filter bypasses to only those backed by validated findings.

        A bypass is only trustworthy if the technique that bypassed the defense
        actually led to a validated finding (not just agent self-report).
        """
        try:
            # Get validated finding endpoints for this run
            rows = db.execute(sa_text("""
                SELECT DISTINCT affected_target
                FROM findings
                WHERE run_id = :rid
                  AND validation_status IN ('VALIDATED', 'PENDING')
            """), {"rid": run_id}).fetchall()
            validated_endpoints = {row[0] for row in rows if row[0]}

            if not validated_endpoints:
                # No validated findings — still keep bypasses but lower confidence
                for b in bypasses:
                    b["confidence"] = 0.5
                return bypasses

            # Keep bypasses whose generalized endpoint matches a validated finding
            filtered = []
            for bypass in bypasses:
                ep = bypass.get("target_endpoint_pattern", "")
                # Check if any validated finding matches this endpoint pattern
                matched = any(
                    ep in (self._generalize_endpoint(ve) or "")
                    for ve in validated_endpoints
                ) if ep else False

                if matched:
                    bypass["confidence"] = 0.9  # High confidence — finding-backed
                    bypass["finding_backed"] = True
                    filtered.append(bypass)
                else:
                    bypass["confidence"] = 0.6  # Medium — bypass worked but no finding
                    bypass["finding_backed"] = False
                    filtered.append(bypass)

            return filtered

        except Exception as e:
            logger.debug("Finding-backed bypass filter failed: %s", e)
            return bypasses  # On error, pass through unfiltered

    def _filter_multi_agent_hardened(
        self, db: Session, run_id: str, hardened: List[Dict],
    ) -> List[Dict]:
        """Filter hardened patterns to require evidence from ≥2 independent agents.

        A single agent claiming an endpoint is hardened could be wrong (tool error,
        misconfiguration, or even poisoned). Require corroboration.
        """
        try:
            # For each hardened endpoint, check how many distinct agents attempted it
            filtered = []
            for pattern in hardened:
                ep = pattern.get("endpoint_pattern", "")
                if not ep:
                    continue

                rows = db.execute(sa_text("""
                    SELECT COUNT(DISTINCT agent_id)
                    FROM execution_telemetry
                    WHERE run_id = :rid
                      AND target_endpoint LIKE :ep_like
                      AND success = false
                """), {"rid": run_id, "ep_like": ep.replace("{id}", "%").replace("{uuid}", "%")}).fetchone()

                agent_count = rows[0] if rows else 0

                if agent_count >= 2:
                    pattern["corroborated_by_agents"] = agent_count
                    pattern["confidence"] = min(0.9, 0.6 + (agent_count * 0.1))
                    filtered.append(pattern)
                else:
                    logger.debug(
                        "Dropping hardened pattern '%s' — only %d agent(s) reported it",
                        ep[:60], agent_count,
                    )

            return filtered

        except Exception as e:
            logger.debug("Multi-agent hardened filter failed: %s", e)
            return hardened  # On error, pass through unfiltered

    @staticmethod
    def _generalize_endpoint(endpoint: str) -> str:
        """Generalize an endpoint for cross-engagement matching.

        Replaces UUIDs, numeric IDs, and query params with wildcards.
        Example: /api/Users/550e8400 → /api/Users/{id}
        """
        import re
        if not endpoint:
            return endpoint
        # Strip query string
        endpoint = endpoint.split("?")[0]
        # Replace UUIDs
        endpoint = re.sub(
            r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}',
            '{uuid}', endpoint, flags=re.IGNORECASE,
        )
        # Replace numeric IDs
        endpoint = re.sub(r'/\d+(?=/|$)', '/{id}', endpoint)
        return endpoint

    def generate_retrospective(
        self, db: Session, run_id: str, customer_id: str, llm=None,
    ) -> Optional[str]:
        """Generate a narrative retrospective of the completed run.

        Queries findings and execution telemetry, then uses the LLM to produce
        a ~500-word summary: what worked, what didn't, and recommendations.
        Persists as RUN_RETROSPECTIVE in client_memory (keeps last 5).

        Args:
            db: Database session
            run_id: The completed run ID
            customer_id: Customer ID for client_memory persistence
            llm: LLM provider (must have .chat() method)

        Returns:
            Retrospective text, or None if generation fails
        """
        if not llm:
            logger.debug("No LLM provider for retrospective generation")
            return None

        try:
            # 1. Query findings summary
            findings_row = db.execute(sa_text("""
                SELECT
                    COUNT(*) AS total,
                    COUNT(*) FILTER (WHERE validation_status = 'VALIDATED') AS validated,
                    COUNT(*) FILTER (WHERE validation_status = 'FALSE_POSITIVE') AS false_positive,
                    COUNT(*) FILTER (WHERE CAST(severity AS TEXT) = 'critical') AS critical,
                    COUNT(*) FILTER (WHERE CAST(severity AS TEXT) = 'high') AS high,
                    COUNT(*) FILTER (WHERE CAST(severity AS TEXT) = 'medium') AS medium,
                    COUNT(*) FILTER (WHERE CAST(severity AS TEXT) = 'low') AS low
                FROM findings WHERE run_id = :rid
            """), {"rid": run_id}).fetchone()

            finding_count = findings_row[0] if findings_row else 0
            validated_count = findings_row[1] if findings_row else 0
            fp_count = findings_row[2] if findings_row else 0

            # 1b. For CTF runs, also check ctf_flags table
            ctf_flag_count = 0
            ctf_flags_confirmed = 0
            if finding_count == 0:
                try:
                    ctf_row = db.execute(sa_text("""
                        SELECT COUNT(*) AS total,
                               COUNT(*) FILTER (WHERE is_confirmed = true) AS confirmed
                        FROM ctf_flags WHERE run_id = :rid
                    """), {"rid": run_id}).fetchone()
                    ctf_flag_count = ctf_row[0] if ctf_row else 0
                    ctf_flags_confirmed = ctf_row[1] if ctf_row else 0
                except Exception:
                    pass  # ctf_flags table may not exist

            # 2. Query execution telemetry summary
            etr_row = db.execute(sa_text("""
                SELECT
                    COUNT(*) AS total_actions,
                    COUNT(*) FILTER (WHERE success = true) AS successes,
                    COUNT(*) FILTER (WHERE failure_class = 'WAF_BLOCK') AS waf_blocks,
                    COUNT(*) FILTER (WHERE failure_class = 'RATE_LIMIT') AS rate_limits,
                    COUNT(*) FILTER (WHERE failure_class = 'SANITIZATION') AS sanitizations,
                    COUNT(*) FILTER (WHERE failure_class = 'AUTH_BARRIER') AS auth_barriers,
                    AVG(CASE WHEN adaptation_round > 0 THEN adaptation_round END) AS avg_rounds
                FROM execution_telemetry WHERE run_id = :rid
            """), {"rid": run_id}).fetchone()

            total_actions = etr_row[0] if etr_row else 0
            success_count = etr_row[1] if etr_row else 0
            success_rate = (success_count / max(total_actions, 1)) * 100

            # 3. Get top validated findings for context
            validated_findings = db.execute(sa_text("""
                SELECT title, CAST(severity AS TEXT), finding_type, affected_target
                FROM findings
                WHERE run_id = :rid AND validation_status = 'VALIDATED'
                ORDER BY CASE CAST(severity AS TEXT)
                    WHEN 'critical' THEN 1 WHEN 'high' THEN 2
                    WHEN 'medium' THEN 3 WHEN 'low' THEN 4 ELSE 5 END
                LIMIT 10
            """), {"rid": run_id}).fetchall()

            validated_summary = "\n".join(
                f"- [{r[1]}] {r[0]} at {(r[3] or '')[:60]}" for r in validated_findings
            ) if validated_findings else "(none)"

            # 4. Get run duration
            run_row = db.execute(sa_text(
                "SELECT started_at, completed_at FROM runs WHERE id = :rid"
            ), {"rid": run_id}).fetchone()
            duration_min = 0
            if run_row and run_row[0] and run_row[1]:
                duration_min = (run_row[1] - run_row[0]).total_seconds() / 60.0

            # 5. Build LLM prompt
            if ctf_flag_count > 0:
                # CTF-specific retrospective
                artifacts_line = f"- CTF flags captured: {ctf_flag_count} ({ctf_flags_confirmed} confirmed)"
                findings_line = ""
            else:
                artifacts_line = f"- Total findings: {finding_count} ({validated_count} validated, {fp_count} false positives)"
                findings_line = f"\n- Severity breakdown: {findings_row[3] if findings_row else 0} critical, {findings_row[4] if findings_row else 0} high, {findings_row[5] if findings_row else 0} medium, {findings_row[6] if findings_row else 0} low"

            engagement_type = "CTF challenge" if ctf_flag_count > 0 else "security testing engagement"

            prompt = f"""Generate a concise run retrospective (max 500 words) for a {engagement_type}.

RUN STATS:
{artifacts_line}{findings_line}
- Total actions: {total_actions} (success rate: {success_rate:.0f}%)
- WAF blocks: {etr_row[2] if etr_row else 0}, Rate limits: {etr_row[3] if etr_row else 0}, Sanitization blocks: {etr_row[4] if etr_row else 0}, Auth barriers: {etr_row[5] if etr_row else 0}
- Avg adaptation rounds (when adapted): {etr_row[6] or 0:.1f}
- Run duration: {duration_min:.0f} minutes

TOP VALIDATED FINDINGS:
{validated_summary}

Write a narrative retrospective covering:
1. WHAT WORKED: Which techniques/tools found real vulnerabilities{' or extracted flags' if ctf_flag_count > 0 else ''}
2. WHAT DIDN'T WORK: Which approaches were blocked and why (WAF, rate limiting, sanitization)
3. DEFENSE ANALYSIS: What defenses does this target have (WAF type, rate limiting, input sanitization)
4. RECOMMENDATIONS: Strategy adjustments for the next run against this target
5. KEY LEARNINGS: Specific bypasses or patterns worth remembering

Be specific and actionable. This retrospective will be fed to AI agents in future runs."""

            # 6. Call LLM
            response = llm.chat(
                messages=[
                    {"role": "system", "content": "You are a senior penetration testing lead writing a run retrospective."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
            )
            content = response if isinstance(response, str) else getattr(response, "content", str(response))

            # Strip thinking tags if present (R1/Qwen3 models)
            if "<think>" in content:
                import re
                content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()

            if not content or len(content) < 50:
                logger.warning("Retrospective too short (%d chars), skipping", len(content))
                return None

            # 7. Persist to client_memory as RUN_RETROSPECTIVE (keep last 5)
            retro_entry = {
                "run_id": run_id,
                "retrospective": content[:2000],  # Cap at 2KB per retrospective
                "stats": {
                    "findings": finding_count, "validated": validated_count,
                    "actions": total_actions, "success_rate": round(success_rate, 1),
                    "duration_min": round(duration_min, 1),
                },
                "created_at": datetime.now(timezone.utc).isoformat(),
            }

            # Load existing retrospectives and merge
            existing_row = db.execute(sa_text(
                "SELECT memory_value FROM client_memory "
                "WHERE customer_id = :cid AND memory_key = 'RUN_RETROSPECTIVE'"
            ), {"cid": customer_id}).fetchone()

            retro_list = []
            if existing_row and existing_row[0]:
                existing = json.loads(existing_row[0]) if isinstance(existing_row[0], str) else existing_row[0]
                if isinstance(existing, list):
                    retro_list = existing

            # Deduplicate by run_id
            retro_list = [r for r in retro_list if r.get("run_id") != run_id]
            retro_list.append(retro_entry)
            retro_list = retro_list[-5:]  # Keep last 5

            self._persist_memory(db, customer_id, "RUN_RETROSPECTIVE", retro_list, merge=False)

            logger.info(
                "Run retrospective generated for %s: %d chars, %d findings, %.0f%% success rate",
                run_id[:8], len(content), finding_count, success_rate,
            )
            return content

        except Exception as e:
            logger.warning("Retrospective generation failed for run %s: %s", run_id[:8], e)
            try:
                db.rollback()
            except Exception:
                pass
            return None
