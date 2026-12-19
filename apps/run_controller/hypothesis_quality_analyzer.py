"""HypothesisQualityAnalyzer — computes per-mode effectiveness and persists to client_memory.

Runs at finalization alongside LearningCurator. Reads verdict stats collected
during the attack loop (Redis hash `hyp_stats:{run_id}`) and computes:
- Per-mode hit rates (confirmed / tested)
- Effective patterns (endpoint+vuln_type combos that got CONFIRMED)
- Waste patterns (always DENIED — skip next time)

Persists to `client_memory` key `HYPOTHESIS_EFFECTIVENESS` for the next run's
planner to consume.
"""
import json
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Redis key patterns
STATS_KEY = "hyp_stats:{run_id}"          # Hash: mode → JSON({confirmed, denied, inconclusive, total})
CONFIRMED_KEY = "hyp_confirmed:{run_id}"  # List: JSON({mode, vuln_type, endpoint, severity})
DENIED_KEY = "hyp_denied:{run_id}"        # List: JSON({mode, vuln_type, endpoint})

# Minimum samples before trusting a mode's hit rate
_MIN_SAMPLES = 5


class HypothesisQualityAnalyzer:
    """Analyze hypothesis effectiveness and persist for next run."""

    def __init__(self, redis_client, run_id: str):
        self._redis = redis_client
        self._run_id = run_id

    # ==========================================================================
    # Collection (called during attack loop by RunController)
    # ==========================================================================

    def record_verdict(
        self,
        mode: str,
        vuln_type: str,
        endpoint: str,
        verdict: str,
        severity: str = "medium",
    ) -> None:
        """Record a single hypothesis verdict for later analysis."""
        if not self._redis or not mode:
            return
        try:
            stats_key = STATS_KEY.format(run_id=self._run_id)
            # Increment mode counters in a hash
            raw = self._redis.hget(stats_key, mode)
            counters = json.loads(raw) if raw else {"confirmed": 0, "denied": 0, "inconclusive": 0, "total": 0}
            counters["total"] += 1
            v = verdict.upper()
            if v == "CONFIRMED":
                counters["confirmed"] += 1
            elif v == "DENIED":
                counters["denied"] += 1
            else:
                counters["inconclusive"] += 1
            self._redis.hset(stats_key, mode, json.dumps(counters))
            self._redis.expire(stats_key, 86400)  # 24h TTL

            # Track individual confirmed/denied for pattern extraction
            record = {"mode": mode, "vuln_type": vuln_type, "endpoint": endpoint}
            if v == "CONFIRMED":
                record["severity"] = severity
                self._redis.rpush(
                    CONFIRMED_KEY.format(run_id=self._run_id),
                    json.dumps(record),
                )
                self._redis.expire(CONFIRMED_KEY.format(run_id=self._run_id), 86400)
            elif v == "DENIED":
                self._redis.rpush(
                    DENIED_KEY.format(run_id=self._run_id),
                    json.dumps(record),
                )
                self._redis.expire(DENIED_KEY.format(run_id=self._run_id), 86400)
        except Exception as e:
            logger.debug("[%s] record_verdict failed: %s", self._run_id[:8], e)

    # ==========================================================================
    # Analysis (called at finalization)
    # ==========================================================================

    def analyze(self) -> Dict[str, Any]:
        """Compute effectiveness metrics from collected verdict data.

        Returns dict with:
          - mode_stats: {mode: {confirmed, denied, inconclusive, total, hit_rate}}
          - effective_patterns: [{vuln_type, endpoint_pattern, severity, mode}]
          - waste_patterns: [{vuln_type, endpoint_pattern, mode}]
          - summary: human-readable text block for prompt injection
        """
        if not self._redis:
            return {}

        try:
            # Load per-mode stats
            stats_key = STATS_KEY.format(run_id=self._run_id)
            raw_stats = self._redis.hgetall(stats_key) or {}
            mode_stats = {}
            for mode_bytes, counters_bytes in raw_stats.items():
                mode = mode_bytes.decode("utf-8") if isinstance(mode_bytes, bytes) else mode_bytes
                counters = json.loads(counters_bytes)
                total = counters.get("total", 0)
                confirmed = counters.get("confirmed", 0)
                hit_rate = confirmed / total if total > 0 else 0.0
                mode_stats[mode] = {**counters, "hit_rate": round(hit_rate, 3)}

            # Load confirmed patterns
            confirmed_key = CONFIRMED_KEY.format(run_id=self._run_id)
            raw_confirmed = self._redis.lrange(confirmed_key, 0, -1) or []
            confirmed_records = []
            for raw in raw_confirmed:
                try:
                    r = json.loads(raw)
                    confirmed_records.append(r)
                except Exception:
                    pass

            # Load denied patterns
            denied_key = DENIED_KEY.format(run_id=self._run_id)
            raw_denied = self._redis.lrange(denied_key, 0, -1) or []
            denied_records = []
            for raw in raw_denied:
                try:
                    r = json.loads(raw)
                    denied_records.append(r)
                except Exception:
                    pass

            # Extract effective patterns (confirmed combos)
            effective_patterns = self._extract_effective_patterns(confirmed_records)

            # Extract waste patterns (always denied, never confirmed)
            waste_patterns = self._extract_waste_patterns(denied_records, confirmed_records)

            # Build human-readable summary for prompt injection
            summary = self._build_summary(mode_stats, effective_patterns, waste_patterns)

            return {
                "mode_stats": mode_stats,
                "effective_patterns": effective_patterns,
                "waste_patterns": waste_patterns,
                "summary": summary,
            }
        except Exception as e:
            logger.warning("[%s] analyze failed: %s", self._run_id[:8], e)
            return {}

    def persist(self, db, customer_id: str) -> bool:
        """Persist effectiveness data to client_memory for next run's planner.

        Merges with existing data (keeps last 5 runs worth of stats).
        """
        analysis = self.analyze()
        if not analysis or not analysis.get("mode_stats"):
            return False

        try:
            # Load existing effectiveness data
            row = db.execute(
                _sa_text(
                    "SELECT memory_value FROM client_memory "
                    "WHERE customer_id = :cid AND memory_key = 'HYPOTHESIS_EFFECTIVENESS'"
                ),
                {"cid": customer_id},
            ).fetchone()

            existing = {}
            if row and row[0]:
                existing = json.loads(row[0]) if isinstance(row[0], str) else row[0]

            # Merge mode stats (weighted running average)
            merged_stats = existing.get("mode_stats", {})
            for mode, stats in analysis["mode_stats"].items():
                if mode in merged_stats:
                    old = merged_stats[mode]
                    old_total = old.get("total", 0)
                    new_total = stats["total"]
                    combined_total = old_total + new_total
                    if combined_total > 0:
                        merged_stats[mode] = {
                            "confirmed": old.get("confirmed", 0) + stats["confirmed"],
                            "denied": old.get("denied", 0) + stats["denied"],
                            "inconclusive": old.get("inconclusive", 0) + stats.get("inconclusive", 0),
                            "total": combined_total,
                            "hit_rate": round(
                                (old.get("confirmed", 0) + stats["confirmed"]) / combined_total, 3
                            ),
                        }
                else:
                    merged_stats[mode] = stats

            # Merge patterns (keep unique, cap at 30 each)
            old_effective = existing.get("effective_patterns", [])
            new_effective = analysis.get("effective_patterns", [])
            merged_effective = _merge_patterns(old_effective, new_effective, max_count=30)

            old_waste = existing.get("waste_patterns", [])
            new_waste = analysis.get("waste_patterns", [])
            merged_waste = _merge_patterns(old_waste, new_waste, max_count=30)

            # Build summary from merged data
            summary = self._build_summary(merged_stats, merged_effective, merged_waste)

            payload = json.dumps({
                "mode_stats": merged_stats,
                "effective_patterns": merged_effective,
                "waste_patterns": merged_waste,
                "summary": summary,
                "runs_analyzed": existing.get("runs_analyzed", 0) + 1,
            })

            # Upsert to client_memory
            db.execute(
                _sa_text(
                    "INSERT INTO client_memory (customer_id, memory_key, memory_value, updated_at) "
                    "VALUES (:cid, 'HYPOTHESIS_EFFECTIVENESS', :val, NOW()) "
                    "ON CONFLICT (customer_id, memory_key) "
                    "DO UPDATE SET memory_value = :val, updated_at = NOW()"
                ),
                {"cid": customer_id, "val": payload},
            )
            db.commit()
            logger.info("[%s] Hypothesis effectiveness persisted (%d modes, %d effective, %d waste)",
                        self._run_id[:8], len(merged_stats), len(merged_effective), len(merged_waste))
            return True
        except Exception as e:
            logger.warning("[%s] persist effectiveness failed: %s", self._run_id[:8], e)
            try:
                db.rollback()
            except Exception:
                pass
            return False

    # ==========================================================================
    # Internal helpers
    # ==========================================================================

    @staticmethod
    def _extract_effective_patterns(confirmed: List[Dict]) -> List[Dict]:
        """Extract vuln_type + endpoint_pattern combos from confirmed findings."""
        # Group by vuln_type, generalize endpoint to a pattern
        from collections import Counter
        combos = Counter()
        records = {}
        for r in confirmed:
            vt = r.get("vuln_type", "unknown")
            ep = _generalize_endpoint(r.get("endpoint", ""))
            key = f"{vt}|{ep}"
            combos[key] += 1
            if key not in records:
                records[key] = {
                    "vuln_type": vt,
                    "endpoint_pattern": ep,
                    "severity": r.get("severity", "medium"),
                    "mode": r.get("mode", "unknown"),
                    "count": 0,
                }
            records[key]["count"] = combos[key]

        # Sort by count descending
        return sorted(records.values(), key=lambda x: x["count"], reverse=True)[:30]

    @staticmethod
    def _extract_waste_patterns(denied: List[Dict], confirmed: List[Dict]) -> List[Dict]:
        """Extract patterns that are always denied and never confirmed."""
        confirmed_types = {r.get("vuln_type", "") for r in confirmed}
        from collections import Counter
        combos = Counter()
        records = {}
        for r in denied:
            vt = r.get("vuln_type", "unknown")
            ep = _generalize_endpoint(r.get("endpoint", ""))
            key = f"{vt}|{ep}"
            combos[key] += 1
            if key not in records:
                records[key] = {
                    "vuln_type": vt,
                    "endpoint_pattern": ep,
                    "mode": r.get("mode", "unknown"),
                    "count": 0,
                }
            records[key]["count"] = combos[key]

        # Only include patterns that were never confirmed (by vuln_type)
        waste = [r for r in records.values() if r["vuln_type"] not in confirmed_types and r["count"] >= 2]
        return sorted(waste, key=lambda x: x["count"], reverse=True)[:30]

    @staticmethod
    def _build_summary(
        mode_stats: Dict[str, Dict],
        effective: List[Dict],
        waste: List[Dict],
    ) -> str:
        """Build a compact text summary for prompt injection."""
        lines = ["HYPOTHESIS EFFECTIVENESS (from prior runs):"]

        if mode_stats:
            lines.append("\nMode hit rates:")
            for mode, stats in sorted(mode_stats.items(), key=lambda x: x[1].get("hit_rate", 0), reverse=True):
                total = stats.get("total", 0)
                if total < _MIN_SAMPLES:
                    continue
                lines.append(
                    f"  {mode}: {stats.get('hit_rate', 0):.1%} "
                    f"({stats.get('confirmed', 0)}/{total} confirmed)"
                )

        if effective:
            lines.append("\nHigh-value patterns (generate MORE like these):")
            for p in effective[:10]:
                lines.append(f"  - {p['vuln_type']} on {p['endpoint_pattern']} ({p.get('count', 1)}x confirmed)")

        if waste:
            lines.append("\nWaste patterns (AVOID these — always denied):")
            for p in waste[:10]:
                lines.append(f"  - {p['vuln_type']} on {p['endpoint_pattern']} ({p.get('count', 1)}x denied)")

        return "\n".join(lines)


# ==========================================================================
# Module-level helpers
# ==========================================================================

def _generalize_endpoint(endpoint: str) -> str:
    """Generalize a specific endpoint URL to a pattern.

    e.g. /api/v2/users/12345 → /api/v2/users/{id}
    """
    import re
    if not endpoint:
        return "unknown"
    # Strip query string and fragment
    ep = endpoint.split("?")[0].split("#")[0]
    # Replace numeric path segments with {id}
    ep = re.sub(r"/\d+(?=/|$)", "/{id}", ep)
    # Replace UUIDs with {uuid}
    ep = re.sub(r"/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", "/{uuid}", ep)
    # Replace hex hashes with {hash}
    ep = re.sub(r"/[0-9a-f]{24,}(?=/|$)", "/{hash}", ep)
    return ep


def _merge_patterns(old: List[Dict], new: List[Dict], max_count: int = 30) -> List[Dict]:
    """Merge two pattern lists, deduplicating by vuln_type+endpoint_pattern."""
    seen = {}
    for p in old + new:
        key = f"{p.get('vuln_type', '')}|{p.get('endpoint_pattern', '')}"
        if key in seen:
            seen[key]["count"] = seen[key].get("count", 1) + p.get("count", 1)
        else:
            seen[key] = dict(p)
    return sorted(seen.values(), key=lambda x: x.get("count", 1), reverse=True)[:max_count]


def _sa_text(sql: str):
    """Import and return sqlalchemy.text()."""
    from sqlalchemy import text as sa_text
    return sa_text(sql)
