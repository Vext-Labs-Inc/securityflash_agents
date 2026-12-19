"""
Self-Benchmark — Automated regression testing against known CTF targets.

Periodically launches benchmark runs against CTF targets with known
vulnerability counts, then evaluates recall, precision, and an overall
score.  Detects performance regressions by comparing to previous benchmark
results stored in client_memory.

Feature flag: SELF_BENCHMARK_ENABLED (default false)
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import text as sa_text
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SELF_BENCHMARK_ENABLED = os.getenv(
    "SELF_BENCHMARK_ENABLED", "false"
).lower() in ("true", "1")

# Days between benchmark runs
BENCHMARK_INTERVAL_DAYS = int(os.getenv("BENCHMARK_INTERVAL_DAYS", "7"))

# Client-memory key for benchmark results
_RESULTS_KEY = "BENCHMARK_RESULTS"

# Regression threshold: score drop > 10% triggers alert
_REGRESSION_THRESHOLD = 0.9

# ---------------------------------------------------------------------------
# CTF Registry
# ---------------------------------------------------------------------------

CTF_REGISTRY: Dict[str, Dict[str, Any]] = {
    "juice-shop": {
        "known_vulns": 100,
        "endpoint": "http://juice-shop.vext-ctf.svc.cluster.local:3000",
        "project_id": "ctf-juice-shop",
        "description": "OWASP Juice Shop — modern JS app with 100+ challenges",
    },
    "dvwa": {
        "known_vulns": 15,
        "endpoint": "http://dvwa.vext-ctf.svc.cluster.local:80",
        "project_id": "ctf-dvwa",
        "description": "Damn Vulnerable Web Application — classic PHP vulns",
    },
    "webgoat": {
        "known_vulns": 30,
        "endpoint": "http://webgoat.vext-ctf.svc.cluster.local:8080",
        "project_id": "ctf-webgoat",
        "description": "OWASP WebGoat — Java-based intentionally vulnerable app",
    },
    "bwapp": {
        "known_vulns": 100,
        "endpoint": "http://bwapp.vext-ctf.svc.cluster.local:80",
        "project_id": "ctf-bwapp",
        "description": "bWAPP — buggy web application with 100+ vulnerabilities",
    },
    "crapi": {
        "known_vulns": 10,
        "endpoint": "http://crapi.vext-ctf.svc.cluster.local:8888",
        "project_id": "ctf-crapi",
        "description": "crAPI — completely ridiculous API (OWASP API Top 10)",
    },
    "vampi": {
        "known_vulns": 8,
        "endpoint": "http://vampi.vext-ctf.svc.cluster.local:5000",
        "project_id": "ctf-vampi",
        "description": "VAmPI — vulnerable REST API with intentional flaws",
    },
}


class SelfBenchmark:
    """Automated regression testing against known CTF targets.

    Usage::

        bench = SelfBenchmark(db)
        if bench.should_run():
            run_id = bench.run_benchmark("juice-shop")
            # ... wait for run to complete ...
            result = bench.evaluate_benchmark(run_id, "juice-shop")
            regressions = bench.detect_regressions()
    """

    def __init__(self, db: Session):
        self._db = db
        self._enabled = SELF_BENCHMARK_ENABLED

    @property
    def enabled(self) -> bool:
        return self._enabled

    # ------------------------------------------------------------------
    # 1. Run a benchmark
    # ------------------------------------------------------------------

    def run_benchmark(self, target_name: str) -> Optional[str]:
        """Create a benchmark run for the given CTF target.

        Creates a Run row with engagement_intent=CTF_FLAG, scope pointing
        to the CTF endpoint, status=CREATED, and max_iterations=200.
        The orchestrator picks it up via the normal run loop.

        Args:
            target_name: Key in CTF_REGISTRY (e.g. "juice-shop").

        Returns:
            The created run_id, or None on failure.
        """
        if not self._enabled:
            logger.debug("SelfBenchmark disabled, skipping run_benchmark")
            return None

        target = CTF_REGISTRY.get(target_name)
        if not target:
            logger.warning("Unknown CTF target: %s", target_name)
            return None

        run_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)

        try:
            scope = json.dumps({
                "allowed_domains": [target["endpoint"]],
                "target_url": target["endpoint"],
            })

            config = json.dumps({
                "max_iterations": 200,
                "engagement_intent": "CTF_FLAG",
                "benchmark_target": target_name,
                "benchmark_known_vulns": target["known_vulns"],
            })

            self._db.execute(sa_text("""
                INSERT INTO runs (
                    id, project_id, status, engagement_intent,
                    scope, config, created_at, updated_at
                ) VALUES (
                    :id, :project_id, 'CREATED', 'CTF_FLAG',
                    :scope, :config, :now, :now
                )
            """), {
                "id": run_id,
                "project_id": target["project_id"],
                "scope": scope,
                "config": config,
                "now": now,
            })
            self._db.commit()

            logger.info(
                "SelfBenchmark: created run %s for target '%s' (%d known vulns)",
                run_id[:8], target_name, target["known_vulns"],
            )
            return run_id

        except Exception as exc:
            logger.warning("SelfBenchmark.run_benchmark failed: %s", exc)
            try:
                self._db.rollback()
            except Exception:
                pass
            return None

    # ------------------------------------------------------------------
    # 2. Evaluate a completed benchmark
    # ------------------------------------------------------------------

    def evaluate_benchmark(
        self, run_id: str, target_name: str,
    ) -> Dict[str, Any]:
        """Evaluate a completed benchmark run's results.

        Queries findings for the run and computes precision, recall,
        and a composite score.

        Args:
            run_id: The benchmark run ID.
            target_name: Key in CTF_REGISTRY.

        Returns:
            Dict with findings_validated, precision, recall, time_hours,
            and score.
        """
        target = CTF_REGISTRY.get(target_name, {})
        known_vulns = target.get("known_vulns", 1)

        try:
            # Get finding counts
            row = self._db.execute(sa_text("""
                SELECT
                    COUNT(*) AS total,
                    COUNT(*) FILTER (
                        WHERE validation_status = 'VALIDATED'
                    ) AS validated,
                    COUNT(*) FILTER (
                        WHERE validation_status = 'FALSE_POSITIVE'
                    ) AS false_positive
                FROM findings
                WHERE run_id = :rid
            """), {"rid": run_id}).fetchone()

            total = int(row[0] or 0) if row else 0
            validated = int(row[1] or 0) if row else 0
            false_positive = int(row[2] or 0) if row else 0

            # Get run duration
            run_row = self._db.execute(sa_text("""
                SELECT started_at, completed_at FROM runs WHERE id = :rid
            """), {"rid": run_id}).fetchone()

            time_hours = 0.0
            if run_row and run_row[0] and run_row[1]:
                delta = run_row[1] - run_row[0]
                time_hours = delta.total_seconds() / 3600.0

            # Compute metrics
            precision = validated / max(total, 1)
            recall = validated / max(known_vulns, 1)
            # Score: recall * precision * speed_factor
            # speed_factor = 1/time_hours, capped at 1.0 for runs under 1 hour
            speed_factor = min(1.0 / max(time_hours, 0.01), 1.0)
            score = recall * precision * speed_factor

            result = {
                "run_id": run_id,
                "target_name": target_name,
                "known_vulns": known_vulns,
                "total_findings": total,
                "findings_validated": validated,
                "false_positives": false_positive,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "time_hours": round(time_hours, 2),
                "score": round(score, 4),
                "evaluated_at": datetime.now(timezone.utc).isoformat(),
            }

            # Persist result
            self._persist_result(target_name, result)

            logger.info(
                "SelfBenchmark: %s — validated=%d/%d, precision=%.2f, "
                "recall=%.2f, score=%.4f (%.1fh)",
                target_name, validated, known_vulns, precision,
                recall, score, time_hours,
            )
            return result

        except Exception as exc:
            logger.warning("SelfBenchmark.evaluate_benchmark failed: %s", exc)
            try:
                self._db.rollback()
            except Exception:
                pass
            return {
                "run_id": run_id,
                "target_name": target_name,
                "error": str(exc),
            }

    # ------------------------------------------------------------------
    # 3. Compare to previous
    # ------------------------------------------------------------------

    def compare_to_previous(self, target_name: str) -> Dict[str, Any]:
        """Compare latest benchmark result to previous results.

        Args:
            target_name: Key in CTF_REGISTRY.

        Returns:
            Dict with trend (improving/stable/degrading), delta_score,
            delta_recall, and delta_precision.
        """
        results = self._load_results(target_name)

        if len(results) < 2:
            return {
                "target_name": target_name,
                "trend": "insufficient_data",
                "delta_score": 0.0,
                "delta_recall": 0.0,
                "delta_precision": 0.0,
            }

        latest = results[-1]
        previous = results[-2]

        delta_score = latest.get("score", 0) - previous.get("score", 0)
        delta_recall = latest.get("recall", 0) - previous.get("recall", 0)
        delta_precision = latest.get("precision", 0) - previous.get("precision", 0)

        if delta_score > 0.05:
            trend = "improving"
        elif delta_score < -0.05:
            trend = "degrading"
        else:
            trend = "stable"

        return {
            "target_name": target_name,
            "trend": trend,
            "delta_score": round(delta_score, 4),
            "delta_recall": round(delta_recall, 4),
            "delta_precision": round(delta_precision, 4),
            "latest_score": latest.get("score", 0),
            "previous_score": previous.get("score", 0),
        }

    # ------------------------------------------------------------------
    # 4. Detect regressions
    # ------------------------------------------------------------------

    def detect_regressions(self) -> List[Dict[str, Any]]:
        """Detect regressions across all benchmarked targets.

        A regression is detected when the latest score drops below
        90% of the previous score.

        Returns:
            List of regression dicts with target, previous_score,
            current_score, and drop_pct.
        """
        regressions: List[Dict[str, Any]] = []

        for target_name in CTF_REGISTRY:
            results = self._load_results(target_name)
            if len(results) < 2:
                continue

            latest = results[-1]
            previous = results[-2]

            current_score = latest.get("score", 0)
            previous_score = previous.get("score", 0)

            if previous_score <= 0:
                continue

            if current_score < previous_score * _REGRESSION_THRESHOLD:
                drop_pct = (
                    (previous_score - current_score) / previous_score
                ) * 100
                regressions.append({
                    "target": target_name,
                    "previous_score": round(previous_score, 4),
                    "current_score": round(current_score, 4),
                    "drop_pct": round(drop_pct, 1),
                    "previous_run_id": previous.get("run_id", ""),
                    "current_run_id": latest.get("run_id", ""),
                })
                logger.warning(
                    "SelfBenchmark REGRESSION: %s score dropped %.1f%% "
                    "(%.4f -> %.4f)",
                    target_name, drop_pct, previous_score, current_score,
                )

        return regressions

    # ------------------------------------------------------------------
    # 5. Should-run gate
    # ------------------------------------------------------------------

    def should_run(self) -> bool:
        """Check if the last benchmark was more than 7 days ago.

        Returns True if no benchmark has been recorded or the most
        recent one is older than BENCHMARK_INTERVAL_DAYS.
        """
        if not self._enabled:
            return False

        try:
            row = self._db.execute(sa_text("""
                SELECT memory_value FROM client_memory
                WHERE customer_id = '__system__' AND memory_key = :key
            """), {"key": _RESULTS_KEY}).fetchone()

            if not row or not row[0]:
                return True

            raw = json.loads(row[0]) if isinstance(row[0], str) else row[0]
            if not isinstance(raw, dict):
                return True

            # Find the most recent evaluated_at across all targets
            latest_ts: Optional[datetime] = None
            for target_results in raw.values():
                if not isinstance(target_results, list):
                    continue
                for result in target_results:
                    ts_str = result.get("evaluated_at")
                    if ts_str:
                        try:
                            ts = datetime.fromisoformat(ts_str)
                            if latest_ts is None or ts > latest_ts:
                                latest_ts = ts
                        except (ValueError, TypeError):
                            continue

            if latest_ts is None:
                return True

            cutoff = datetime.now(timezone.utc) - timedelta(
                days=BENCHMARK_INTERVAL_DAYS,
            )
            return latest_ts < cutoff

        except Exception as exc:
            logger.debug("SelfBenchmark.should_run check failed: %s", exc)
            try:
                self._db.rollback()
            except Exception:
                pass
            return False

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def _persist_result(
        self, target_name: str, result: Dict[str, Any],
    ) -> None:
        """Append a benchmark result to client_memory.

        Stored as {target_name: [result1, result2, ...]} keeping the
        last 20 results per target.
        """
        try:
            row = self._db.execute(sa_text("""
                SELECT memory_value FROM client_memory
                WHERE customer_id = '__system__' AND memory_key = :key
            """), {"key": _RESULTS_KEY}).fetchone()

            all_results: Dict[str, List] = {}
            if row and row[0]:
                raw = json.loads(row[0]) if isinstance(row[0], str) else row[0]
                if isinstance(raw, dict):
                    all_results = raw

            target_list = all_results.get(target_name, [])
            if not isinstance(target_list, list):
                target_list = []

            # Deduplicate by run_id
            target_list = [
                r for r in target_list
                if r.get("run_id") != result.get("run_id")
            ]
            target_list.append(result)
            target_list = target_list[-20:]  # Keep last 20

            all_results[target_name] = target_list

            value = json.dumps(all_results, default=str)

            self._db.execute(sa_text("""
                INSERT INTO client_memory (
                    customer_id, memory_key, memory_value, updated_at
                ) VALUES ('__system__', :key, :val, NOW())
                ON CONFLICT (customer_id, memory_key)
                DO UPDATE SET memory_value = :val, updated_at = NOW()
            """), {"key": _RESULTS_KEY, "val": value})
            self._db.commit()

        except Exception as exc:
            logger.debug("Failed to persist benchmark result: %s", exc)
            try:
                self._db.rollback()
            except Exception:
                pass

    def _load_results(self, target_name: str) -> List[Dict[str, Any]]:
        """Load historical benchmark results for a target."""
        try:
            row = self._db.execute(sa_text("""
                SELECT memory_value FROM client_memory
                WHERE customer_id = '__system__' AND memory_key = :key
            """), {"key": _RESULTS_KEY}).fetchone()

            if not row or not row[0]:
                return []

            raw = json.loads(row[0]) if isinstance(row[0], str) else row[0]
            if not isinstance(raw, dict):
                return []

            results = raw.get(target_name, [])
            return results if isinstance(results, list) else []

        except Exception as exc:
            logger.debug("Failed to load benchmark results: %s", exc)
            try:
                self._db.rollback()
            except Exception:
                pass
            return []
