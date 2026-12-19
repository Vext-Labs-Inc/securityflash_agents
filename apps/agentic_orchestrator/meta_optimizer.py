"""
Meta-Optimizer — Analyzes cross-run performance trends and proposes
configuration changes to improve the platform's effectiveness over time.

Runs periodically (every N completed runs) to detect systemic patterns
in agent utilization, false-positive rates, phase durations, and tool
effectiveness.  Produces rule-based and LLM-assisted proposals that
operators can review before applying.

Feature flag: META_OPTIMIZER_ENABLED (default false)
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import text as sa_text
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

META_OPTIMIZER_ENABLED = os.getenv(
    "META_OPTIMIZER_ENABLED", "false"
).lower() in ("true", "1")

META_OPTIMIZER_CYCLE_RUNS = int(
    os.getenv("META_OPTIMIZER_CYCLE_RUNS", "50")
)

# Client-memory key for tracking last optimization run
_LAST_RUN_KEY = "META_OPTIMIZER_LAST_RUN"

# Client-memory key for persisting proposals
_PROPOSALS_KEY = "META_OPTIMIZER_PROPOSALS"

# Maximum proposals per cycle
_MAX_PROPOSALS = 10


class MetaOptimizer:
    """Analyzes historical run data and proposes configuration optimizations.

    Usage in orchestrator finalization::

        optimizer = MetaOptimizer(db, llm_provider=llm)
        if optimizer.should_run():
            metrics = optimizer.analyze_trends()
            proposals = optimizer.propose_changes(metrics)
            # proposals are persisted to client_memory for operator review
    """

    def __init__(self, db: Session, llm_provider=None):
        self._db = db
        self._llm = llm_provider
        self._enabled = META_OPTIMIZER_ENABLED

    @property
    def enabled(self) -> bool:
        return self._enabled

    # ------------------------------------------------------------------
    # 1. Trend analysis
    # ------------------------------------------------------------------

    def analyze_trends(self, lookback_runs: int = 50) -> Dict[str, Any]:
        """Query recent runs and compute aggregate performance metrics.

        Args:
            lookback_runs: Number of most-recent completed runs to analyze.

        Returns:
            Dict with trend metrics including averages, rates, and
            distributions across findings, agents, phases, and tools.
        """
        metrics: Dict[str, Any] = {
            "analyzed_at": datetime.now(timezone.utc).isoformat(),
            "lookback_runs": lookback_runs,
        }

        try:
            metrics.update(self._compute_finding_metrics(lookback_runs))
            metrics.update(self._compute_agent_utilization(lookback_runs))
            metrics.update(self._compute_phase_distribution(lookback_runs))
            metrics.update(self._compute_adaptation_rate(lookback_runs))
            metrics.update(self._compute_tool_distribution(lookback_runs))
        except Exception as exc:
            logger.warning("MetaOptimizer.analyze_trends error: %s", exc)
            try:
                self._db.rollback()
            except Exception:
                pass

        return metrics

    def _compute_finding_metrics(self, lookback: int) -> Dict[str, Any]:
        """Avg findings per run, FP rate, and time-to-first-finding."""
        row = self._db.execute(sa_text("""
            WITH recent_runs AS (
                SELECT id, started_at, completed_at
                FROM runs
                WHERE status = 'COMPLETED'
                ORDER BY completed_at DESC
                LIMIT :limit
            ),
            run_findings AS (
                SELECT r.id AS run_id,
                       r.started_at,
                       COUNT(f.id) AS total_findings,
                       COUNT(f.id) FILTER (
                           WHERE f.validation_status = 'VALIDATED'
                       ) AS validated,
                       COUNT(f.id) FILTER (
                           WHERE f.validation_status = 'FALSE_POSITIVE'
                       ) AS false_positive,
                       MIN(f.created_at) AS first_finding_at
                FROM recent_runs r
                LEFT JOIN findings f ON f.run_id = r.id
                GROUP BY r.id, r.started_at
            )
            SELECT
                AVG(total_findings) AS avg_findings,
                CASE WHEN SUM(validated + false_positive) > 0
                     THEN SUM(false_positive)::float / SUM(validated + false_positive)
                     ELSE 0 END AS avg_fp_rate,
                AVG(EXTRACT(EPOCH FROM (first_finding_at - started_at)) / 60.0)
                    AS avg_time_to_first_finding_min,
                COUNT(*) AS run_count
            FROM run_findings
        """), {"limit": lookback}).fetchone()

        avg_findings = float(row[0] or 0) if row else 0.0
        avg_fp_rate = float(row[1] or 0) if row else 0.0
        avg_ttff = float(row[2] or 0) if row else 0.0

        # Compute trend by comparing first half vs second half
        trend = "stable"
        try:
            halves = self._db.execute(sa_text("""
                WITH recent_runs AS (
                    SELECT id, ROW_NUMBER() OVER (ORDER BY completed_at DESC) AS rn
                    FROM runs WHERE status = 'COMPLETED'
                    ORDER BY completed_at DESC LIMIT :limit
                )
                SELECT
                    CASE WHEN rn <= :half THEN 'recent' ELSE 'older' END AS cohort,
                    AVG(fc.cnt) AS avg_f
                FROM recent_runs r
                LEFT JOIN LATERAL (
                    SELECT COUNT(*) AS cnt FROM findings
                    WHERE run_id = r.id AND validation_status = 'VALIDATED'
                ) fc ON true
                GROUP BY cohort
            """), {"limit": lookback, "half": lookback // 2}).fetchall()

            cohort_map = {r[0]: float(r[1] or 0) for r in halves}
            recent_avg = cohort_map.get("recent", 0)
            older_avg = cohort_map.get("older", 0)
            if older_avg > 0:
                change = (recent_avg - older_avg) / older_avg
                if change > 0.1:
                    trend = "improving"
                elif change < -0.1:
                    trend = "degrading"
        except Exception:
            pass

        return {
            "avg_findings_per_run": round(avg_findings, 2),
            "avg_findings_trend": trend,
            "avg_fp_rate": round(avg_fp_rate, 4),
            "avg_time_to_first_finding_min": round(avg_ttff, 2),
        }

    def _compute_agent_utilization(self, lookback: int) -> Dict[str, Any]:
        """Average agent utilization (active_iterations / max_iterations)."""
        row = self._db.execute(sa_text("""
            WITH recent_runs AS (
                SELECT id FROM runs
                WHERE status = 'COMPLETED'
                ORDER BY completed_at DESC LIMIT :limit
            )
            SELECT AVG(
                CASE WHEN et.max_iter > 0
                     THEN et.active_iter::float / et.max_iter
                     ELSE 0 END
            ) AS avg_utilization
            FROM recent_runs r
            LEFT JOIN LATERAL (
                SELECT
                    COUNT(*) AS active_iter,
                    MAX(iteration_number) AS max_iter
                FROM execution_telemetry
                WHERE run_id = r.id
            ) et ON true
        """), {"limit": lookback}).fetchone()

        utilization = float(row[0] or 0) if row else 0.0
        return {"agent_utilization": round(min(utilization, 1.0), 4)}

    def _compute_phase_distribution(self, lookback: int) -> Dict[str, Any]:
        """Average time spent in each phase as a fraction of total run time."""
        rows = self._db.execute(sa_text("""
            WITH recent_runs AS (
                SELECT id,
                       EXTRACT(EPOCH FROM (completed_at - started_at)) AS total_sec
                FROM runs
                WHERE status = 'COMPLETED'
                  AND started_at IS NOT NULL
                  AND completed_at IS NOT NULL
                ORDER BY completed_at DESC LIMIT :limit
            ),
            phase_times AS (
                SELECT st.phase,
                       EXTRACT(EPOCH FROM (st.completed_at - st.created_at)) AS dur_sec,
                       rr.total_sec
                FROM swarm_tasks_v2 st
                JOIN recent_runs rr ON rr.id = st.run_id
                WHERE st.phase IS NOT NULL
                  AND st.completed_at IS NOT NULL
            )
            SELECT phase,
                   AVG(dur_sec) AS avg_dur,
                   AVG(dur_sec / NULLIF(total_sec, 0)) AS avg_fraction
            FROM phase_times
            GROUP BY phase
            ORDER BY avg_fraction DESC
        """), {"limit": lookback}).fetchall()

        distribution = {}
        for row in rows:
            distribution[row[0]] = {
                "avg_duration_sec": round(float(row[1] or 0), 1),
                "avg_fraction": round(float(row[2] or 0), 4),
            }
        return {"phase_duration_distribution": distribution}

    def _compute_adaptation_rate(self, lookback: int) -> Dict[str, Any]:
        """Fraction of adaptations that led to a successful outcome."""
        row = self._db.execute(sa_text("""
            WITH recent_runs AS (
                SELECT id FROM runs
                WHERE status = 'COMPLETED'
                ORDER BY completed_at DESC LIMIT :limit
            )
            SELECT
                COUNT(*) FILTER (WHERE adaptation_round > 0) AS total_adaptations,
                COUNT(*) FILTER (
                    WHERE adaptation_round > 0 AND success = true
                ) AS successful_adaptations
            FROM execution_telemetry et
            JOIN recent_runs rr ON rr.id = et.run_id
        """), {"limit": lookback}).fetchone()

        total = int(row[0] or 0) if row else 0
        success = int(row[1] or 0) if row else 0
        rate = success / max(total, 1)
        return {"adaptation_success_rate": round(rate, 4)}

    def _compute_tool_distribution(self, lookback: int) -> Dict[str, Any]:
        """Most and least used tools across recent runs."""
        rows = self._db.execute(sa_text("""
            WITH recent_runs AS (
                SELECT id FROM runs
                WHERE status = 'COMPLETED'
                ORDER BY completed_at DESC LIMIT :limit
            )
            SELECT command_id,
                   COUNT(*) AS usage_count,
                   COUNT(*) FILTER (WHERE success = true) AS success_count
            FROM execution_telemetry et
            JOIN recent_runs rr ON rr.id = et.run_id
            WHERE command_id IS NOT NULL
            GROUP BY command_id
            ORDER BY usage_count DESC
        """), {"limit": lookback}).fetchall()

        tools = []
        for row in rows:
            total = int(row[1] or 0)
            tools.append({
                "command_id": row[0],
                "usage_count": total,
                "success_rate": round(int(row[2] or 0) / max(total, 1), 3),
            })
        return {
            "tool_usage_distribution": tools,
            "most_used_tools": [t["command_id"] for t in tools[:5]],
            "least_used_tools": [t["command_id"] for t in tools[-5:]] if len(tools) > 5 else [],
        }

    # ------------------------------------------------------------------
    # 2. Propose changes
    # ------------------------------------------------------------------

    def propose_changes(self, metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate rule-based and LLM-assisted configuration proposals.

        Args:
            metrics: Output from analyze_trends().

        Returns:
            List of proposal dicts, each containing config_key,
            current_value, proposed_value, expected_improvement,
            confidence, and reasoning.
        """
        proposals: List[Dict[str, Any]] = []

        # --- Rule-based proposals ---
        utilization = metrics.get("agent_utilization", 0.5)
        current_agents = int(os.getenv("AGENTS_PER_RUN", "27"))

        if utilization < 0.5:
            new_count = max(10, int(current_agents * 0.7))
            proposals.append({
                "config_key": "AGENTS_PER_RUN",
                "current_value": str(current_agents),
                "proposed_value": str(new_count),
                "expected_improvement": "Reduce idle agent cost by ~30%",
                "confidence": 0.7,
                "reasoning": (
                    f"Agent utilization is {utilization:.1%}, well below 50%. "
                    f"Reducing agent count from {current_agents} to {new_count} "
                    f"should eliminate idle agents without affecting coverage."
                ),
            })
        elif utilization > 0.9:
            new_count = min(50, int(current_agents * 1.3))
            proposals.append({
                "config_key": "AGENTS_PER_RUN",
                "current_value": str(current_agents),
                "proposed_value": str(new_count),
                "expected_improvement": "Increase coverage breadth by ~20%",
                "confidence": 0.6,
                "reasoning": (
                    f"Agent utilization is {utilization:.1%}, near saturation. "
                    f"Increasing agent count from {current_agents} to {new_count} "
                    f"should improve coverage of uncovered endpoints."
                ),
            })

        # Phase budget trimming
        phase_dist = metrics.get("phase_duration_distribution", {})
        for phase_name, phase_metrics in phase_dist.items():
            fraction = phase_metrics.get("avg_fraction", 0)
            if 0 < fraction < 0.05:
                proposals.append({
                    "config_key": f"PHASE_BUDGET_{phase_name.upper()}",
                    "current_value": "default",
                    "proposed_value": "reduced",
                    "expected_improvement": (
                        f"Reallocate ~{fraction:.1%} run time from {phase_name} to higher-yield phases"
                    ),
                    "confidence": 0.5,
                    "reasoning": (
                        f"Phase '{phase_name}' consumes only {fraction:.1%} of run time "
                        f"on average. Reducing its budget would free time for more "
                        f"productive phases."
                    ),
                })

        # Adaptation threshold tuning
        adaptation_rate = metrics.get("adaptation_success_rate", 0.5)
        if adaptation_rate < 0.1:
            proposals.append({
                "config_key": "REFLECTION_MIN_FAILURES",
                "current_value": os.getenv("REFLECTION_MIN_FAILURES", "3"),
                "proposed_value": "5",
                "expected_improvement": "Reduce wasted adaptation cycles by ~40%",
                "confidence": 0.6,
                "reasoning": (
                    f"Adaptation success rate is only {adaptation_rate:.1%}. "
                    f"Raising the failure threshold before triggering reflection "
                    f"will reduce futile adaptation attempts."
                ),
            })

        # FP rate mitigation
        fp_rate = metrics.get("avg_fp_rate", 0)
        if fp_rate > 0.3:
            proposals.append({
                "config_key": "VALIDATOR_STRICTNESS",
                "current_value": os.getenv("VALIDATOR_STRICTNESS", "standard"),
                "proposed_value": "strict",
                "expected_improvement": f"Reduce FP rate from {fp_rate:.0%} toward 20%",
                "confidence": 0.5,
                "reasoning": (
                    f"False-positive rate is {fp_rate:.0%}, well above the 20% target. "
                    f"Switching to strict validation should filter more spurious findings."
                ),
            })

        # --- LLM-assisted proposals ---
        if self._llm and len(proposals) < _MAX_PROPOSALS:
            try:
                llm_proposals = self._get_llm_proposals(metrics)
                proposals.extend(llm_proposals)
            except Exception as exc:
                logger.debug("LLM proposal generation failed: %s", exc)

        proposals = proposals[:_MAX_PROPOSALS]

        # Persist proposals to client_memory
        self._persist_proposals(proposals)

        logger.info(
            "MetaOptimizer generated %d proposals (utilization=%.2f, fp_rate=%.2f, adaptation=%.2f)",
            len(proposals), utilization, fp_rate, adaptation_rate,
        )
        return proposals

    def _get_llm_proposals(self, metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Ask the LLM to review metrics and suggest additional optimizations."""
        metrics_summary = json.dumps(
            {k: v for k, v in metrics.items() if k != "tool_usage_distribution"},
            indent=2,
            default=str,
        )

        prompt = f"""You are a performance optimization expert for an autonomous security testing platform.

Review the following cross-run performance metrics and propose 2-3 specific configuration changes.

METRICS:
{metrics_summary}

TOP TOOLS BY USAGE:
{json.dumps(metrics.get('most_used_tools', []))}
LEAST USED TOOLS:
{json.dumps(metrics.get('least_used_tools', []))}

For each proposal, return a JSON object with exactly these fields:
- config_key: the environment variable or config key to change
- current_value: best guess at current value (or "unknown")
- proposed_value: recommended new value
- expected_improvement: one-sentence expected benefit
- confidence: float 0.0-1.0
- reasoning: 2-3 sentence justification

Return a JSON array of 2-3 proposals. No markdown, just raw JSON."""

        response = self._llm.chat(
            messages=[
                {"role": "system", "content": "You are a platform optimization advisor. Respond only with valid JSON."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        content = response if isinstance(response, str) else getattr(response, "content", str(response))

        # Strip thinking tags if present
        if "<think>" in content:
            import re
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()

        # Extract JSON array
        content = content.strip()
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]

        parsed = json.loads(content)
        if not isinstance(parsed, list):
            parsed = [parsed]

        # Validate structure
        valid = []
        for item in parsed[:3]:
            if isinstance(item, dict) and "config_key" in item and "proposed_value" in item:
                item.setdefault("confidence", 0.4)
                item.setdefault("expected_improvement", "LLM-suggested optimization")
                item.setdefault("reasoning", "")
                item["source"] = "llm"
                valid.append(item)

        return valid

    # ------------------------------------------------------------------
    # 3. Should-run gate
    # ------------------------------------------------------------------

    def should_run(self) -> bool:
        """Check whether enough runs have completed since the last optimization.

        Returns True if the count of completed runs since the last
        recorded optimization exceeds META_OPTIMIZER_CYCLE_RUNS.
        """
        if not self._enabled:
            return False

        try:
            row = self._db.execute(sa_text("""
                SELECT memory_value FROM client_memory
                WHERE memory_key = :key
                LIMIT 1
            """), {"key": _LAST_RUN_KEY}).fetchone()

            last_run_id = None
            if row and row[0]:
                data = json.loads(row[0]) if isinstance(row[0], str) else row[0]
                last_run_id = data.get("last_run_id") if isinstance(data, dict) else None

            if last_run_id:
                count_row = self._db.execute(sa_text("""
                    SELECT COUNT(*) FROM runs
                    WHERE status = 'COMPLETED'
                      AND completed_at > (
                          SELECT completed_at FROM runs WHERE id = :last_id
                      )
                """), {"last_id": last_run_id}).fetchone()
                completed_since = int(count_row[0]) if count_row else 0
            else:
                count_row = self._db.execute(sa_text(
                    "SELECT COUNT(*) FROM runs WHERE status = 'COMPLETED'"
                )).fetchone()
                completed_since = int(count_row[0]) if count_row else 0

            return completed_since >= META_OPTIMIZER_CYCLE_RUNS

        except Exception as exc:
            logger.debug("MetaOptimizer.should_run check failed: %s", exc)
            try:
                self._db.rollback()
            except Exception:
                pass
            return False

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def _persist_proposals(self, proposals: List[Dict[str, Any]]) -> None:
        """Save proposals to client_memory for operator review."""
        if not proposals:
            return

        entry = {
            "proposals": proposals,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
        value = json.dumps(entry, default=str)

        try:
            self._db.execute(sa_text("""
                INSERT INTO client_memory (customer_id, memory_key, memory_value, updated_at)
                VALUES ('__system__', :key, :val, NOW())
                ON CONFLICT (customer_id, memory_key)
                DO UPDATE SET memory_value = :val, updated_at = NOW()
            """), {"key": _PROPOSALS_KEY, "val": value})
            self._db.commit()
        except Exception as exc:
            logger.debug("Failed to persist optimizer proposals: %s", exc)
            try:
                self._db.rollback()
            except Exception:
                pass

    def mark_completed(self, run_id: str) -> None:
        """Record that the optimizer ran after this run_id."""
        entry = {
            "last_run_id": run_id,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        value = json.dumps(entry, default=str)

        try:
            self._db.execute(sa_text("""
                INSERT INTO client_memory (customer_id, memory_key, memory_value, updated_at)
                VALUES ('__system__', :key, :val, NOW())
                ON CONFLICT (customer_id, memory_key)
                DO UPDATE SET memory_value = :val, updated_at = NOW()
            """), {"key": _LAST_RUN_KEY, "val": value})
            self._db.commit()
        except Exception as exc:
            logger.debug("Failed to mark optimizer completion: %s", exc)
            try:
                self._db.rollback()
            except Exception:
                pass
