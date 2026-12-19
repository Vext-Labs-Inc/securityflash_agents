"""
Prompt Evolution Manager -- Wires the SelfEvolutionEngine into the orchestrator lifecycle.

Monitors per-run performance metrics (findings, validation rates, timing),
feeds them into the evolution engine for trend detection, and manages
the lifecycle of prompt mutations (propose -> test -> deploy).

Deployed mutations are served to agents at spawn time via
get_active_prompt_overrides() so that evolved prompts are injected
into the agent's system prompt automatically.

Feature flag: PROMPT_EVOLUTION_ENABLED (default false)
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

from sqlalchemy import text as sa_text
from sqlalchemy.orm import Session

from apps.unified_agent.self_evolution import (
    AgentMutation,
    PerformanceMetric,
    SelfEvolutionEngine,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROMPT_EVOLUTION_ENABLED = os.getenv(
    "PROMPT_EVOLUTION_ENABLED", "false"
).lower() in ("true", "1")

# How many completed runs between evolution cycles
PROMPT_EVOLUTION_CYCLE_RUNS = int(
    os.getenv("PROMPT_EVOLUTION_CYCLE_RUNS", "10")
)

# Client-memory key for tracking cycle count
_EVOLUTION_CYCLE_KEY = "EVOLUTION_CYCLE_COUNT"

# Client-memory key for persisted mutation history
_MUTATION_HISTORY_KEY = "PROMPT_EVOLUTION_MUTATIONS"


class PromptEvolutionManager:
    """Bridges SelfEvolutionEngine with the orchestrator's run lifecycle.

    Typical usage in the orchestrator finalization path::

        mgr = PromptEvolutionManager(db, llm_provider=llm)
        mgr.collect_run_metrics(run_id)
        await mgr.evolve_if_due()

    And at agent spawn::

        overrides = mgr.get_active_prompt_overrides("INJECTION")
    """

    def __init__(self, db: Session, llm_provider=None):
        self._db = db
        self._llm = llm_provider
        self.engine = SelfEvolutionEngine(llm_provider=llm_provider)
        self._enabled = PROMPT_EVOLUTION_ENABLED

    @property
    def enabled(self) -> bool:
        return self._enabled

    # ------------------------------------------------------------------
    # 1. Collect metrics from a completed run
    # ------------------------------------------------------------------

    def collect_run_metrics(self, run_id: str) -> Dict[str, Any]:
        """Query execution_telemetry + findings tables and feed into the engine.

        Builds a per-specialty PerformanceMetrics summary, then calls
        ``engine.record_run_results()`` so the trend tracker updates.

        Returns the computed metrics dict for observability.
        """
        if not self._enabled:
            return {"status": "disabled"}

        metrics: Dict[str, Any] = {}
        try:
            # -- aggregate findings --
            findings_row = self._db.execute(sa_text("""
                SELECT
                    COUNT(*) AS total,
                    COUNT(*) FILTER (WHERE validation_status = 'VALIDATED') AS validated,
                    COUNT(*) FILTER (WHERE validation_status = 'FALSE_POSITIVE') AS fp,
                    COUNT(DISTINCT affected_target) AS unique_endpoints
                FROM findings
                WHERE run_id = :rid
            """), {"rid": run_id}).fetchone()

            total_findings = findings_row[0] if findings_row else 0
            validated = findings_row[1] if findings_row else 0
            fp = findings_row[2] if findings_row else 0
            unique_eps = findings_row[3] if findings_row else 0

            # -- aggregate telemetry --
            telemetry_row = self._db.execute(sa_text("""
                SELECT
                    COUNT(*) AS total,
                    COUNT(*) FILTER (WHERE success = true) AS successes,
                    AVG(execution_time_sec) AS avg_time
                FROM execution_telemetry
                WHERE run_id = :rid
            """), {"rid": run_id}).fetchone()

            total_actions = telemetry_row[0] if telemetry_row else 0
            successes = telemetry_row[1] if telemetry_row else 0
            avg_time = float(telemetry_row[2] or 0) if telemetry_row else 0.0
            adapt_rate = (successes / max(total_actions, 1))

            # -- per-specialty breakdown from telemetry --
            specialty_rows = self._db.execute(sa_text("""
                SELECT
                    COALESCE(agent_specialty, 'unknown') AS specialty,
                    COUNT(*) FILTER (WHERE success = true) AS s,
                    COUNT(*) FILTER (WHERE success = false) AS f,
                    AVG(execution_time_sec) AS avg_t
                FROM execution_telemetry
                WHERE run_id = :rid
                GROUP BY agent_specialty
            """), {"rid": run_id}).fetchall()

            # Build per-specialty results for the evolution engine
            for row in specialty_rows:
                specialty = row[0] or "unknown"
                s_count = row[1] or 0
                f_count = row[2] or 0
                total = s_count + f_count
                if total == 0:
                    continue

                results = {
                    "general": {
                        "found": s_count,
                        "false_positives": f_count,
                        "time_seconds": float(row[3] or 0),
                    }
                }
                self.engine.record_run_results(run_id, specialty, results)

            metrics = {
                "run_id": run_id,
                "findings_count": total_findings,
                "validated_count": validated,
                "fp_count": fp,
                "unique_endpoints": unique_eps,
                "adaptation_success_rate": round(adapt_rate, 3),
                "avg_time_to_finding_sec": round(avg_time, 2),
                "specialties_tracked": len(specialty_rows),
            }

            logger.info(
                "PromptEvolution: collected metrics for run %s — "
                "%d findings (%d validated, %d FP), adapt_rate=%.2f",
                run_id[:8], total_findings, validated, fp, adapt_rate,
            )

        except Exception as exc:
            logger.warning(
                "PromptEvolution: metric collection failed for run %s: %s",
                run_id[:8], exc,
            )
            try:
                self._db.rollback()
            except Exception:
                pass
            metrics = {"status": "error", "error": str(exc)}

        return metrics

    # ------------------------------------------------------------------
    # 2. Trigger evolution cycle if enough runs have elapsed
    # ------------------------------------------------------------------

    async def evolve_if_due(self) -> Dict[str, Any]:
        """Check run count since last evolution and trigger if threshold met.

        Reads the cycle counter from ``client_memory`` (key
        EVOLUTION_CYCLE_COUNT). If >= ``PROMPT_EVOLUTION_CYCLE_RUNS``,
        runs: detect_degradations -> generate_mutations -> start_mutation_test.
        Resets the counter afterward.

        Returns a summary dict of the evolution cycle results.
        """
        if not self._enabled:
            return {"status": "disabled"}

        try:
            # Read current cycle count
            row = self._db.execute(sa_text("""
                SELECT memory_value FROM client_memory
                WHERE memory_key = :key
                LIMIT 1
            """), {"key": _EVOLUTION_CYCLE_KEY}).fetchone()

            cycle_count = 0
            customer_id = "__system__"
            if row and row[0]:
                try:
                    data = json.loads(row[0]) if isinstance(row[0], str) else row[0]
                    cycle_count = int(data.get("count", 0))
                    customer_id = data.get("customer_id", "__system__")
                except (json.JSONDecodeError, TypeError, ValueError):
                    cycle_count = 0

            cycle_count += 1

            if cycle_count < PROMPT_EVOLUTION_CYCLE_RUNS:
                # Not due yet -- persist incremented counter
                self._upsert_cycle_count(customer_id, cycle_count)
                return {
                    "status": "not_due",
                    "runs_until_next": PROMPT_EVOLUTION_CYCLE_RUNS - cycle_count,
                }

            # --- Evolution cycle ---
            logger.info(
                "PromptEvolution: cycle triggered after %d runs (threshold=%d)",
                cycle_count, PROMPT_EVOLUTION_CYCLE_RUNS,
            )

            # Step 1: Detect degradations
            degradations = self.engine.detect_degradations()
            if not degradations:
                self._upsert_cycle_count(customer_id, 0)
                return {"status": "no_degradations", "cycle_count_reset": True}

            results = {
                "status": "evolved",
                "degradations_found": len(degradations),
                "mutations_generated": 0,
                "tests_started": 0,
            }

            # Step 2: Generate mutations for top degradation
            for deg in degradations[:3]:
                mutations = await self.engine.generate_mutations(deg)
                results["mutations_generated"] += len(mutations)

                # Step 3: Start testing
                for mutation in mutations:
                    if self.engine.start_mutation_test(mutation):
                        results["tests_started"] += 1
                        self._persist_mutation(customer_id, mutation)

            # Reset counter
            self._upsert_cycle_count(customer_id, 0)

            logger.info(
                "PromptEvolution: cycle complete — %d degradations, "
                "%d mutations, %d tests started",
                results["degradations_found"],
                results["mutations_generated"],
                results["tests_started"],
            )
            return results

        except Exception as exc:
            logger.warning("PromptEvolution: evolution cycle failed: %s", exc)
            try:
                self._db.rollback()
            except Exception:
                pass
            return {"status": "error", "error": str(exc)}

    # ------------------------------------------------------------------
    # 3. Serve active prompt overrides to agents at spawn time
    # ------------------------------------------------------------------

    def get_active_prompt_overrides(self, specialty: str) -> Dict[str, str]:
        """Return deployed mutation overrides for a given agent specialty.

        Queries the ``client_memory`` table for mutations with
        status='DEPLOYED' matching the requested specialty.

        Returns a dict of override keys to override values suitable for
        injecting into the agent's system prompt or configuration.
        """
        if not self._enabled:
            return {}

        overrides: Dict[str, str] = {}
        try:
            row = self._db.execute(sa_text("""
                SELECT memory_value FROM client_memory
                WHERE memory_key = :key
                LIMIT 1
            """), {"key": _MUTATION_HISTORY_KEY}).fetchone()

            if not row or not row[0]:
                return {}

            mutations_data = json.loads(row[0]) if isinstance(row[0], str) else row[0]
            if not isinstance(mutations_data, list):
                return {}

            for entry in mutations_data:
                if not isinstance(entry, dict):
                    continue
                if entry.get("status") != "deployed":
                    continue
                target = entry.get("target_specialty", "").upper()
                if target != specialty.upper():
                    continue

                mut_type = entry.get("mutation_type", "unknown")
                mut_value = entry.get("mutated_value", "")
                if mut_value:
                    overrides[f"evolution.{mut_type}"] = mut_value

            if overrides:
                logger.debug(
                    "PromptEvolution: %d overrides for specialty %s",
                    len(overrides), specialty,
                )

        except Exception as exc:
            logger.warning(
                "PromptEvolution: failed to load overrides for %s: %s",
                specialty, exc,
            )
            try:
                self._db.rollback()
            except Exception:
                pass

        return overrides

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _upsert_cycle_count(self, customer_id: str, count: int) -> None:
        """Persist the evolution cycle counter to client_memory."""
        value = json.dumps({"count": count, "customer_id": customer_id,
                            "updated_at": time.time()})
        try:
            self._db.execute(sa_text("""
                INSERT INTO client_memory (customer_id, memory_key, memory_value, updated_at)
                VALUES (:cid, :key, :val, NOW())
                ON CONFLICT (customer_id, memory_key)
                DO UPDATE SET memory_value = :val, updated_at = NOW()
            """), {"cid": customer_id, "key": _EVOLUTION_CYCLE_KEY, "val": value})
            self._db.commit()
        except Exception as exc:
            logger.debug("PromptEvolution: cycle count persist failed: %s", exc)
            try:
                self._db.rollback()
            except Exception:
                pass

    def _persist_mutation(self, customer_id: str, mutation: AgentMutation) -> None:
        """Append a mutation record to client_memory for persistence."""
        entry = {
            "mutation_id": mutation.mutation_id,
            "target_specialty": mutation.target_specialty,
            "mutation_type": mutation.mutation_type,
            "description": mutation.description[:300],
            "hypothesis": mutation.hypothesis[:500],
            "status": mutation.status,
            "mutated_value": mutation.mutated_value[:2000] if mutation.mutated_value else "",
            "created_at": mutation.created_at,
        }
        try:
            row = self._db.execute(sa_text("""
                SELECT memory_value FROM client_memory
                WHERE customer_id = :cid AND memory_key = :key
            """), {"cid": customer_id, "key": _MUTATION_HISTORY_KEY}).fetchone()

            existing: List[Dict] = []
            if row and row[0]:
                try:
                    existing = json.loads(row[0]) if isinstance(row[0], str) else row[0]
                    if not isinstance(existing, list):
                        existing = []
                except (json.JSONDecodeError, TypeError):
                    existing = []

            # Deduplicate by mutation_id
            existing = [e for e in existing if e.get("mutation_id") != entry["mutation_id"]]
            existing.append(entry)
            existing = existing[-100:]  # Cap history

            value = json.dumps(existing, default=str)
            self._db.execute(sa_text("""
                INSERT INTO client_memory (customer_id, memory_key, memory_value, updated_at)
                VALUES (:cid, :key, :val, NOW())
                ON CONFLICT (customer_id, memory_key)
                DO UPDATE SET memory_value = :val, updated_at = NOW()
            """), {"cid": customer_id, "key": _MUTATION_HISTORY_KEY, "val": value})
            self._db.commit()
        except Exception as exc:
            logger.debug("PromptEvolution: mutation persist failed: %s", exc)
            try:
                self._db.rollback()
            except Exception:
                pass
