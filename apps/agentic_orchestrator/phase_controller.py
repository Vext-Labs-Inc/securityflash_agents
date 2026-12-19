"""
PhaseController - Manages phase transitions for SwarmManager.

Uses raw SQL for phase advancement (avoiding ORM mapper conflicts
with API models like RunPhaseEvent). Uses HTTP calls for terminal
phases (P14 scoring, P15 gate/finalization) where API services
have complex ORM dependencies.
"""
import json
import logging
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional
from uuid import UUID, uuid4

import requests
from sqlalchemy.orm import Session
from sqlalchemy import text as sa_text

from apps.api.models.pentest_phase import (
    PentestPhase,
    PHASE_TRANSITIONS,
    get_phase_display_name,
)
from apps.agentic_orchestrator.phase_config import (
    PHASE_COMPLETION_CRITERIA,
    LLM_REASONING_PHASES,
)

logger = logging.getLogger(__name__)


class PhaseController:
    """Controls phase transitions using raw SQL to avoid ORM mapper conflicts."""

    def __init__(self, orchestrator_id: str):
        self.actor = f"swarm_manager_{orchestrator_id}"
        self.api_url = os.getenv(
            "CONTROL_PLANE_INTERNAL_URL",
            "http://vext-api.vext.svc.cluster.local:8000"
        ).rstrip("/")
        self.internal_token = os.getenv("INTERNAL_SERVICE_TOKEN", "")

    # =========================================================================
    # PHASE STATE QUERIES
    # =========================================================================

    def get_current_phase(self, db: Session, run_id: UUID) -> Optional[PentestPhase]:
        """Get current phase from run via raw SQL."""
        result = db.execute(
            sa_text("SELECT current_phase FROM runs WHERE id = :rid"),
            {"rid": str(run_id)}
        ).fetchone()
        if not result or not result[0]:
            return None
        try:
            return PentestPhase(result[0])
        except ValueError:
            logger.warning("Unknown phase value: %s for run %s", result[0], run_id)
            return None

    def is_phase_complete(
        self, db: Session, run_id: UUID, phase: PentestPhase,
    ) -> bool:
        """Check if all tasks for the current phase are in terminal state."""
        criteria = PHASE_COMPLETION_CRITERIA.get(phase, "all_tasks_terminal")

        if criteria == "no_tasks_required":
            return True

        if criteria == "api_service_done":
            return True

        if criteria == "llm_reasoning_done":
            # Check if LLM reasoning marker exists for this phase
            result = db.execute(
                sa_text("""
                    SELECT COUNT(*) FROM run_phase_events
                    WHERE run_id = :rid
                      AND phase = :phase
                      AND event_type = 'PHASE_COMPLETED'
                """),
                {"rid": str(run_id), "phase": phase.value}
            ).scalar()
            return (result or 0) > 0

        # "all_tasks_terminal": check all tasks with this phase are terminal
        non_terminal = db.execute(
            sa_text("""
                SELECT COUNT(*) FROM swarm_tasks_v2
                WHERE run_id = :rid
                  AND phase = :phase
                  AND status NOT IN (
                      'SUCCESS', 'SUCCEEDED', 'FAILED', 'CANCELLED',
                      'ERROR', 'TIMEOUT', 'BLOCKED'
                  )
            """),
            {"rid": str(run_id), "phase": phase.value}
        ).scalar()

        # Also check there IS at least one task for this phase
        total = db.execute(
            sa_text("""
                SELECT COUNT(*) FROM swarm_tasks_v2
                WHERE run_id = :rid AND phase = :phase
            """),
            {"rid": str(run_id), "phase": phase.value}
        ).scalar()

        if total == 0:
            # No tasks yet — phase is not complete (tasks haven't been created)
            return False

        return non_terminal == 0  # All tasks terminal

    # =========================================================================
    # PHASE TRANSITIONS
    # =========================================================================

    def advance_phase(
        self, db: Session, run_id: UUID, next_phase: PentestPhase,
        message: Optional[str] = None,
    ) -> bool:
        """Advance run to next phase using raw SQL.

        Validates the transition, completes current phase, and starts next.
        """
        now = datetime.now(timezone.utc)

        # 1. Get current phase and phase_history
        result = db.execute(
            sa_text("SELECT current_phase, phase_history FROM runs WHERE id = :rid"),
            {"rid": str(run_id)}
        ).fetchone()
        if not result:
            logger.error("Run %s not found", run_id)
            return False

        current_phase_str = result[0]
        phase_history = result[1] or []

        # 2. Parse current phase
        current_phase = None
        if current_phase_str:
            try:
                current_phase = PentestPhase(current_phase_str)
            except ValueError:
                pass

        # 3. Validate transition
        allowed = PHASE_TRANSITIONS.get(current_phase, [])
        if next_phase not in allowed:
            logger.error(
                "Invalid phase transition %s -> %s for run %s (allowed: %s)",
                current_phase_str, next_phase.value, run_id,
                [p.value for p in allowed]
            )
            return False

        # 4. Complete current phase in history
        if current_phase:
            for entry in phase_history:
                if (entry.get("phase") == current_phase.value and
                        entry.get("status") == "IN_PROGRESS"):
                    entry["status"] = "COMPLETED"
                    entry["ended_at"] = now.isoformat()
                    break

            # Emit PHASE_COMPLETED event for current phase
            self._insert_event(
                db, run_id, "PHASE_COMPLETED", current_phase.value, now,
                f"Phase {get_phase_display_name(current_phase)} completed"
            )

        # 5. Add new phase to history
        phase_history.append({
            "phase": next_phase.value,
            "status": "IN_PROGRESS",
            "started_at": now.isoformat(),
            "ended_at": None,
        })

        # 6. Update run
        db.execute(
            sa_text("""
                UPDATE runs
                SET current_phase = :phase,
                    phase_history = CAST(:history AS jsonb),
                    last_activity_at = :now
                WHERE id = :rid
            """),
            {
                "phase": next_phase.value,
                "history": json.dumps(phase_history),
                "now": now,
                "rid": str(run_id),
            }
        )

        # 7. Emit PHASE_STARTED event for new phase
        self._insert_event(
            db, run_id, "PHASE_STARTED", next_phase.value, now,
            message or f"Phase {get_phase_display_name(next_phase)} started"
        )

        db.commit()
        logger.info(
            "Phase advanced: %s -> %s for run %s",
            current_phase_str or "None", next_phase.value, run_id
        )
        return True

    def complete_current_phase(
        self, db: Session, run_id: UUID, message: Optional[str] = None,
    ) -> bool:
        """Complete current phase without advancing (for LLM/API phases)."""
        now = datetime.now(timezone.utc)

        result = db.execute(
            sa_text("SELECT current_phase, phase_history FROM runs WHERE id = :rid"),
            {"rid": str(run_id)}
        ).fetchone()
        if not result or not result[0]:
            return False

        current_phase_str = result[0]
        phase_history = result[1] or []

        # Mark phase as completed in history
        for entry in phase_history:
            if (entry.get("phase") == current_phase_str and
                    entry.get("status") == "IN_PROGRESS"):
                entry["status"] = "COMPLETED"
                entry["ended_at"] = now.isoformat()
                break

        db.execute(
            sa_text("""
                UPDATE runs
                SET phase_history = CAST(:history AS jsonb),
                    last_activity_at = :now
                WHERE id = :rid
            """),
            {
                "history": json.dumps(phase_history),
                "now": now,
                "rid": str(run_id),
            }
        )

        self._insert_event(
            db, run_id, "PHASE_COMPLETED", current_phase_str, now,
            message or f"Phase {current_phase_str} completed"
        )

        db.commit()
        logger.info("Phase completed: %s for run %s", current_phase_str, run_id)
        return True

    def skip_phase(
        self,
        db: Session,
        run_id: UUID,
        phase: PentestPhase,
        reason: str,
    ) -> bool:
        """Mark a phase as skipped and emit PHASE_SKIPPED event."""
        now = datetime.now(timezone.utc)
        result = db.execute(
            sa_text("SELECT phase_history FROM runs WHERE id = :rid"),
            {"rid": str(run_id)},
        ).fetchone()
        if not result:
            logger.error("Run %s not found for skip_phase", run_id)
            return False

        phase_history = result[0] or []
        phase_history.append(
            {
                "phase": phase.value,
                "status": "SKIPPED",
                "skipped_at": now.isoformat(),
                "reason": reason,
            }
        )
        db.execute(
            sa_text(
                """
                UPDATE runs
                SET phase_history = CAST(:history AS jsonb),
                    last_activity_at = :now
                WHERE id = :rid
                """
            ),
            {
                "history": json.dumps(phase_history),
                "now": now,
                "rid": str(run_id),
            },
        )
        self._insert_event(
            db=db,
            run_id=run_id,
            event_type="PHASE_SKIPPED",
            phase=phase.value,
            ts=now,
            message=f"Phase {get_phase_display_name(phase)} skipped: {reason}",
        )
        db.commit()
        logger.info("Phase skipped: %s for run %s (reason=%s)", phase.value, run_id, reason)
        return True

    # =========================================================================
    # TERMINAL PHASE API CALLS
    # =========================================================================

    def run_scoring_and_finalize(self, run_id: UUID) -> Dict:
        """Call API to run Phase 14 scoring + Phase 15 gate finalization."""
        endpoints = [
            f"{self.api_url}/api/v1/internal/runs/{run_id}/completion/finalize",
            # Backward-compatible alias.
            f"{self.api_url}/api/v1/internal/runs/{run_id}/phase/score-and-finalize",
        ]

        last_error: Optional[Exception] = None
        for endpoint in endpoints:
            try:
                resp = requests.post(
                    endpoint,
                    headers={"X-Internal-Token": self.internal_token},
                    timeout=15,
                )
                # Try legacy alias only when canonical endpoint is not present.
                if resp.status_code == 404 and endpoint.endswith("/completion/finalize"):
                    continue
                resp.raise_for_status()
                result = resp.json()
                logger.info(
                    "Scoring + finalization for run %s via %s: status=%s, gate=%s",
                    run_id,
                    endpoint,
                    result.get("run_status"),
                    result.get("gate_passed"),
                )
                return result
            except Exception as e:
                last_error = e
                logger.warning("Phase 14/15 API call failed for run %s via %s: %s", run_id, endpoint, e)

        return {"error": str(last_error) if last_error else "unknown error"}

    # =========================================================================
    # EVENT EMISSION
    # =========================================================================

    def emit_event(
        self, db: Session, run_id: UUID, event_type: str,
        phase: Optional[str] = None, message: Optional[str] = None,
        task_id: Optional[UUID] = None,
    ) -> None:
        """Emit a phase event via raw SQL."""
        now = datetime.now(timezone.utc)
        self._insert_event(
            db, run_id, event_type, phase, now, message, task_id
        )
        db.commit()

    def _insert_event(
        self, db: Session, run_id: UUID, event_type: str,
        phase: Optional[str], ts: datetime,
        message: Optional[str] = None,
        task_id: Optional[UUID] = None,
    ) -> None:
        """Insert a phase event (no commit — caller manages transaction)."""
        db.execute(
            sa_text("""
                INSERT INTO run_phase_events
                  (id, run_id, event_type, phase, ts, actor, actor_type, message, task_id)
                VALUES
                  (:id, :run_id, :event_type, :phase, :ts, :actor, 'SWARM_MANAGER', :message, :task_id)
            """),
            {
                "id": str(uuid4()),
                "run_id": str(run_id),
                "event_type": event_type,
                "phase": phase,
                "ts": ts,
                "actor": self.actor,
                "message": message,
                "task_id": str(task_id) if task_id else None,
            }
        )
