"""Session event persistence and sequencing service."""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional
from datetime import datetime, timezone

from sqlalchemy import text
from sqlalchemy.orm import Session

from apps.api.models.session_event import SessionEvent
from apps.api.models.project import Project
from apps.api.models.run import Run
try:
    from apps.api.services.redaction_service import get_redaction_service
except ImportError:
    # Orchestrator doesn't have redaction_service; skip redaction
    def get_redaction_service():  # type: ignore[misc]
        class _Noop:
            def redact_meta(self, payload):
                return payload
        return _Noop()


def resolve_tenant_id(db: Session, run_id: str) -> str:
    """Resolve tenant/customer id from run -> project mapping."""
    run = db.query(Run).filter(Run.id == run_id).first()
    if not run:
        return "unknown"
    project = db.query(Project).filter(Project.id == run.project_id).first()
    return project.customer_id if project else "unknown"


def next_session_sequence(db: Session, session_id: str) -> int:
    """
    Allocate the next sequence number for a session atomically.
    Uses an upsert on session_event_sequences.
    """
    result = db.execute(
        text(
            """
            INSERT INTO session_event_sequences (session_id, last_seq)
            VALUES (:session_id, 1)
            ON CONFLICT (session_id)
            DO UPDATE SET last_seq = session_event_sequences.last_seq + 1
            RETURNING last_seq
            """
        ),
        {"session_id": session_id},
    )
    return int(result.scalar_one())


def _redact_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if payload is None:
        return None
    redaction = get_redaction_service()
    return redaction.redact_meta(payload)


def emit_session_event(
    db: Session,
    *,
    session_id: str,
    run_id: str,
    tenant_id: str,
    event_type: str,
    severity: str = "INFO",
    payload: Optional[Dict[str, Any]] = None,
    actor: Optional[str] = None,
    trace_id: Optional[str] = None,
    span_id: Optional[str] = None,
    redaction_applied: bool = True,
    allow_duplicate: bool = True,
) -> SessionEvent:
    """Persist a canonical session event with monotonic sequence."""
    if not allow_duplicate:
        existing = (
            db.query(SessionEvent)
            .filter(SessionEvent.session_id == session_id, SessionEvent.event_type == event_type)
            .first()
        )
        if existing:
            return existing

    redacted_payload = _redact_payload(payload) if redaction_applied else payload
    seq = next_session_sequence(db, session_id)
    event = SessionEvent(
        session_id=session_id,
        run_id=run_id,
        tenant_id=tenant_id,
        sequence_number=seq,
        ts=datetime.now(timezone.utc),
        event_type=event_type,
        severity=severity.upper(),
        payload=redacted_payload,
        redaction_applied=bool(redaction_applied),
        actor=actor,
        trace_id=trace_id,
        span_id=span_id,
    )
    db.add(event)
    db.flush()
    return event


def emit_session_events_batch(
    db: Session,
    *,
    session_id: str,
    run_id: str,
    tenant_id: str,
    events: Iterable[Dict[str, Any]],
    actor: Optional[str] = None,
    redaction_applied: bool = True,
) -> list[SessionEvent]:
    created: list[SessionEvent] = []
    for item in events:
        created.append(
            emit_session_event(
                db,
                session_id=session_id,
                run_id=run_id,
                tenant_id=tenant_id,
                event_type=item.get("event_type", "agent.log"),
                severity=item.get("severity", "INFO"),
                payload=item.get("payload"),
                actor=item.get("actor") or actor,
                trace_id=item.get("trace_id"),
                span_id=item.get("span_id"),
                redaction_applied=redaction_applied,
                allow_duplicate=True,
            )
        )
    return created


def serialize_session_event(event: SessionEvent) -> Dict[str, Any]:
    return {
        "event_id": str(event.id),
        "session_id": str(event.session_id),
        "run_id": str(event.run_id),
        "tenant_id": event.tenant_id,
        "sequence_number": event.sequence_number,
        "timestamp": event.ts.isoformat(),
        "type": event.event_type,
        "severity": event.severity,
        "payload": event.payload,
        "redaction_applied": event.redaction_applied,
        "actor": event.actor,
        "trace_id": event.trace_id,
        "span_id": event.span_id,
    }
