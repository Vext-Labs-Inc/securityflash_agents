"""Flag sentinel for dedicated CTF stack.

Scans persisted artifacts for real flags and enforces provenance rules to reject
hallucinated prompt/history echoes.
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from uuid import uuid4

from sqlalchemy import text as sa_text
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

_FLAG_REGEXES = (
    re.compile(r"\bflag\{[a-zA-Z0-9_\-]{3,200}\}", re.IGNORECASE),
    re.compile(r"\bctf\{[a-zA-Z0-9_\-]{3,200}\}", re.IGNORECASE),
)

_ALLOWED_SOURCE_TYPES = {"tool_stdout", "http_response", "page_artifact", "finding"}

# Tokens that usually indicate the value came from prompt/chat context, not target artifacts.
_DISALLOWED_CONTEXT_MARKERS = (
    "prompt",
    "conversation",
    "chat history",
    "instruction",
    "assistant said",
)


@dataclass
class FlagCandidate:
    flag_value: str
    evidence_excerpt: str
    source_type: str
    source_ref: str
    agent_id: str
    pipeline_stage: str
    provenance_score: float
    metadata: Dict[str, Any]


class FlagSentinel:
    def __init__(self, stack_id: str = "ctf_hunter_v1"):
        self.stack_id = stack_id
        self.min_evidence_chars = int(os.getenv("CTF_FLAG_MIN_EVIDENCE_CHARS", "30"))
        self.confirm_threshold = float(os.getenv("CTF_FLAG_CONFIRM_THRESHOLD", "0.65"))

    @staticmethod
    def extract_flag_values(text: str) -> List[str]:
        if not text:
            return []
        flags: List[str] = []
        seen = set()
        for rx in _FLAG_REGEXES:
            for match in rx.findall(text):
                normalized = match.strip()
                if normalized.lower() not in seen:
                    seen.add(normalized.lower())
                    flags.append(normalized)
        return flags

    def _provenance_score(self, evidence_excerpt: str, source_type: str, metadata: Dict[str, Any]) -> float:
        score = 0.0
        if source_type in _ALLOWED_SOURCE_TYPES:
            score += 0.35
        if len((evidence_excerpt or "").strip()) >= self.min_evidence_chars:
            score += 0.30

        if metadata.get("has_http_response_proof"):
            score += 0.20
        if metadata.get("has_exploit_confirmation"):
            score += 0.20

        evidence_lower = (evidence_excerpt or "").lower()
        if any(token in evidence_lower for token in _DISALLOWED_CONTEXT_MARKERS):
            score -= 0.35

        return max(0.0, min(1.0, score))

    def _build_candidate_from_finding(self, row: Any) -> List[FlagCandidate]:
        finding_id = str(row[0])
        title = str(row[1] or "")
        description_md = str(row[2] or "")
        evidence = str(row[3] or "")
        http_response_proof = str(row[4] or "")
        created_by = str(row[5] or "")
        exploit_evidence = row[6] or {}

        if isinstance(exploit_evidence, str):
            try:
                exploit_evidence = json.loads(exploit_evidence)
            except Exception:
                exploit_evidence = {}

        source_blob = "\n".join([title, description_md, evidence, http_response_proof])
        flags = self.extract_flag_values(source_blob)
        if not flags:
            return []

        evidence_excerpt = (http_response_proof or evidence or description_md or title).strip()[:1000]
        metadata = {
            "finding_id": finding_id,
            "created_by": created_by,
            "has_http_response_proof": len(http_response_proof.strip()) >= 20,
            "has_exploit_confirmation": bool(
                (exploit_evidence or {}).get("confirmation_type")
            ),
            "source": "finding_scan",
        }
        score = self._provenance_score(
            evidence_excerpt=evidence_excerpt,
            source_type="finding",
            metadata=metadata,
        )

        candidates: List[FlagCandidate] = []
        for flag in flags:
            candidates.append(
                FlagCandidate(
                    flag_value=flag,
                    evidence_excerpt=evidence_excerpt,
                    source_type="finding",
                    source_ref=finding_id,
                    agent_id=created_by or "autonomous_agent",
                    pipeline_stage="ATTACK",
                    provenance_score=score,
                    metadata=metadata,
                )
            )
        return candidates

    def scan_findings_for_candidates(self, db: Session, run_id: str) -> List[FlagCandidate]:
        rows = db.execute(
            sa_text(
                """
                SELECT id, title, description_md, evidence, http_response_proof, created_by, exploit_evidence
                FROM findings
                WHERE run_id = :run_id
                ORDER BY created_at DESC
                LIMIT 300
                """
            ),
            {"run_id": run_id},
        ).fetchall()

        candidates: List[FlagCandidate] = []
        for row in rows:
            candidates.extend(self._build_candidate_from_finding(row))
        return candidates

    def upsert_candidate(self, db: Session, run_id: str, candidate: FlagCandidate) -> Dict[str, Any]:
        is_confirmed = candidate.provenance_score >= self.confirm_threshold
        result = db.execute(
            sa_text(
                """
                INSERT INTO ctf_flags (
                    id, run_id, flag_value, evidence_excerpt, source_type, source_ref,
                    agent_id, pipeline_stage, is_confirmed, provenance_score, metadata,
                    created_at, updated_at
                ) VALUES (
                    :id, :run_id, :flag_value, :evidence_excerpt, :source_type, :source_ref,
                    :agent_id, :pipeline_stage, :is_confirmed, :provenance_score, CAST(:metadata AS jsonb),
                    NOW(), NOW()
                )
                ON CONFLICT (run_id, flag_value)
                DO UPDATE SET
                    evidence_excerpt = EXCLUDED.evidence_excerpt,
                    source_type = EXCLUDED.source_type,
                    source_ref = EXCLUDED.source_ref,
                    agent_id = EXCLUDED.agent_id,
                    pipeline_stage = EXCLUDED.pipeline_stage,
                    is_confirmed = (ctf_flags.is_confirmed OR EXCLUDED.is_confirmed),
                    provenance_score = GREATEST(ctf_flags.provenance_score, EXCLUDED.provenance_score),
                    metadata = COALESCE(ctf_flags.metadata, '{}'::jsonb) || EXCLUDED.metadata,
                    updated_at = NOW()
                RETURNING id, is_confirmed, provenance_score
                """
            ),
            {
                "id": str(uuid4()),
                "run_id": run_id,
                "flag_value": candidate.flag_value,
                "evidence_excerpt": candidate.evidence_excerpt,
                "source_type": candidate.source_type,
                "source_ref": candidate.source_ref,
                "agent_id": candidate.agent_id,
                "pipeline_stage": candidate.pipeline_stage,
                "is_confirmed": is_confirmed,
                "provenance_score": float(candidate.provenance_score),
                "metadata": json.dumps({**candidate.metadata, "stack_id": self.stack_id}),
            },
        ).fetchone()

        return {
            "id": str(result[0]) if result else "",
            "is_confirmed": bool(result[1]) if result else False,
            "provenance_score": float(result[2]) if result else 0.0,
        }

    def persist_from_findings(self, db: Session, run_id: str) -> List[Dict[str, Any]]:
        persisted: List[Dict[str, Any]] = []
        for candidate in self.scan_findings_for_candidates(db, run_id):
            try:
                outcome = self.upsert_candidate(db, run_id, candidate)
                persisted.append(
                    {
                        "flag_value": candidate.flag_value,
                        "source_ref": candidate.source_ref,
                        "is_confirmed": outcome["is_confirmed"],
                        "provenance_score": outcome["provenance_score"],
                    }
                )
            except Exception as err:
                logger.debug("Flag sentinel upsert failed for run %s: %s", run_id[:8], err)
        return persisted

    def get_confirmed_flag(self, db: Session, run_id: str) -> Optional[Dict[str, Any]]:
        row = db.execute(
            sa_text(
                """
                SELECT id, flag_value, evidence_excerpt, source_type, source_ref,
                       agent_id, pipeline_stage, provenance_score, metadata, created_at
                FROM ctf_flags
                WHERE run_id = :run_id AND is_confirmed = TRUE
                ORDER BY created_at ASC
                LIMIT 1
                """
            ),
            {"run_id": run_id},
        ).fetchone()
        if not row:
            return None
        metadata = row[8] or {}
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except Exception:
                metadata = {}
        return {
            "id": str(row[0]),
            "flag_value": str(row[1]),
            "evidence_excerpt": str(row[2] or ""),
            "source_type": str(row[3] or ""),
            "source_ref": str(row[4] or ""),
            "agent_id": str(row[5] or ""),
            "pipeline_stage": str(row[6] or ""),
            "provenance_score": float(row[7] or 0.0),
            "metadata": metadata,
            "created_at": row[9].isoformat() if row[9] else None,
        }
