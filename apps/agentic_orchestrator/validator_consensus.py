"""
3-Validator Consensus Engine for Bug Bounty False Positive Gating.

Collects votes from multiple validators and determines consensus.
Findings only reach VALIDATED or FALSE_POSITIVE status after 2/3+ agreement.
Split votes result in DISPUTED status for manual review.

Rules:
1. 2+ validators agree VALIDATED → VALIDATED
2. 2+ validators agree FALSE_POSITIVE → FALSE_POSITIVE
3. Split vote (1:1:1 or 2:1 with low confidence) → DISPUTED
4. All agree but avg confidence < 0.75 → CONFIDENCE_GATED
5. On severity dispute, use conservative (lower) severity
"""
import json
import logging
import os
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass

from sqlalchemy import text as sa_text
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

# Configuration
REQUIRED_VOTES = int(os.environ.get("VALIDATOR_CONSENSUS_VOTES", "3"))
CONSENSUS_THRESHOLD = int(os.environ.get("VALIDATOR_CONSENSUS_THRESHOLD", "2"))
CONFIDENCE_GATE = float(os.environ.get("VALIDATOR_CONFIDENCE_GATE", "0.75"))

# New quality gates (Pillar 2)
REQUIRE_INDEPENDENT_EVIDENCE = os.environ.get(
    "REQUIRE_INDEPENDENT_EVIDENCE", "true"
).lower() in ("true", "1", "yes")
CHECKLIST_MIN_SCORE = float(os.environ.get("CHECKLIST_MIN_SCORE", "0.7"))

# Severity ranking for conservative downgrade on disputes
SEVERITY_RANK = {
    "INFO": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4,
}
RANK_TO_SEVERITY = {v: k for k, v in SEVERITY_RANK.items()}


@dataclass
class ValidatorVote:
    """A single validator's vote on a finding."""
    validator_id: str
    status: str  # VALIDATED or FALSE_POSITIVE
    severity: str
    cvss_score: float
    cvss_vector: str
    confidence: float
    notes: str
    voted_at: str
    cwe_ids: List[str] = None
    cve_ids: List[str] = None
    has_independent_evidence: bool = False  # Replay-confirmed, not just LLM assessment
    checklist_score: float = 0.0  # Per-class checklist score (0.0-1.0)


@dataclass
class ConsensusResult:
    """Result of consensus evaluation."""
    consensus_status: str  # VALIDATED, FALSE_POSITIVE, DISPUTED, CONFIDENCE_GATED, PENDING
    final_severity: str
    final_cvss_score: float
    final_cvss_vector: str
    avg_confidence: float
    vote_count: int
    votes_validated: int
    votes_false_positive: int
    reason: str
    final_cwe_ids: List[str] = None
    final_cve_ids: List[str] = None


def record_vote(
    db: Session,
    finding_id: str,
    validator_id: str,
    status: str,
    severity: str = None,
    cvss_score: float = None,
    cvss_vector: str = None,
    confidence: float = None,
    notes: str = None,
    cwe_ids: List[str] = None,
    cve_ids: List[str] = None,
    has_independent_evidence: bool = False,
    checklist_score: float = 0.0,
) -> ConsensusResult:
    """Record a validator's vote and check if consensus is reached.

    Args:
        db: Database session
        finding_id: Finding UUID
        validator_id: Validator pod/instance ID
        status: VALIDATED or FALSE_POSITIVE
        severity: Validator's assessed severity
        cvss_score: CVSS score
        cvss_vector: CVSS vector string
        confidence: Confidence score 0.0-1.0
        notes: Validation notes
        has_independent_evidence: Whether validator independently reproduced (replay, not just LLM)
        checklist_score: Per-class checklist score (0.0-1.0)

    Returns:
        ConsensusResult with current consensus state
    """
    # Load existing votes
    existing_votes = _load_votes(db, finding_id)

    # Check for duplicate vote from same validator
    for v in existing_votes:
        if v.validator_id == validator_id:
            logger.info(
                "Validator %s already voted on finding %s, updating vote",
                validator_id, finding_id,
            )
            existing_votes = [v for v in existing_votes if v.validator_id != validator_id]
            break

    # Add new vote
    new_vote = ValidatorVote(
        validator_id=validator_id,
        status=status.upper(),
        severity=(severity or "MEDIUM").upper(),
        cvss_score=cvss_score or 0.0,
        cvss_vector=cvss_vector or "",
        confidence=confidence or 0.5,
        notes=notes or "",
        voted_at=datetime.now(timezone.utc).isoformat(),
        cwe_ids=cwe_ids or [],
        cve_ids=cve_ids or [],
        has_independent_evidence=has_independent_evidence,
        checklist_score=checklist_score,
    )
    all_votes = existing_votes + [new_vote]

    # Persist votes to database
    _save_votes(db, finding_id, all_votes)

    # Evaluate consensus
    result = _evaluate_consensus(all_votes)

    # If consensus reached, update finding status
    if result.consensus_status in ("VALIDATED", "FALSE_POSITIVE", "DISPUTED", "CONFIDENCE_GATED", "NEEDS_MANUAL"):
        _apply_consensus(db, finding_id, result)

    logger.info(
        "Consensus for finding %s: %s (votes=%d/%d, validated=%d, fp=%d, confidence=%.2f)",
        finding_id, result.consensus_status, result.vote_count, REQUIRED_VOTES,
        result.votes_validated, result.votes_false_positive, result.avg_confidence,
    )

    return result


def _load_votes(db: Session, finding_id: str) -> List[ValidatorVote]:
    """Load existing validator votes from the finding's validator_votes JSONB field."""
    try:
        row = db.execute(
            sa_text("SELECT validator_votes FROM findings WHERE id = :fid"),
            {"fid": finding_id},
        ).fetchone()

        if not row or not row[0]:
            return []

        votes_data = row[0]
        if isinstance(votes_data, str):
            votes_data = json.loads(votes_data)

        return [
            ValidatorVote(
                validator_id=v.get("validator_id", "unknown"),
                status=v.get("status", "PENDING"),
                severity=v.get("severity", "MEDIUM"),
                cvss_score=v.get("cvss_score", 0.0),
                cvss_vector=v.get("cvss_vector", ""),
                confidence=v.get("confidence", 0.5),
                notes=v.get("notes", ""),
                voted_at=v.get("voted_at", ""),
                cwe_ids=v.get("cwe_ids", []),
                cve_ids=v.get("cve_ids", []),
                has_independent_evidence=v.get("has_independent_evidence", False),
                checklist_score=v.get("checklist_score", 0.0),
            )
            for v in votes_data
        ]
    except Exception as e:
        logger.warning("Failed to load votes for finding %s: %s", finding_id, e)
        return []


def _save_votes(db: Session, finding_id: str, votes: List[ValidatorVote]) -> None:
    """Persist votes to the finding's validator_votes JSONB field."""
    votes_json = json.dumps([
        {
            "validator_id": v.validator_id,
            "status": v.status,
            "severity": v.severity,
            "cvss_score": v.cvss_score,
            "cvss_vector": v.cvss_vector,
            "confidence": v.confidence,
            "notes": v.notes,
            "voted_at": v.voted_at,
            "cwe_ids": v.cwe_ids or [],
            "cve_ids": v.cve_ids or [],
            "has_independent_evidence": v.has_independent_evidence,
            "checklist_score": v.checklist_score,
        }
        for v in votes
    ])

    try:
        db.execute(
            sa_text(
                "UPDATE findings SET "
                "validator_votes = CAST(:votes AS jsonb), "
                "consensus_count = :count "
                "WHERE id = :fid"
            ),
            {"votes": votes_json, "count": len(votes), "fid": finding_id},
        )
        db.commit()
    except Exception as e:
        logger.error("Failed to save votes for finding %s: %s", finding_id, e)
        db.rollback()


def _evaluate_consensus(votes: List[ValidatorVote]) -> ConsensusResult:
    """Evaluate consensus from collected votes.

    Returns ConsensusResult — may be PENDING if not enough votes yet.
    """
    vote_count = len(votes)

    # Not enough votes yet
    if vote_count < REQUIRED_VOTES:
        return ConsensusResult(
            consensus_status="PENDING",
            final_severity="MEDIUM",
            final_cvss_score=0.0,
            final_cvss_vector="",
            avg_confidence=0.0,
            vote_count=vote_count,
            votes_validated=sum(1 for v in votes if v.status == "VALIDATED"),
            votes_false_positive=sum(1 for v in votes if v.status == "FALSE_POSITIVE"),
            reason=f"Waiting for {REQUIRED_VOTES - vote_count} more vote(s)",
        )

    # Count votes by status
    validated_votes = [v for v in votes if v.status == "VALIDATED"]
    fp_votes = [v for v in votes if v.status == "FALSE_POSITIVE"]
    n_validated = len(validated_votes)
    n_fp = len(fp_votes)

    # Calculate average confidence
    all_confidences = [v.confidence for v in votes if v.confidence > 0]
    avg_confidence = sum(all_confidences) / len(all_confidences) if all_confidences else 0.0

    # Determine consensus
    if n_validated >= CONSENSUS_THRESHOLD:
        # Majority says VALIDATED
        if avg_confidence < CONFIDENCE_GATE:
            consensus_status = "CONFIDENCE_GATED"
            reason = (
                f"Validators agree VALIDATED ({n_validated}/{vote_count}) but "
                f"avg confidence {avg_confidence:.2f} < {CONFIDENCE_GATE} gate"
            )
        else:
            consensus_status = "VALIDATED"
            reason = f"{n_validated}/{vote_count} validators confirmed VALIDATED (confidence={avg_confidence:.2f})"

        # NEW: Independent evidence requirement
        # At least 1 validator must have replay-confirmed (not just LLM text assessment)
        if REQUIRE_INDEPENDENT_EVIDENCE and consensus_status == "VALIDATED":
            any_independent = any(v.has_independent_evidence for v in validated_votes)
            if not any_independent:
                consensus_status = "NEEDS_MANUAL"
                reason = (
                    f"Validators agree VALIDATED ({n_validated}/{vote_count}) but "
                    f"NO validator has independent evidence (all LLM-only) — "
                    f"requires manual review or replay confirmation"
                )
                logger.warning(
                    "INDEPENDENT_EVIDENCE_GATE: Finding has %d VALIDATED votes but "
                    "none with independent replay evidence — downgrading to NEEDS_MANUAL",
                    n_validated,
                )

        # NEW: Checklist score gate
        # Average checklist score across validated votes must meet threshold
        if consensus_status == "VALIDATED":
            checklist_scores = [v.checklist_score for v in validated_votes if v.checklist_score > 0]
            if checklist_scores:
                avg_checklist = sum(checklist_scores) / len(checklist_scores)
                if avg_checklist < CHECKLIST_MIN_SCORE:
                    consensus_status = "NEEDS_MANUAL"
                    reason = (
                        f"Validators agree VALIDATED ({n_validated}/{vote_count}) but "
                        f"avg checklist score {avg_checklist:.2f} < {CHECKLIST_MIN_SCORE} threshold — "
                        f"missing required evidence artifacts"
                    )
                    logger.warning(
                        "CHECKLIST_GATE: avg checklist score %.2f < %.2f — "
                        "downgrading to NEEDS_MANUAL",
                        avg_checklist, CHECKLIST_MIN_SCORE,
                    )

        # Use conservative severity (lowest among VALIDATED votes)
        final_severity = _conservative_severity(validated_votes)
        final_cvss = _aggregate_cvss(validated_votes)

    elif n_fp >= CONSENSUS_THRESHOLD:
        # Majority says FALSE_POSITIVE
        consensus_status = "FALSE_POSITIVE"
        reason = f"{n_fp}/{vote_count} validators confirmed FALSE_POSITIVE"
        final_severity = "INFO"
        final_cvss = (0.0, "")

    else:
        # Split vote — disputed
        consensus_status = "DISPUTED"
        reason = f"Split vote: {n_validated} VALIDATED, {n_fp} FALSE_POSITIVE"
        # Use conservative severity on disputes
        final_severity = _conservative_severity(votes)
        final_cvss = _aggregate_cvss(votes)

    # Merge CWE/CVE IDs from agreeing votes (union of all)
    if consensus_status == "VALIDATED":
        agreeing = validated_votes
    elif consensus_status == "FALSE_POSITIVE":
        agreeing = fp_votes
    else:
        agreeing = votes
    merged_cwe = sorted(set(cwe for v in agreeing for cwe in (v.cwe_ids or [])))
    merged_cve = sorted(set(cve for v in agreeing for cve in (v.cve_ids or [])))

    return ConsensusResult(
        consensus_status=consensus_status,
        final_severity=final_severity,
        final_cvss_score=final_cvss[0],
        final_cvss_vector=final_cvss[1],
        avg_confidence=avg_confidence,
        vote_count=vote_count,
        votes_validated=n_validated,
        votes_false_positive=n_fp,
        reason=reason,
        final_cwe_ids=merged_cwe or None,
        final_cve_ids=merged_cve or None,
    )


def _conservative_severity(votes: List[ValidatorVote]) -> str:
    """Return the most conservative (lowest) severity among votes.

    On disputes, we downgrade severity to reduce risk of false reports.
    """
    if not votes:
        return "MEDIUM"

    severities = [v.severity.upper() for v in votes if v.severity]
    if not severities:
        return "MEDIUM"

    # Return lowest severity
    min_rank = min(SEVERITY_RANK.get(s, 2) for s in severities)
    return RANK_TO_SEVERITY.get(min_rank, "MEDIUM")


def _aggregate_cvss(votes: List[ValidatorVote]) -> Tuple[float, str]:
    """Aggregate CVSS scores from multiple validators.

    Uses the minimum (most conservative) score.
    """
    scores = [v.cvss_score for v in votes if v.cvss_score and v.cvss_score > 0]
    vectors = [v.cvss_vector for v in votes if v.cvss_vector]

    if not scores:
        return (0.0, "")

    min_score = min(scores)
    # Use the vector from the vote with the minimum score
    min_vote = min(
        (v for v in votes if v.cvss_score and v.cvss_score > 0),
        key=lambda v: v.cvss_score,
    )
    return (min_score, min_vote.cvss_vector or (vectors[0] if vectors else ""))


def _apply_consensus(db: Session, finding_id: str, result: ConsensusResult) -> None:
    """Apply consensus result to the finding in the database."""
    # Map consensus status to finding validation_status
    status_map = {
        "VALIDATED": "VALIDATED",
        "FALSE_POSITIVE": "FALSE_POSITIVE",
        "DISPUTED": "NEEDS_MANUAL",
        "CONFIDENCE_GATED": "NEEDS_MANUAL",
        "NEEDS_MANUAL": "NEEDS_MANUAL",  # From independent evidence / checklist gates
    }
    validation_status = status_map.get(result.consensus_status, "PENDING")

    # EVIDENCE QUALITY GATE: injection findings MUST have structured exploit_evidence
    # to survive validation. Without HTTP proof, even unanimous VALIDATED → FALSE_POSITIVE.
    if validation_status == "VALIDATED":
        try:
            row = db.execute(
                sa_text(
                    "SELECT CAST(finding_type AS TEXT) as ft, exploit_evidence "
                    "FROM findings WHERE id = :fid"
                ),
                {"fid": finding_id},
            ).fetchone()
            if row:
                finding_type = (row[0] or "").lower().replace("-", "_")
                exploit_ev = row[1] if row[1] else {}
                injection_types = {
                    "sqli", "sql_injection", "xss", "xss_reflected", "xss_stored",
                    "xss_dom", "ssti", "command_injection", "cmdi", "crlf",
                    "nosql", "nosql_injection",
                }
                if finding_type in injection_types:
                    has_http = bool(exploit_ev.get("http_response"))
                    has_timing = bool(exploit_ev.get("timing"))
                    has_confirmation = bool(exploit_ev.get("confirmation_type"))
                    if not has_http and not has_timing and not has_confirmation:
                        logger.warning(
                            "EVIDENCE GATE: Overriding VALIDATED→FALSE_POSITIVE for injection "
                            "finding %s (%s) — no structured exploit evidence",
                            finding_id, finding_type,
                        )
                        validation_status = "FALSE_POSITIVE"
                        result = ConsensusResult(
                            consensus_status="FALSE_POSITIVE",
                            final_severity="INFO",
                            final_cvss_score=0.0,
                            final_cvss_vector="",
                            avg_confidence=result.avg_confidence,
                            vote_count=result.vote_count,
                            votes_validated=result.votes_validated,
                            votes_false_positive=result.votes_false_positive,
                            reason=f"EVIDENCE GATE: {result.reason} — overridden, no structured exploit evidence for injection finding",
                        )
        except Exception as eg_err:
            logger.debug("Evidence gate check failed for %s: %s", finding_id, eg_err)
            try:
                db.rollback()
            except Exception:
                pass

    try:
        db.execute(
            sa_text(
                "UPDATE findings SET "
                "validation_status = :status, "
                "consensus_status = :consensus, "
                "severity = CAST(:severity AS severity_enum), "
                "cvss_v3_1_score = :cvss_score, "
                "cvss_v3_1_vector = :cvss_vector, "
                "cwe_ids = CAST(:cwe_ids AS jsonb), "
                "cve_ids = CAST(:cve_ids AS jsonb) "
                "WHERE id = :fid"
            ),
            {
                "status": validation_status,
                "consensus": result.consensus_status,
                "severity": result.final_severity.lower(),
                "cvss_score": result.final_cvss_score,
                "cvss_vector": result.final_cvss_vector,
                "cwe_ids": json.dumps(result.final_cwe_ids or []),
                "cve_ids": json.dumps(result.final_cve_ids or []),
                "fid": finding_id,
            },
        )
        db.commit()
        logger.info(
            "Applied consensus %s to finding %s (severity=%s, cvss=%.1f)",
            result.consensus_status, finding_id, result.final_severity, result.final_cvss_score,
        )

        # === Immediate HackerOne reporting on VALIDATED findings ===
        # Don't wait for REPORTING stage — submit the moment consensus confirms
        if validation_status == "VALIDATED":
            try:
                _submit_to_hackerone_immediate(db, finding_id)
            except Exception as e:
                logger.warning("Immediate H1 report failed for %s: %s", finding_id, e)

            # === Slack notification for VALIDATED findings ===
            try:
                _notify_slack_validated(db, finding_id, result)
            except Exception as e:
                logger.warning("Slack notification failed for %s: %s", finding_id, e)

        # Phase 4: Publish validation outcome to ETR stream for technique graph feedback.
        # The orchestrator's _process_etr_stream will update TechniqueNode.validation_outcome.
        try:
            _publish_validation_to_etr_stream(db, finding_id, result.consensus_status)
        except Exception:
            pass  # Non-critical — technique graph feedback is best-effort

    except Exception as e:
        logger.error("Failed to apply consensus for finding %s: %s", finding_id, e)
        db.rollback()


def _submit_to_hackerone_immediate(db: Session, finding_id: str) -> None:
    """Submit a VALIDATED finding to HackerOne immediately — don't wait for REPORTING stage.

    Loads finding + project info, checks reporter eligibility, submits via H1 API,
    and stores the h1_report_id back on the finding row.
    """
    import asyncio
    from apps.agentic_orchestrator.hackerone_reporter import HackerOneReporter

    reporter = HackerOneReporter()
    if not reporter.enabled or not reporter.api_token:
        logger.debug("H1 reporter disabled or no API token — skipping immediate report for %s", finding_id)
        return

    # Load finding + project name (use actual DB column names)
    row = db.execute(
        sa_text(
            "SELECT f.id, f.title, f.description_md, f.severity, f.category, "
            "f.affected_target, f.reproducibility_md, f.validation_status, "
            "f.cvss_v3_1_score, f.cvss_v3_1_vector, f.hackerone_report_id, "
            "p.name AS project_name "
            "FROM findings f "
            "JOIN runs r ON r.id = f.run_id "
            "JOIN projects p ON p.id = r.project_id "
            "WHERE f.id = :fid"
        ),
        {"fid": finding_id},
    ).fetchone()

    if not row:
        logger.warning("Finding %s not found for immediate H1 report", finding_id)
        return

    project_name = row.project_name or ""
    h1_handle = reporter.get_h1_handle(project_name)
    if not h1_handle:
        logger.info("No H1 handle for project '%s' — skipping immediate report for %s", project_name, finding_id)
        return

    # Check if already reported (dedicated column on findings table)
    if row.hackerone_report_id:
        logger.info("Finding %s already reported to H1 as %s", finding_id, row.hackerone_report_id)
        return

    # Safety filter: skip findings whose titles indicate no vulnerability was found
    # (validator sometimes incorrectly marks negative findings as VALIDATED)
    title_lower = (row.title or "").lower()
    negative_patterns = [
        "no vulnerabilit", "no exploitable", "non-interactive", "no interactive",
        "no xss", "no reflected", "no stored", "no dom", "no injection",
        "no ssrf", "no idor", "no cors", "no sensitive", "not vulnerable",
        "no flaws", "no exposed", "no clickjacking", "unreachable",
    ]
    if any(pat in title_lower for pat in negative_patterns):
        logger.info("Skipping H1 report for negative finding %s: '%s'", finding_id[:8], row.title[:60])
        return

    finding_dict = {
        "id": str(row.id),
        "title": row.title,
        "description": row.description_md,
        "severity": row.severity,
        "category": row.category,
        "affected_url": row.affected_target,
        "evidence": row.reproducibility_md,
        "validation_status": row.validation_status,
        "cvss_score": row.cvss_v3_1_score,
        "cvss_vector": row.cvss_v3_1_vector,
    }

    if not reporter.should_report(finding_dict):
        logger.info("Finding %s does not meet H1 auto-report criteria (severity=%s)", finding_id, row.severity)
        return

    # submit_report is async — run in a new event loop
    try:
        loop = asyncio.new_event_loop()
        report_id = loop.run_until_complete(
            reporter.submit_report(finding_dict, h1_handle, project_name)
        )
        loop.close()
    except Exception as e:
        logger.warning("Async H1 submit failed for %s: %s", finding_id, e)
        return

    if report_id:
        # Store h1_report_id directly on the findings row
        try:
            db.execute(
                sa_text(
                    "UPDATE findings SET hackerone_report_id = :rid, submitted_at = now() WHERE id = :fid"
                ),
                {"rid": report_id, "fid": finding_id},
            )
            db.commit()
            logger.info(
                "IMMEDIATE H1 REPORT: finding %s -> %s report_id=%s (severity=%s)",
                finding_id[:8], h1_handle, report_id, row.severity,
            )
        except Exception as e:
            logger.error("Failed to store h1_report_id for %s: %s", finding_id, e)
            db.rollback()
    else:
        logger.warning("H1 report submission returned no report_id for finding %s", finding_id)


def _notify_slack_validated(db: Session, finding_id: str, result: ConsensusResult) -> None:
    """Send Slack notification when a finding is VALIDATED by consensus.

    Uses the SlackClient via SLACK_WEBHOOK_URL env var.
    """
    import asyncio

    webhook_url = os.environ.get("SLACK_WEBHOOK_URL")
    if not webhook_url:
        logger.debug("SLACK_WEBHOOK_URL not set — skipping Slack notification for %s", finding_id)
        return

    # Load finding details
    row = db.execute(
        sa_text(
            "SELECT f.title, f.affected_target, f.severity, f.cvss_v3_1_score, "
            "f.cwe_ids, f.cve_ids, p.name AS project_name "
            "FROM findings f "
            "JOIN runs r ON r.id = f.run_id "
            "JOIN projects p ON p.id = r.project_id "
            "WHERE f.id = :fid"
        ),
        {"fid": finding_id},
    ).fetchone()

    if not row:
        return

    title = row.title or "Unknown Finding"
    target = row.affected_target or "unknown"
    severity = (row.severity or "MEDIUM").upper()
    cvss = row.cvss_v3_1_score or result.final_cvss_score
    cwe_ids = row.cwe_ids or result.final_cwe_ids or []
    cve_ids = row.cve_ids or result.final_cve_ids or []
    project = row.project_name or "Unknown"

    # Build Slack message
    cwe_str = ", ".join(cwe_ids[:5]) if cwe_ids else "None"
    cve_str = ", ".join(cve_ids[:5]) if cve_ids else "None"

    severity_emoji = {
        "CRITICAL": ":rotating_light:",
        "HIGH": ":warning:",
        "MEDIUM": ":large_orange_diamond:",
        "LOW": ":information_source:",
    }.get(severity, ":bell:")

    message = (
        f"{severity_emoji} *VALIDATED FINDING* — {severity}\n\n"
        f"*{title}*\n"
        f"Target: `{target}`\n"
        f"Project: {project}\n"
        f"CVSS: {cvss}\n"
        f"CWE: {cwe_str}\n"
        f"CVE: {cve_str}\n"
        f"Consensus: {result.votes_validated}/{result.vote_count} validators (confidence: {result.avg_confidence:.2f})\n"
        f"Finding ID: `{finding_id[:8]}`"
    )

    import httpx
    try:
        # Synchronous send via httpx (we're in a sync context)
        with httpx.Client(timeout=10.0) as client:
            resp = client.post(webhook_url, json={"text": message})
            if resp.status_code in (200, 201, 202):
                logger.info("Slack notification sent for VALIDATED finding %s", finding_id[:8])
            else:
                logger.warning("Slack webhook returned %d for finding %s", resp.status_code, finding_id[:8])
    except Exception as e:
        logger.warning("Slack notification failed for %s: %s", finding_id[:8], e)


def _publish_validation_to_etr_stream(
    db: Session, finding_id: str, consensus_status: str
) -> None:
    """Publish validation outcome to the ETR stream for technique graph updates.

    Looks up the finding's run_id and publishes a validation event to
    disc:{run_id}:etr so the orchestrator can update the technique graph.
    """
    import json

    # Get run_id for this finding
    row = db.execute(
        sa_text("SELECT run_id FROM findings WHERE id = :fid"),
        {"fid": finding_id},
    ).fetchone()
    if not row:
        return

    run_id = str(row[0])

    redis_url = os.environ.get("REDIS_URL", "")
    if not redis_url:
        return

    try:
        from redis import Redis
        redis_client = Redis.from_url(redis_url, decode_responses=True, socket_timeout=5)
        stream_key = f"disc:{run_id}:etr"

        event_data = {
            "event_type": "validation_feedback",
            "finding_id": finding_id,
            "validation_outcome": consensus_status,
            "run_id": run_id,
        }
        redis_client.xadd(
            stream_key,
            {"data": json.dumps(event_data, default=str), "ts": ""},
            maxlen=10000,
        )
    except Exception as e:
        logger.debug("Failed to publish validation feedback to ETR stream: %s", e)
