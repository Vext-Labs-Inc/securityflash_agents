"""Cipher Triage Agent — automated senior pentester review for INCONCLUSIVE findings.

Sits between hypothesis workers and validators. Uses ONE Opus call to
evaluate evidence quality and decide: RETRY, DISMISS, or ESCALATE.

Generates RL reward signals for the Foundry training pipeline.
"""
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

TRIAGE_SYSTEM_PROMPT = """You are a senior penetration tester reviewing findings before they reach the client report. Your job: determine if this finding has REAL exploitable evidence or is just an untested theory.

You are ruthlessly honest. Hypotheses are not findings. HTTP 403s are not bypasses. Timeout errors are not vulnerabilities. A finding without proof is noise."""

TRIAGE_USER_PROMPT_TEMPLATE = """FINDING UNDER REVIEW:
- Vulnerability type: {vuln_type}
- Target endpoint: {endpoint}
- Claimed severity: {severity}
- Title: {finding_title}

HYPOTHESIS (what the agent was testing):
{reasoning}

TEST PROCEDURE:
{test_procedure}

VERDICT: {verdict_str}

PROOF TEXT:
{proof}

RAW TEST OUTPUT (last 500 chars):
{test_output}

EVIDENCE QUALITY: {evidence_quality}
HTTP Exchanges: {num_exchanges}
Status codes seen: {status_codes}

EVALUATE:
1. Does the proof contain ACTUAL HTTP responses (status codes, headers, body)? Or just a theory?
2. Did the agent actually reach the endpoint? (any real HTTP status code)
3. Does the evidence match the claimed vuln type?
4. If retesting: what EXACT request would confirm or deny this?

DECISION RULES:
- DISMISS if proof is entirely theoretical with no HTTP evidence
- DISMISS if all requests failed/timed out with no signal
- RETRY if endpoint was reached + some anomaly detected but proof incomplete
- RETRY if WAF blocked initial test but bypass is plausible
- ESCALATE only if: evidence is ambiguous AND severity is HIGH/CRITICAL AND the hypothesis is novel
- Default to DISMISS when in doubt — quality over quantity

Return ONLY valid JSON:
{{"decision": "RETRY|DISMISS|ESCALATE", "confidence": 0.0-1.0, "reasoning": "2-3 sentences", "retry_instructions": "if RETRY: exact payload + expected response", "escalation_summary": "if ESCALATE: 3 lines for human reviewer"}}"""


@dataclass
class TriageDecision:
    decision: str  # RETRY, DISMISS, ESCALATE
    confidence: float = 0.5
    reasoning: str = ""
    retry_instructions: str = ""
    escalation_summary: str = ""
    evidence_quality: str = "none"


def classify_evidence_quality(verdict: dict) -> tuple:
    """Classify the evidence in a verdict. Returns (quality_str, num_exchanges, status_codes)."""
    evidence = verdict.get("exploit_evidence") or verdict.get("evidence") or {}
    if isinstance(evidence, str):
        try:
            evidence = json.loads(evidence)
        except (json.JSONDecodeError, TypeError):
            evidence = {}

    exchanges = evidence.get("http_exchanges", []) if isinstance(evidence, dict) else []
    status_codes = [ex.get("status_code") for ex in exchanges if ex.get("status_code")]

    if not exchanges:
        proof = verdict.get("proof", "") or ""
        if len(proof) > 50:
            return "hypothesis_only", 0, []
        return "none", 0, []

    # Check if exchanges are real or synthesized proof_text entries
    real_exchanges = [ex for ex in exchanges if ex.get("type") != "proof_text" and ex.get("status_code")]
    if real_exchanges:
        if any(ex.get("body_snippet") for ex in real_exchanges):
            return "full_http", len(real_exchanges), status_codes
        return "partial_http", len(real_exchanges), status_codes

    return "hypothesis_only", len(exchanges), status_codes


def triage_inconclusive_finding(
    llm_provider,
    hypothesis: dict,
    verdict: dict,
    run_id: str,
    training_client=None,
) -> TriageDecision:
    """Evaluate an INCONCLUSIVE finding and decide RETRY/DISMISS/ESCALATE.

    Args:
        llm_provider: LLM provider with chat_json() method (should be Bedrock Opus).
        hypothesis: The original hypothesis dict.
        verdict: The worker's verdict dict.
        run_id: Current run ID.
        training_client: Optional training data client for reward signals.

    Returns:
        TriageDecision with the evaluation result.
    """
    evidence_quality, num_exchanges, status_codes = classify_evidence_quality(verdict)

    # Fast path: no evidence at all = auto-dismiss (save the LLM call)
    if evidence_quality == "none":
        decision = TriageDecision(
            decision="DISMISS",
            confidence=0.95,
            reasoning="No evidence whatsoever — no proof text, no HTTP exchanges, no test output.",
            evidence_quality="none",
        )
        _record_triage_reward(training_client, run_id, hypothesis, decision)
        return decision

    # Build prompt
    prompt = TRIAGE_USER_PROMPT_TEMPLATE.format(
        vuln_type=hypothesis.get("vuln_type", "unknown"),
        endpoint=hypothesis.get("target_endpoint", "unknown"),
        severity=verdict.get("severity", hypothesis.get("severity", "medium")),
        finding_title=verdict.get("finding_title", "Unknown"),
        reasoning=hypothesis.get("reasoning", "")[:300],
        test_procedure=hypothesis.get("test_procedure", "")[:300],
        verdict_str=verdict.get("verdict", "INCONCLUSIVE"),
        proof=(verdict.get("proof", "") or "")[:500],
        test_output=(verdict.get("test_output", "") or "")[-500:],
        evidence_quality=evidence_quality,
        num_exchanges=num_exchanges,
        status_codes=status_codes or "none",
    )

    start = time.monotonic()
    try:
        result = llm_provider.chat_json(
            system_prompt=TRIAGE_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
        )
        latency_ms = int((time.monotonic() - start) * 1000)
    except Exception as e:
        logger.warning("[%s] Triage LLM call failed: %s — defaulting to DISMISS", run_id[:8], e)
        decision = TriageDecision(
            decision="DISMISS",
            confidence=0.5,
            reasoning=f"LLM call failed: {e}",
            evidence_quality=evidence_quality,
        )
        _record_triage_reward(training_client, run_id, hypothesis, decision)
        return decision

    # Parse response
    decision_str = (result.get("decision", "DISMISS") or "DISMISS").upper()
    if decision_str not in ("RETRY", "DISMISS", "ESCALATE"):
        decision_str = "DISMISS"

    decision = TriageDecision(
        decision=decision_str,
        confidence=float(result.get("confidence", 0.5)),
        reasoning=result.get("reasoning", ""),
        retry_instructions=result.get("retry_instructions", ""),
        escalation_summary=result.get("escalation_summary", ""),
        evidence_quality=evidence_quality,
    )

    # Log the triage LLM trace for Foundry training
    if training_client:
        try:
            training_client.log_inference(
                run_id=run_id,
                provider="bedrock",
                model="claude-opus-4-6",
                system_prompt=TRIAGE_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
                response=json.dumps(result),
                latency_ms=latency_ms,
                context={
                    "phase": "cipher_triage",
                    "decision": decision.decision,
                    "evidence_quality": decision.evidence_quality,
                    "vuln_type": hypothesis.get("vuln_type", ""),
                },
                finding_discovered=False,
            )
        except Exception:
            pass

    _record_triage_reward(training_client, run_id, hypothesis, decision)

    logger.info(
        "[%s] TRIAGE %s (confidence=%.2f, evidence=%s): %s on %s — %s",
        run_id[:8],
        decision.decision,
        decision.confidence,
        decision.evidence_quality,
        verdict.get("finding_title", "?")[:50],
        hypothesis.get("target_endpoint", "?")[:50],
        decision.reasoning[:100],
    )

    return decision


def _record_triage_reward(training_client, run_id: str, hypothesis: dict, decision: TriageDecision):
    """Record reward signal for the Foundry RL pipeline."""
    if not training_client:
        return
    try:
        if decision.decision == "DISMISS":
            training_client.log_outcome(
                finding_id=hypothesis.get("id", ""),
                outcome_type="false_positive",
                context={"source": "cipher_triage", "reasoning": decision.reasoning[:200]},
            )
        # RETRY and ESCALATE rewards are recorded later when the outcome is known
    except Exception:
        pass


def notify_slack_escalation(
    run_id: str,
    hypothesis: dict,
    verdict: dict,
    triage_result: TriageDecision,
) -> None:
    """Send Slack notification for triage escalation."""
    webhook_url = os.environ.get("SLACK_WEBHOOK_URL")
    if not webhook_url:
        logger.debug("SLACK_WEBHOOK_URL not set — skipping triage escalation notification")
        return

    message = (
        ":mag: *CIPHER TRIAGE — Needs Human Review*\n\n"
        f"*{verdict.get('finding_title', 'Unknown')}*\n"
        f"Type: `{hypothesis.get('vuln_type', 'unknown')}`\n"
        f"Endpoint: `{hypothesis.get('target_endpoint', '')}`\n"
        f"Severity: {verdict.get('severity', hypothesis.get('severity', 'medium'))}\n"
        f"Evidence: {triage_result.evidence_quality}\n"
        f"Confidence: {triage_result.confidence:.0%}\n\n"
        f"*Triage Assessment:*\n{triage_result.escalation_summary or triage_result.reasoning}\n\n"
        f"Run: `{run_id[:8]}`"
    )

    try:
        import httpx
        with httpx.Client(timeout=10.0) as client:
            client.post(webhook_url, json={"text": message})
    except Exception as e:
        logger.warning("Slack escalation notification failed: %s", e)
