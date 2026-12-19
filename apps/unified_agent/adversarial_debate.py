"""
Adversarial Debate — Three-agent debate system for finding validation.

Replaces simple LLM-based validation with a structured prosecutor/defense/judge
debate. Each finding goes through three sequential LLM calls:

1. ProsecutorAgent: Argues the finding is VALIDATED based on evidence.
2. DefenseAgent: Argues the finding is FALSE_POSITIVE, citing known FP patterns.
3. JudgeAgent (Opus): Makes final determination citing both arguments.

This produces more reliable validation verdicts by forcing explicit consideration
of both sides before rendering judgment.

Feature flag: ADVERSARIAL_DEBATE_ENABLED (default: false)
"""
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

ADVERSARIAL_DEBATE_ENABLED = os.getenv(
    "ADVERSARIAL_DEBATE_ENABLED", "false"
).lower() in ("true", "1")

# Maximum words per argument to keep context windows manageable
_MAX_ARGUMENT_WORDS = 300


@dataclass
class DebateVerdict:
    """Result of an adversarial debate on a finding."""

    verdict: str  # "VALIDATED" or "FALSE_POSITIVE"
    reasoning: str
    prosecutor_argument: str
    defense_argument: str
    judge_reasoning: str
    confidence: float  # 0.0-1.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _truncate_to_words(text: str, max_words: int) -> str:
    """Truncate text to a maximum number of words."""
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]) + "..."


def _format_evidence(evidence: Dict[str, Any]) -> str:
    """Format evidence dict into a readable string for LLM prompts."""
    if not evidence:
        return "(no evidence provided)"
    parts = []
    for key, value in evidence.items():
        if isinstance(value, str) and len(value) > 500:
            value = value[:500] + "..."
        parts.append(f"  {key}: {value}")
    return "\n".join(parts)


def _format_fp_patterns(patterns: List[Dict]) -> str:
    """Format known false-positive patterns for the defense agent."""
    if not patterns:
        return "(no known FP patterns)"
    lines = []
    for p in patterns[:10]:
        reason = p.get("reason", "")
        vuln_class = p.get("vuln_class", "")
        conf = p.get("confidence", 0)
        lines.append(f"  - {vuln_class}: {reason} (conf={conf:.2f})")
    return "\n".join(lines)


_PROSECUTOR_SYSTEM = """You are a senior penetration tester acting as the PROSECUTOR in a finding validation debate.
Your job is to argue that this security finding is GENUINE and should be VALIDATED.

Focus on:
- Concrete evidence of exploitability (HTTP responses, error messages, data leaks)
- Reproduction steps that demonstrate the vulnerability
- Impact analysis showing real security risk
- Whether the evidence matches known vulnerability signatures

Be specific. Cite exact evidence. Do not speculate without basis.
Limit your argument to 300 words."""

_DEFENSE_SYSTEM = """You are a senior application security engineer acting as the DEFENSE in a finding validation debate.
Your job is to argue that this security finding is a FALSE POSITIVE.

Focus on:
- Common hallucination patterns in automated security testing
- Insufficient evidence (e.g., status codes that don't prove exploitation)
- Alternative benign explanations for the observed behavior
- Known false-positive patterns from previous engagements
- Missing reproduction steps or incomplete exploit chains
- Whether the "evidence" actually demonstrates a vulnerability vs. normal behavior

Be specific. Point out gaps in the prosecution's argument.
Limit your argument to 300 words."""

_JUDGE_SYSTEM = """You are the chief security officer acting as JUDGE in a finding validation debate.
You have heard arguments from both the Prosecutor (arguing VALIDATED) and Defense (arguing FALSE_POSITIVE).

Your task:
1. Evaluate both arguments on their merits
2. Cite specific points from EACH side that influenced your decision
3. Make a DEFINITIVE determination: VALIDATED or FALSE_POSITIVE
4. Assign a confidence score (0.0-1.0)

You MUST respond in valid JSON with exactly these fields:
{
  "verdict": "VALIDATED" or "FALSE_POSITIVE",
  "reasoning": "Your detailed reasoning citing both arguments",
  "confidence": 0.0-1.0
}

Be decisive. Every finding must receive a clear verdict."""


class AdversarialDebate:
    """Three-agent adversarial debate system for finding validation.

    Usage:
        debate = AdversarialDebate(llm_provider)
        verdict = debate.debate(finding_dict, evidence_dict, fp_patterns)
        if verdict.verdict == "VALIDATED":
            ...
    """

    def __init__(self, llm_provider):
        """Initialize the debate system.

        Args:
            llm_provider: LLM provider with a .chat() method. Must support
                model_override parameter for the judge (Opus).
        """
        self._llm = llm_provider
        self._enabled = ADVERSARIAL_DEBATE_ENABLED
        self._debate_count = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    def debate(
        self,
        finding: Dict[str, Any],
        evidence: Dict[str, Any],
        fp_patterns: List[Dict] = None,
    ) -> DebateVerdict:
        """Run a full adversarial debate on a finding.

        Args:
            finding: Finding dict with title, finding_type, severity, affected_target, etc.
            evidence: Evidence dict with HTTP responses, screenshots, tool output, etc.
            fp_patterns: Known false-positive patterns from client_memory.

        Returns:
            DebateVerdict with the final determination.
        """
        if not self._enabled:
            return DebateVerdict(
                verdict="PENDING",
                reasoning="Adversarial debate disabled",
                prosecutor_argument="",
                defense_argument="",
                judge_reasoning="",
                confidence=0.0,
            )

        self._debate_count += 1
        start_time = time.time()
        fp_patterns = fp_patterns or []

        finding_summary = (
            f"Title: {finding.get('title', 'Unknown')}\n"
            f"Type: {finding.get('finding_type', 'Unknown')}\n"
            f"Severity: {finding.get('severity', 'Unknown')}\n"
            f"Target: {finding.get('affected_target', 'Unknown')}\n"
            f"Description: {finding.get('description', '')[:500]}"
        )
        evidence_text = _format_evidence(evidence)

        # Step 1: Prosecutor argues VALIDATED
        prosecutor_argument = self._run_prosecutor(finding_summary, evidence_text)

        # Step 2: Defense argues FALSE_POSITIVE
        defense_argument = self._run_defense(
            finding_summary, evidence_text, prosecutor_argument, fp_patterns,
        )

        # Step 3: Judge renders verdict (using Opus)
        verdict = self._run_judge(
            finding_summary, evidence_text, prosecutor_argument, defense_argument,
        )

        elapsed = time.time() - start_time
        logger.info(
            "Debate #%d on '%s': %s (conf=%.2f, %.1fs)",
            self._debate_count,
            finding.get("title", "?")[:50],
            verdict.verdict,
            verdict.confidence,
            elapsed,
        )

        return verdict

    def _run_prosecutor(self, finding_summary: str, evidence_text: str) -> str:
        """Run the prosecutor agent to argue VALIDATED."""
        prompt = (
            f"FINDING UNDER REVIEW:\n{finding_summary}\n\n"
            f"EVIDENCE:\n{evidence_text}\n\n"
            "Present your argument for why this finding should be VALIDATED."
        )

        try:
            response = self._llm.chat(
                messages=[
                    {"role": "system", "content": _PROSECUTOR_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
            text = response if isinstance(response, str) else getattr(response, "content", str(response))
            return _truncate_to_words(text.strip(), _MAX_ARGUMENT_WORDS)

        except Exception as e:
            logger.warning("Prosecutor agent failed: %s", e)
            return f"(Prosecutor agent error: {e})"

    def _run_defense(
        self,
        finding_summary: str,
        evidence_text: str,
        prosecutor_argument: str,
        fp_patterns: List[Dict],
    ) -> str:
        """Run the defense agent to argue FALSE_POSITIVE."""
        fp_text = _format_fp_patterns(fp_patterns)
        prompt = (
            f"FINDING UNDER REVIEW:\n{finding_summary}\n\n"
            f"EVIDENCE:\n{evidence_text}\n\n"
            f"KNOWN FALSE-POSITIVE PATTERNS:\n{fp_text}\n\n"
            f"PROSECUTOR'S ARGUMENT:\n{prosecutor_argument}\n\n"
            "Present your argument for why this finding is a FALSE POSITIVE."
        )

        try:
            response = self._llm.chat(
                messages=[
                    {"role": "system", "content": _DEFENSE_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
            text = response if isinstance(response, str) else getattr(response, "content", str(response))
            return _truncate_to_words(text.strip(), _MAX_ARGUMENT_WORDS)

        except Exception as e:
            logger.warning("Defense agent failed: %s", e)
            return f"(Defense agent error: {e})"

    def _run_judge(
        self,
        finding_summary: str,
        evidence_text: str,
        prosecutor_argument: str,
        defense_argument: str,
    ) -> DebateVerdict:
        """Run the judge agent (Opus) to render a verdict."""
        prompt = (
            f"FINDING UNDER REVIEW:\n{finding_summary}\n\n"
            f"EVIDENCE:\n{evidence_text}\n\n"
            f"PROSECUTOR'S ARGUMENT (for VALIDATED):\n{prosecutor_argument}\n\n"
            f"DEFENSE'S ARGUMENT (for FALSE_POSITIVE):\n{defense_argument}\n\n"
            "Render your verdict as JSON."
        )

        try:
            response = self._llm.chat(
                messages=[
                    {"role": "system", "content": _JUDGE_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                model_override="opus",
            )
            text = response if isinstance(response, str) else getattr(response, "content", str(response))

            # Strip thinking tags if present (R1/Qwen3 models)
            if "<think>" in text:
                import re
                text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

            # Parse JSON from response
            judge_data = self._parse_judge_response(text)

            return DebateVerdict(
                verdict=judge_data.get("verdict", "FALSE_POSITIVE"),
                reasoning=judge_data.get("reasoning", ""),
                prosecutor_argument=prosecutor_argument,
                defense_argument=defense_argument,
                judge_reasoning=judge_data.get("reasoning", ""),
                confidence=float(judge_data.get("confidence", 0.5)),
            )

        except Exception as e:
            logger.warning("Judge agent failed: %s", e)
            # On judge failure, return PENDING so the finding gets retried
            return DebateVerdict(
                verdict="PENDING",
                reasoning=f"Judge agent error: {e}",
                prosecutor_argument=prosecutor_argument,
                defense_argument=defense_argument,
                judge_reasoning="",
                confidence=0.0,
            )

    @staticmethod
    def _parse_judge_response(text: str) -> Dict[str, Any]:
        """Extract JSON from the judge's response text."""
        # Try direct JSON parse first
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Try to extract JSON block from markdown code fences
        import re
        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        # Try to find any JSON object in the text
        brace_match = re.search(r"\{[^{}]*\"verdict\"[^{}]*\}", text, re.DOTALL)
        if brace_match:
            try:
                return json.loads(brace_match.group(0))
            except json.JSONDecodeError:
                pass

        # Fallback: try to extract verdict from text
        if "VALIDATED" in text.upper() and "FALSE_POSITIVE" not in text.upper():
            return {"verdict": "VALIDATED", "reasoning": text[:500], "confidence": 0.6}
        elif "FALSE_POSITIVE" in text.upper():
            return {"verdict": "FALSE_POSITIVE", "reasoning": text[:500], "confidence": 0.6}

        logger.warning("Could not parse judge response: %s", text[:200])
        return {"verdict": "FALSE_POSITIVE", "reasoning": "Unparseable judge response", "confidence": 0.3}

    def get_stats(self) -> Dict[str, Any]:
        """Return debate system statistics."""
        return {
            "enabled": self._enabled,
            "debates_conducted": self._debate_count,
        }
