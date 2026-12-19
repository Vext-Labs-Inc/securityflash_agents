"""
EvaluatorAgent — Independent quality assessment of findings and campaigns.

Implements Anthropic's generator/evaluator (GAN) pattern: a SEPARATE agent
that critically evaluates the quality of findings and attack campaigns.
The evaluator is intentionally MORE SKEPTICAL than the generator agent.

Core capabilities:
  1. Finding evaluation — independent assessment of evidence quality,
     severity accuracy, true positive confidence, and reproduction completeness
  2. Campaign progress evaluation — sprint contract adherence, coverage gaps,
     quality grading (A-F)
  3. Sprint contract negotiation — define measurable success criteria before
     each phase
  4. Bug filing against campaigns — identify systemic issues in the attack
     campaign itself

Design principles (from Anthropic's insight):
  - Evaluator uses a DIFFERENT system prompt than the generator — tuned for
    critical assessment, not encouragement
  - Evaluator should be harder to satisfy than the generator
  - Evaluator findings are used for course correction, not punishment
  - Every finding goes through the evaluator before submission

Integration:
  Initialized in AGISecurityAgent.__init__().
  Before each phase in _adapt(): negotiate sprint contract.
  In _learn(): evaluate every finding before submission.
  Every 50 iterations: evaluate campaign progress, file bugs if needed.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Feature flag
EVALUATOR_AGENT_ENABLED = os.getenv("EVALUATOR_AGENT_ENABLED", "false").lower() == "true"

# Evaluator system prompt — intentionally skeptical
_EVALUATOR_SYSTEM_PROMPT = (
    "You are a senior security review board evaluating bug bounty submissions. "
    "You are SKEPTICAL by default. Most automated findings are false positives "
    "or low-quality noise. Your job is to REJECT weak findings and only accept "
    "findings with clear, reproducible, impactful evidence.\n\n"
    "Evaluation criteria:\n"
    "1. EVIDENCE: Is there concrete proof? HTTP response diffs, timing data, "
    "extracted data, or confirmed execution? 'nuclei said so' is NOT sufficient.\n"
    "2. SEVERITY: Is the severity rating accurate? Most automated tools "
    "over-rate severity. A reflected XSS is not CRITICAL.\n"
    "3. TRUE POSITIVE: Could this be a false positive? Check for known FP "
    "patterns: WAF block pages misread as vulns, error pages misread as "
    "injection, generic 200 responses misread as IDOR.\n"
    "4. REPRODUCTION: Can a human reproduce this? Are the steps complete? "
    "Is the target URL specific? Are headers/cookies/payloads included?\n\n"
    "Be direct and specific in your criticism. If a finding is weak, say why."
)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

class EvaluationVerdict(str, Enum):
    """Evaluator's verdict on a finding."""
    ACCEPT = "ACCEPT"           # Finding is high-quality, submit it
    NEEDS_WORK = "NEEDS_WORK"   # Finding has potential but needs improvement
    REJECT = "REJECT"           # Finding is likely FP or too weak to submit


class CampaignGrade(str, Enum):
    """Grade for campaign progress evaluation."""
    A = "A"  # Excellent — exceeding contract
    B = "B"  # Good — meeting contract
    C = "C"  # Adequate — partially meeting contract
    D = "D"  # Poor — significantly below contract
    F = "F"  # Failing — not meeting any criteria


@dataclass
class EvaluationResult:
    """Result of evaluating a single finding."""
    verdict: EvaluationVerdict = EvaluationVerdict.NEEDS_WORK
    confidence: float = 0.5
    evidence_score: float = 0.0     # 0.0-1.0: quality of evidence
    severity_accurate: bool = True
    suggested_severity: str = ""     # only set if severity_accurate=False
    likely_true_positive: bool = True
    reproduction_complete: bool = True
    issues: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    reasoning: str = ""


@dataclass
class CampaignEvaluation:
    """Result of evaluating campaign progress."""
    grade: CampaignGrade = CampaignGrade.C
    coverage_achieved: float = 0.0
    quality_score: float = 0.0
    findings_quality_distribution: Dict[str, int] = field(default_factory=dict)
    untested_vectors: List[str] = field(default_factory=list)
    feedback: str = ""
    bugs: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class SprintContract:
    """Measurable success criteria for a testing phase."""
    target: str = ""
    phase: str = ""
    endpoint_coverage_target: float = 0.8
    attack_types_required: List[str] = field(default_factory=list)
    min_finding_quality: str = "CANDIDATE"  # minimum maturity level
    evidence_min_chars: int = 200
    max_false_positive_rate: float = 0.3
    time_budget_iterations: int = 100
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target": self.target,
            "phase": self.phase,
            "endpoint_coverage_target": self.endpoint_coverage_target,
            "attack_types_required": self.attack_types_required,
            "min_finding_quality": self.min_finding_quality,
            "evidence_min_chars": self.evidence_min_chars,
            "max_false_positive_rate": self.max_false_positive_rate,
            "time_budget_iterations": self.time_budget_iterations,
        }


@dataclass
class CampaignBug:
    """A 'bug' filed against the attack campaign itself."""
    issue_type: str          # coverage_gap, quality_issue, strategy_failure, efficiency
    description: str
    affected_component: str  # endpoint, phase, tool, strategy
    severity: str = "medium"  # low, medium, high
    suggestion: str = ""
    filed_at: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# Known false positive patterns
# ---------------------------------------------------------------------------

_KNOWN_FP_PATTERNS = [
    # WAF/CDN block pages misread as vulns
    {"signal": "403", "context": "waf", "reason": "WAF block page, not a vulnerability"},
    {"signal": "access denied", "context": "block", "reason": "Access denied is defense, not vuln"},
    # Generic error pages
    {"signal": "500", "context": "error", "reason": "Server error may not indicate exploitability"},
    {"signal": "internal server error", "context": "", "reason": "Generic 500 without exploit proof"},
    # Reflected input without execution proof
    {"signal": "reflected", "context": "xss", "reason": "Input reflection without execution proof"},
    # CORS wildcard on public APIs
    {"signal": "access-control-allow-origin: *", "context": "cors",
     "reason": "CORS wildcard on public API is often intentional"},
    # Information disclosure that isn't sensitive
    {"signal": "server:", "context": "header", "reason": "Server header disclosure is typically informational"},
    {"signal": "x-powered-by", "context": "header", "reason": "Technology disclosure via headers is low-impact"},
]

# Evidence quality signals
_STRONG_EVIDENCE_SIGNALS = [
    "baseline_response", "exploit_response", "timing_delta",
    "extracted_data", "status_code_diff", "body_length_diff",
    "confirmed", "validated", "reproduced", "demonstrated",
]

_WEAK_EVIDENCE_SIGNALS = [
    "potential", "possible", "may be", "could be", "might",
    "appears to", "seems to", "detected", "observed",
    "nuclei", "scanner", "automated",
]


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class EvaluatorAgent:
    """
    Independent evaluator that critically assesses findings and campaigns.

    Uses a separate Cipher call with an evaluator persona that is
    intentionally more skeptical than the generator agent.

    Parameters
    ----------
    cipher_client :
        CipherClient instance with .generate() async method.
    run_id : str
        Current run ID.
    agent_id : str
        Current agent ID.
    redis_client : optional
        Redis client for publishing bugs and evaluations.
    """

    def __init__(
        self,
        cipher_client: Any,
        run_id: str = "",
        agent_id: str = "",
        redis_client: Any = None,
    ):
        self._cipher = cipher_client
        self._run_id = run_id
        self._agent_id = agent_id
        self._redis = redis_client

        # Track evaluations for campaign-level assessment
        self._evaluations: List[EvaluationResult] = []
        self._filed_bugs: List[CampaignBug] = []
        self._current_contract: Optional[SprintContract] = None

    # -----------------------------------------------------------------------
    # 1. Evaluate individual finding
    # -----------------------------------------------------------------------

    async def evaluate_finding(
        self,
        finding: Dict[str, Any],
        evidence: str = "",
        target_context: Optional[Dict[str, Any]] = None,
    ) -> EvaluationResult:
        """
        Independent assessment of a finding's quality.

        Checks:
        - Evidence sufficiency (not just 'nuclei said so')
        - Severity accuracy (not inflated)
        - True positive confidence (cross-check FP patterns)
        - Reproduction path completeness

        Returns EvaluationResult with verdict, issues, and suggestions.
        """
        if not EVALUATOR_AGENT_ENABLED:
            # When disabled, do a lightweight rule-based check
            return self._rule_based_evaluation(finding, evidence)

        # Try LLM-based evaluation
        try:
            return await self._llm_evaluate_finding(finding, evidence, target_context)
        except Exception as exc:
            logger.warning("EvaluatorAgent: LLM evaluation failed, using rules: %s", exc)
            return self._rule_based_evaluation(finding, evidence)

    def _rule_based_evaluation(
        self,
        finding: Dict[str, Any],
        evidence: str = "",
    ) -> EvaluationResult:
        """Rule-based finding evaluation (no LLM call)."""
        result = EvaluationResult()
        issues: List[str] = []
        suggestions: List[str] = []

        title = str(finding.get("title", "")).lower()
        evidence_text = evidence or str(finding.get("evidence", ""))
        exploit_ev = finding.get("exploit_evidence") or {}
        severity = str(finding.get("severity", "MEDIUM")).upper()

        # 1. Evidence quality
        evidence_len = len(evidence_text)
        if evidence_len < 50:
            result.evidence_score = 0.1
            issues.append("Evidence is extremely thin (< 50 chars)")
        elif evidence_len < 200:
            result.evidence_score = 0.3
            issues.append("Evidence is minimal — may not convince a reviewer")
            suggestions.append("Add HTTP response diffs or timing data")
        elif evidence_len < 500:
            result.evidence_score = 0.6
        else:
            result.evidence_score = 0.8

        # Boost for strong evidence signals
        strong_signals = sum(
            1 for s in _STRONG_EVIDENCE_SIGNALS
            if s in evidence_text.lower() or s in str(exploit_ev).lower()
        )
        result.evidence_score = min(1.0, result.evidence_score + strong_signals * 0.1)

        # Penalize for weak evidence signals
        weak_signals = sum(
            1 for s in _WEAK_EVIDENCE_SIGNALS
            if s in evidence_text.lower()
        )
        if weak_signals >= 3 and strong_signals == 0:
            issues.append("Evidence uses hedging language with no concrete proof")
            result.evidence_score = max(0.0, result.evidence_score - 0.2)

        # Has baseline comparison?
        has_baseline = bool(exploit_ev.get("baseline_response") and exploit_ev.get("exploit_response"))
        if has_baseline:
            result.evidence_score = min(1.0, result.evidence_score + 0.2)

        # 2. Severity accuracy
        finding_type = str(finding.get("finding_type", finding.get("category", ""))).lower()
        result.severity_accurate = True

        # Common over-ratings
        severity_overrate_patterns = {
            "xss_reflected": {"max": "MEDIUM", "reason": "Reflected XSS is typically MEDIUM"},
            "open_redirect": {"max": "MEDIUM", "reason": "Open redirect is typically MEDIUM"},
            "clickjacking": {"max": "LOW", "reason": "Clickjacking is typically LOW"},
            "cors": {"max": "MEDIUM", "reason": "CORS misconfiguration is typically MEDIUM"},
            "csrf": {"max": "MEDIUM", "reason": "CSRF is typically MEDIUM"},
            "header_injection": {"max": "MEDIUM", "reason": "Header injection is typically MEDIUM"},
            "info_disclosure": {"max": "LOW", "reason": "Information disclosure is typically LOW"},
        }
        sev_rank = {"INFO": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}

        for pattern, correction in severity_overrate_patterns.items():
            if pattern in finding_type or pattern in title:
                max_sev = correction["max"]
                if sev_rank.get(severity, 0) > sev_rank.get(max_sev, 0):
                    result.severity_accurate = False
                    result.suggested_severity = max_sev
                    issues.append(
                        f"Severity {severity} appears inflated — "
                        f"{correction['reason']}"
                    )
                break

        # 3. True positive check
        result.likely_true_positive = True
        for fp_pattern in _KNOWN_FP_PATTERNS:
            signal = fp_pattern["signal"]
            context = fp_pattern.get("context", "")
            if signal in evidence_text.lower():
                if not context or context in finding_type or context in title:
                    result.likely_true_positive = False
                    issues.append(
                        f"Possible false positive: {fp_pattern['reason']}"
                    )
                    break

        # 4. Reproduction completeness
        result.reproduction_complete = True
        has_url = bool(finding.get("url") or finding.get("affected_target"))
        has_payload = bool(finding.get("payload_used") or exploit_ev.get("payload"))
        has_steps = bool(finding.get("reproduction_steps"))

        if not has_url:
            result.reproduction_complete = False
            issues.append("Missing target URL — cannot reproduce")
            suggestions.append("Include specific endpoint URL")
        if not has_payload and finding_type not in ("info_disclosure", "misconfig"):
            result.reproduction_complete = False
            suggestions.append("Include the exact payload used")
        if not has_steps:
            suggestions.append("Add step-by-step reproduction instructions")

        # Determine verdict
        if (
            result.evidence_score >= 0.6
            and result.likely_true_positive
            and result.severity_accurate
            and result.reproduction_complete
        ):
            result.verdict = EvaluationVerdict.ACCEPT
            result.confidence = min(0.95, result.evidence_score)
        elif result.evidence_score >= 0.3 and result.likely_true_positive:
            result.verdict = EvaluationVerdict.NEEDS_WORK
            result.confidence = result.evidence_score * 0.7
        else:
            result.verdict = EvaluationVerdict.REJECT
            result.confidence = max(0.1, 1.0 - result.evidence_score)

        result.issues = issues
        result.suggestions = suggestions

        # Track for campaign evaluation
        self._evaluations.append(result)

        logger.info(
            "EvaluatorAgent (rules): verdict=%s confidence=%.2f evidence=%.2f "
            "issues=%d — %s",
            result.verdict.value, result.confidence, result.evidence_score,
            len(issues), finding.get("title", "untitled")[:60],
        )

        return result

    async def _llm_evaluate_finding(
        self,
        finding: Dict[str, Any],
        evidence: str,
        target_context: Optional[Dict[str, Any]],
    ) -> EvaluationResult:
        """LLM-based finding evaluation using Cipher with evaluator persona."""
        finding_summary = json.dumps({
            "title": finding.get("title", ""),
            "type": finding.get("finding_type", finding.get("category", "")),
            "severity": finding.get("severity", ""),
            "url": finding.get("url", finding.get("affected_target", "")),
            "payload": finding.get("payload_used", ""),
            "evidence": evidence[:1500] if evidence else str(finding.get("evidence", ""))[:1500],
        }, indent=2)

        prompt = (
            f"Evaluate this security finding for submission quality.\n\n"
            f"Finding:\n{finding_summary}\n\n"
            f"Respond with a JSON object:\n"
            f'{{"verdict": "ACCEPT"|"NEEDS_WORK"|"REJECT", '
            f'"confidence": 0.0-1.0, '
            f'"evidence_score": 0.0-1.0, '
            f'"severity_accurate": true|false, '
            f'"suggested_severity": "only if severity_accurate is false", '
            f'"likely_true_positive": true|false, '
            f'"reproduction_complete": true|false, '
            f'"issues": ["list of specific issues"], '
            f'"suggestions": ["list of improvements"]}}'
        )

        raw = await self._cipher.generate(
            prompt=prompt,
            system=_EVALUATOR_SYSTEM_PROMPT,
            temperature=0.1,  # Low temperature for consistent evaluation
            max_tokens=1024,
        )

        # Parse response
        import re
        json_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not json_match:
            logger.warning("EvaluatorAgent: no JSON in LLM response, falling back to rules")
            return self._rule_based_evaluation(finding, evidence)

        try:
            data = json.loads(json_match.group())
        except json.JSONDecodeError:
            return self._rule_based_evaluation(finding, evidence)

        verdict_str = data.get("verdict", "NEEDS_WORK").upper()
        verdict_map = {
            "ACCEPT": EvaluationVerdict.ACCEPT,
            "NEEDS_WORK": EvaluationVerdict.NEEDS_WORK,
            "REJECT": EvaluationVerdict.REJECT,
        }

        result = EvaluationResult(
            verdict=verdict_map.get(verdict_str, EvaluationVerdict.NEEDS_WORK),
            confidence=float(data.get("confidence", 0.5)),
            evidence_score=float(data.get("evidence_score", 0.5)),
            severity_accurate=bool(data.get("severity_accurate", True)),
            suggested_severity=str(data.get("suggested_severity", "")),
            likely_true_positive=bool(data.get("likely_true_positive", True)),
            reproduction_complete=bool(data.get("reproduction_complete", True)),
            issues=data.get("issues", []),
            suggestions=data.get("suggestions", []),
            reasoning=raw[:500],
        )

        self._evaluations.append(result)

        logger.info(
            "EvaluatorAgent (LLM): verdict=%s confidence=%.2f evidence=%.2f — %s",
            result.verdict.value, result.confidence, result.evidence_score,
            finding.get("title", "untitled")[:60],
        )

        return result

    # -----------------------------------------------------------------------
    # 2. Evaluate campaign progress
    # -----------------------------------------------------------------------

    async def evaluate_campaign_progress(
        self,
        run_stats: Dict[str, Any],
        findings: List[Dict[str, Any]],
        coverage: Dict[str, Any],
    ) -> CampaignEvaluation:
        """
        Evaluate overall campaign quality and progress.

        Assesses:
        - Coverage achievement vs contract
        - Finding quality distribution
        - Untested attack vectors
        - Overall grade (A-F)
        """
        evaluation = CampaignEvaluation()

        # Coverage metrics
        total_endpoints = coverage.get("total_endpoints", 1)
        tested_endpoints = coverage.get("tested_endpoints", 0)
        evaluation.coverage_achieved = min(1.0, tested_endpoints / max(1, total_endpoints))

        # Finding quality distribution
        quality_dist = {"ACCEPT": 0, "NEEDS_WORK": 0, "REJECT": 0}
        for ev in self._evaluations:
            quality_dist[ev.verdict.value] = quality_dist.get(ev.verdict.value, 0) + 1
        evaluation.findings_quality_distribution = quality_dist

        # Quality score: weighted by verdict
        total_evaluated = len(self._evaluations) or 1
        quality_score = (
            quality_dist.get("ACCEPT", 0) * 1.0
            + quality_dist.get("NEEDS_WORK", 0) * 0.5
            + quality_dist.get("REJECT", 0) * 0.0
        ) / total_evaluated
        evaluation.quality_score = quality_score

        # Untested vectors
        tested_types = set()
        for f in findings:
            ft = str(f.get("finding_type", f.get("category", ""))).lower()
            if ft:
                tested_types.add(ft)

        expected_types = {"xss", "sqli", "ssrf", "idor", "csrf", "open_redirect"}
        untested = expected_types - tested_types
        evaluation.untested_vectors = sorted(untested)

        # Grade calculation
        contract = self._current_contract
        if contract:
            coverage_met = evaluation.coverage_achieved >= contract.endpoint_coverage_target
            quality_met = quality_score >= 0.6
            types_met = len(untested) <= 2

            if coverage_met and quality_met and types_met:
                evaluation.grade = CampaignGrade.A if quality_score >= 0.8 else CampaignGrade.B
            elif coverage_met or quality_met:
                evaluation.grade = CampaignGrade.C
            elif evaluation.coverage_achieved >= 0.3:
                evaluation.grade = CampaignGrade.D
            else:
                evaluation.grade = CampaignGrade.F
        else:
            # No contract — grade on absolute metrics
            if evaluation.coverage_achieved >= 0.8 and quality_score >= 0.7:
                evaluation.grade = CampaignGrade.A
            elif evaluation.coverage_achieved >= 0.6 and quality_score >= 0.5:
                evaluation.grade = CampaignGrade.B
            elif evaluation.coverage_achieved >= 0.4:
                evaluation.grade = CampaignGrade.C
            elif evaluation.coverage_achieved >= 0.2:
                evaluation.grade = CampaignGrade.D
            else:
                evaluation.grade = CampaignGrade.F

        # Generate feedback
        feedback_lines = [
            f"Campaign grade: {evaluation.grade.value}",
            f"Coverage: {evaluation.coverage_achieved:.0%} of endpoints tested",
            f"Quality: {quality_score:.0%} ({quality_dist})",
            f"Findings evaluated: {total_evaluated}",
        ]
        if untested:
            feedback_lines.append(f"Untested vectors: {', '.join(untested)}")

        evaluation.feedback = "\n".join(feedback_lines)

        # Auto-file bugs for critical issues
        bugs = self._identify_campaign_bugs(
            evaluation, run_stats, findings,
        )
        evaluation.bugs = [
            {"type": b.issue_type, "description": b.description,
             "severity": b.severity, "suggestion": b.suggestion}
            for b in bugs
        ]
        self._filed_bugs.extend(bugs)

        logger.info(
            "EvaluatorAgent campaign eval: grade=%s coverage=%.0f%% quality=%.0f%% "
            "findings=%d bugs=%d",
            evaluation.grade.value,
            evaluation.coverage_achieved * 100,
            quality_score * 100,
            total_evaluated,
            len(bugs),
        )

        return evaluation

    # -----------------------------------------------------------------------
    # 3. Sprint contract negotiation
    # -----------------------------------------------------------------------

    async def negotiate_sprint_contract(
        self,
        target: str,
        tech_stack: Dict[str, str],
        available_iterations: int,
        phase: str = "ATTACK",
    ) -> SprintContract:
        """
        Define measurable success criteria before a testing phase.

        Adapts requirements based on tech stack and available time.
        """
        # Determine required attack types based on tech stack
        attack_types = ["xss", "sqli", "ssrf", "idor"]  # universal baseline

        tech_lower = " ".join(str(v) for v in tech_stack.values()).lower()

        if "graphql" in tech_lower:
            attack_types.extend(["graphql_injection", "batch_dos"])
        if "node" in tech_lower or "express" in tech_lower:
            attack_types.extend(["prototype_pollution", "nosql_injection"])
        if "java" in tech_lower or "spring" in tech_lower:
            attack_types.extend(["deserialization", "spel_injection"])
        if "php" in tech_lower:
            attack_types.extend(["lfi", "type_juggling"])
        if "django" in tech_lower or "flask" in tech_lower:
            attack_types.extend(["ssti", "mass_assignment"])

        # Scale coverage target by available time
        if available_iterations >= 200:
            coverage_target = 0.8
        elif available_iterations >= 100:
            coverage_target = 0.6
        else:
            coverage_target = 0.4

        contract = SprintContract(
            target=target,
            phase=phase,
            endpoint_coverage_target=coverage_target,
            attack_types_required=list(set(attack_types)),
            min_finding_quality="CANDIDATE",
            evidence_min_chars=200,
            max_false_positive_rate=0.3,
            time_budget_iterations=available_iterations,
        )

        self._current_contract = contract

        logger.info(
            "EvaluatorAgent: sprint contract — coverage=%.0f%% types=%d time=%d iters",
            coverage_target * 100,
            len(contract.attack_types_required),
            available_iterations,
        )

        return contract

    # -----------------------------------------------------------------------
    # 4. File bugs against campaign
    # -----------------------------------------------------------------------

    def file_bug(
        self,
        issue_type: str,
        description: str,
        affected_component: str,
        severity: str = "medium",
        suggestion: str = "",
    ) -> CampaignBug:
        """
        File a 'bug' against the attack campaign itself.

        These bugs go back to the planning layer for course correction.
        """
        bug = CampaignBug(
            issue_type=issue_type,
            description=description,
            affected_component=affected_component,
            severity=severity,
            suggestion=suggestion,
        )
        self._filed_bugs.append(bug)

        logger.warning(
            "EvaluatorAgent BUG: [%s] %s — %s (suggestion: %s)",
            severity, issue_type, description[:100],
            suggestion[:80] if suggestion else "none",
        )

        # Publish to Redis
        if self._redis:
            try:
                self._redis.xadd(
                    f"disc:{self._run_id}:evaluator_bugs",
                    {
                        "agent_id": self._agent_id,
                        "issue_type": issue_type,
                        "description": description[:500],
                        "affected_component": affected_component,
                        "severity": severity,
                        "suggestion": suggestion[:300],
                        "ts": str(time.time()),
                    },
                    maxlen=100,
                )
            except Exception as exc:
                logger.debug("EvaluatorAgent: Redis bug publish failed: %s", exc)

        return bug

    def get_bugs(self, severity: Optional[str] = None) -> List[CampaignBug]:
        """Retrieve filed bugs, optionally filtered by severity."""
        if severity:
            return [b for b in self._filed_bugs if b.severity == severity]
        return list(self._filed_bugs)

    def get_bug_summary_for_prompt(self) -> str:
        """Format recent bugs as context for the planning prompt."""
        if not self._filed_bugs:
            return ""

        recent = self._filed_bugs[-5:]
        lines = ["EVALUATOR BUGS (issues with current campaign):"]
        for bug in recent:
            lines.append(
                f"  - [{bug.severity.upper()}] {bug.issue_type}: "
                f"{bug.description[:120]}"
            )
            if bug.suggestion:
                lines.append(f"    Suggestion: {bug.suggestion[:100]}")
        lines.append("Address these issues in the next planning cycle.")

        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _identify_campaign_bugs(
        self,
        evaluation: CampaignEvaluation,
        run_stats: Dict[str, Any],
        findings: List[Dict[str, Any]],
    ) -> List[CampaignBug]:
        """Auto-identify systemic campaign issues."""
        bugs: List[CampaignBug] = []

        # Bug: low coverage despite many iterations
        iterations = run_stats.get("iterations", 0)
        if iterations > 100 and evaluation.coverage_achieved < 0.3:
            bugs.append(CampaignBug(
                issue_type="coverage_gap",
                description=(
                    f"After {iterations} iterations, only "
                    f"{evaluation.coverage_achieved:.0%} endpoint coverage. "
                    f"Agent may be stuck on a small subset of endpoints."
                ),
                affected_component="strategy",
                severity="high",
                suggestion="Diversify endpoint targeting — spread across all discovered URLs",
            ))

        # Bug: high rejection rate
        reject_count = evaluation.findings_quality_distribution.get("REJECT", 0)
        total_evaluated = sum(evaluation.findings_quality_distribution.values()) or 1
        if reject_count / total_evaluated > 0.5 and total_evaluated >= 5:
            bugs.append(CampaignBug(
                issue_type="quality_issue",
                description=(
                    f"{reject_count}/{total_evaluated} findings rejected by evaluator. "
                    f"Agent is producing too much noise."
                ),
                affected_component="finding_quality",
                severity="high",
                suggestion=(
                    "Focus on depth over breadth — verify findings before submitting. "
                    "Add baseline comparisons to all exploit evidence."
                ),
            ))

        # Bug: no reproduction steps on submitted findings
        no_repro = sum(
            1 for f in findings
            if not f.get("reproduction_steps") and not f.get("payload_used")
        )
        if no_repro > 3:
            bugs.append(CampaignBug(
                issue_type="quality_issue",
                description=(
                    f"{no_repro} findings submitted without reproduction steps. "
                    f"These will likely be rejected by the bug bounty platform."
                ),
                affected_component="evidence_collection",
                severity="medium",
                suggestion="Always include payload, URL, and step-by-step reproduction",
            ))

        # Bug: untested attack vectors
        if len(evaluation.untested_vectors) >= 3:
            bugs.append(CampaignBug(
                issue_type="coverage_gap",
                description=(
                    f"Major attack vectors untested: "
                    f"{', '.join(evaluation.untested_vectors[:5])}"
                ),
                affected_component="attack_breadth",
                severity="medium",
                suggestion=(
                    f"Allocate iterations to test: "
                    f"{', '.join(evaluation.untested_vectors[:3])}"
                ),
            ))

        # Bug: single endpoint domination
        endpoint_counts: Dict[str, int] = {}
        for f in findings:
            url = str(f.get("url", f.get("affected_target", "")))
            if url:
                endpoint_counts[url] = endpoint_counts.get(url, 0) + 1
        if endpoint_counts:
            max_endpoint = max(endpoint_counts.values())
            if max_endpoint > 5 and len(findings) > 5:
                dominant = [
                    url for url, c in endpoint_counts.items() if c == max_endpoint
                ][0]
                bugs.append(CampaignBug(
                    issue_type="efficiency",
                    description=(
                        f"Agent spent disproportionate effort on {dominant} "
                        f"({max_endpoint} findings). Other endpoints may be neglected."
                    ),
                    affected_component="strategy",
                    severity="low",
                    suggestion="Rotate to untested endpoints after 3 findings per URL",
                ))

        return bugs
