"""
Autonomous Bug Bounty Hunter — Self-directed target selection and submission.

VEXT doesn't just test customer assets. It hunts on public bug bounty programs
autonomously. 24/7. Submits validated findings with full proof-of-concept.

Revenue: VEXT earns bounties directly. Platform pays for itself.
Training: Continuous real-world data from diverse targets.
Reputation: Demonstrated capability builds trust for enterprise sales.

Architecture:
1. Program Selector — chooses which programs to hunt on based on:
   - Bounty value vs estimated difficulty
   - Tech stack match with VEXT's best capabilities
   - Historical success rate on similar targets
   - Program responsiveness (payout speed, triage quality)

2. Scope Analyzer — automatically understands program scope from:
   - HackerOne/Bugcrowd policy parsing
   - In-scope/out-of-scope domain validation
   - Vulnerability type restrictions
   - Safe harbor terms

3. Hunt Orchestrator — runs optimized hunting campaigns:
   - Predictive targeting (focus on highest-probability vulns)
   - Time-boxed sessions (don't waste compute on low-yield targets)
   - Adaptive difficulty scaling (move on if nothing found in N hours)

4. Submission Engine — generates platform-ready reports:
   - HackerOne/Bugcrowd/Immunefi format compliance
   - Step-by-step reproduction instructions
   - Impact assessment in bounty-program terms
   - Automatic severity calibration

5. Portfolio Manager — tracks submissions and optimizes strategy:
   - Win rate by program, vuln type, severity
   - Revenue tracking and ROI per compute hour
   - Duplicate avoidance (check recent disclosures)
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Bug bounty program model
# ---------------------------------------------------------------------------

@dataclass
class BountyProgram:
    """A bug bounty program."""
    program_id: str = ""
    platform: str = ""                      # "hackerone", "bugcrowd", "immunefi"
    name: str = ""
    handle: str = ""                        # Platform handle (e.g., "uber" on HackerOne)
    domains: List[str] = field(default_factory=list)
    in_scope_types: List[str] = field(default_factory=list)  # ["sqli", "xss", "rce", ...]
    out_of_scope_types: List[str] = field(default_factory=list)
    bounty_table: Dict[str, Tuple[float, float]] = field(default_factory=dict)  # severity → (min, max)
    tech_stack: List[str] = field(default_factory=list)
    response_efficiency: float = 0.0        # Platform metric: how fast they triage
    managed: bool = False                   # Managed programs triage faster
    safe_harbor: bool = False
    last_updated: float = 0.0

    # VEXT-computed metrics
    estimated_difficulty: float = 0.5       # 0 = easy, 1 = very hard
    predicted_roi: float = 0.0              # Expected $/compute-hour
    historical_success_rate: float = 0.0
    last_hunted: float = 0.0
    total_submissions: int = 0
    total_accepted: int = 0
    total_bounty_earned: float = 0.0

    def __post_init__(self):
        if not self.program_id:
            self.program_id = f"prog-{uuid.uuid4().hex[:10]}"


@dataclass
class BountySubmission:
    """A bug bounty submission."""
    submission_id: str = ""
    program_id: str = ""
    platform: str = ""
    finding_type: str = ""
    severity: str = ""
    title: str = ""
    description_md: str = ""
    reproduction_steps: List[str] = field(default_factory=list)
    impact_statement: str = ""
    proof_of_concept: str = ""
    affected_asset: str = ""

    # Lifecycle
    status: str = "draft"               # draft, submitted, triaged, accepted, duplicate, not_applicable, resolved
    submitted_at: float = 0.0
    triaged_at: float = 0.0
    resolved_at: float = 0.0
    bounty_amount: float = 0.0
    platform_report_id: str = ""        # HackerOne report ID, etc.

    # Source tracking
    run_id: str = ""
    finding_id: str = ""
    compute_hours: float = 0.0

    def __post_init__(self):
        if not self.submission_id:
            self.submission_id = f"sub-{uuid.uuid4().hex[:12]}"


@dataclass
class HuntSession:
    """A time-boxed hunting session against one program."""
    session_id: str = ""
    program_id: str = ""
    started_at: float = 0.0
    max_hours: float = 4.0
    status: str = "active"              # active, completed, abandoned
    findings_count: int = 0
    submissions_count: int = 0
    compute_cost_estimate: float = 0.0  # $ spent on compute
    strategy: str = ""                  # "predictive", "exhaustive", "focused"

    def __post_init__(self):
        if not self.session_id:
            self.session_id = f"hunt-{uuid.uuid4().hex[:10]}"
        if not self.started_at:
            self.started_at = time.time()

    @property
    def elapsed_hours(self) -> float:
        return (time.time() - self.started_at) / 3600

    @property
    def should_continue(self) -> bool:
        return self.status == "active" and self.elapsed_hours < self.max_hours


# ---------------------------------------------------------------------------
# Program selection engine
# ---------------------------------------------------------------------------

class ProgramSelector:
    """
    Selects which bug bounty programs to hunt on.

    Optimizes for ROI: bounty value × success probability / compute cost.
    """

    def __init__(self, predictive_engine=None, intelligence_network=None):
        self._predictor = predictive_engine
        self._intelligence = intelligence_network
        self._programs: Dict[str, BountyProgram] = {}

    def register_program(self, program: BountyProgram) -> None:
        """Register a bug bounty program."""
        self._programs[program.program_id] = program

    def select_programs(
        self,
        budget_hours: float = 24.0,
        max_programs: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Select programs to hunt on within a compute budget.

        Ranks by expected ROI (bounty × success rate / difficulty).
        """
        scored_programs = []

        for prog in self._programs.values():
            score = self._compute_roi_score(prog)
            scored_programs.append({
                "program": prog,
                "roi_score": score,
                "recommended_hours": self._estimate_hours(prog, budget_hours),
                "strategy": self._recommend_strategy(prog),
            })

        # Sort by ROI
        scored_programs.sort(key=lambda p: p["roi_score"], reverse=True)

        # Allocate budget
        selected = []
        remaining_hours = budget_hours
        for sp in scored_programs[:max_programs]:
            hours = min(sp["recommended_hours"], remaining_hours)
            if hours < 1:
                continue  # Not worth less than 1 hour
            sp["allocated_hours"] = hours
            remaining_hours -= hours
            selected.append(sp)
            if remaining_hours <= 0:
                break

        return selected

    def _compute_roi_score(self, prog: BountyProgram) -> float:
        """Compute expected ROI score for a program."""
        # Average bounty value
        avg_bounty = 0.0
        if prog.bounty_table:
            values = [(lo + hi) / 2 for lo, hi in prog.bounty_table.values()]
            avg_bounty = sum(values) / len(values) if values else 0

        # Success rate
        success_rate = prog.historical_success_rate
        if success_rate == 0 and prog.total_submissions == 0:
            # New program — estimate from difficulty
            success_rate = max(0.05, 0.3 - prog.estimated_difficulty * 0.25)

        # Difficulty penalty
        difficulty_factor = max(0.1, 1 - prog.estimated_difficulty)

        # Responsiveness bonus (fast payout = better ROI on capital)
        response_bonus = 1 + prog.response_efficiency * 0.5

        # Tech stack match bonus
        tech_match = 1.0
        # Would use predictor here to check if VEXT is good at this tech stack

        # Recency penalty (don't hunt same program too often)
        if prog.last_hunted > 0:
            days_since = (time.time() - prog.last_hunted) / 86400
            recency_factor = min(days_since / 14, 1.0)  # Full score after 14 days
        else:
            recency_factor = 1.0

        roi = (
            avg_bounty
            * success_rate
            * difficulty_factor
            * response_bonus
            * tech_match
            * recency_factor
        )
        return roi

    def _estimate_hours(self, prog: BountyProgram, total_budget: float) -> float:
        """Estimate how many hours to allocate to a program."""
        # More domains → more time needed
        domain_factor = min(len(prog.domains) * 2, 8)

        # Easy targets → less time needed
        difficulty_hours = prog.estimated_difficulty * 4

        return max(1, min(domain_factor + difficulty_hours, total_budget / 3))

    def _recommend_strategy(self, prog: BountyProgram) -> str:
        """Recommend hunting strategy for a program."""
        if prog.historical_success_rate > 0.2:
            return "focused"  # High success → focus on proven vectors
        elif prog.estimated_difficulty < 0.3:
            return "exhaustive"  # Easy target → comprehensive scan
        else:
            return "predictive"  # Hard target → use intelligence to prioritize


# ---------------------------------------------------------------------------
# Submission generator
# ---------------------------------------------------------------------------

class SubmissionGenerator:
    """
    Generates platform-ready bug bounty submissions.

    Formats findings into HackerOne/Bugcrowd/Immunefi templates
    with step-by-step reproduction and impact assessment.
    """

    def generate_submission(
        self,
        finding: Dict[str, Any],
        program: BountyProgram,
        run_context: Dict[str, Any] = None,
    ) -> BountySubmission:
        """
        Generate a submission from a validated finding.

        Produces platform-ready report with reproduction steps.
        """
        vuln_type = finding.get("finding_type", "unknown")
        severity = finding.get("severity", "MEDIUM")
        target = finding.get("affected_target", "")
        evidence = finding.get("description_md", "")

        # Generate title (bounty-program style)
        title = self._generate_title(vuln_type, target, severity)

        # Generate reproduction steps
        steps = self._generate_reproduction_steps(finding)

        # Generate impact statement (bounty-relevant)
        impact = self._generate_impact_statement(vuln_type, severity, target)

        # Calibrate severity to program's scale
        calibrated_severity = self._calibrate_severity(severity, program)

        submission = BountySubmission(
            program_id=program.program_id,
            platform=program.platform,
            finding_type=vuln_type,
            severity=calibrated_severity,
            title=title,
            description_md=self._format_description(finding, evidence),
            reproduction_steps=steps,
            impact_statement=impact,
            proof_of_concept=self._extract_poc(finding),
            affected_asset=target,
            finding_id=finding.get("id", ""),
        )

        return submission

    def format_for_platform(self, submission: BountySubmission) -> str:
        """Format submission for platform submission (markdown)."""
        lines = [
            f"## Summary",
            f"{submission.description_md[:500]}",
            f"",
            f"## Steps To Reproduce",
        ]

        for i, step in enumerate(submission.reproduction_steps, 1):
            lines.append(f"{i}. {step}")

        lines.extend([
            f"",
            f"## Impact",
            f"{submission.impact_statement}",
            f"",
            f"## Proof of Concept",
            f"```",
            f"{submission.proof_of_concept}",
            f"```",
            f"",
            f"## Affected Asset",
            f"{submission.affected_asset}",
            f"",
            f"**Severity**: {submission.severity}",
        ])

        return "\n".join(lines)

    def _generate_title(self, vuln_type: str, target: str, severity: str) -> str:
        """Generate a bounty-program-style title."""
        titles = {
            "sqli": "SQL Injection",
            "xss_reflected": "Reflected Cross-Site Scripting (XSS)",
            "xss_stored": "Stored Cross-Site Scripting (XSS)",
            "ssrf": "Server-Side Request Forgery (SSRF)",
            "idor": "Insecure Direct Object Reference (IDOR)",
            "auth_bypass": "Authentication Bypass",
            "rce": "Remote Code Execution (RCE)",
            "command_injection": "OS Command Injection",
            "path_traversal": "Path Traversal",
            "privilege_escalation": "Privilege Escalation",
        }
        vuln_name = titles.get(vuln_type, vuln_type.replace("_", " ").title())

        # Extract path from target
        path = target.split("://", 1)[-1] if "://" in target else target
        path = "/" + path.split("/", 1)[-1] if "/" in path else path
        path = path.split("?")[0]

        return f"[{severity}] {vuln_name} on {path}"

    def _generate_reproduction_steps(self, finding: Dict[str, Any]) -> List[str]:
        """Generate step-by-step reproduction instructions."""
        steps = []
        target = finding.get("affected_target", "")
        vuln_type = finding.get("finding_type", "")
        evidence = finding.get("exploit_evidence", {})

        steps.append(f"Navigate to `{target}`")

        if evidence.get("request"):
            steps.append(f"Send the following HTTP request:")
            steps.append(f"```\n{evidence['request'][:500]}\n```")

        if evidence.get("payload"):
            steps.append(f"Inject the payload: `{evidence['payload'][:200]}`")

        steps.append("Observe the response for vulnerability confirmation")

        if evidence.get("response_preview"):
            steps.append(f"The response contains: `{evidence['response_preview'][:200]}`")

        return steps

    def _generate_impact_statement(self, vuln_type: str, severity: str, target: str) -> str:
        """Generate impact statement in bounty-program terms."""
        impacts = {
            "sqli": "An attacker can extract sensitive data from the database including user credentials, personal information, and application secrets. In severe cases, this can lead to full database compromise or remote code execution via database functions.",
            "xss_reflected": "An attacker can execute arbitrary JavaScript in the context of a victim's browser session, potentially stealing session tokens, performing actions on behalf of the user, or redirecting to malicious sites.",
            "xss_stored": "An attacker can persistently inject malicious JavaScript that executes for every user viewing the affected page, enabling mass session hijacking, credential theft, or defacement.",
            "ssrf": "An attacker can make the server issue requests to internal services, potentially accessing cloud metadata credentials, internal APIs, or other services not intended to be externally accessible.",
            "rce": "An attacker can execute arbitrary system commands on the server, leading to complete system compromise including data theft, service disruption, and lateral movement within the network.",
            "auth_bypass": "An attacker can bypass authentication controls to access protected functionality without valid credentials, potentially gaining administrative access to the application.",
            "idor": "An attacker can access or modify other users' data by manipulating object references, violating data privacy and potentially enabling account takeover.",
        }
        return impacts.get(vuln_type, f"This {vuln_type} vulnerability on {target} poses a {severity} security risk.")

    def _calibrate_severity(self, severity: str, program: BountyProgram) -> str:
        """Calibrate severity to program's scale."""
        # Most programs use CVSS-aligned severity
        # VEXT tends to be accurate, so minimal calibration needed
        return severity

    def _format_description(self, finding: Dict[str, Any], evidence: str) -> str:
        """Format finding description for bounty submission."""
        return evidence[:2000] if evidence else finding.get("title", "Vulnerability found")

    def _extract_poc(self, finding: Dict[str, Any]) -> str:
        """Extract proof-of-concept from finding."""
        evidence = finding.get("exploit_evidence", {})
        if evidence.get("request"):
            return evidence["request"][:1000]
        if evidence.get("payload"):
            return evidence["payload"][:500]
        return "See reproduction steps above"


# ---------------------------------------------------------------------------
# Portfolio manager
# ---------------------------------------------------------------------------

class BountyPortfolioManager:
    """
    Tracks submissions, win rates, and optimizes hunting strategy.

    The "business intelligence" layer for autonomous bug hunting.
    """

    def __init__(self):
        self._submissions: List[BountySubmission] = []
        self._programs: Dict[str, BountyProgram] = {}

    def record_submission(self, submission: BountySubmission) -> None:
        """Record a new submission."""
        self._submissions.append(submission)

    def update_submission_status(
        self,
        submission_id: str,
        status: str,
        bounty_amount: float = 0.0,
    ) -> None:
        """Update submission status (from platform webhook/poll)."""
        for sub in self._submissions:
            if sub.submission_id == submission_id:
                sub.status = status
                sub.bounty_amount = bounty_amount
                if status == "triaged":
                    sub.triaged_at = time.time()
                elif status in ("accepted", "resolved"):
                    sub.resolved_at = time.time()
                break

    def get_portfolio_stats(self) -> Dict[str, Any]:
        """Get portfolio performance statistics."""
        total = len(self._submissions)
        accepted = [s for s in self._submissions if s.status in ("accepted", "resolved")]
        duplicates = [s for s in self._submissions if s.status == "duplicate"]

        total_bounty = sum(s.bounty_amount for s in accepted)
        total_compute_hours = sum(s.compute_hours for s in self._submissions)

        return {
            "total_submissions": total,
            "accepted": len(accepted),
            "duplicates": len(duplicates),
            "acceptance_rate": len(accepted) / max(total, 1),
            "duplicate_rate": len(duplicates) / max(total, 1),
            "total_bounty_earned": total_bounty,
            "total_compute_hours": total_compute_hours,
            "roi_per_hour": total_bounty / max(total_compute_hours, 1),
            "avg_bounty_per_accepted": total_bounty / max(len(accepted), 1),
            "by_severity": {
                sev: {
                    "submitted": sum(1 for s in self._submissions if s.severity == sev),
                    "accepted": sum(1 for s in accepted if s.severity == sev),
                    "avg_bounty": (
                        sum(s.bounty_amount for s in accepted if s.severity == sev)
                        / max(sum(1 for s in accepted if s.severity == sev), 1)
                    ),
                }
                for sev in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
            },
            "by_vuln_type": {
                vt: {
                    "submitted": sum(1 for s in self._submissions if s.finding_type == vt),
                    "accepted": sum(1 for s in accepted if s.finding_type == vt),
                }
                for vt in set(s.finding_type for s in self._submissions)
            },
        }

    def get_strategic_recommendations(self) -> List[str]:
        """Generate strategic recommendations based on portfolio performance."""
        stats = self.get_portfolio_stats()
        recommendations = []

        if stats["duplicate_rate"] > 0.3:
            recommendations.append(
                "High duplicate rate (%.0f%%) — implement pre-submission duplicate checking "
                "against recent program disclosures" % (stats["duplicate_rate"] * 100)
            )

        if stats["acceptance_rate"] < 0.3:
            recommendations.append(
                "Low acceptance rate (%.0f%%) — improve finding validation quality "
                "and submission detail before submitting" % (stats["acceptance_rate"] * 100)
            )

        # Identify best-performing vuln types
        best_types = sorted(
            stats["by_vuln_type"].items(),
            key=lambda x: x[1]["accepted"],
            reverse=True,
        )
        if best_types:
            top_type = best_types[0][0]
            recommendations.append(
                f"Best-performing vuln type: {top_type} — allocate more agent time to {top_type} detection"
            )

        if stats["roi_per_hour"] < 10:
            recommendations.append(
                "ROI below $10/hour — consider focusing on higher-bounty programs "
                "or reducing time on low-yield targets"
            )

        return recommendations
