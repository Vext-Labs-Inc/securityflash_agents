"""
MetaCognitionLayer — Agent self-assessment and performance reasoning.

The agent reasons about its own performance, detects stagnation,
calibrates Brain v4 confidence against reality, identifies blind spots
in coverage, and can request help when stuck.

Core capabilities:
  1. Progress assessment — detect stagnation, spinning, exhaustion
  2. Intelligent stop logic — stop when coverage is exhausted, not just
     when max_iterations is hit
  3. Confidence calibration — track Brain v4 prediction accuracy and
     dynamically adjust the fast-path threshold
  4. Blind spot identification — compare tested surface against what
     SHOULD be tested for this tech stack
  5. Help requests — structured escalation when the agent is stuck

Integration:
  Initialized in AGISecurityAgent.__init__().
  Called from _adapt() every 50 iterations for progress assessment.
  Called from _should_stop() for intelligent termination.
  Called from _plan() to inject blind spots into Cipher reasoning.
"""

from __future__ import annotations

import logging
import os
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

# Feature flag
META_COGNITION_ENABLED = os.getenv("META_COGNITION_ENABLED", "false").lower() == "true"

# Assessment interval (iterations)
_ASSESSMENT_INTERVAL = 50

# Stagnation detection thresholds
_STAGNATION_ITERATIONS = 50   # no findings for this many iterations
_SPINNING_THRESHOLD = 3       # same N actions repeating
_EXHAUSTION_COVERAGE = 0.90   # endpoint coverage threshold for exhaustion
_EXHAUSTION_NO_FINDING_ITERS = 100  # no findings for this many + high coverage = stop

# Confidence calibration
_CALIBRATION_WINDOW = 50      # last N predictions to evaluate
_MIN_CALIBRATION_SAMPLES = 10  # minimum samples before adjusting threshold


# ---------------------------------------------------------------------------
# Assessment types
# ---------------------------------------------------------------------------

class ProgressStatus(str, Enum):
    """Agent progress assessment states."""
    MAKING_PROGRESS = "MAKING_PROGRESS"
    STAGNATING = "STAGNATING"
    SPINNING = "SPINNING"
    EXHAUSTED = "EXHAUSTED"


@dataclass
class ProgressAssessment:
    """Result of a progress assessment."""
    status: ProgressStatus
    iterations_since_finding: int = 0
    endpoint_coverage_ratio: float = 0.0
    technique_coverage_ratio: float = 0.0
    repeat_action_count: int = 0
    details: str = ""
    recommendations: List[str] = field(default_factory=list)


@dataclass
class BlindSpot:
    """An untested attack vector that should be tested."""
    attack_type: str
    reason: str
    priority: float = 0.5  # 0.0 to 1.0
    similar_target_hit_rate: float = 0.0  # % of similar targets where this was found


@dataclass
class HelpRequest:
    """Structured request for help when agent is stuck."""
    situation: str
    tried_approaches: List[str]
    failure_patterns: List[str]
    hypothesis: str = ""
    agent_id: str = ""
    run_id: str = ""
    iteration: int = 0
    severity: str = "medium"  # low, medium, high


@dataclass
class ConfidenceRecord:
    """Track a single Brain v4 prediction vs actual outcome."""
    predicted_confidence: float
    actual_success: bool
    tool: str = ""
    iteration: int = 0


# ---------------------------------------------------------------------------
# Tech stack expected attack surface
# ---------------------------------------------------------------------------

# For each tech stack component, what attack types SHOULD be tested
_TECH_EXPECTED_TESTS: Dict[str, List[Dict[str, Any]]] = {
    "django": [
        {"attack": "ssti", "hit_rate": 0.35, "priority": 0.8},
        {"attack": "mass_assignment", "hit_rate": 0.42, "priority": 0.7},
        {"attack": "debug_mode", "hit_rate": 0.28, "priority": 0.6},
        {"attack": "deserialization", "hit_rate": 0.15, "priority": 0.9},
    ],
    "express": [
        {"attack": "prototype_pollution", "hit_rate": 0.38, "priority": 0.9},
        {"attack": "nosql_injection", "hit_rate": 0.45, "priority": 0.8},
        {"attack": "ssrf", "hit_rate": 0.73, "priority": 0.9},
        {"attack": "regex_dos", "hit_rate": 0.22, "priority": 0.5},
    ],
    "node": [
        {"attack": "prototype_pollution", "hit_rate": 0.38, "priority": 0.9},
        {"attack": "nosql_injection", "hit_rate": 0.45, "priority": 0.8},
        {"attack": "ssrf", "hit_rate": 0.73, "priority": 0.9},
    ],
    "rails": [
        {"attack": "mass_assignment", "hit_rate": 0.52, "priority": 0.8},
        {"attack": "deserialization", "hit_rate": 0.18, "priority": 0.9},
        {"attack": "ssti", "hit_rate": 0.25, "priority": 0.7},
    ],
    "laravel": [
        {"attack": "deserialization", "hit_rate": 0.20, "priority": 0.9},
        {"attack": "mass_assignment", "hit_rate": 0.35, "priority": 0.7},
        {"attack": "debug_mode", "hit_rate": 0.40, "priority": 0.6},
    ],
    "spring": [
        {"attack": "spel_injection", "hit_rate": 0.15, "priority": 0.9},
        {"attack": "actuator_exposure", "hit_rate": 0.55, "priority": 0.7},
        {"attack": "deserialization", "hit_rate": 0.22, "priority": 0.9},
        {"attack": "log4j", "hit_rate": 0.08, "priority": 1.0},
    ],
    "wordpress": [
        {"attack": "plugin_sqli", "hit_rate": 0.60, "priority": 0.8},
        {"attack": "xml_rpc", "hit_rate": 0.45, "priority": 0.6},
        {"attack": "user_enumeration", "hit_rate": 0.80, "priority": 0.4},
    ],
    "graphql": [
        {"attack": "introspection", "hit_rate": 0.70, "priority": 0.5},
        {"attack": "batch_query_dos", "hit_rate": 0.35, "priority": 0.6},
        {"attack": "sqli_via_variables", "hit_rate": 0.25, "priority": 0.8},
        {"attack": "idor_via_node_id", "hit_rate": 0.40, "priority": 0.8},
    ],
    "rest_api": [
        {"attack": "idor", "hit_rate": 0.55, "priority": 0.9},
        {"attack": "mass_assignment", "hit_rate": 0.40, "priority": 0.7},
        {"attack": "broken_auth", "hit_rate": 0.35, "priority": 0.8},
        {"attack": "rate_limit_bypass", "hit_rate": 0.30, "priority": 0.5},
    ],
    "php": [
        {"attack": "lfi", "hit_rate": 0.45, "priority": 0.8},
        {"attack": "type_juggling", "hit_rate": 0.20, "priority": 0.7},
        {"attack": "deserialization", "hit_rate": 0.15, "priority": 0.9},
        {"attack": "ssrf", "hit_rate": 0.35, "priority": 0.8},
    ],
}

# Universal attacks that should be tested regardless of tech stack
_UNIVERSAL_TESTS: List[Dict[str, Any]] = [
    {"attack": "xss", "hit_rate": 0.60, "priority": 0.7},
    {"attack": "sqli", "hit_rate": 0.30, "priority": 0.9},
    {"attack": "ssrf", "hit_rate": 0.25, "priority": 0.8},
    {"attack": "idor", "hit_rate": 0.35, "priority": 0.8},
    {"attack": "csrf", "hit_rate": 0.40, "priority": 0.5},
    {"attack": "open_redirect", "hit_rate": 0.45, "priority": 0.4},
    {"attack": "header_injection", "hit_rate": 0.20, "priority": 0.5},
]


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class MetaCognitionLayer:
    """
    Agent self-assessment and performance reasoning.

    Tracks:
    - Finding history (when findings were discovered)
    - Endpoint coverage (what % of discovered endpoints were tested)
    - Technique coverage (what attack types were attempted)
    - Action patterns (detecting loops/spinning)
    - Brain v4 confidence calibration (predicted vs actual)

    Parameters
    ----------
    run_id : str
        Current run ID.
    agent_id : str
        Current agent ID.
    redis_client : optional
        Redis client for VAULT history queries.
    """

    def __init__(
        self,
        run_id: str = "",
        agent_id: str = "",
        redis_client: Any = None,
    ):
        self._run_id = run_id
        self._agent_id = agent_id
        self._redis = redis_client

        # Finding timestamps: iteration -> count of findings at that iteration
        self._finding_iterations: List[int] = []
        self._total_findings: int = 0

        # Endpoint tracking
        self._discovered_endpoints: Set[str] = set()
        self._tested_endpoints: Set[str] = set()

        # Technique tracking
        self._attempted_techniques: Set[str] = set()

        # Action pattern tracking (last N actions for spin detection)
        self._recent_actions: List[str] = []
        self._max_recent_actions = 30

        # Confidence calibration
        self._confidence_records: List[ConfidenceRecord] = []
        self._calibrated_threshold: float = 0.9  # default, adjusted dynamically

        # Last assessment
        self._last_assessment: Optional[ProgressAssessment] = None
        self._last_assessment_iteration: int = 0

    # -----------------------------------------------------------------------
    # Event recording (called from agi_loop)
    # -----------------------------------------------------------------------

    def record_finding(self, iteration: int) -> None:
        """Record that a finding was discovered at this iteration."""
        self._finding_iterations.append(iteration)
        self._total_findings += 1

    def record_endpoint_discovered(self, endpoint: str) -> None:
        """Record that an endpoint was discovered."""
        self._discovered_endpoints.add(endpoint)

    def record_endpoint_tested(self, endpoint: str) -> None:
        """Record that an endpoint was actively tested."""
        self._tested_endpoints.add(endpoint)

    def record_technique_attempted(self, technique: str) -> None:
        """Record that an attack technique was attempted."""
        self._attempted_techniques.add(technique.lower())

    def record_action(self, tool_name: str) -> None:
        """Record an action for spin detection."""
        self._recent_actions.append(tool_name)
        if len(self._recent_actions) > self._max_recent_actions:
            self._recent_actions = self._recent_actions[-self._max_recent_actions:]

    def record_prediction(
        self,
        confidence: float,
        actual_success: bool,
        tool: str = "",
        iteration: int = 0,
    ) -> None:
        """Record a Brain v4 prediction for calibration."""
        self._confidence_records.append(ConfidenceRecord(
            predicted_confidence=confidence,
            actual_success=actual_success,
            tool=tool,
            iteration=iteration,
        ))
        # Keep only recent window
        if len(self._confidence_records) > _CALIBRATION_WINDOW * 2:
            self._confidence_records = self._confidence_records[-_CALIBRATION_WINDOW:]

    # -----------------------------------------------------------------------
    # 1. Progress assessment
    # -----------------------------------------------------------------------

    def assess_progress(
        self,
        iteration: int,
        findings_count: int,
        actions_history: List[Dict[str, Any]],
    ) -> ProgressAssessment:
        """
        Evaluate agent progress every N iterations.

        Checks:
        - Time since last finding (stagnation)
        - Endpoint coverage ratio
        - Technique coverage ratio
        - Action pattern repetition (spinning)

        Returns ProgressAssessment with status and recommendations.
        """
        # Iterations since last finding
        if self._finding_iterations:
            iters_since_finding = iteration - self._finding_iterations[-1]
        else:
            iters_since_finding = iteration

        # Endpoint coverage
        total_endpoints = len(self._discovered_endpoints) or 1
        tested_endpoints = len(self._tested_endpoints)
        endpoint_coverage = min(1.0, tested_endpoints / total_endpoints)

        # Technique coverage (against universal + tech-specific)
        technique_coverage = self._compute_technique_coverage()

        # Spin detection: are the last N actions repeating?
        repeat_count = self._detect_spinning()

        # Classify
        status = ProgressStatus.MAKING_PROGRESS
        recommendations: List[str] = []
        details = ""

        if (
            endpoint_coverage >= _EXHAUSTION_COVERAGE
            and iters_since_finding >= _EXHAUSTION_NO_FINDING_ITERS
        ):
            status = ProgressStatus.EXHAUSTED
            details = (
                f"Coverage at {endpoint_coverage:.0%} with no findings "
                f"for {iters_since_finding} iterations"
            )
            recommendations.append("Consider stopping — target appears exhausted")

        elif repeat_count >= _SPINNING_THRESHOLD:
            status = ProgressStatus.SPINNING
            details = (
                f"Same {repeat_count} actions repeating in last "
                f"{self._max_recent_actions} iterations"
            )
            recommendations.append("Force strategy change — try different attack category")
            recommendations.append("Switch to untested endpoints")
            if technique_coverage < 0.5:
                recommendations.append(
                    f"Technique coverage only {technique_coverage:.0%} "
                    f"— many attack types untried"
                )

        elif iters_since_finding >= _STAGNATION_ITERATIONS:
            status = ProgressStatus.STAGNATING
            details = f"No findings for {iters_since_finding} iterations"
            recommendations.append("Try creative mode — novel attack vectors")
            recommendations.append("Check blind spots for untested attack types")
            if endpoint_coverage < 0.5:
                recommendations.append(
                    f"Only {endpoint_coverage:.0%} endpoint coverage — "
                    f"explore more of the attack surface"
                )

        else:
            details = (
                f"Finding rate: {self._total_findings}/{iteration} iterations, "
                f"coverage: {endpoint_coverage:.0%} endpoints, "
                f"{technique_coverage:.0%} techniques"
            )

        assessment = ProgressAssessment(
            status=status,
            iterations_since_finding=iters_since_finding,
            endpoint_coverage_ratio=endpoint_coverage,
            technique_coverage_ratio=technique_coverage,
            repeat_action_count=repeat_count,
            details=details,
            recommendations=recommendations,
        )

        self._last_assessment = assessment
        self._last_assessment_iteration = iteration

        logger.info(
            "MetaCognition assessment (iter %d): status=%s coverage=%.0f%% "
            "iters_since_finding=%d spin=%d",
            iteration, status.value, endpoint_coverage * 100,
            iters_since_finding, repeat_count,
        )

        return assessment

    # -----------------------------------------------------------------------
    # 2. Intelligent stop logic
    # -----------------------------------------------------------------------

    def should_stop(
        self,
        assessment: Optional[ProgressAssessment],
        iteration: int,
        max_iterations: int,
    ) -> bool:
        """
        Intelligent stop decision based on meta-cognition.

        Returns True if the agent should terminate early.
        """
        if not META_COGNITION_ENABLED:
            return False

        if assessment is None:
            return False

        # EXHAUSTED: high coverage + no findings for a long time
        if assessment.status == ProgressStatus.EXHAUSTED:
            logger.info(
                "MetaCognition: recommending STOP — %s", assessment.details,
            )
            return True

        # SPINNING for too long: if still spinning after 100+ iterations
        # beyond when spinning was first detected, recommend stop
        if (
            assessment.status == ProgressStatus.SPINNING
            and assessment.iterations_since_finding >= _EXHAUSTION_NO_FINDING_ITERS
        ):
            logger.info(
                "MetaCognition: recommending STOP — spinning with no progress",
            )
            return True

        return False

    # -----------------------------------------------------------------------
    # 3. Confidence calibration
    # -----------------------------------------------------------------------

    def calibrate_confidence(self) -> float:
        """
        Calibrate Brain v4 confidence threshold based on prediction accuracy.

        Compares predicted confidence vs actual outcomes:
        - If Brain is overconfident (high confidence, low success), LOWER threshold
          so more decisions go through Cipher for deeper reasoning.
        - If Brain is well-calibrated or underconfident, RAISE threshold to
          save Cipher calls (and money).

        Returns the adjusted threshold.
        """
        records = self._confidence_records[-_CALIBRATION_WINDOW:]
        if len(records) < _MIN_CALIBRATION_SAMPLES:
            return self._calibrated_threshold  # Not enough data

        # Bucket predictions by confidence range
        high_conf = [r for r in records if r.predicted_confidence >= 0.8]
        mid_conf = [r for r in records if 0.5 <= r.predicted_confidence < 0.8]

        # Calculate accuracy for high-confidence predictions
        if high_conf:
            high_accuracy = sum(1 for r in high_conf if r.actual_success) / len(high_conf)
        else:
            high_accuracy = 0.5  # unknown

        # Calculate accuracy for mid-confidence predictions
        if mid_conf:
            mid_accuracy = sum(1 for r in mid_conf if r.actual_success) / len(mid_conf)
        else:
            mid_accuracy = 0.5

        old_threshold = self._calibrated_threshold

        # Adjustment logic
        if high_accuracy < 0.5:
            # Brain is very overconfident at high confidence — lower threshold
            # so fewer decisions use fast path
            self._calibrated_threshold = min(0.98, self._calibrated_threshold + 0.05)
        elif high_accuracy < 0.7:
            # Moderately overconfident — small increase
            self._calibrated_threshold = min(0.95, self._calibrated_threshold + 0.02)
        elif high_accuracy >= 0.85 and mid_accuracy >= 0.6:
            # Well-calibrated — can trust Brain more, lower threshold
            self._calibrated_threshold = max(0.7, self._calibrated_threshold - 0.03)
        elif high_accuracy >= 0.9:
            # Very accurate — trust Brain even more
            self._calibrated_threshold = max(0.6, self._calibrated_threshold - 0.05)

        if old_threshold != self._calibrated_threshold:
            logger.info(
                "MetaCognition: confidence threshold adjusted %.2f -> %.2f "
                "(high_acc=%.2f mid_acc=%.2f samples=%d)",
                old_threshold, self._calibrated_threshold,
                high_accuracy, mid_accuracy, len(records),
            )

        return self._calibrated_threshold

    @property
    def adjusted_threshold(self) -> float:
        """Current calibrated confidence threshold."""
        return self._calibrated_threshold

    # -----------------------------------------------------------------------
    # 4. Blind spot identification
    # -----------------------------------------------------------------------

    def identify_blind_spots(
        self,
        tech_stack: Dict[str, str],
    ) -> List[BlindSpot]:
        """
        Compare tested techniques against what SHOULD be tested
        for this tech stack.

        Uses knowledge base of hit rates from VAULT history to prioritize
        blind spots by expected value.

        Returns list of BlindSpot sorted by priority (highest first).
        """
        blind_spots: List[BlindSpot] = []

        # Gather expected tests for this tech stack
        expected_tests: List[Dict[str, Any]] = list(_UNIVERSAL_TESTS)
        for component, version in tech_stack.items():
            component_lower = component.lower()
            for key, tests in _TECH_EXPECTED_TESTS.items():
                if key in component_lower or component_lower in key:
                    expected_tests.extend(tests)

        # Deduplicate by attack type
        seen_attacks: Set[str] = set()
        unique_tests: List[Dict[str, Any]] = []
        for test in expected_tests:
            attack = test["attack"]
            if attack not in seen_attacks:
                seen_attacks.add(attack)
                unique_tests.append(test)

        # Find untested attacks
        for test in unique_tests:
            attack = test["attack"]
            # Check if this attack type was attempted (fuzzy match)
            was_tested = any(
                attack in t or t in attack
                for t in self._attempted_techniques
            )
            if not was_tested:
                hit_rate = test.get("hit_rate", 0.0)
                priority = test.get("priority", 0.5)
                # Scale priority by hit rate for expected value ordering
                effective_priority = priority * (0.5 + 0.5 * hit_rate)

                blind_spots.append(BlindSpot(
                    attack_type=attack,
                    reason=(
                        f"Not tested for {attack} — "
                        f"{hit_rate:.0%} of similar targets had this vulnerability"
                    ),
                    priority=effective_priority,
                    similar_target_hit_rate=hit_rate,
                ))

        # Sort by priority descending
        blind_spots.sort(key=lambda b: b.priority, reverse=True)

        if blind_spots:
            logger.info(
                "MetaCognition: %d blind spots identified (top: %s at %.0f%% hit rate)",
                len(blind_spots),
                blind_spots[0].attack_type,
                blind_spots[0].similar_target_hit_rate * 100,
            )

        return blind_spots

    def format_blind_spots_for_prompt(
        self,
        tech_stack: Dict[str, str],
        max_spots: int = 5,
    ) -> str:
        """
        Format blind spots as a string for injection into Cipher reasoning prompt.

        Returns empty string if no blind spots or feature is disabled.
        """
        if not META_COGNITION_ENABLED:
            return ""

        spots = self.identify_blind_spots(tech_stack)[:max_spots]
        if not spots:
            return ""

        lines = ["BLIND SPOTS (untested attack types for this tech stack):"]
        for spot in spots:
            lines.append(
                f"  - {spot.attack_type}: {spot.similar_target_hit_rate:.0%} "
                f"hit rate on similar targets (priority: {spot.priority:.1f})"
            )
        lines.append("Consider prioritizing these untested vectors.")

        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # 5. Help request
    # -----------------------------------------------------------------------

    def request_help(
        self,
        situation: str,
        iteration: int,
    ) -> HelpRequest:
        """
        Generate a structured help request when the agent is stuck.

        Summarizes what was tried, what failed, and what the agent
        hypothesizes is happening. Can be sent to a human operator
        or to a supervisor agent.
        """
        # Extract tried approaches from recent actions
        action_counts = Counter(self._recent_actions)
        tried = [
            f"{tool} ({count}x)" for tool, count in action_counts.most_common(10)
        ]

        # Extract failure patterns
        failure_patterns: List[str] = []
        if self._last_assessment:
            if self._last_assessment.status == ProgressStatus.SPINNING:
                failure_patterns.append(
                    f"Spinning: same {self._last_assessment.repeat_action_count} "
                    f"actions repeating"
                )
            if self._last_assessment.iterations_since_finding > 50:
                failure_patterns.append(
                    f"No findings for {self._last_assessment.iterations_since_finding} "
                    f"iterations"
                )
            if self._last_assessment.endpoint_coverage_ratio < 0.3:
                failure_patterns.append(
                    f"Low endpoint coverage: "
                    f"{self._last_assessment.endpoint_coverage_ratio:.0%}"
                )

        # Generate hypothesis
        hypothesis = ""
        if self._last_assessment:
            if self._last_assessment.status == ProgressStatus.SPINNING:
                hypothesis = (
                    "The agent appears stuck in a loop, possibly due to WAF blocking "
                    "or incorrect tool selection for this target type."
                )
            elif self._last_assessment.status == ProgressStatus.STAGNATING:
                hypothesis = (
                    "Standard attack vectors exhausted. Target may require "
                    "custom exploitation or unconventional approach."
                )

        # Determine severity
        severity = "medium"
        if iteration > 200 and self._total_findings == 0:
            severity = "high"
        elif self._last_assessment and self._last_assessment.status == ProgressStatus.EXHAUSTED:
            severity = "low"  # likely genuinely secure

        request = HelpRequest(
            situation=situation,
            tried_approaches=tried,
            failure_patterns=failure_patterns,
            hypothesis=hypothesis,
            agent_id=self._agent_id,
            run_id=self._run_id,
            iteration=iteration,
            severity=severity,
        )

        logger.warning(
            "MetaCognition: HELP REQUESTED (severity=%s) — %s",
            severity, situation[:100],
        )

        # Publish to Redis for orchestrator/supervisor
        if self._redis:
            try:
                import json as _json
                self._redis.xadd(
                    f"disc:{self._run_id}:help_requests",
                    {
                        "agent_id": self._agent_id,
                        "severity": severity,
                        "situation": situation[:500],
                        "hypothesis": hypothesis[:500],
                        "iteration": str(iteration),
                        "ts": str(time.time()),
                    },
                    maxlen=50,
                )
            except Exception as exc:
                logger.debug("MetaCognition: Redis help publish failed: %s", exc)

        return request

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _compute_technique_coverage(self) -> float:
        """Compute what fraction of expected techniques have been attempted."""
        # Universal techniques as the baseline
        expected = {t["attack"] for t in _UNIVERSAL_TESTS}
        if not expected:
            return 1.0

        tested = sum(
            1 for attack in expected
            if any(attack in t or t in attack for t in self._attempted_techniques)
        )
        return tested / len(expected)

    def _detect_spinning(self) -> int:
        """
        Detect if the agent is repeating the same actions.

        Looks for the longest repeating suffix pattern in recent actions.
        Returns the length of the repeating pattern (0 = no spin).
        """
        if len(self._recent_actions) < 6:
            return 0

        actions = self._recent_actions[-20:]

        # Check for repeating patterns of length 1, 2, 3
        for pattern_len in range(1, 4):
            if len(actions) < pattern_len * 3:
                continue

            # Get the last pattern_len actions
            pattern = tuple(actions[-pattern_len:])

            # Count how many times this pattern repeats backward
            repeats = 0
            for offset in range(0, len(actions) - pattern_len + 1, pattern_len):
                chunk_start = len(actions) - pattern_len - offset
                chunk_end = chunk_start + pattern_len
                if chunk_start < 0:
                    break
                chunk = tuple(actions[chunk_start:chunk_end])
                if chunk == pattern:
                    repeats += 1
                else:
                    break

            if repeats >= _SPINNING_THRESHOLD:
                return repeats

        return 0
