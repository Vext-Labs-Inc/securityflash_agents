"""
Self-Modifying Agent Architecture — Agents that evolve their own capabilities.

This is the ultimate moat: a system that improves itself without human engineering.

Current state: Agent roles are fixed (INJECTION, XSS, etc.) with static tool chains
and static system prompts. If XSS detection accuracy drops because modern frameworks
use shadow DOM, a human engineer must update the methodology.

Future state: The agent detects its own performance degradation, analyzes why,
generates a hypothesis for improvement, tests the hypothesis, and deploys the
fix to itself — all autonomously.

Architecture:
1. Performance Monitor — tracks per-agent, per-vuln-type success rates over time
2. Degradation Detector — identifies statistically significant drops
3. Root Cause Analyzer — uses LLM to hypothesize WHY performance dropped
4. Strategy Mutator — generates modified prompts, tool chains, or payloads
5. A/B Tester — tests mutations against baseline in controlled runs
6. Promotion Engine — deploys successful mutations to all agents

This is inspired by:
- AutoML (neural architecture search adapted for prompt/tool optimization)
- Evolutionary strategies (population of agent configurations)
- Online learning (continuous adaptation without catastrophic forgetting)
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Performance tracking
# ---------------------------------------------------------------------------

@dataclass
class PerformanceMetric:
    """A single performance measurement."""
    metric_id: str = ""
    agent_specialty: str = ""
    vuln_type: str = ""
    metric_type: str = ""           # "detection_rate", "false_positive_rate", "time_to_find"
    value: float = 0.0
    sample_size: int = 0
    timestamp: float = 0.0
    run_id: str = ""
    context: Dict[str, Any] = field(default_factory=dict)  # tech_stack, waf, etc.


@dataclass
class PerformanceTrend:
    """Performance trend over time for a specific metric."""
    specialty: str = ""
    vuln_type: str = ""
    metric_type: str = ""
    current_value: float = 0.0
    historical_mean: float = 0.0
    historical_std: float = 0.0
    trend_direction: str = ""       # "improving", "stable", "degrading"
    degradation_severity: float = 0.0  # 0 = none, 1 = complete failure
    z_score: float = 0.0           # Standard deviations from mean
    sample_count: int = 0
    first_seen: float = 0.0
    last_seen: float = 0.0


# ---------------------------------------------------------------------------
# Evolution data structures
# ---------------------------------------------------------------------------

@dataclass
class AgentMutation:
    """A proposed modification to an agent's configuration."""
    mutation_id: str = ""
    target_specialty: str = ""
    mutation_type: str = ""         # See MUTATION_TYPES below
    description: str = ""
    hypothesis: str = ""            # WHY this mutation should help

    # What's being changed
    original_value: str = ""
    mutated_value: str = ""

    # Evaluation
    status: str = "proposed"        # proposed, testing, succeeded, failed, deployed
    baseline_metric: float = 0.0
    mutated_metric: float = 0.0
    improvement: float = 0.0       # Relative improvement (e.g., 0.15 = 15% better)
    confidence: float = 0.0
    test_runs: int = 0

    created_at: float = 0.0

    def __post_init__(self):
        if not self.mutation_id:
            self.mutation_id = f"mut-{uuid.uuid4().hex[:10]}"
        if not self.created_at:
            self.created_at = time.time()


MUTATION_TYPES = {
    "prompt_refinement": "Modify agent system prompt to address detected weakness",
    "tool_chain_reorder": "Reorder tool execution chain for better coverage",
    "tool_addition": "Add a tool that addresses the detected gap",
    "tool_removal": "Remove an underperforming tool to save time budget",
    "payload_update": "Update default payloads for a detection technique",
    "methodology_update": "Modify attack methodology based on technique effectiveness",
    "parameter_tuning": "Adjust numerical parameters (timeout, retry count, etc.)",
    "detection_pattern": "Add new detection patterns for evolved defenses",
    "context_expansion": "Add more context to agent prompts for better decisions",
    "specialization_split": "Split one broad specialty into two focused ones",
}


@dataclass
class EvolutionGeneration:
    """One generation of the evolutionary process."""
    generation_id: str = ""
    generation_number: int = 0
    mutations: List[AgentMutation] = field(default_factory=list)
    best_mutation: Optional[str] = None     # mutation_id of best performer
    avg_improvement: float = 0.0
    deployed_count: int = 0
    created_at: float = 0.0


# ---------------------------------------------------------------------------
# Self-Evolution Engine
# ---------------------------------------------------------------------------

class SelfEvolutionEngine:
    """
    Autonomous agent self-improvement system.

    The engine monitors agent performance, detects degradation,
    hypothesizes improvements, tests them, and deploys winners.
    """

    def __init__(self, llm_provider=None, redis_client=None):
        self._llm = llm_provider
        self._redis = redis_client

        # Performance history
        self._metrics: List[PerformanceMetric] = []
        self._trends: Dict[str, PerformanceTrend] = {}  # key = "specialty:vuln_type:metric"

        # Evolution state
        self._generations: List[EvolutionGeneration] = []
        self._active_mutations: Dict[str, AgentMutation] = {}
        self._deployed_mutations: Dict[str, AgentMutation] = {}

        # Configuration
        self._degradation_threshold_z = 2.0     # Z-score to trigger evolution
        self._min_sample_size = 20              # Minimum runs before detecting trends
        self._mutation_test_runs = 5            # Runs to test each mutation
        self._improvement_threshold = 0.05      # 5% improvement to deploy
        self._max_active_mutations = 3          # Max concurrent tests

    # -----------------------------------------------------------------------
    # Performance monitoring
    # -----------------------------------------------------------------------

    def record_metric(self, metric: PerformanceMetric) -> None:
        """Record a performance metric from a completed run."""
        metric.timestamp = metric.timestamp or time.time()
        self._metrics.append(metric)

        # Update trend
        key = f"{metric.agent_specialty}:{metric.vuln_type}:{metric.metric_type}"
        self._update_trend(key, metric)

    def record_run_results(
        self,
        run_id: str,
        specialty: str,
        results: Dict[str, Any],
    ) -> None:
        """
        Convenience method: record all metrics from a run.

        Results format: {
            "sqli": {"found": 3, "false_positives": 1, "time_seconds": 120},
            "xss": {"found": 1, "false_positives": 0, "time_seconds": 90},
            ...
        }
        """
        for vuln_type, data in results.items():
            found = data.get("found", 0)
            fps = data.get("false_positives", 0)
            total = found + fps

            if total > 0:
                # Detection rate
                self.record_metric(PerformanceMetric(
                    agent_specialty=specialty,
                    vuln_type=vuln_type,
                    metric_type="detection_rate",
                    value=found / total,
                    sample_size=total,
                    run_id=run_id,
                ))

                # False positive rate
                self.record_metric(PerformanceMetric(
                    agent_specialty=specialty,
                    vuln_type=vuln_type,
                    metric_type="false_positive_rate",
                    value=fps / total,
                    sample_size=total,
                    run_id=run_id,
                ))

            # Time to find
            if data.get("time_seconds"):
                self.record_metric(PerformanceMetric(
                    agent_specialty=specialty,
                    vuln_type=vuln_type,
                    metric_type="time_to_find",
                    value=data["time_seconds"],
                    sample_size=1,
                    run_id=run_id,
                ))

    def _update_trend(self, key: str, metric: PerformanceMetric) -> None:
        """Update the performance trend for a metric."""
        if key not in self._trends:
            self._trends[key] = PerformanceTrend(
                specialty=metric.agent_specialty,
                vuln_type=metric.vuln_type,
                metric_type=metric.metric_type,
                first_seen=metric.timestamp,
            )

        trend = self._trends[key]
        trend.last_seen = metric.timestamp
        trend.sample_count += 1

        # Running mean and variance (Welford's algorithm)
        n = trend.sample_count
        delta = metric.value - trend.historical_mean
        trend.historical_mean += delta / n
        delta2 = metric.value - trend.historical_mean
        trend.historical_std += delta * delta2

        if n > 1:
            variance = trend.historical_std / (n - 1)
            trend.historical_std_computed = math.sqrt(max(variance, 0))
        else:
            trend.historical_std_computed = 0.0

        trend.current_value = metric.value

        # Calculate z-score (how far from historical mean)
        if trend.historical_std_computed > 0 and n >= self._min_sample_size:
            trend.z_score = (metric.value - trend.historical_mean) / trend.historical_std_computed

            # For detection_rate: negative z-score = degrading
            # For false_positive_rate: positive z-score = degrading
            if metric.metric_type in ("detection_rate",):
                if trend.z_score < -self._degradation_threshold_z:
                    trend.trend_direction = "degrading"
                    trend.degradation_severity = min(abs(trend.z_score) / 5.0, 1.0)
                elif trend.z_score > self._degradation_threshold_z:
                    trend.trend_direction = "improving"
                else:
                    trend.trend_direction = "stable"
            elif metric.metric_type in ("false_positive_rate", "time_to_find"):
                if trend.z_score > self._degradation_threshold_z:
                    trend.trend_direction = "degrading"
                    trend.degradation_severity = min(trend.z_score / 5.0, 1.0)
                elif trend.z_score < -self._degradation_threshold_z:
                    trend.trend_direction = "improving"
                else:
                    trend.trend_direction = "stable"

    # -----------------------------------------------------------------------
    # Degradation detection
    # -----------------------------------------------------------------------

    def detect_degradations(self) -> List[Dict[str, Any]]:
        """
        Detect performance degradations across all tracked metrics.

        Returns list of degradation events that need attention.
        """
        degradations = []

        for key, trend in self._trends.items():
            if trend.trend_direction == "degrading" and trend.sample_count >= self._min_sample_size:
                degradations.append({
                    "key": key,
                    "specialty": trend.specialty,
                    "vuln_type": trend.vuln_type,
                    "metric": trend.metric_type,
                    "current": trend.current_value,
                    "historical_mean": trend.historical_mean,
                    "z_score": trend.z_score,
                    "severity": trend.degradation_severity,
                    "sample_count": trend.sample_count,
                })

        degradations.sort(key=lambda d: d["severity"], reverse=True)
        return degradations

    # -----------------------------------------------------------------------
    # Mutation generation — the creative part
    # -----------------------------------------------------------------------

    async def generate_mutations(
        self,
        degradation: Dict[str, Any],
        current_config: Dict[str, Any] = None,
    ) -> List[AgentMutation]:
        """
        Generate mutation hypotheses for a detected degradation.

        Uses LLM to analyze the degradation and propose fixes.
        """
        mutations = []

        # Generate deterministic mutations based on degradation type
        deterministic = self._generate_deterministic_mutations(degradation, current_config or {})
        mutations.extend(deterministic)

        # Generate LLM-powered mutations (creative hypotheses)
        if self._llm:
            llm_mutations = await self._generate_llm_mutations(degradation, current_config or {})
            mutations.extend(llm_mutations)

        # Limit to top candidates
        return mutations[:5]

    def _generate_deterministic_mutations(
        self,
        degradation: Dict[str, Any],
        config: Dict[str, Any],
    ) -> List[AgentMutation]:
        """Generate rule-based mutations from degradation patterns."""
        mutations = []
        specialty = degradation["specialty"]
        vuln_type = degradation["vuln_type"]
        metric = degradation["metric"]

        if metric == "detection_rate":
            # Detection rate dropped — need better detection
            mutations.append(AgentMutation(
                target_specialty=specialty,
                mutation_type="payload_update",
                description=f"Add modern evasion-aware payloads for {vuln_type} detection",
                hypothesis=(
                    f"Detection rate for {vuln_type} dropped by {degradation['severity']:.0%}. "
                    f"Modern frameworks and WAFs likely block our standard payloads. "
                    f"Adding encoded/obfuscated variants should improve bypass rate."
                ),
            ))

            mutations.append(AgentMutation(
                target_specialty=specialty,
                mutation_type="tool_chain_reorder",
                description=f"Reorder tool chain: browser-first for {vuln_type}",
                hypothesis=(
                    f"CLI tools may be getting blocked by WAF. "
                    f"Browser-based detection is stealthier and can handle "
                    f"JavaScript-rendered content that CLI tools miss."
                ),
            ))

            mutations.append(AgentMutation(
                target_specialty=specialty,
                mutation_type="detection_pattern",
                description=f"Add secondary detection signals for {vuln_type}",
                hypothesis=(
                    f"Primary detection signals (error messages, timing) may be suppressed "
                    f"by modern error handling. Adding secondary signals (response length diff, "
                    f"header changes, status code patterns) could recover detection capability."
                ),
            ))

        elif metric == "false_positive_rate":
            # FP rate increased — need better validation
            mutations.append(AgentMutation(
                target_specialty=specialty,
                mutation_type="methodology_update",
                description=f"Add confirmation step before reporting {vuln_type}",
                hypothesis=(
                    f"False positive rate for {vuln_type} increased to {degradation['current']:.0%}. "
                    f"Adding a mandatory confirmation step (second payload, different technique) "
                    f"before reporting should reduce FPs without significantly impacting detection."
                ),
            ))

            mutations.append(AgentMutation(
                target_specialty=specialty,
                mutation_type="context_expansion",
                description=f"Add baseline comparison for {vuln_type} confirmation",
                hypothesis=(
                    f"FPs may come from inconsistent baseline responses. "
                    f"Adding explicit baseline measurement before injection testing "
                    f"would make differential analysis more reliable."
                ),
            ))

        elif metric == "time_to_find":
            # Getting slower — need efficiency
            mutations.append(AgentMutation(
                target_specialty=specialty,
                mutation_type="tool_removal",
                description=f"Remove slow/redundant tools from {vuln_type} chain",
                hypothesis=(
                    f"Time to find {vuln_type} increased significantly. "
                    f"Some tools in the chain may be redundant or slow. "
                    f"Removing the lowest-yield tools should reduce time without "
                    f"significantly impacting detection."
                ),
            ))

            mutations.append(AgentMutation(
                target_specialty=specialty,
                mutation_type="parameter_tuning",
                description=f"Reduce scan depth for initial {vuln_type} detection",
                hypothesis=(
                    f"Running full-depth scans on every endpoint is slow. "
                    f"Initial detection should be shallow and fast, with deep "
                    f"scanning only on endpoints that show promising signals."
                ),
            ))

        return mutations

    async def _generate_llm_mutations(
        self,
        degradation: Dict[str, Any],
        config: Dict[str, Any],
    ) -> List[AgentMutation]:
        """Use LLM to generate creative mutation hypotheses."""
        try:
            # Build context
            recent_metrics = [
                m for m in self._metrics[-50:]
                if m.agent_specialty == degradation["specialty"]
                and m.vuln_type == degradation["vuln_type"]
            ]

            context = (
                f"Performance degradation detected:\n"
                f"- Specialty: {degradation['specialty']}\n"
                f"- Vuln type: {degradation['vuln_type']}\n"
                f"- Metric: {degradation['metric']}\n"
                f"- Current: {degradation['current']:.3f}\n"
                f"- Historical mean: {degradation['historical_mean']:.3f}\n"
                f"- Z-score: {degradation['z_score']:.2f}\n"
                f"- Severity: {degradation['severity']:.0%}\n\n"
                f"Recent performance history (last {len(recent_metrics)} measurements):\n"
                f"{json.dumps([{'value': m.value, 'run': m.run_id[:8]} for m in recent_metrics[-10:]], indent=2)}\n\n"
                f"Generate 2 specific, actionable mutation hypotheses explaining:\n"
                f"1. WHY the degradation is happening (root cause)\n"
                f"2. WHAT specific change to make (prompt modification, tool change, parameter)\n"
                f"3. WHY that change should fix it (causal reasoning)\n\n"
                f"Be specific — mention exact tools, payload types, or prompt sections."
            )

            response = await self._llm.acomplete(
                system_prompt=(
                    "You are a meta-learning system analyzing an autonomous security agent's "
                    "performance. Generate specific mutation hypotheses. Each must include: "
                    "1) Root cause analysis 2) Specific change 3) Expected improvement. "
                    "Output as JSON array of objects with 'hypothesis' and 'change' fields."
                ),
                prompt=context,
                temperature=0.4,
                max_tokens=800,
            )

            # Parse LLM response
            mutations = []
            try:
                # Try to extract JSON
                json_match = response[response.index("["):response.rindex("]") + 1]
                proposals = json.loads(json_match)
                for proposal in proposals[:2]:
                    mutations.append(AgentMutation(
                        target_specialty=degradation["specialty"],
                        mutation_type="prompt_refinement",
                        description=proposal.get("change", "")[:200],
                        hypothesis=proposal.get("hypothesis", "")[:500],
                    ))
            except (ValueError, json.JSONDecodeError):
                # Fallback: treat entire response as one hypothesis
                mutations.append(AgentMutation(
                    target_specialty=degradation["specialty"],
                    mutation_type="prompt_refinement",
                    description=f"LLM-generated improvement for {degradation['vuln_type']}",
                    hypothesis=response[:500],
                ))

            return mutations

        except Exception as exc:
            logger.warning("SelfEvolution: LLM mutation generation failed: %s", exc)
            return []

    # -----------------------------------------------------------------------
    # A/B testing
    # -----------------------------------------------------------------------

    def start_mutation_test(self, mutation: AgentMutation) -> bool:
        """
        Start A/B testing a mutation.

        Returns True if test started, False if too many active tests.
        """
        if len(self._active_mutations) >= self._max_active_mutations:
            return False

        mutation.status = "testing"
        self._active_mutations[mutation.mutation_id] = mutation

        logger.info(
            "SelfEvolution: started testing mutation %s — %s for %s",
            mutation.mutation_id, mutation.mutation_type, mutation.target_specialty,
        )
        return True

    def record_test_result(
        self,
        mutation_id: str,
        baseline_value: float,
        mutated_value: float,
    ) -> Optional[Dict[str, Any]]:
        """
        Record a test result for a mutation.

        Returns evaluation if enough test runs collected, None otherwise.
        """
        mutation = self._active_mutations.get(mutation_id)
        if not mutation:
            return None

        mutation.test_runs += 1

        # Running average
        mutation.baseline_metric = (
            (mutation.baseline_metric * (mutation.test_runs - 1) + baseline_value)
            / mutation.test_runs
        )
        mutation.mutated_metric = (
            (mutation.mutated_metric * (mutation.test_runs - 1) + mutated_value)
            / mutation.test_runs
        )

        if mutation.test_runs >= self._mutation_test_runs:
            # Evaluate
            if mutation.baseline_metric > 0:
                mutation.improvement = (
                    (mutation.mutated_metric - mutation.baseline_metric) / mutation.baseline_metric
                )
            else:
                mutation.improvement = mutation.mutated_metric

            # Statistical significance (simplified)
            mutation.confidence = min(mutation.test_runs / 10, 1.0)

            if mutation.improvement >= self._improvement_threshold:
                mutation.status = "succeeded"
                logger.info(
                    "SelfEvolution: mutation %s SUCCEEDED — %.1f%% improvement",
                    mutation.mutation_id, mutation.improvement * 100,
                )
            else:
                mutation.status = "failed"
                logger.info(
                    "SelfEvolution: mutation %s FAILED — %.1f%% change (threshold: %.1f%%)",
                    mutation.mutation_id, mutation.improvement * 100,
                    self._improvement_threshold * 100,
                )

            # Move from active to evaluated
            del self._active_mutations[mutation_id]

            return {
                "mutation_id": mutation.mutation_id,
                "status": mutation.status,
                "improvement": mutation.improvement,
                "confidence": mutation.confidence,
                "test_runs": mutation.test_runs,
                "description": mutation.description,
            }

        return None

    def deploy_mutation(self, mutation_id: str) -> bool:
        """Deploy a successful mutation to all agents."""
        # Find the mutation
        mutation = None
        for m in self._active_mutations.values():
            if m.mutation_id == mutation_id:
                mutation = m
                break

        # Check previous generations
        for gen in self._generations:
            for m in gen.mutations:
                if m.mutation_id == mutation_id and m.status == "succeeded":
                    mutation = m
                    break

        if not mutation or mutation.status != "succeeded":
            return False

        mutation.status = "deployed"
        self._deployed_mutations[mutation_id] = mutation

        logger.info(
            "SelfEvolution: DEPLOYED mutation %s — %s (%.1f%% improvement)",
            mutation.mutation_id, mutation.description, mutation.improvement * 100,
        )
        return True

    # -----------------------------------------------------------------------
    # Evolution cycle — the main loop
    # -----------------------------------------------------------------------

    async def run_evolution_cycle(self) -> Dict[str, Any]:
        """
        Run one complete evolution cycle:
        1. Detect degradations
        2. Generate mutations for worst degradations
        3. Start A/B tests
        4. Evaluate completed tests
        5. Deploy winners

        Called periodically (e.g., after every N runs).
        """
        cycle_results = {
            "degradations_detected": 0,
            "mutations_generated": 0,
            "tests_started": 0,
            "tests_completed": 0,
            "mutations_deployed": 0,
        }

        # 1. Detect degradations
        degradations = self.detect_degradations()
        cycle_results["degradations_detected"] = len(degradations)

        if not degradations:
            return cycle_results

        # 2. Generate mutations for top degradations
        generation = EvolutionGeneration(
            generation_number=len(self._generations) + 1,
            created_at=time.time(),
        )

        for degradation in degradations[:3]:  # Top 3 degradations
            mutations = await self.generate_mutations(degradation)
            generation.mutations.extend(mutations)
            cycle_results["mutations_generated"] += len(mutations)

        # 3. Start tests
        for mutation in generation.mutations:
            if self.start_mutation_test(mutation):
                cycle_results["tests_started"] += 1

        self._generations.append(generation)

        return cycle_results

    # -----------------------------------------------------------------------
    # Reporting
    # -----------------------------------------------------------------------

    def get_evolution_status(self) -> Dict[str, Any]:
        """Get current evolution status."""
        return {
            "total_metrics_tracked": len(self._trends),
            "active_tests": len(self._active_mutations),
            "deployed_mutations": len(self._deployed_mutations),
            "total_generations": len(self._generations),
            "degradations": self.detect_degradations()[:5],
            "recent_mutations": [
                {
                    "id": m.mutation_id,
                    "type": m.mutation_type,
                    "specialty": m.target_specialty,
                    "status": m.status,
                    "improvement": m.improvement,
                    "description": m.description[:100],
                }
                for m in list(self._active_mutations.values()) + list(self._deployed_mutations.values())
            ][-10:],
            "performance_summary": {
                key: {
                    "current": trend.current_value,
                    "mean": trend.historical_mean,
                    "direction": trend.trend_direction,
                    "severity": trend.degradation_severity,
                }
                for key, trend in self._trends.items()
                if trend.sample_count >= 5
            },
        }

    def format_for_prompt(self, specialty: str, max_chars: int = 1500) -> str:
        """Format evolution context for agent prompt injection."""
        relevant_mutations = [
            m for m in self._deployed_mutations.values()
            if m.target_specialty == specialty
        ]

        if not relevant_mutations:
            return ""

        lines = ["=== EVOLVED CAPABILITIES (auto-improved) ==="]
        for m in relevant_mutations[-5:]:
            lines.append(f"- {m.description} (improvement: {m.improvement:.0%})")
            if m.hypothesis:
                lines.append(f"  Reason: {m.hypothesis[:150]}")

        result = "\n".join(lines)
        return result[:max_chars]
