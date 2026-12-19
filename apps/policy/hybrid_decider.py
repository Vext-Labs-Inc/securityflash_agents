"""
VEXT Brain - Hybrid Decider

Routes action decisions between the policy network and LLM fallback.

Decision logic:
  1. Policy network predicts action (< 5ms)
  2. If confidence >= threshold → use policy action directly (no LLM call)
  3. If confidence < threshold → call LLM for reasoning
  4. If policy disagrees with LLM → log discrepancy for training

This eliminates ~80% of LLM calls while maintaining quality via
selective fallback on uncertain predictions.

Feature flags:
  VEXT_POLICY_ENGINE_ENABLED: Master switch for policy network
  VEXT_POLICY_CONFIDENCE_THRESHOLD: Min confidence for auto-approve (default 0.7)
  VEXT_POLICY_SHADOW_MODE: Log policy decisions without acting on them
  VEXT_POLICY_LLM_OVERRIDE: Allow LLM to override policy (default true)
"""

import os
import time
import logging
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, Tuple

import numpy as np

from apps.policy.policy_inference import (
    PolicyEngine, PolicyAction, POLICY_ENGINE_ENABLED,
)
from apps.policy.runtime_config import SHADOW_MODE

logger = logging.getLogger(__name__)

# ── Feature Flags ────────────────────────────────────────────────────────────

CONFIDENCE_THRESHOLD = float(os.getenv("VEXT_POLICY_CONFIDENCE_THRESHOLD", "0.7"))
LLM_OVERRIDE = os.getenv("VEXT_POLICY_LLM_OVERRIDE", "true").lower() in ("true", "1")
UTILITY_SCORING_ENABLED = os.getenv("VEXT_UTILITY_SCORING_ENABLED", "false").lower() in ("true", "1")

# Action types that always require LLM reasoning (creative tasks)
LLM_REQUIRED_ACTIONS = {"research", "analyze", "write_file", "share", "note"}

# Tools that need LLM for payload generation
PAYLOAD_TOOLS = {
    "vuln.sqli", "vuln.xss", "vuln.crlf", "vuln.command_injection",
    "vuln.ssrf", "vuln.lfi", "vuln.ssti",
}

# ── Utility Scoring Weights ──────────────────────────────────────────────────
# U(action) = w1*expected_reward + w2*info_gain + w3*novelty - w4*cost - w5*risk
_W_EXPECTED_REWARD = float(os.getenv("VEXT_UTILITY_W_REWARD", "0.4"))
_W_INFO_GAIN = float(os.getenv("VEXT_UTILITY_W_INFO", "0.2"))
_W_NOVELTY = float(os.getenv("VEXT_UTILITY_W_NOVELTY", "0.15"))
_W_COST = float(os.getenv("VEXT_UTILITY_W_COST", "0.15"))
_W_RISK = float(os.getenv("VEXT_UTILITY_W_RISK", "0.1"))
# Minimum utility score to use policy action (below this → LLM fallback)
_UTILITY_MIN_THRESHOLD = float(os.getenv("VEXT_UTILITY_MIN_THRESHOLD", "0.3"))


@dataclass
class DecisionResult:
    """Result of the hybrid decision process."""
    action: Dict[str, Any]       # Final action dict (compatible with agent schema)
    source: str                  # "policy", "llm", "policy+llm"
    policy_action: Optional[PolicyAction] = None
    llm_action: Optional[Dict[str, Any]] = None
    policy_confidence: float = 0.0
    utility_score: float = 0.0   # Multi-criteria utility score (IBM gap: utility-based agent)
    decision_time_ms: float = 0.0
    llm_saved: bool = False      # True if LLM call was avoided
    disagreement: bool = False   # True if policy and LLM disagreed


@dataclass
class DeciderStats:
    """Running statistics for the hybrid decider."""
    total_decisions: int = 0
    policy_only: int = 0         # Policy confident enough, no LLM
    llm_only: int = 0            # Policy not loaded or disabled
    policy_plus_llm: int = 0     # Low confidence → LLM fallback
    shadow_logged: int = 0       # Shadow mode observations
    disagreements: int = 0
    total_llm_saved_ms: float = 0.0  # Estimated LLM time saved

    @property
    def llm_save_rate(self) -> float:
        if self.total_decisions == 0:
            return 0.0
        return self.policy_only / self.total_decisions

    def summary(self) -> str:
        return (
            f"Decisions: {self.total_decisions} | "
            f"Policy-only: {self.policy_only} ({self.llm_save_rate:.0%}) | "
            f"LLM fallback: {self.policy_plus_llm} | "
            f"Disagreements: {self.disagreements} | "
            f"Est. LLM time saved: {self.total_llm_saved_ms/1000:.1f}s"
        )


class UtilityScorer:
    """
    Multi-criteria utility scoring for action selection (IBM gap: Utility-Based Agent).

    Replaces simple confidence thresholding with a principled scoring function:
        U(action) = w1*expected_reward + w2*info_gain + w3*novelty - w4*cost - w5*risk

    Each component is normalized to [0, 1] so weights represent relative importance.
    """

    def __init__(
        self,
        endpoint_action_counts: Optional[Dict[str, int]] = None,
        waf_block_count: int = 0,
        circuit_breaker_open_endpoints: Optional[set] = None,
    ):
        self._endpoint_counts = endpoint_action_counts or {}
        self._waf_blocks = waf_block_count
        self._cb_open = circuit_breaker_open_endpoints or set()

    def score(self, policy_action: PolicyAction) -> float:
        """
        Compute utility score for a policy action.

        Returns a float in [0, 1] where higher = better action.
        """
        # 1. Expected reward: use policy confidence as proxy for Q-value
        # (In CQL, confidence correlates with Q-value magnitude)
        expected_reward = policy_action.confidence

        # 2. Information gain: inverse of how many times we've tested this endpoint
        endpoint = policy_action.target_endpoint or ""
        action_count = self._endpoint_counts.get(endpoint, 0)
        # Diminishing returns: 1.0 for untested, decays with exploration
        info_gain = 1.0 / (1.0 + action_count) if endpoint else 0.5

        # 3. Novelty: placeholder for curiosity module (Week 7).
        # Until then, use technique graph edge count heuristic.
        # Low confidence = likely novel territory = higher novelty bonus
        novelty = max(0.0, 1.0 - policy_action.confidence)

        # 4. Cost: estimated time + token cost
        # Policy-only: ~5ms, no tokens. LLM: ~1500ms, ~2K tokens.
        # We're evaluating the policy action, so cost is low (5ms)
        # But some tools are inherently expensive (browser actions)
        tool = policy_action.tool_name or ""
        if tool.startswith("browser") or tool.startswith("vuln."):
            cost = 0.4  # Medium cost (browser/exploit tools take time)
        else:
            cost = 0.1  # Low cost (recon/enum tools are fast)

        # 5. Risk: scope violation risk + WAF block risk
        risk = 0.0
        if endpoint and endpoint in self._cb_open:
            risk += 0.5  # Circuit breaker is open → high risk of wasted action
        if self._waf_blocks > 5:
            risk += 0.3  # Recent WAF blocks → risky to keep hammering
        risk = min(1.0, risk)

        # Weighted combination
        utility = (
            _W_EXPECTED_REWARD * expected_reward
            + _W_INFO_GAIN * info_gain
            + _W_NOVELTY * novelty
            - _W_COST * cost
            - _W_RISK * risk
        )

        return max(0.0, min(1.0, utility))

    def update_context(
        self,
        endpoint_action_counts: Optional[Dict[str, int]] = None,
        waf_block_count: Optional[int] = None,
        circuit_breaker_open_endpoints: Optional[set] = None,
    ):
        """Update the scorer's context with latest agent state."""
        if endpoint_action_counts is not None:
            self._endpoint_counts = endpoint_action_counts
        if waf_block_count is not None:
            self._waf_blocks = waf_block_count
        if circuit_breaker_open_endpoints is not None:
            self._cb_open = circuit_breaker_open_endpoints


class HybridDecider:
    """
    Routes decisions between the policy network and LLM.

    Integrates into the agent's decision loop:
      1. Before calling LLM, check if policy can handle it
      2. If yes → return policy action (saves ~1-2s per decision)
      3. If no → fall through to LLM

    Usage:
        decider = HybridDecider(policy_engine)
        result = decider.decide(state, technique_graph)
        if result.llm_saved:
            # Use result.action directly, no LLM needed
        else:
            # Call LLM as normal
    """

    def __init__(
        self,
        policy_engine: Optional[PolicyEngine] = None,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        shadow_mode: bool = SHADOW_MODE,
    ):
        self.engine = policy_engine
        self.threshold = confidence_threshold
        self.shadow_mode = shadow_mode
        self.stats = DeciderStats()
        self.utility_scorer = UtilityScorer() if UTILITY_SCORING_ENABLED else None

        # Discrepancy log for offline analysis
        self._discrepancy_buffer: List[Dict[str, Any]] = []
        self._max_discrepancy_buffer = 1000

    @property
    def is_active(self) -> bool:
        """Whether the policy engine is loaded and enabled."""
        return (
            POLICY_ENGINE_ENABLED and
            self.engine is not None and
            self.engine.is_loaded
        )

    def decide(
        self,
        state: np.ndarray,
        technique_graph: Optional[Any] = None,
        endpoint_embeddings: Optional[Dict[str, np.ndarray]] = None,
        current_action_type: Optional[str] = None,
    ) -> DecisionResult:
        """
        Make a hybrid decision: policy network first, LLM fallback if needed.

        Args:
            state: Encoded state vector.
            technique_graph: Live technique graph for GNN.
            endpoint_embeddings: Precomputed endpoint embeddings.
            current_action_type: Hint about expected action type (optional).

        Returns:
            DecisionResult with action and metadata.
        """
        t0 = time.monotonic()
        self.stats.total_decisions += 1

        # If policy engine not available, signal LLM needed
        if not self.is_active:
            self.stats.llm_only += 1
            return DecisionResult(
                action={},
                source="llm",
                llm_saved=False,
            )

        # Get policy prediction
        policy_action = self.engine.predict(
            state, technique_graph, endpoint_embeddings,
        )

        if policy_action is None:
            self.stats.llm_only += 1
            return DecisionResult(
                action={},
                source="llm",
                llm_saved=False,
            )

        dt_ms = (time.monotonic() - t0) * 1000

        # Shadow mode: log but don't act on policy decisions
        if self.shadow_mode:
            self.stats.shadow_logged += 1
            return DecisionResult(
                action={},
                source="llm",
                policy_action=policy_action,
                policy_confidence=policy_action.confidence,
                decision_time_ms=dt_ms,
                llm_saved=False,
            )

        # Check if this action type requires LLM
        if policy_action.action_type in LLM_REQUIRED_ACTIONS:
            self.stats.policy_plus_llm += 1
            return DecisionResult(
                action=self._policy_to_action_dict(policy_action),
                source="policy+llm",
                policy_action=policy_action,
                policy_confidence=policy_action.confidence,
                decision_time_ms=dt_ms,
                llm_saved=False,
            )

        # Check if tool needs LLM for payload generation
        if policy_action.tool_name in PAYLOAD_TOOLS:
            # Policy picks the tool, LLM generates the payload
            self.stats.policy_plus_llm += 1
            return DecisionResult(
                action=self._policy_to_action_dict(policy_action),
                source="policy+llm",
                policy_action=policy_action,
                policy_confidence=policy_action.confidence,
                decision_time_ms=dt_ms,
                llm_saved=False,
            )

        # ── Utility-based scoring (IBM gap: Utility-Based Agent) ──
        # When enabled, replaces simple confidence threshold with multi-criteria scoring
        if self.utility_scorer is not None:
            u_score = self.utility_scorer.score(policy_action)

            if u_score >= _UTILITY_MIN_THRESHOLD and policy_action.confidence >= 0.5:
                # Utility score is high enough → use policy action
                self.stats.policy_only += 1
                self.stats.total_llm_saved_ms += 1500
                return DecisionResult(
                    action=self._policy_to_action_dict(policy_action),
                    source="policy",
                    policy_action=policy_action,
                    policy_confidence=policy_action.confidence,
                    utility_score=u_score,
                    decision_time_ms=dt_ms,
                    llm_saved=True,
                )

            # Utility too low → LLM fallback
            self.stats.policy_plus_llm += 1
            return DecisionResult(
                action=self._policy_to_action_dict(policy_action),
                source="policy+llm",
                policy_action=policy_action,
                policy_confidence=policy_action.confidence,
                utility_score=u_score,
                decision_time_ms=dt_ms,
                llm_saved=False,
            )

        # ── Original confidence-based threshold (fallback when utility scoring disabled) ──
        # High confidence → use policy directly
        if policy_action.confidence >= self.threshold:
            self.stats.policy_only += 1
            self.stats.total_llm_saved_ms += 1500  # Estimated LLM call time
            return DecisionResult(
                action=self._policy_to_action_dict(policy_action),
                source="policy",
                policy_action=policy_action,
                policy_confidence=policy_action.confidence,
                decision_time_ms=dt_ms,
                llm_saved=True,
            )

        # Low confidence → request LLM fallback
        self.stats.policy_plus_llm += 1
        return DecisionResult(
            action=self._policy_to_action_dict(policy_action),
            source="policy+llm",
            policy_action=policy_action,
            policy_confidence=policy_action.confidence,
            decision_time_ms=dt_ms,
            llm_saved=False,
        )

    def record_llm_action(
        self,
        llm_action: Dict[str, Any],
        policy_action: Optional[PolicyAction],
    ):
        """
        Record the LLM's action for disagreement tracking.

        Call this after the LLM makes its decision so we can
        detect when policy and LLM disagree (training signal).
        """
        if policy_action is None:
            return

        llm_tool = llm_action.get("target", "")
        if not llm_tool:
            llm_tool = llm_action.get("action_type", "")

        # Check for disagreement
        policy_tool = policy_action.tool_name
        llm_action_type = llm_action.get("action_type", "")

        disagreement = (
            policy_action.action_type != llm_action_type or
            policy_tool != llm_tool
        )

        if disagreement:
            self.stats.disagreements += 1
            self._log_discrepancy(policy_action, llm_action)

    def get_policy_hint(self, policy_action: Optional[PolicyAction]) -> str:
        """
        Generate a hint string to inject into the LLM prompt.

        When the policy has a suggestion but confidence is low,
        this hint guides the LLM toward the policy's recommendation
        while still allowing it to override.
        """
        if policy_action is None:
            return ""

        hint = (
            f"[VEXT Brain suggests: {policy_action.action_type} → "
            f"{policy_action.tool_name}"
        )
        if policy_action.target_endpoint:
            hint += f" on {policy_action.target_endpoint}"
        hint += f" (confidence: {policy_action.confidence:.0%})]"

        return hint

    def _policy_to_action_dict(self, action: PolicyAction) -> Dict[str, Any]:
        """Convert PolicyAction to the agent's action schema."""
        return {
            "action_type": action.action_type,
            "target": action.tool_name,
            "params": {},
            "reasoning": f"Policy network decision (confidence: {action.confidence:.0%})",
            "hypothesis_id": "",
            "expected_signal": "",
            "success_criteria": "",
            "abort_condition": "",
            "_policy_source": True,
            "_policy_confidence": action.confidence,
            "_policy_tool": action.tool_name,
            "_policy_approach": action.approach,
        }

    def _log_discrepancy(self, policy_action: PolicyAction, llm_action: Dict[str, Any]):
        """Log a policy/LLM disagreement for offline training."""
        if len(self._discrepancy_buffer) >= self._max_discrepancy_buffer:
            self._discrepancy_buffer.pop(0)

        self._discrepancy_buffer.append({
            "timestamp": time.time(),
            "policy_action_type": policy_action.action_type,
            "policy_tool": policy_action.tool_name,
            "policy_confidence": policy_action.confidence,
            "llm_action_type": llm_action.get("action_type"),
            "llm_target": llm_action.get("target"),
            "llm_reasoning": llm_action.get("reasoning", "")[:200],
        })

    def get_discrepancies(self) -> List[Dict[str, Any]]:
        """Return logged discrepancies for analysis."""
        return list(self._discrepancy_buffer)

    def log_summary(self):
        """Log the current stats summary."""
        logger.info("Hybrid Decider: %s", self.stats.summary())
