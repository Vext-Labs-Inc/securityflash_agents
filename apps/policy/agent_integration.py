"""
VEXT Brain - Agent Integration Module

Provides the glue code that wires the policy network into the
AutonomousHybridAgent. Designed to be imported and called from
autonomous_agent.py without modifying its core logic heavily.

Integration points:
  1. __init__: Initialize PolicyEngine + HybridDecider + LiveStateEncoder
  2. Before _reasoning_step(): Ask policy for action, skip LLM if confident
  3. After action execution: Update state encoder and technique graph
  4. On findings: Update state encoder

Feature flags (all default to disabled for safety):
  VEXT_POLICY_ENGINE_ENABLED=true     — Master switch
  VEXT_POLICY_SHADOW_MODE=true        — Log only, don't act
  VEXT_POLICY_CONFIDENCE_THRESHOLD=0.7 — Min confidence to skip LLM

Usage in autonomous_agent.py:

    from apps.policy.agent_integration import PolicyIntegration

    # In __init__:
    self._policy = PolicyIntegration.create(
        specialty=self.specialty_name,
        run_id=self.run_id,
    )

    # In main loop, before LLM call:
    policy_result = self._policy.try_policy_action(state_hint={...})
    if policy_result is not None:
        action = policy_result  # Skip LLM call entirely
    else:
        action = await self._reasoning_step()  # Normal LLM path

    # After action execution:
    self._policy.record_action(action, result)
"""

import os
import logging
import time
from typing import Optional, Dict, Any, List

from apps.policy.runtime_config import (
    BRAIN_CANARY_PERCENT,
    BRAIN_MODE,
    BRAIN_MODEL_PATH,
    EXPERIMENTAL_RUNTIME_ENABLED,
    POLICY_ENGINE_ENABLED,
    WORLD_MODEL_ENABLED,
    action_allowed_for_mode,
    effective_brain_mode,
)

logger = logging.getLogger(__name__)


class PolicyIntegration:
    """
    Self-contained policy network integration for the autonomous agent.

    Handles all initialization, state tracking, and decision routing
    in a single class. The agent just calls try_policy_action() and
    record_action() — all complexity is encapsulated here.
    """

    def __init__(
        self,
        specialty: str = "GENERALIST",
        run_id: str = "",
        phase: str = "PASSIVE_RECON",
        tech_stack: Optional[List[str]] = None,
        agent_id: str = "",
    ):
        self._specialty = specialty
        self._run_id = run_id
        self._agent_id = agent_id
        self._configured_mode = BRAIN_MODE
        self._runtime_mode, self._canary_bucket = effective_brain_mode(agent_id)
        self._current_phase = phase
        self._model_path = BRAIN_MODEL_PATH
        self._experimental_runtime = EXPERIMENTAL_RUNTIME_ENABLED and self._runtime_mode == "active"
        self._enabled = POLICY_ENGINE_ENABLED and self._runtime_mode != "disabled"
        self._last_policy_hint = ""
        self._last_policy_action = None
        self._last_trace = {
            "brain_mode": self._runtime_mode,
            "canary_bucket": self._canary_bucket,
            "policy_confidence": None,
            "policy_action": None,
            "llm_fallback_used": None,
        }

        # Initialize components (lazy — only if enabled)
        self._engine = None
        self._decider = None
        self._state_encoder = None
        self._runtime_graph = None

        # Extended ML components (Phase II-IV)
        self._world_model = None
        self._mcts = None
        self._curiosity = None
        self._options = None
        self._go_explore = None

        if self._enabled:
            self._initialize(specialty, phase, tech_stack)

    @classmethod
    def create(
        cls,
        specialty: str = "GENERALIST",
        run_id: str = "",
        phase: str = "PASSIVE_RECON",
        tech_stack: Optional[List[str]] = None,
        agent_id: str = "",
    ) -> "PolicyIntegration":
        """Factory method — always returns an instance, even if disabled."""
        return cls(
            specialty=specialty, run_id=run_id, phase=phase,
            tech_stack=tech_stack, agent_id=agent_id,
        )

    @property
    def is_active(self) -> bool:
        return self._enabled and self._decider is not None and self._decider.is_active

    @property
    def is_canary(self) -> bool:
        """True if this agent was selected for the canary policy rollout."""
        return self._runtime_mode == "canary"

    @property
    def brain_mode(self) -> str:
        return self._runtime_mode

    def _initialize(self, specialty: str, phase: str, tech_stack: Optional[List[str]]):
        """Initialize all policy components."""
        try:
            from apps.policy.policy_inference import PolicyEngine
            from apps.policy.hybrid_decider import HybridDecider
            from apps.policy.state_encoder import LiveStateEncoder
            from apps.policy.runtime_graph import RuntimeTechniqueGraph

            self._engine = PolicyEngine.from_checkpoint(model_path=self._model_path)
            self._decider = HybridDecider(policy_engine=self._engine)
            self._state_encoder = LiveStateEncoder(
                specialty=specialty, phase=phase, tech_stack=tech_stack or [],
            )
            self._runtime_graph = RuntimeTechniqueGraph(run_id=self._run_id)

            if self._engine.is_loaded:
                logger.info(
                    "VEXT Brain policy engine initialized (specialty=%s, shadow=%s)",
                    specialty,
                    self._runtime_mode == "shadow",
                )
            else:
                logger.warning(
                    "Policy engine unavailable for run %s (mode=%s, model_path=%s, reason=%s) — deterministic fallback only",
                    self._run_id,
                    self._runtime_mode,
                    self._model_path,
                    getattr(self._engine, "failure_reason", "unknown"),
                )
                self._enabled = False
                self._runtime_mode = "disabled"

        except Exception as e:
            logger.warning("Policy engine initialization failed: %s — LLM-only mode", e)
            self._enabled = False

        if self._enabled and WORLD_MODEL_ENABLED:
            self._init_world_model()
        if self._enabled and self._experimental_runtime:
            self._init_mcts()
            self._init_curiosity()
            self._init_options()
            self._init_go_explore()

    def _init_world_model(self):
        try:
            from apps.policy.world_model_integration import WorldModelRuntime
            self._world_model = WorldModelRuntime()
            if self._world_model.is_loaded:
                logger.info("World model loaded")
        except Exception as e:
            logger.debug("World model not available: %s", e)

    def _init_mcts(self):
        try:
            from apps.policy.mcts_integration import MCTSRuntime
            self._mcts = MCTSRuntime()
            if self._mcts.is_loaded:
                logger.info("MCTS planner loaded")
        except Exception as e:
            logger.debug("MCTS not available: %s", e)

    def _init_curiosity(self):
        try:
            from apps.policy.curiosity_integration import CuriosityEngine
            self._curiosity = CuriosityEngine()
            if self._curiosity.is_loaded:
                logger.info("Curiosity engine loaded")
        except Exception as e:
            logger.debug("Curiosity not available: %s", e)

    def _init_options(self):
        try:
            from apps.policy.options_integration import OptionsRuntime
            self._options = OptionsRuntime()
            if self._options.is_loaded:
                logger.info("Options framework loaded")
        except Exception as e:
            logger.debug("Options not available: %s", e)

    def _init_go_explore(self):
        try:
            from apps.policy.go_explore_integration import GoExploreRuntime
            self._go_explore = GoExploreRuntime(run_id=self._run_id)
            if self._go_explore is not None:
                logger.info("Go-Explore loaded")
        except Exception as e:
            logger.debug("Go-Explore not available: %s", e)

    def try_policy_action(
        self,
        state_hint: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Try to get an action from the policy network.

        Returns:
            Action dict (compatible with agent schema) if policy is confident enough.
            None if LLM should be called instead.
        """
        if not self.is_active:
            return None

        try:
            # Encode current state
            state_vec = self._state_encoder.encode()

            # Get endpoint embeddings from technique graph
            ep_embeddings = None
            if self._runtime_graph.num_nodes > 0 and self._engine._gnn is not None:
                ep_embeddings = self._runtime_graph.get_endpoint_embeddings(self._engine._gnn)

            # Ask the hybrid decider
            result = self._decider.decide(
                state=state_vec,
                endpoint_embeddings=ep_embeddings,
            )
            self._last_policy_action = result.policy_action
            self._last_trace = self._build_trace_metadata(
                policy_action=result.policy_action,
                policy_confidence=result.policy_confidence,
                llm_fallback_used=not result.llm_saved,
            )

            if result.llm_saved:
                if not self._action_is_allowed(result.action):
                    self._last_policy_hint = self._decider.get_policy_hint(result.policy_action)
                    return None

                # World model simulation: verify action via imagined rollout
                if (
                    self._world_model
                    and self._world_model.is_loaded
                    and result.policy_action is not None
                    and self._runtime_mode in {"canary", "active"}
                ):
                    try:
                        action_idx = result.policy_action.action_index if hasattr(result.policy_action, "action_index") else 0
                        _, expected_return = self._world_model.get_best_action(
                            state_vec, [action_idx],
                        )
                        if expected_return < -0.5:
                            logger.debug("World model vetoed action (return=%.2f) — falling through to LLM", expected_return)
                            return None
                    except Exception:
                        pass  # world model failure doesn't block policy

                # Policy is confident — return action directly
                logger.debug(
                    "Policy action (no LLM): %s → %s (confidence: %.0f%%)",
                    result.action.get("action_type"),
                    result.action.get("target"),
                    result.policy_confidence * 100,
                )
                return result.action

            # MCTS planning for uncertain decisions (confidence 0.5-0.7)
            if self._experimental_runtime and self._mcts and self._mcts.is_loaded:
                try:
                    if self._mcts.should_use_mcts(result.policy_confidence):
                        mcts_result = self._mcts.plan_action(state_vec)
                        if mcts_result.expected_return > -0.5:
                            logger.debug(
                                "MCTS action: %d (return=%.2f, %dms)",
                                mcts_result.best_action,
                                mcts_result.expected_return,
                                mcts_result.planning_time_ms,
                            )
                            # Convert MCTS action to agent action dict
                            if self._decider:
                                mcts_action = self._decider.action_index_to_dict(mcts_result.best_action)
                                if mcts_action and self._action_is_allowed(mcts_action):
                                    return mcts_action
                except Exception as e:
                    logger.debug("MCTS planning error: %s", e)

            # Policy not confident enough — provide hint to LLM
            if result.policy_action is not None:
                self._last_policy_hint = self._decider.get_policy_hint(result.policy_action)
                self._last_policy_action = result.policy_action
            else:
                self._last_policy_hint = ""
                self._last_policy_action = None

            return None

        except Exception as e:
            logger.debug("Policy inference error: %s", e)
            return None

    def get_llm_hint(self) -> str:
        """
        Get a hint string to inject into the LLM prompt.

        Call this when the policy wasn't confident enough to act alone.
        The hint guides the LLM toward the policy's suggestion.
        """
        return getattr(self, "_last_policy_hint", "")

    def _action_is_allowed(self, action: Optional[Dict[str, Any]]) -> bool:
        if not action:
            return False
        return action_allowed_for_mode(
            self._runtime_mode,
            self._current_phase,
            action.get("action_type", ""),
            action.get("target", ""),
        )

    def _serialize_policy_action(self, policy_action: Optional[Any]) -> Optional[Dict[str, Any]]:
        if policy_action is None:
            return None
        return {
            "action_type": getattr(policy_action, "action_type", None),
            "tool_name": getattr(policy_action, "tool_name", None),
            "target_endpoint": getattr(policy_action, "target_endpoint", None),
            "confidence": getattr(policy_action, "confidence", None),
            "approach": getattr(policy_action, "approach", None),
            "source": getattr(policy_action, "source", None),
        }

    def _build_trace_metadata(
        self,
        policy_action: Optional[Any] = None,
        policy_confidence: Optional[float] = None,
        final_action: Optional[Dict[str, Any]] = None,
        llm_fallback_used: Optional[bool] = None,
        replay_outcome: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return {
            "brain_mode": self._runtime_mode,
            "canary_bucket": self._canary_bucket,
            "policy_confidence": policy_confidence,
            "policy_action": self._serialize_policy_action(policy_action),
            "final_action": final_action,
            "llm_fallback_used": llm_fallback_used,
            "replay_outcome": replay_outcome,
        }

    def get_trace_metadata(
        self,
        final_action: Optional[Dict[str, Any]] = None,
        replay_outcome: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        metadata = dict(getattr(self, "_last_trace", {}) or {})
        if final_action is not None:
            metadata["final_action"] = final_action
            metadata["llm_fallback_used"] = not bool(final_action.get("_policy_source"))
        if replay_outcome is not None:
            metadata["replay_outcome"] = replay_outcome
        return metadata

    # ── v105: Browser-level Brain decisions ─────────────────────────────

    def try_browser_action(self, page_state: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """
        Try to get a browser micro-action from the Brain policy.

        Called from browser_loop.py before each LLM call. If the Brain
        has high confidence about what to do on the page, returns a
        browser action dict and skips the LLM call entirely.

        Args:
            page_state: Dict with url, has_forms, has_params, page_title, etc.

        Returns:
            Browser action dict or None if Brain isn't confident enough.
        """
        if not self._enabled or self._engine is None or not self._engine.is_loaded:
            return None

        try:
            import numpy as np
            from ml.rl.state_encoder import BROWSER_SUBTYPES

            # Encode page state into the policy's state vector
            state = np.zeros(205, dtype=np.float32)
            if page_state:
                # Encode basic page features into state vector slots
                state[180] = 1.0 if page_state.get("has_forms") else 0.0
                state[181] = 1.0 if page_state.get("has_params") else 0.0
                state[182] = min(len(page_state.get("url", "")) / 200.0, 1.0)
                state[183] = 1.0 if "login" in page_state.get("url", "").lower() else 0.0
                state[184] = 1.0 if "search" in page_state.get("url", "").lower() else 0.0
                state[185] = 1.0 if "api" in page_state.get("url", "").lower() else 0.0

            # Get Brain prediction
            policy_action = self._engine.predict(state)
            if policy_action is None:
                return None

            # Only use Brain for browser actions with decent confidence
            if policy_action.action_type != "browser" or policy_action.confidence < 0.6:
                return None

            # Map Brain's tool prediction to browser action
            browser_action = {
                "action": policy_action.tool_name,  # navigate, fill_form, click_element, etc.
                "description": f"Brain browser action (confidence: {policy_action.confidence:.0%})",
                "reasoning": f"Brain policy: {policy_action.approach} approach on {page_state.get('url', '')}",
                "_brain_guided": True,
            }

            logger.info(
                "Brain browser action: %s (confidence=%.2f, approach=%s)",
                policy_action.tool_name, policy_action.confidence, policy_action.approach,
            )
            return browser_action

        except Exception as e:
            logger.debug("Brain browser action failed: %s", e)
            return None

    def record_action(
        self,
        action: Dict[str, Any],
        result: Dict[str, Any],
    ):
        """
        Record an action execution result for state tracking.

        Call this after EVERY action execution (whether from policy or LLM).
        """
        if not self._enabled:
            return

        try:
            pre_state = self._state_encoder.encode() if self._state_encoder else None
            action_type = action.get("action_type", "cli_tool")
            command_id = action.get("target", "")

            # Normalize: if target is a URL and action_type is cli_tool,
            # the command_id is somewhere else
            if command_id.startswith("http"):
                command_id = action.get("_policy_tool", action_type)

            success = result.get("success", result.get("status") == "COMPLETED")
            failure_class = result.get("failure_class", "")
            http_status = result.get("http_status") or result.get("status_code")

            # Update state encoder
            if self._state_encoder:
                self._state_encoder.update_from_action(
                    action_type=action_type,
                    command_id=command_id,
                    target_endpoint=action.get("target", ""),
                    success=success,
                    failure_class=failure_class,
                    http_status=http_status,
                )

            # Update technique graph
            if self._runtime_graph:
                parent_id = result.get("_parent_node_id")
                adaptation_round = result.get("adaptation_round", 0)

                node_id = self._runtime_graph.add_action(
                    action_type=action_type,
                    command_id=command_id,
                    target_endpoint=action.get("target", ""),
                    success=success,
                    failure_class=failure_class,
                    adaptation_round=adaptation_round,
                    http_status=http_status,
                    execution_time_sec=result.get("duration_sec", 0),
                    parent_node_id=parent_id,
                )

                # Store node_id on result for adaptation chain tracking
                result["_node_id"] = node_id

            # Record LLM action for disagreement tracking
            if self._decider and hasattr(self, "_last_policy_action"):
                self._decider.record_llm_action(
                    action, getattr(self, "_last_policy_action", None),
                )

            # Update curiosity models
            if self._curiosity and self._curiosity.is_loaded and self._state_encoder:
                try:
                    next_state = self._state_encoder.encode()
                    action_idx = self._state_encoder.action_to_index(command_id)
                    if pre_state is not None:
                        self._curiosity.update(pre_state, action_idx, next_state)
                except Exception:
                    pass

            # Update Go-Explore archive
            if self._go_explore:
                try:
                    current_state = self._state_encoder.encode() if self._state_encoder else None
                    if current_state is not None:
                        reward = 1.0 if success else -0.1
                        self._go_explore.process_agent_state(current_state, [], reward)
                except Exception:
                    pass

            # Update options framework
            if self._options and self._options.is_loaded and self._state_encoder:
                try:
                    next_state = self._state_encoder.encode()
                    reward = 1.0 if success else -0.1
                    if pre_state is not None:
                        self._options.update_from_execution(
                            pre_state, 0, reward, next_state, False,
                        )
                except Exception:
                    pass

            result["_brain_trace"] = self.get_trace_metadata(
                final_action=action,
                replay_outcome=result.get("replay_outcome") or result.get("replay_status"),
            )

        except Exception as e:
            logger.debug("Policy record_action error: %s", e)

    def record_finding(self, validated: bool = False, false_positive: bool = False):
        """Record a finding discovery."""
        if self._state_encoder:
            self._state_encoder.update_from_finding(validated, false_positive)

    def update_phase(self, phase: str):
        """Update the current pentesting phase."""
        self._current_phase = phase
        if self._state_encoder:
            self._state_encoder.update_phase(phase)

    def update_tech_stack(self, tech_stack: List[str]):
        """Update detected tech stack."""
        if self._state_encoder:
            self._state_encoder.update_tech_stack(tech_stack)

    def update_cross_run_learnings(self, learnings: Dict[str, Any]):
        """Update cross-run learning context."""
        if self._state_encoder:
            self._state_encoder.update_cross_run_learnings(
                past_findings=learnings.get("past_finding_count", 0),
                past_bypasses=learnings.get("past_bypass_count", 0),
                hardened_endpoints=learnings.get("hardened_endpoint_count", 0),
                past_false_positives=learnings.get("past_false_positive_count", 0),
                technique_effectiveness=learnings.get("technique_effectiveness"),
            )

    def log_stats(self):
        """Log policy engine statistics and publish AB experiment metrics."""
        logger.info(
            "Brain runtime: configured=%s effective=%s bucket=%s agent=%s",
            self._configured_mode,
            self._runtime_mode,
            self._canary_bucket,
            self._agent_id,
        )
        if self._decider:
            self._decider.log_summary()
        if self._engine and self._engine.is_loaded:
            logger.info(
                "Policy engine: %d inferences, %.1fms avg",
                self._engine._inference_count,
                self._engine.avg_inference_ms,
            )
        if self._runtime_graph:
            logger.info(
                "Technique graph: %d nodes, %d edges, %d endpoints",
                self._runtime_graph.num_nodes,
                self._runtime_graph.num_edges,
                self._runtime_graph.num_endpoints,
            )
        if self._world_model and self._world_model.is_loaded:
            logger.info("World model: active")
        if self._mcts and self._mcts.is_loaded:
            logger.info("MCTS planner: active")
        if self._curiosity and self._curiosity.is_loaded:
            stats = self._curiosity.get_stats()
            logger.info("Curiosity: alpha=%.2f, %s", stats.get("alpha", 0), stats.get("type", ""))
        if self._options and self._options.is_loaded:
            logger.info("Options: current=%s", self._options.get_current_option_name())
        if self._go_explore:
            logger.info("Go-Explore: coverage=%.1f%%", self._go_explore.get_coverage() * 100)

        # ── AB Experiment Metrics ─────────────────────────────────────────────
        # Publish structured metrics for canary vs control comparison.
        # Written to Redis key `brain_ab:{run_id}:{agent_id}` as JSON.
        # The orchestrator or a metrics pipeline can aggregate these.
        self._publish_ab_metrics()

    def _publish_ab_metrics(self):
        """Publish structured AB experiment metrics to Redis for centralized analysis."""
        try:
            import json as _json

            variant = "canary" if self.is_canary else "control"
            decider_stats = {}
            if self._decider:
                stats = self._decider.stats
                decider_stats = {
                    "total_decisions": stats.total_decisions,
                    "policy_only": stats.policy_only,
                    "llm_only": stats.llm_only,
                    "policy_plus_llm": stats.policy_plus_llm,
                    "shadow_logged": stats.shadow_logged,
                    "disagreements": stats.disagreements,
                    "llm_save_rate": stats.llm_save_rate,
                    "total_llm_saved_ms": stats.total_llm_saved_ms,
                }

            metrics = {
                "run_id": self._run_id,
                "agent_id": self._agent_id,
                "specialty": self._specialty,
                "variant": variant,
                "canary_percent": BRAIN_CANARY_PERCENT,
                "policy_enabled": self._enabled,
                "policy_loaded": self._engine.is_loaded if self._engine else False,
                "decider": decider_stats,
                "inference_count": self._engine._inference_count if self._engine else 0,
                "avg_inference_ms": self._engine.avg_inference_ms if self._engine else 0,
                "graph_nodes": self._runtime_graph.num_nodes if self._runtime_graph else 0,
                "graph_edges": self._runtime_graph.num_edges if self._runtime_graph else 0,
                "graph_endpoints": self._runtime_graph.num_endpoints if self._runtime_graph else 0,
                "findings_validated": getattr(self._state_encoder, "_findings_validated", 0) if self._state_encoder else 0,
                "findings_fp": getattr(self._state_encoder, "_findings_fp", 0) if self._state_encoder else 0,
                "world_model_active": self._world_model is not None and self._world_model.is_loaded if self._world_model else False,
                "mcts_active": self._mcts is not None and self._mcts.is_loaded if self._mcts else False,
                "curiosity_active": self._curiosity is not None and self._curiosity.is_loaded if self._curiosity else False,
            }

            # Publish to Redis (best-effort, non-blocking)
            redis_url = os.getenv("REDIS_URL")
            if redis_url:
                import redis
                r = redis.Redis.from_url(redis_url, decode_responses=True)
                key = f"brain_ab:{self._run_id}:{self._agent_id}"
                r.setex(key, 86400, _json.dumps(metrics))  # TTL: 24h
                logger.debug("Published AB metrics to Redis: %s", key)
            else:
                # Fallback: log as structured JSON for log aggregation
                logger.info("AB_METRICS %s", _json.dumps(metrics))

        except Exception as e:
            logger.debug("Failed to publish AB metrics: %s", e)

    def get_curiosity_bonus(self, state: "np.ndarray") -> float:
        """Get curiosity exploration bonus for a state (used by UtilityScorer)."""
        if self._curiosity and self._curiosity.is_loaded:
            try:
                return self._curiosity.get_novelty_score(state)
            except Exception:
                return 0.0
        return 0.0

    def get_go_explore_frontier(self):
        """Get frontier target from Go-Explore archive."""
        if self._go_explore:
            try:
                return self._go_explore.get_frontier_target()
            except Exception:
                return None
        return None
