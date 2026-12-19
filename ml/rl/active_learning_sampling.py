"""
VEXT Brain - Active Learning Uncertainty Sampling (Phase 4.5)

Wires the existing active_learning.py module into the agent runtime
to prioritize testing on endpoints where the model is most uncertain.
Instead of testing everything equally, focuses on the highest-uncertainty
endpoints where a single test provides the most information.

Integration points:
  - Policy engine: compute uncertainty for each candidate action
  - Hypothesis planner: prioritize uncertain endpoints for hypothesis generation
  - Dispatch: boost priority of tasks targeting uncertain endpoints

Feature flag: VEXT_ACTIVE_LEARNING_ENABLED (default false)
Requires: Policy engine loaded with ensemble model (provides uncertainty via disagreement)
"""

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

ACTIVE_LEARNING_ENABLED = os.getenv(
    "VEXT_ACTIVE_LEARNING_ENABLED", "false"
).lower() in ("true", "1")

# Uncertainty threshold: endpoints above this get priority boost
UNCERTAINTY_THRESHOLD = float(os.getenv("VEXT_AL_UNCERTAINTY_THRESHOLD", "0.3"))

# Maximum endpoints to track (memory bound)
MAX_TRACKED_ENDPOINTS = 1000

# Priority boost for uncertain endpoints (multiplier on dispatch score)
UNCERTAINTY_BOOST = float(os.getenv("VEXT_AL_BOOST", "2.0"))


@dataclass
class EndpointUncertainty:
    """Uncertainty estimate for a target endpoint."""
    endpoint: str
    uncertainty: float  # 0-1, higher = more uncertain
    test_count: int = 0
    last_tested: float = 0.0
    model_disagreement: float = 0.0  # Ensemble disagreement
    outcome_variance: float = 0.0   # Variance in predicted outcomes


@dataclass
class ActiveLearningStats:
    """Statistics for active learning sampling."""
    total_queries: int = 0
    high_uncertainty_count: int = 0
    endpoints_tracked: int = 0
    mean_uncertainty: float = 0.0
    priority_boosts_applied: int = 0


class ActiveLearningSampler:
    """
    Prioritizes testing on uncertain endpoints using ensemble disagreement.

    Uses the policy engine's ensemble model to estimate uncertainty for
    each endpoint, then boosts the priority of high-uncertainty endpoints
    in the dispatch queue.

    Usage:
        sampler = ActiveLearningSampler()

        # During hypothesis generation:
        priorities = sampler.compute_endpoint_priorities(endpoints, state_encoder)

        # During dispatch:
        boost = sampler.get_priority_boost(endpoint)
    """

    def __init__(self):
        self._enabled = ACTIVE_LEARNING_ENABLED
        self._uncertainties: Dict[str, EndpointUncertainty] = {}
        self._stats = ActiveLearningStats()

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    def compute_endpoint_priorities(
        self,
        endpoints: List[str],
        policy_engine: Any = None,
        state_encoder: Any = None,
    ) -> List[Tuple[str, float]]:
        """
        Compute priority scores for endpoints based on model uncertainty.

        Args:
            endpoints: List of target endpoint URLs.
            policy_engine: PolicyEngine with ensemble predictions.
            state_encoder: StateEncoder for encoding endpoint state.

        Returns:
            List of (endpoint, priority_score) tuples, sorted by priority (highest first).
        """
        if not self._enabled:
            return [(ep, 1.0) for ep in endpoints]

        priorities = []
        for endpoint in endpoints:
            uncertainty = self._estimate_uncertainty(endpoint, policy_engine, state_encoder)
            self._update_tracking(endpoint, uncertainty)

            # Priority = base + uncertainty boost
            priority = 1.0 + (uncertainty * UNCERTAINTY_BOOST if uncertainty > UNCERTAINTY_THRESHOLD else 0.0)
            priorities.append((endpoint, priority))

            self._stats.total_queries += 1
            if uncertainty > UNCERTAINTY_THRESHOLD:
                self._stats.high_uncertainty_count += 1

        # Sort by priority (highest first)
        priorities.sort(key=lambda x: x[1], reverse=True)

        # Update stats
        if self._uncertainties:
            self._stats.mean_uncertainty = np.mean(
                [u.uncertainty for u in self._uncertainties.values()]
            )
            self._stats.endpoints_tracked = len(self._uncertainties)

        return priorities

    def _estimate_uncertainty(
        self,
        endpoint: str,
        policy_engine: Any = None,
        state_encoder: Any = None,
    ) -> float:
        """
        Estimate model uncertainty for an endpoint.

        Uses ensemble disagreement if policy engine is available,
        otherwise falls back to visit-count heuristic.
        """
        # Try ensemble disagreement
        if policy_engine is not None and hasattr(policy_engine, "predict_ensemble"):
            try:
                # Encode a representative state for this endpoint
                if state_encoder is not None:
                    state = state_encoder.encode_for_endpoint(endpoint)
                else:
                    state = np.zeros(205, dtype=np.float32)

                # Get ensemble predictions
                predictions = policy_engine.predict_ensemble(state)
                if predictions is not None and len(predictions) > 1:
                    # Disagreement = std across ensemble members
                    disagreement = np.std([p.confidence for p in predictions])
                    return min(1.0, disagreement * 5.0)  # Scale to [0, 1]

            except Exception as e:
                logger.debug("Ensemble uncertainty failed for %s: %s", endpoint, e)

        # Fallback: visit-count heuristic
        # Uncertainty decreases with more tests (inverse sqrt)
        existing = self._uncertainties.get(endpoint)
        if existing:
            return max(0.1, 1.0 / np.sqrt(1 + existing.test_count))
        return 1.0  # Maximum uncertainty for untested endpoints

    def _update_tracking(self, endpoint: str, uncertainty: float) -> None:
        """Update tracking for an endpoint."""
        import time

        if endpoint not in self._uncertainties:
            if len(self._uncertainties) >= MAX_TRACKED_ENDPOINTS:
                # Evict lowest-uncertainty endpoint
                min_ep = min(self._uncertainties, key=lambda k: self._uncertainties[k].uncertainty)
                del self._uncertainties[min_ep]

            self._uncertainties[endpoint] = EndpointUncertainty(
                endpoint=endpoint,
                uncertainty=uncertainty,
            )
        else:
            self._uncertainties[endpoint].uncertainty = uncertainty

    def record_test_result(self, endpoint: str, outcome: float) -> None:
        """
        Record the result of testing an endpoint.

        Args:
            endpoint: Endpoint that was tested.
            outcome: Outcome score (0=nothing, 1=finding).
        """
        import time

        if endpoint in self._uncertainties:
            entry = self._uncertainties[endpoint]
            entry.test_count += 1
            entry.last_tested = time.time()

            # Update outcome variance (running estimate)
            if entry.test_count > 1:
                delta = outcome - (entry.outcome_variance / entry.test_count)
                entry.outcome_variance += delta * delta

    def get_priority_boost(self, endpoint: str) -> float:
        """
        Get the priority boost multiplier for an endpoint.

        Returns 1.0 (no boost) if uncertainty is below threshold,
        or up to UNCERTAINTY_BOOST if highly uncertain.
        """
        if not self._enabled:
            return 1.0

        entry = self._uncertainties.get(endpoint)
        if entry is None:
            return UNCERTAINTY_BOOST  # Unknown = high priority

        if entry.uncertainty > UNCERTAINTY_THRESHOLD:
            self._stats.priority_boosts_applied += 1
            return 1.0 + (entry.uncertainty * UNCERTAINTY_BOOST)

        return 1.0

    def get_most_uncertain(self, top_k: int = 10) -> List[EndpointUncertainty]:
        """Return the top-K most uncertain endpoints."""
        sorted_eps = sorted(
            self._uncertainties.values(),
            key=lambda x: x.uncertainty,
            reverse=True,
        )
        return sorted_eps[:top_k]

    def format_for_hypothesis_injection(self, max_items: int = 5) -> str:
        """Format uncertain endpoints for injection into hypothesis prompts."""
        most_uncertain = self.get_most_uncertain(max_items)
        if not most_uncertain:
            return ""

        lines = ["## High-Uncertainty Endpoints (Active Learning Priority)"]
        for ep in most_uncertain:
            lines.append(
                f"- {ep.endpoint} (uncertainty={ep.uncertainty:.2f}, tests={ep.test_count})"
            )
        return "\n".join(lines)

    def get_stats(self) -> Dict[str, Any]:
        """Return active learning statistics."""
        return {
            "enabled": self._enabled,
            "total_queries": self._stats.total_queries,
            "high_uncertainty_count": self._stats.high_uncertainty_count,
            "endpoints_tracked": self._stats.endpoints_tracked,
            "mean_uncertainty": round(self._stats.mean_uncertainty, 4),
            "priority_boosts_applied": self._stats.priority_boosts_applied,
        }
