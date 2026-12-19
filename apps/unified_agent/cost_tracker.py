"""LLM cost tracking per agent and per run.

Tracks token usage and USD cost across all LLM calls, storing aggregates
in Redis so the orchestrator (or any agent) can query run-level spend.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import redis

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Bedrock pricing (USD per 1 000 tokens)
# ---------------------------------------------------------------------------
PRICING: Dict[str, Dict[str, float]] = {
    "claude-sonnet-4-6": {"input": 0.003, "output": 0.015},
    "claude-opus-4-6": {"input": 0.015, "output": 0.075},
    "deepseek-v3": {"input": 0.0005, "output": 0.002},
    "deepseek-r1": {"input": 0.001, "output": 0.004},
}

# Aliases so callers can pass full Bedrock model IDs
_MODEL_ALIASES: Dict[str, str] = {
    "us.anthropic.claude-sonnet-4-6-v1": "claude-sonnet-4-6",
    "anthropic.claude-sonnet-4-6-v1": "claude-sonnet-4-6",
    "us.anthropic.claude-opus-4-6-v1": "claude-opus-4-6",
    "anthropic.claude-opus-4-6-v1": "claude-opus-4-6",
    "deepseek-v3.2": "deepseek-v3",
    "deepseek-r1": "deepseek-r1",
}


def _resolve_model(model_id: str) -> str:
    """Resolve a model identifier to its canonical pricing key."""
    canonical = _MODEL_ALIASES.get(model_id, model_id)
    # Fallback: try substring matching
    if canonical not in PRICING:
        lower = model_id.lower()
        for key in PRICING:
            if key.replace("-", "") in lower.replace("-", ""):
                return key
    return canonical


def _compute_cost(model_id: str, input_tokens: int, output_tokens: int) -> float:
    """Return USD cost for a single LLM call."""
    key = _resolve_model(model_id)
    prices = PRICING.get(key)
    if prices is None:
        logger.warning("No pricing entry for model %s (resolved: %s), assuming zero cost", model_id, key)
        return 0.0
    return (input_tokens * prices["input"] + output_tokens * prices["output"]) / 1000.0


# ---------------------------------------------------------------------------
# CostSummary
# ---------------------------------------------------------------------------
@dataclass
class CostSummary:
    total_usd: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    calls_by_model: Dict[str, int] = field(default_factory=dict)
    cost_by_model: Dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# CostTracker
# ---------------------------------------------------------------------------
class CostTracker:
    """Track LLM costs for a single agent, with run-level aggregation via Redis."""

    def __init__(self, run_id: str, agent_id: str, redis_url: Optional[str] = None):
        self.run_id = run_id
        self.agent_id = agent_id

        self._local = CostSummary()

        redis_url = redis_url or os.environ.get("REDIS_URL", "redis://localhost:6379/0")
        try:
            self._redis: Optional[redis.Redis] = redis.Redis.from_url(
                redis_url, decode_responses=True, socket_connect_timeout=3
            )
            self._redis.ping()
        except Exception:
            logger.warning("Redis unavailable at %s -- cost tracking will be local-only", redis_url)
            self._redis = None

        self._run_budget = float(os.environ.get("VEXT_RUN_TOKEN_BUDGET", "0"))
        self._agent_budget = float(os.environ.get("VEXT_AGENT_TOKEN_BUDGET", "0"))

    # -- keys ---------------------------------------------------------------

    def _key(self, suffix: str) -> str:
        return f"cost:{self.run_id}:{suffix}"

    # -- record -------------------------------------------------------------

    def record_llm_call(self, model_id: str, input_tokens: int, output_tokens: int) -> None:
        """Record a single LLM call and push aggregates to Redis."""
        cost = _compute_cost(model_id, input_tokens, output_tokens)
        canonical = _resolve_model(model_id)

        # Local bookkeeping
        self._local.total_usd += cost
        self._local.total_input_tokens += input_tokens
        self._local.total_output_tokens += output_tokens
        self._local.calls_by_model[canonical] = self._local.calls_by_model.get(canonical, 0) + 1
        self._local.cost_by_model[canonical] = self._local.cost_by_model.get(canonical, 0.0) + cost

        # Redis (best-effort)
        if self._redis is None:
            return
        try:
            pipe = self._redis.pipeline(transaction=False)
            pipe.incrbyfloat(self._key("total_usd"), cost)
            pipe.incrby(self._key("total_tokens"), input_tokens + output_tokens)
            pipe.incrbyfloat(self._key(f"{self.agent_id}:usd"), cost)
            pipe.incrby(self._key(f"{self.agent_id}:tokens"), input_tokens + output_tokens)
            pipe.incrby(self._key(f"by_model:{canonical}:calls"), 1)
            pipe.execute()
        except Exception:
            logger.debug("Failed to push cost data to Redis", exc_info=True)

    # -- query --------------------------------------------------------------

    def get_agent_cost(self) -> CostSummary:
        """Return the cost summary for this agent (local state)."""
        return CostSummary(
            total_usd=self._local.total_usd,
            total_input_tokens=self._local.total_input_tokens,
            total_output_tokens=self._local.total_output_tokens,
            calls_by_model=dict(self._local.calls_by_model),
            cost_by_model=dict(self._local.cost_by_model),
        )

    def get_run_cost(self) -> CostSummary:
        """Aggregate run-level cost from Redis.  Falls back to local if Redis is down."""
        if self._redis is None:
            return self.get_agent_cost()
        try:
            total_usd = float(self._redis.get(self._key("total_usd")) or 0)
            total_tokens = int(self._redis.get(self._key("total_tokens")) or 0)

            # Collect per-model call counts
            calls_by_model: Dict[str, int] = {}
            for model_key in PRICING:
                val = self._redis.get(self._key(f"by_model:{model_key}:calls"))
                if val:
                    calls_by_model[model_key] = int(val)

            return CostSummary(
                total_usd=total_usd,
                total_input_tokens=total_tokens,  # Redis only stores combined
                total_output_tokens=0,
                calls_by_model=calls_by_model,
                cost_by_model={},  # not tracked per-model at run level
            )
        except Exception:
            logger.debug("Failed to read run cost from Redis", exc_info=True)
            return self.get_agent_cost()

    # -- budget -------------------------------------------------------------

    def check_budget(self) -> Tuple[bool, float]:
        """Check if the current run/agent is within budget.

        Returns (within_budget, pct_used) where pct_used is the higher of
        agent-level and run-level utilisation.  Budget of 0 means unlimited.
        """
        pct = 0.0

        if self._agent_budget > 0:
            agent_usd = self._local.total_usd
            pct = max(pct, agent_usd / self._agent_budget)

        if self._run_budget > 0:
            run_cost = self.get_run_cost()
            pct = max(pct, run_cost.total_usd / self._run_budget)

        within = pct < 1.0
        return within, round(pct, 4)

    def should_switch_to_policy_only(self) -> bool:
        """Return True when 80%+ of any applicable budget has been consumed."""
        _, pct = self.check_budget()
        return pct >= 0.80
