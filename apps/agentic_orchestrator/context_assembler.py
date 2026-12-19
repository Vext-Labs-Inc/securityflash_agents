"""
Context assembler for agent launch payloads.

Builds a hierarchical context artifact and stores it in Redis, returning a
reference (`redis:<key>`) that agents can dereference at runtime.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, Optional


class ContextAssembler:
    """Build and persist structured context artifacts."""

    def __init__(self, redis_client=None, ttl_seconds: int = 86400):
        self._redis = redis_client
        self._ttl_seconds = ttl_seconds
        self._fallback: Dict[str, str] = {}

    @staticmethod
    def build(
        *,
        run_id: str,
        phase: str,
        mission_brief: str,
        cross_run_learnings: str,
        objective: str = "",
        source_code: str = "",
        attack_plan: Optional[Any] = None,
        retest_items: Optional[Any] = None,
        intel_shards: Optional[Dict[str, Any]] = None,
        persistent_memory_summary: Optional[str] = None,
        strategic_brief: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Build a tiered context document.

        Tiers:
        - Tier0: current phase state
        - Tier1: compressed run memory
        - Tier2: retrieved tool/intel shards + strategic brief
        - Tier3: cross-run memory + persistent target knowledge
        """
        tier3 = {"cross_run_learnings": cross_run_learnings}
        if persistent_memory_summary:
            tier3["persistent_memory"] = persistent_memory_summary
        return {
            "version": "v2",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "phase": phase,
            "tier0": {"phase": phase, "run_id": run_id},
            "tier1": {"mission_brief": mission_brief, "source_code": source_code},
            "tier2": {"intel_shards": intel_shards or {}},
            "tier3": tier3,
            # Convenience fields consumed by current agents.
            "mission_brief": mission_brief,
            "objective": objective,
            "source_code": source_code,
            "cross_run_learnings": cross_run_learnings,
            "persistent_memory_summary": persistent_memory_summary or "",
            "attack_plan": attack_plan or [],
            "retest_items": retest_items or [],
            "strategic_brief": strategic_brief or {},
        }

    def store(self, run_id: str, agent_key: str, payload: Dict[str, Any]) -> str:
        """Store payload and return `redis:<key>` reference."""
        key = f"intel:{run_id}:context:{agent_key}"
        raw = json.dumps(payload, default=str)
        if self._redis:
            self._redis.set(key, raw, ex=self._ttl_seconds)
        else:
            self._fallback[key] = raw
        return f"redis:{key}"
