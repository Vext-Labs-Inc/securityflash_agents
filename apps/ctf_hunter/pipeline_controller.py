"""CTF Hunter Pipeline Controller.

Dedicated CTF stage graph:
RECON -> PLANNING -> ATTACK -> FLAG_VERIFY -> COMPLETED
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Union

logger = logging.getLogger(__name__)


class PipelineStage(str, Enum):
    RECON = "RECON"
    PLANNING = "PLANNING"
    ATTACK = "ATTACK"
    FLAG_VERIFY = "FLAG_VERIFY"
    COMPLETED = "COMPLETED"


STAGE_ORDER = [
    PipelineStage.RECON,
    PipelineStage.PLANNING,
    PipelineStage.ATTACK,
    PipelineStage.FLAG_VERIFY,
    PipelineStage.COMPLETED,
]

_ALL_ATTACK_ROLES = [
    "injection", "xss", "auth", "access_control",
    "api", "infrastructure", "business_logic",
    "advanced_exploits", "scanner", "secrets",
    "ssrf", "file_upload", "privilege_escalation",
    "deserialization", "cache_poisoning", "cms",
    "client_side", "fuzzer", "cloud_security",
    "subdomain_takeover", "waf_bypass", "supply_chain",
    "zero_day_hunter",
]

_ATTACK_AGENT_COUNT = int(os.getenv("PIPELINE_ATTACK_AGENT_COUNT", str(len(_ALL_ATTACK_ROLES))))
_RECON_AGENT_COUNT = int(os.getenv("PIPELINE_RECON_AGENT_COUNT", "2"))

STAGE_AGENTS = {
    PipelineStage.RECON: ["asset_inventory", "enumerator", "recon"][:_RECON_AGENT_COUNT],
    PipelineStage.PLANNING: [],
    PipelineStage.ATTACK: _ALL_ATTACK_ROLES[:_ATTACK_AGENT_COUNT],
    PipelineStage.FLAG_VERIFY: [],
}

# CTF default SLOs, overridable from env
STAGE_MAX_DURATION = {
    PipelineStage.RECON: int(os.getenv("CTF_PIPELINE_RECON_DURATION_MIN", "10")),
    PipelineStage.PLANNING: int(os.getenv("CTF_PIPELINE_PLANNING_DURATION_MIN", "3")),
    PipelineStage.ATTACK: int(os.getenv("CTF_PIPELINE_ATTACK_DURATION_MIN", "30")),
    PipelineStage.FLAG_VERIFY: int(os.getenv("CTF_PIPELINE_FLAG_VERIFY_DURATION_MIN", "2")),
}

STAGE_MIN_AGENTS = {
    PipelineStage.RECON: 1,
    PipelineStage.ATTACK: min(2, _ATTACK_AGENT_COUNT),
}


@dataclass
class StageStatus:
    stage: PipelineStage
    entered_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    agents_launched: List[str] = field(default_factory=list)
    agents_completed: List[str] = field(default_factory=list)
    findings_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def elapsed_minutes(self) -> float:
        if not self.entered_at:
            return 0.0
        now = datetime.now(timezone.utc)
        return (now - self.entered_at).total_seconds() / 60.0

    @property
    def is_timed_out(self) -> bool:
        max_dur = STAGE_MAX_DURATION.get(self.stage, 60)
        return self.elapsed_minutes >= max_dur


class PipelineController:
    """CTF-specific pipeline controller."""

    def __init__(self, intelligence_store=None):
        self.intel_store = intelligence_store
        self._stage_history: Dict[str, Dict[str, StageStatus]] = {}

    @staticmethod
    def _normalize_stage(stage: Union[PipelineStage, str, Enum]) -> PipelineStage:
        if isinstance(stage, PipelineStage):
            return stage
        if isinstance(stage, Enum):
            return PipelineStage(str(stage.value))
        return PipelineStage(str(stage))

    def get_current_stage(self, run_id: str) -> PipelineStage:
        if self.intel_store:
            stage_data = self.intel_store.get_stage_data(run_id)
            if stage_data:
                stage_str = stage_data.get("stage")
                try:
                    stage = self._normalize_stage(stage_str)
                    entered_at_str = stage_data.get("entered_at")
                    if entered_at_str:
                        self._restore_stage_status(run_id, stage, entered_at_str)
                    return stage
                except (ValueError, TypeError):
                    pass
        return PipelineStage.RECON

    def _restore_stage_status(self, run_id: str, stage: PipelineStage, entered_at_str: str):
        if run_id not in self._stage_history:
            self._stage_history[run_id] = {}
        if stage.value not in self._stage_history[run_id]:
            try:
                entered_at = datetime.fromisoformat(entered_at_str)
                if entered_at.tzinfo is None:
                    entered_at = entered_at.replace(tzinfo=timezone.utc)
                status = StageStatus(stage=stage, entered_at=entered_at)
                if self.intel_store:
                    completions = self.intel_store.get_stage_completions(run_id, stage.value)
                    status.agents_completed = list(completions)
                self._stage_history[run_id][stage.value] = status
            except (ValueError, TypeError) as err:
                logger.warning("Failed to restore stage status for %s: %s", run_id[:8], err)

    def get_stage_status(self, run_id: str, stage: Union[PipelineStage, str, Enum]) -> StageStatus:
        normalized = self._normalize_stage(stage)
        if run_id not in self._stage_history:
            self._stage_history[run_id] = {}
        if normalized.value not in self._stage_history[run_id]:
            self._stage_history[run_id][normalized.value] = StageStatus(stage=normalized)
        return self._stage_history[run_id][normalized.value]

    def enter_stage(self, run_id: str, stage: Union[PipelineStage, str, Enum], metadata: Dict = None):
        normalized = self._normalize_stage(stage)
        status = self.get_stage_status(run_id, normalized)
        if status.entered_at is not None:
            if self.intel_store:
                self.intel_store.store_stage(run_id, normalized.value, status.metadata)
            return
        status.entered_at = datetime.now(timezone.utc)
        status.metadata = metadata or {}
        if self.intel_store:
            self.intel_store.store_stage(run_id, normalized.value, status.metadata)
        logger.info("Run %s entered CTF stage: %s", run_id[:8], normalized.value)

    def record_agent_launched(self, run_id: str, stage: Union[PipelineStage, str, Enum], agent_id: str):
        status = self.get_stage_status(run_id, stage)
        if agent_id not in status.agents_launched:
            status.agents_launched.append(agent_id)

    def record_agent_completed(self, run_id: str, stage: Union[PipelineStage, str, Enum], agent_id: str):
        status = self.get_stage_status(run_id, stage)
        if agent_id not in status.agents_completed:
            status.agents_completed.append(agent_id)
        if self.intel_store:
            self.intel_store.store_agent_completion(run_id, agent_id, status.stage.value)

    def should_advance(self, run_id: str, current_stage: Union[PipelineStage, str, Enum], **kwargs) -> bool:
        stage = self._normalize_stage(current_stage)
        status = self.get_stage_status(run_id, stage)

        if status.is_timed_out:
            logger.info(
                "Run %s CTF stage %s timed out after %.1f min",
                run_id[:8],
                stage.value,
                status.elapsed_minutes,
            )
            return True

        if stage == PipelineStage.RECON:
            return self._check_recon_complete(run_id, status, **kwargs)
        if stage == PipelineStage.PLANNING:
            return self._check_planning_complete(run_id, status, **kwargs)
        if stage == PipelineStage.ATTACK:
            return self._check_attack_complete(run_id, status, **kwargs)
        if stage == PipelineStage.FLAG_VERIFY:
            return self._check_flag_verify_complete(run_id, status, **kwargs)
        return False

    def advance_stage(self, run_id: str, current_stage: Union[PipelineStage, str, Enum]) -> PipelineStage:
        stage = self._normalize_stage(current_stage)
        status = self.get_stage_status(run_id, stage)
        status.completed_at = datetime.now(timezone.utc)

        current_idx = STAGE_ORDER.index(stage)
        if current_idx < len(STAGE_ORDER) - 1:
            next_stage = STAGE_ORDER[current_idx + 1]
        else:
            next_stage = PipelineStage.COMPLETED

        self.enter_stage(run_id, next_stage)
        logger.info(
            "Run %s CTF advanced: %s -> %s (%.1f min)",
            run_id[:8],
            stage.value,
            next_stage.value,
            status.elapsed_minutes,
        )
        return next_stage

    def get_agents_for_stage(self, stage: Union[PipelineStage, str, Enum]) -> List[str]:
        normalized = self._normalize_stage(stage)
        return STAGE_AGENTS.get(normalized, [])

    def _check_recon_complete(self, run_id: str, status: StageStatus, **kwargs) -> bool:
        expected = len(STAGE_AGENTS[PipelineStage.RECON])
        completed = len(status.agents_completed)
        min_agents = STAGE_MIN_AGENTS.get(PipelineStage.RECON, 1)
        if completed >= min_agents:
            logger.info("Run %s CTF RECON complete: %d/%d", run_id[:8], completed, expected)
            return True
        if status.elapsed_minutes > 3.0 and completed >= 1:
            logger.info("Run %s CTF RECON early advance: %d/%d", run_id[:8], completed, expected)
            return True
        return False

    def _check_planning_complete(self, run_id: str, status: StageStatus, **kwargs) -> bool:
        if self.intel_store:
            plan = self.intel_store.get_attack_plan(run_id)
            if plan and plan.total_items > 0:
                return True
        return kwargs.get("plan_created", False)

    def _check_attack_complete(self, run_id: str, status: StageStatus, **kwargs) -> bool:
        # Fast-path: transition to FLAG_VERIFY immediately if flag evidence exists.
        if int(kwargs.get("flag_candidates_count", 0) or 0) > 0:
            return True

        expected = len(STAGE_AGENTS[PipelineStage.ATTACK])
        completed = len(status.agents_completed)
        if completed >= expected:
            return True

        if self.intel_store:
            plan = self.intel_store.get_attack_plan(run_id)
            if plan:
                completed_items = sum(
                    1 for item in plan.priority_targets
                    if item.status in ("completed", "skipped")
                )
                if completed_items >= plan.total_items:
                    return True

        return False

    def _check_flag_verify_complete(self, run_id: str, status: StageStatus, **kwargs) -> bool:
        return bool(kwargs.get("flag_confirmed", False) or kwargs.get("finalized", False))
