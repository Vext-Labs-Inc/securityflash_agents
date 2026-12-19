"""
Role Scheduler — Maps 78 specializations to 15 pod slots per phase.

On each phase transition, the scheduler determines which specializations
should fill the available agent pod slots. This is a prompt-only change:
the same Docker image runs, but each pod receives a SPECIALIZATION_ID
env var that selects its attack technique prompt.
"""
import logging
from typing import Dict, List, Optional, Tuple

from apps.api.models.pentest_phase import PentestPhase
from apps.unified_agent.division_taxonomy import (
    Division,
    SpecializationSpec,
    SPECIALIZATION_REGISTRY,
    PHASE_ROLE_MAP,
    get_active_specs_for_phase,
    get_specialization,
    get_postex_specs,
)

logger = logging.getLogger(__name__)

# Default number of agent pod slots per run
DEFAULT_SLOTS = 15


class RoleScheduler:
    """
    Schedules specialization assignments for agent pods.

    Called by SwarmManager at phase transitions to determine
    which specializations should fill the N pod slots.
    """

    def __init__(self, num_slots: int = DEFAULT_SLOTS):
        self.num_slots = num_slots
        self._current_assignments: Dict[int, str] = {}  # slot_index → spec_id
        self._current_phase: Optional[PentestPhase] = None

    def schedule_for_phase(
        self,
        phase: PentestPhase,
        post_exploitation_authorized: bool = False,
    ) -> List[str]:
        """
        Get the specialization IDs to assign for a given phase.

        Returns a list of spec_ids, one per slot (up to num_slots).
        If fewer specs are active than slots, remaining slots get
        the highest-priority specs duplicated.

        Args:
            phase: Current pentest phase
            post_exploitation_authorized: Whether DC_POSTEX specs are allowed

        Returns:
            List of spec_ids (length == num_slots)
        """
        specs = get_active_specs_for_phase(phase, max_slots=100)  # Get all, we'll cap below

        # Filter out DC_POSTEX if not authorized
        if not post_exploitation_authorized:
            postex_ids = {s.spec_id for s in get_postex_specs()}
            specs = [s for s in specs if s.spec_id not in postex_ids]

        if not specs:
            logger.warning("No specializations active for phase %s, using fallback", phase.value)
            return self._fallback_assignments()

        # Build assignment list
        spec_ids = [s.spec_id for s in specs]

        # If we have more specs than slots, take top N by priority (already sorted)
        if len(spec_ids) >= self.num_slots:
            assignments = spec_ids[:self.num_slots]
        else:
            # Fewer specs than slots: fill remaining by duplicating highest priority
            assignments = list(spec_ids)
            idx = 0
            while len(assignments) < self.num_slots:
                assignments.append(spec_ids[idx % len(spec_ids)])
                idx += 1

        self._current_phase = phase
        self._current_assignments = {i: sid for i, sid in enumerate(assignments)}

        logger.info(
            "Phase %s: scheduled %d specializations across %d slots: %s",
            phase.value,
            len(set(assignments)),
            self.num_slots,
            ", ".join(assignments[:5]) + ("..." if len(assignments) > 5 else ""),
        )

        return assignments

    def rotate_roles(
        self,
        new_phase: PentestPhase,
        prev_phase: Optional[PentestPhase],
        post_exploitation_authorized: bool = False,
    ) -> Dict[int, Tuple[Optional[str], str]]:
        """
        Rotate specializations when phase changes.

        Returns a dict of slot_index → (old_spec_id, new_spec_id)
        for slots that changed. Unchanged slots are not included.
        """
        new_assignments = self.schedule_for_phase(new_phase, post_exploitation_authorized)
        changes: Dict[int, Tuple[Optional[str], str]] = {}

        for i, new_spec in enumerate(new_assignments):
            old_spec = self._current_assignments.get(i)
            if old_spec != new_spec:
                changes[i] = (old_spec, new_spec)

        if changes:
            logger.info(
                "Phase transition %s → %s: %d/%d slots rotated",
                prev_phase.value if prev_phase else "None",
                new_phase.value,
                len(changes),
                self.num_slots,
            )
        else:
            logger.info(
                "Phase transition %s → %s: no role changes needed",
                prev_phase.value if prev_phase else "None",
                new_phase.value,
            )

        return changes

    def get_spec_for_slot(self, slot_index: int) -> Optional[str]:
        """Get the current specialization assigned to a slot."""
        return self._current_assignments.get(slot_index)

    def get_prompt_for_specialization(self, spec_id: str, context: Optional[Dict] = None) -> str:
        """
        Get the full system prompt for a specialization.

        Args:
            spec_id: Specialization ID (e.g. "V01_SQLI")
            context: Optional context dict with shared_discoveries, additional_context, etc.

        Returns:
            Full system prompt string
        """
        from apps.unified_agent.agent_roles import AgentRoleType, resolve_role_for_specialization
        from apps.unified_agent.specialized_prompts import get_specialized_prompt

        context = context or {}

        # Resolve to AgentRoleType
        role_type = resolve_role_for_specialization(spec_id)

        return get_specialized_prompt(
            role_type=role_type,
            shared_discoveries=context.get("shared_discoveries", "No shared discoveries yet."),
            additional_context=context.get("additional_context", ""),
            technique_cards=context.get("technique_cards"),
        )

    def get_division_for_spec(self, spec_id: str) -> Optional[str]:
        """Get the division name for a specialization."""
        spec = get_specialization(spec_id)
        return spec.division.value if spec else None

    def get_lora_adapter_for_spec(self, spec_id: str) -> Optional[str]:
        """Get the LoRA adapter name for a specialization (None = base model)."""
        spec = get_specialization(spec_id)
        return spec.lora_adapter if spec else None

    def get_current_assignments(self) -> Dict[int, str]:
        """Get all current slot → spec_id assignments."""
        return dict(self._current_assignments)

    def _fallback_assignments(self) -> List[str]:
        """Fallback: use first N specs from registry by priority."""
        all_specs = sorted(
            SPECIALIZATION_REGISTRY.values(),
            key=lambda s: s.slot_priority,
            reverse=True,
        )
        return [s.spec_id for s in all_specs[:self.num_slots]]
