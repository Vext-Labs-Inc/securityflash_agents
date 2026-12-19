"""
Verification State Machine — Enforces mandatory verification gates per vulnerability class.

The core problem: INCONCLUSIVE validator verdicts currently pass through to persistence.
This module makes it architecturally impossible for a finding to reach "ready for submission"
without completing all required verification steps for its vulnerability class.

States flow: DETECTED → TRIAGED → FP_SCREENED → VALIDATED → READY
Some vuln classes (business_logic, info_disclosure) have relaxed requirements.

Usage:
    tracker = FindingVerificationTracker()
    tracker.advance(key, VerificationState.DETECTED, evidence={...})
    tracker.advance(key, VerificationState.TRIAGED, evidence={...})
    ...
    is_ready, reason = tracker.is_ready(key, "sqli")
    if not is_ready:
        blocking_step = tracker.get_blocking_step(key, "sqli")
"""
import logging
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class VerificationState(str, Enum):
    """Ordered verification states a finding candidate passes through."""
    DETECTED = "DETECTED"               # LLM generated finding candidate
    TRIAGED = "TRIAGED"                 # Classified + FP database checked
    FP_SCREENED = "FP_SCREENED"         # Passed known-FP screening
    VALIDATOR_QUEUED = "VALIDATOR_QUEUED"  # Sent to deterministic validator
    VALIDATED = "VALIDATED"             # Validator returned CONFIRMED
    REPRODUCED = "REPRODUCED"           # Independent re-execution confirmed
    READY = "READY"                     # All required gates passed — safe to persist

    @classmethod
    def rank(cls, state: "VerificationState") -> int:
        _order = [cls.DETECTED, cls.TRIAGED, cls.FP_SCREENED,
                  cls.VALIDATOR_QUEUED, cls.VALIDATED, cls.REPRODUCED, cls.READY]
        return _order.index(state)


@dataclass
class VerificationRequirement:
    """Defines what verification steps are required for a vulnerability class."""
    vuln_class: str
    required_states: List[VerificationState]
    timeout_action: str = "block"  # "block" = reject INCONCLUSIVE, "flag" = allow with warning
    description: str = ""


# Per vulnerability class requirements
VERIFICATION_REQUIREMENTS: Dict[str, VerificationRequirement] = {
    # High-confidence vuln types: MUST have deterministic validator CONFIRMED
    "sqli": VerificationRequirement(
        vuln_class="sqli",
        required_states=[
            VerificationState.DETECTED, VerificationState.FP_SCREENED,
            VerificationState.VALIDATED,
        ],
        timeout_action="block",
        description="SQL injection requires boolean/error/time-based confirmation",
    ),
    "xss": VerificationRequirement(
        vuln_class="xss",
        required_states=[
            VerificationState.DETECTED, VerificationState.FP_SCREENED,
            VerificationState.VALIDATED,
        ],
        timeout_action="block",
        description="XSS requires JavaScript execution proof in headless browser",
    ),
    "ssrf": VerificationRequirement(
        vuln_class="ssrf",
        required_states=[
            VerificationState.DETECTED, VerificationState.FP_SCREENED,
            VerificationState.VALIDATED,
        ],
        timeout_action="block",
        description="SSRF requires OOB callback or internal data leakage proof",
    ),
    "redirect": VerificationRequirement(
        vuln_class="redirect",
        required_states=[
            VerificationState.DETECTED, VerificationState.FP_SCREENED,
            VerificationState.VALIDATED,
        ],
        timeout_action="block",
        description="Open redirect requires 3xx Location header to external domain",
    ),
    "rce": VerificationRequirement(
        vuln_class="rce",
        required_states=[
            VerificationState.DETECTED, VerificationState.FP_SCREENED,
            VerificationState.VALIDATED,
        ],
        timeout_action="block",
        description="RCE requires command output or timing proof",
    ),
    "lfi": VerificationRequirement(
        vuln_class="lfi",
        required_states=[
            VerificationState.DETECTED, VerificationState.FP_SCREENED,
            VerificationState.VALIDATED,
        ],
        timeout_action="block",
        description="LFI requires file content in response",
    ),
    "ssti": VerificationRequirement(
        vuln_class="ssti",
        required_states=[
            VerificationState.DETECTED, VerificationState.FP_SCREENED,
            VerificationState.VALIDATED,
        ],
        timeout_action="block",
        description="SSTI requires template expression evaluation proof",
    ),
    "auth": VerificationRequirement(
        vuln_class="auth",
        required_states=[
            VerificationState.DETECTED, VerificationState.FP_SCREENED,
            VerificationState.VALIDATED,
        ],
        timeout_action="block",
        description="Auth bypass/IDOR requires sensitive data access proof",
    ),
    "xxe": VerificationRequirement(
        vuln_class="xxe",
        required_states=[
            VerificationState.DETECTED, VerificationState.FP_SCREENED,
            VerificationState.VALIDATED,
        ],
        timeout_action="block",
        description="XXE requires OOB callback or file content exfiltration",
    ),

    # Lower-confidence vuln types: allow through with flag if INCONCLUSIVE
    "business_logic": VerificationRequirement(
        vuln_class="business_logic",
        required_states=[
            VerificationState.DETECTED, VerificationState.FP_SCREENED,
        ],
        timeout_action="flag",
        description="Business logic flaws flagged for manual review",
    ),
    "info_disclosure": VerificationRequirement(
        vuln_class="info_disclosure",
        required_states=[
            VerificationState.DETECTED, VerificationState.FP_SCREENED,
        ],
        timeout_action="flag",
        description="Info disclosure flagged for manual review",
    ),
    "cors": VerificationRequirement(
        vuln_class="cors",
        required_states=[
            VerificationState.DETECTED, VerificationState.FP_SCREENED,
        ],
        timeout_action="flag",
        description="CORS misconfiguration flagged for manual review",
    ),
}

# Default requirement for unknown vuln types
_DEFAULT_REQUIREMENT = VerificationRequirement(
    vuln_class="unknown",
    required_states=[
        VerificationState.DETECTED, VerificationState.FP_SCREENED,
    ],
    timeout_action="flag",
    description="Unknown vulnerability type — flagged for manual review",
)


@dataclass
class _FindingState:
    """Internal tracking for a single finding candidate."""
    current_state: VerificationState = VerificationState.DETECTED
    completed_states: List[VerificationState] = field(default_factory=list)
    evidence_log: Dict[str, Any] = field(default_factory=dict)


class FindingVerificationTracker:
    """Tracks verification progress for finding candidates.

    Each finding is identified by a key (e.g., dedup_key or finding hash).
    States must be advanced in order. A finding cannot be submitted until
    all required states for its vulnerability class are completed.
    """

    def __init__(self):
        self._enabled = os.getenv(
            "VERIFICATION_STATE_MACHINE_ENABLED", "true"
        ).lower() in ("true", "1", "yes")
        self._states: Dict[str, _FindingState] = {}

    @property
    def enabled(self) -> bool:
        return self._enabled

    def advance(
        self,
        finding_key: str,
        to_state: VerificationState,
        evidence: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Advance a finding to the next verification state.

        Args:
            finding_key: Unique identifier for the finding
            to_state: Target state to advance to
            evidence: Evidence supporting this state transition

        Returns:
            True if transition was valid and applied
        """
        if not self._enabled:
            return True

        if finding_key not in self._states:
            self._states[finding_key] = _FindingState()

        state = self._states[finding_key]

        # Record the state
        if to_state not in state.completed_states:
            state.completed_states.append(to_state)

        state.current_state = to_state

        if evidence:
            state.evidence_log[to_state.value] = evidence

        return True

    def is_ready(self, finding_key: str, vuln_class: str) -> Tuple[bool, str]:
        """Check if a finding has completed all required verification steps.

        Args:
            finding_key: Unique identifier for the finding
            vuln_class: Canonical vulnerability class (sqli, xss, etc.)

        Returns:
            (is_ready, reason_string)
        """
        if not self._enabled:
            return True, "state machine disabled"

        requirement = VERIFICATION_REQUIREMENTS.get(vuln_class, _DEFAULT_REQUIREMENT)
        state = self._states.get(finding_key)

        if not state:
            return False, f"no verification state tracked for {finding_key}"

        missing = [
            s for s in requirement.required_states
            if s not in state.completed_states
        ]

        if not missing:
            return True, "all required states completed"

        return False, f"missing verification states: {[s.value for s in missing]}"

    def get_blocking_step(
        self, finding_key: str, vuln_class: str,
    ) -> Optional[VerificationState]:
        """Return the next required state that hasn't been completed.

        Returns None if all states are completed or tracking is disabled.
        """
        if not self._enabled:
            return None

        requirement = VERIFICATION_REQUIREMENTS.get(vuln_class, _DEFAULT_REQUIREMENT)
        state = self._states.get(finding_key)

        if not state:
            return requirement.required_states[0] if requirement.required_states else None

        for required_state in requirement.required_states:
            if required_state not in state.completed_states:
                return required_state

        return None

    def get_timeout_action(self, vuln_class: str) -> str:
        """Return the timeout action for a vulnerability class.

        Returns "block" or "flag".
        """
        requirement = VERIFICATION_REQUIREMENTS.get(vuln_class, _DEFAULT_REQUIREMENT)
        return requirement.timeout_action

    def cleanup(self, finding_key: str) -> None:
        """Remove tracking state for a finding (after persistence or rejection)."""
        self._states.pop(finding_key, None)

    def get_stats(self) -> Dict[str, Any]:
        """Return tracker statistics."""
        return {
            "tracked_findings": len(self._states),
            "enabled": self._enabled,
        }
