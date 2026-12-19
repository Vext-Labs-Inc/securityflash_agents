"""
Hypothesis Tracker — enforce evidence-first reasoning in agent loop.

Inspired by LuaN1aoAgent's causal graph:
Evidence → Hypothesis → Test → Proof → Report

Each agent action should be driven by a hypothesis, not blind scanning.
The tracker records hypotheses and their outcomes to prevent:
- Repeated testing of the same hypothesis
- Blind tool execution without a hypothesis
- Submitting findings without evidence chains

Usage in agent loop:
    tracker = HypothesisTracker()

    # Before running a tool:
    h_id = tracker.add_hypothesis(
        target="/api/users",
        vuln_type="sqli",
        reasoning="Parameter 'id' is echoed in SQL error when single quote injected",
        evidence=["HTTP 500 with 'You have an error in your SQL syntax' on /api/users?id='"]
    )

    # After tool execution:
    tracker.resolve(h_id, confirmed=True, proof="sqlmap extracted 3 tables")
    # or:
    tracker.resolve(h_id, confirmed=False, reason="No injection point found")
"""
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class HypothesisStatus(str, Enum):
    PENDING = "PENDING"
    TESTING = "TESTING"
    CONFIRMED = "CONFIRMED"
    DENIED = "DENIED"
    ABANDONED = "ABANDONED"


@dataclass
class Hypothesis:
    id: str
    target: str              # URL or endpoint being tested
    vuln_type: str           # sqli, xss, ssrf, etc.
    reasoning: str           # WHY we think this is vulnerable
    evidence: List[str]      # What evidence led to this hypothesis
    status: HypothesisStatus = HypothesisStatus.PENDING
    proof: str = ""          # What proved/disproved it
    created_at: float = field(default_factory=time.time)
    resolved_at: Optional[float] = None
    tool_used: str = ""      # Which tool was used to test


class HypothesisTracker:
    """Track hypotheses to enforce evidence-first reasoning."""

    def __init__(self, max_hypotheses: int = 100):
        self._hypotheses: Dict[str, Hypothesis] = {}
        self._counter = 0
        self._max = max_hypotheses
        # Track targets+vuln_type combos already tested
        self._tested: set = set()

    def add_hypothesis(
        self,
        target: str,
        vuln_type: str,
        reasoning: str,
        evidence: Optional[List[str]] = None,
    ) -> str:
        """Record a new hypothesis. Returns hypothesis ID."""
        self._counter += 1
        h_id = f"H-{self._counter:04d}"

        # Check if this target+vuln_type was already tested
        key = f"{target}:{vuln_type}"
        if key in self._tested:
            logger.info("HYPOTHESIS: %s already tested %s — skipping", h_id, key[:60])
            return ""

        h = Hypothesis(
            id=h_id,
            target=target,
            vuln_type=vuln_type,
            reasoning=reasoning,
            evidence=evidence or [],
        )
        self._hypotheses[h_id] = h

        # Evict old hypotheses if at capacity
        if len(self._hypotheses) > self._max:
            oldest = min(self._hypotheses.values(), key=lambda x: x.created_at)
            if oldest.status in (HypothesisStatus.DENIED, HypothesisStatus.ABANDONED):
                del self._hypotheses[oldest.id]

        logger.info(
            "HYPOTHESIS %s: %s may be vulnerable to %s BECAUSE %s (evidence: %d items)",
            h_id, target[:40], vuln_type, reasoning[:60], len(h.evidence),
        )
        return h_id

    def start_testing(self, h_id: str, tool: str = ""):
        """Mark hypothesis as being tested."""
        h = self._hypotheses.get(h_id)
        if h:
            h.status = HypothesisStatus.TESTING
            h.tool_used = tool

    def resolve(
        self,
        h_id: str,
        confirmed: bool,
        proof: str = "",
        reason: str = "",
    ):
        """Resolve a hypothesis as confirmed or denied."""
        h = self._hypotheses.get(h_id)
        if not h:
            return

        h.status = HypothesisStatus.CONFIRMED if confirmed else HypothesisStatus.DENIED
        h.proof = proof or reason
        h.resolved_at = time.time()

        # Track as tested
        key = f"{h.target}:{h.vuln_type}"
        self._tested.add(key)

        elapsed = h.resolved_at - h.created_at
        logger.info(
            "HYPOTHESIS %s %s: %s on %s — %s (%.1fs)",
            h.id,
            h.status.value,
            h.vuln_type,
            h.target[:40],
            (proof or reason)[:60],
            elapsed,
        )

    def abandon(self, h_id: str, reason: str = ""):
        """Abandon a hypothesis without testing."""
        h = self._hypotheses.get(h_id)
        if h:
            h.status = HypothesisStatus.ABANDONED
            h.proof = reason
            h.resolved_at = time.time()

    def already_tested(self, target: str, vuln_type: str) -> bool:
        """Check if this target+vuln_type was already tested."""
        return f"{target}:{vuln_type}" in self._tested

    def get_summary(self) -> str:
        """Get a concise summary for context injection."""
        confirmed = [h for h in self._hypotheses.values() if h.status == HypothesisStatus.CONFIRMED]
        denied = [h for h in self._hypotheses.values() if h.status == HypothesisStatus.DENIED]
        pending = [h for h in self._hypotheses.values() if h.status == HypothesisStatus.PENDING]

        lines = [f"HYPOTHESES: {len(confirmed)} confirmed, {len(denied)} denied, {len(pending)} pending"]

        if confirmed:
            lines.append("CONFIRMED:")
            for h in confirmed[-5:]:
                lines.append(f"  {h.vuln_type} on {h.target[:30]} — {h.proof[:60]}")

        if denied:
            lines.append(f"DENIED ({len(denied)} total):")
            # Show recent denials to avoid repeating
            for h in denied[-5:]:
                lines.append(f"  {h.vuln_type} on {h.target[:30]} — {h.proof[:60]}")

        return "\n".join(lines)

    @property
    def stats(self) -> Dict[str, int]:
        """Get hypothesis statistics."""
        counts = {s.value: 0 for s in HypothesisStatus}
        for h in self._hypotheses.values():
            counts[h.status.value] += 1
        return counts
