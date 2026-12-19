"""
Planner for ANALYZE_EVIDENCE task type.
Analyzes previous evidence and proposes follow-up actions or validation packs.
Uses NeuroSploit adapter to detect exploits and generate validation packs.
"""
from typing import List, Dict, Any
import logging
from apps.swarm.tasks.base_planner import BaseTaskPlanner

logger = logging.getLogger(__name__)

# Optional import - NeuroSploit adapter may not be available
try:
    from apps.integrations.neurosploit_adapter import get_neurosploit_adapter
    NEUROSPLOIT_AVAILABLE = True
except ImportError:
    NEUROSPLOIT_AVAILABLE = False
    logger.warning("NeuroSploit adapter not available - using fallback planning")


class AnalyzeEvidencePlanner(BaseTaskPlanner):
    """Planner for analyzing evidence and proposing validation packs."""

    def plan(
        self,
        task: Any,
        run_context: Dict[str, Any],
        max_proposals: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Analyze evidence and propose validation packs for risky findings.
        This planner should NOT propose auto-executable actions for risky items.
        Instead, it should create validation packs (manual steps).
        """
        target = task.target_key
        input_json = task.input_json or {}
        
        proposals = []

        # Use NeuroSploit adapter to analyze evidence (if available)
        if NEUROSPLOIT_AVAILABLE:
            try:
                neurosploit = get_neurosploit_adapter()
            except Exception as e:
                logger.warning(f"NeuroSploit adapter failed: {e}")
                neurosploit = None
        else:
            neurosploit = None
        
        # Get evidence from context
        evidence_summary = run_context.get("evidence_summary", {})
        
        # Check if evidence suggests exploit opportunities
        # In production, this would use LLM to analyze evidence
        # For now, check for common exploit indicators
        exploit_indicators = [
            "vulnerability", "exploit", "rce", "sql injection", "xss",
            "command injection", "path traversal", "ssrf"
        ]
        
        evidence_text = str(evidence_summary).lower()
        has_exploit_indicators = any(indicator in evidence_text for indicator in exploit_indicators)
        
        if has_exploit_indicators:
            # Generate validation pack (not ActionSpec)
            # Validation packs are created via separate API endpoint
            logger.info(f"Evidence analysis detected exploit indicators for {target}, validation pack should be created")
            # Note: Validation packs are created separately, not as ActionSpecs
            # This planner returns empty to signal that validation pack creation is needed

        return proposals  # Return empty - validation packs created via separate flow
