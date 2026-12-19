"""
Agent Scratchpad — Persistent notes that survive context compaction.

Unlike conversation history (which gets compacted), scratchpad entries
persist for the entire run. The agent explicitly writes and reads notes.
This gives the LLM a durable memory across hundreds of iterations.
"""
import logging
from datetime import datetime, timezone
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

VALID_CATEGORIES = {
    "hypothesis", "observation", "dead_end", "bypass",
    "credential", "vulnerability", "technique", "general",
}


class AgentScratchpad:
    """Persistent notes the agent writes to itself across iterations."""

    def __init__(self, max_entries: int = 50, max_prompt_chars: int = 2000):
        self._entries: List[Dict] = []
        self._max_entries = max_entries
        self._max_prompt_chars = max_prompt_chars

    def __bool__(self) -> bool:
        return len(self._entries) > 0

    def write(self, category: str, content: str, priority: int = 0, iteration: int = 0):
        """Write a note. Higher priority notes survive eviction longer."""
        category = category if category in VALID_CATEGORIES else "general"
        content = content.strip()
        if len(content) < 10:
            return  # Reject trivially short notes

        self._entries.append({
            "category": category,
            "content": content[:500],
            "priority": priority,
            "iteration": iteration,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

        # Evict lowest-priority oldest entries if over limit
        if len(self._entries) > self._max_entries:
            self._entries.sort(key=lambda e: (e["priority"], e["iteration"]))
            self._entries = self._entries[-self._max_entries:]

    def read(self, category: Optional[str] = None, limit: int = 10) -> List[Dict]:
        """Read notes, optionally filtered by category."""
        entries = self._entries
        if category:
            entries = [e for e in entries if e["category"] == category]
        return entries[-limit:]

    def to_prompt_context(self, max_chars: int = None) -> str:
        """Format scratchpad for injection into LLM prompt."""
        if not self._entries:
            return ""

        max_chars = max_chars or self._max_prompt_chars
        parts = ["=== YOUR NOTES (persisted across compaction) ==="]
        char_count = len(parts[0])

        # Show highest priority and most recent first
        sorted_entries = sorted(
            self._entries,
            key=lambda e: (-e["priority"], -e.get("iteration", 0)),
        )

        for entry in sorted_entries[:20]:
            line = f"[{entry['category']}] {entry['content']}"
            if char_count + len(line) + 1 > max_chars:
                break
            parts.append(line)
            char_count += len(line) + 1

        return "\n".join(parts)
