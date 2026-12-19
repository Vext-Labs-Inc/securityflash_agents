"""
Context Manager — Progressive conversation compaction for autonomous agents.

Implements a 3-tier compaction strategy to keep multi-turn conversation history
within the 32K token context window while preserving security-relevant evidence.
"""
import json
import logging
import re
from typing import Dict, List

logger = logging.getLogger(__name__)

# Rough chars-to-tokens ratio (conservative for code/payload-heavy content)
CHARS_PER_TOKEN = 3.5


class ContextBudget:
    """Token budget allocation for the 32K context window."""

    def __init__(self, total_tokens: int = 32768):
        self.total_tokens = total_tokens
        self.system_prompt_ratio = 0.25    # ~8K for system prompt
        self.history_ratio = 0.45          # ~14.7K for conversation history
        self.current_ratio = 0.20          # ~6.5K for current observation + action
        self.safety_ratio = 0.10           # ~3.3K safety margin

    def history_limit_chars(self) -> int:
        return int(self.total_tokens * self.history_ratio * CHARS_PER_TOKEN)

    def estimate_tokens(self, text: str) -> int:
        return int(len(text) / CHARS_PER_TOKEN)


class ConversationCompactor:
    """Progressive compaction for multi-turn agent conversations.

    Tier 1: Strip verbose tool outputs from old messages (keep recent 8 verbatim)
    Tier 2: Compress old assistant messages to action+outcome summaries
    Tier 3: Emergency — keep initial context + bridge + last 8 messages
    """

    def __init__(self, budget: ContextBudget = None):
        self.budget = budget or ContextBudget()
        self.compaction_count = 0

    def maybe_compact(self, messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """Compact conversation if estimated tokens exceed 70% of history budget."""
        max_chars = self.budget.history_limit_chars()
        total_chars = sum(len(str(m.get("content", ""))) for m in messages)

        if total_chars <= int(max_chars * 0.70):
            return messages

        return self.compact(messages, max_chars)

    def compact(
        self,
        messages: List[Dict[str, str]],
        max_chars: int,
    ) -> List[Dict[str, str]]:
        """Multi-tier compaction. Returns compacted message list."""
        total_chars = sum(len(str(m.get("content", ""))) for m in messages)
        if total_chars <= max_chars:
            return messages

        # Tier 1: Strip verbose tool outputs from old messages (keep recent 8)
        compacted = list(messages)
        keep_recent = min(8, len(compacted) - 1)

        if len(compacted) > keep_recent + 2:
            for i in range(1, len(compacted) - keep_recent):
                content = str(compacted[i].get("content", ""))
                if len(content) > 500:
                    compacted[i] = {
                        "role": compacted[i]["role"],
                        "content": self._strip_verbose(content),
                    }

        total_chars = sum(len(str(m.get("content", ""))) for m in compacted)
        if total_chars <= max_chars:
            self.compaction_count += 1
            logger.info("Tier 1 compaction: %d chars → %d chars", total_chars, max_chars)
            return compacted

        # Tier 2: Compress old assistant messages to action summaries
        if len(compacted) > keep_recent + 2:
            for i in range(1, len(compacted) - keep_recent):
                if compacted[i]["role"] == "assistant":
                    compacted[i] = {
                        "role": "assistant",
                        "content": self._summarize_assistant(compacted[i]["content"]),
                    }

        total_chars = sum(len(str(m.get("content", ""))) for m in compacted)
        if total_chars <= max_chars:
            self.compaction_count += 1
            logger.info("Tier 2 compaction: %d chars → %d chars", total_chars, max_chars)
            return compacted

        # Tier 3: Emergency — keep initial context + bridge + last 8
        self.compaction_count += 1
        initial = compacted[:1]
        recent = compacted[-keep_recent:]
        dropped_msgs = compacted[1:-keep_recent] if len(compacted) > keep_recent + 1 else []
        dropped_count = len(dropped_msgs)

        evidence = self._extract_key_evidence(dropped_msgs)
        bridge = {
            "role": "user",
            "content": (
                f"[{dropped_count} earlier exchanges compacted to fit context window. "
                f"Key observations preserved below.]\n{evidence}"
            ),
        }

        logger.info("Tier 3 emergency compaction: dropped %d messages, kept %d recent",
                     dropped_count, keep_recent)
        return initial + [bridge] + recent

    def compact_with_state(
        self,
        messages: List[Dict[str, str]],
        max_chars: int,
        hypothesis_summary: str = "",
    ) -> List[Dict[str, str]]:
        """v60: Multi-tier compaction with external state preservation.

        If hypothesis_summary is provided and Tier 3 is triggered, appends
        the hypothesis state to the bridge message so it survives compaction.
        """
        result = self.compact(messages, max_chars)

        if hypothesis_summary and self.compaction_count > 0:
            # Find the bridge message (Tier 3 creates it with "[...compacted...]")
            for i, msg in enumerate(result):
                if msg["role"] == "user" and "compacted" in msg.get("content", ""):
                    result[i] = {
                        "role": "user",
                        "content": (
                            msg["content"]
                            + f"\n\nHYPOTHESIS STATE (preserved across compaction):\n{hypothesis_summary}"
                        ),
                    }
                    break
        return result

    def _strip_verbose(self, content: str) -> str:
        """Strip verbose output, keep observation summaries and key signals."""
        lines = content.split("\n")
        kept = []
        for line in lines:
            stripped = line.strip()
            # Keep result/observation headers (truncated)
            if any(stripped.startswith(kw) for kw in (
                "RESULT", "Output:", "NEW DISCOVERIES", "SWARM UPDATE",
                "PLAN", "CURRENT PLAN", "YOUR NOTES",
            )):
                kept.append(line[:250])
            # Keep short lines (likely reasoning, headers)
            elif len(line) < 120:
                kept.append(line)
            # Skip long lines (verbose tool output, HTML, etc.)
        return "\n".join(kept[:25])

    def _summarize_assistant(self, content: str) -> str:
        """Compress assistant message to action+outcome summary."""
        # Strip reasoning tags for summary
        clean = re.sub(r'<reasoning>.*?</reasoning>', '', content, flags=re.DOTALL).strip()

        try:
            action = json.loads(clean)
            action_type = action.get("action_type", "?")
            target = action.get("target", "?")[:50]
            reasoning = action.get("reasoning", "")[:100]
            return f'{action_type} -> {target} | {reasoning}'
        except (json.JSONDecodeError, ValueError):
            return content[:200]

    def _extract_key_evidence(self, messages: List[Dict]) -> str:
        """Extract security-relevant observations from dropped messages."""
        evidence = []
        for msg in messages:
            content = str(msg.get("content", ""))
            # HTTP error codes indicating potential vulnerabilities
            if any(code in content for code in ("500 ", "502 ", "401 ", "403 ", "200 ")):
                for line in content.split("\n"):
                    if any(code in line for code in ("500", "502", "401", "403")):
                        evidence.append(line.strip()[:150])
                        break
            # Sensitive data indicators
            for kw in ("flag{", "secret", "token", "password", "sqli", "xss",
                        "injection", "bypass", "vulnerability", "FINDING",
                        "hypothesis", "DISPROVED", "CONFIRMED", "techniques tried",
                        "coverage", "baseline", "VALIDATOR FEEDBACK",
                        "SIGNALS:", "AUTH TOKEN", "JWT TOKEN", "SQL ERROR",
                        "NEXT TECHNIQUE", "SUPPRESSED", "SELF-VERIFY",
                        "exploit evidence", "eyj"):
                if kw in content.lower():
                    # Find the relevant line
                    for line in content.split("\n"):
                        if kw in line.lower():
                            evidence.append(line.strip()[:150])
                            break
                    break
        # Deduplicate and limit
        seen = set()
        unique = []
        for e in evidence:
            if e not in seen:
                seen.add(e)
                unique.append(e)
        return "\n".join(unique[-15:])
