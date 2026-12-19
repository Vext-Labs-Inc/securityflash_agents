"""
Tool Gap Detector -- Identifies missing tool capabilities from run failures.

Scans execution telemetry for TOOL_ERROR failure classes and agent scratchpad
entries with 'dead_end' category to identify scenarios where agents needed a
tool that does not exist. Aggregates gaps across runs and, when a gap appears
in 3+ runs, flags it as high-priority. Optionally generates a runner spec
via LLM using the BaseRunner interface pattern.

Generated specs are saved to ``proposed_runners/`` for human review.

Feature flag: TOOL_GAP_DETECTION_ENABLED (default false)
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional

from sqlalchemy import text as sa_text
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TOOL_GAP_DETECTION_ENABLED = os.getenv(
    "TOOL_GAP_DETECTION_ENABLED", "false"
).lower() in ("true", "1")

_CLIENT_MEMORY_KEY = "TOOL_GAPS"
_MIN_RUNS_FOR_HIGH_PRIORITY = 3
_PROPOSED_RUNNERS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "proposed_runners",
)

# BaseRunner interface template for LLM code generation
_BASE_RUNNER_TEMPLATE = '''"""
{tool_name} Runner -- Auto-generated from tool gap detection.

Gap description: {gap_description}
Runs seen in: {runs_seen} runs
Generated at: {generated_at}
"""
from typing import Any, Dict, List, Optional
from apps.workers.runners.base import BaseRunner


class {class_name}(BaseRunner):
    """Runner for {tool_name}."""

    def __init__(self):
        super().__init__(
            tool_name="{tool_name}",
            max_runtime_sec=0,       # unlimited
            output_cap_kb=1024,
            use_isolated_env=True,
        )

    def build_command(
        self,
        run_id: str,
        target: str,
        params: Dict[str, Any],
    ) -> List[str]:
        """Build the CLI command to execute."""
        # Stub: return a no-op command; replace with real implementation
        return ["echo", "TODO: implement {tool_name} command for", target]

    def parse_output(
        self,
        stdout: str,
        stderr: str,
        exit_code: int,
    ) -> Dict[str, Any]:
        """Parse tool output into structured results."""
        # Stub: return raw output; replace with real parsing
        return {{"stdout": stdout, "stderr": stderr, "exit_code": exit_code, "findings": []}}
'''


class ToolGapDetector:
    """Detects missing tool capabilities and proposes new runners.

    Usage in orchestrator finalization::

        detector = ToolGapDetector(db, llm_provider=llm)
        gaps = detector.scan_run_for_gaps(run_id)
        high_priority = detector.aggregate_gaps()
        for gap in high_priority:
            spec = detector.generate_runner_spec(gap)
    """

    def __init__(self, db: Session, llm_provider=None):
        self._db = db
        self._llm = llm_provider
        self._enabled = TOOL_GAP_DETECTION_ENABLED

    @property
    def enabled(self) -> bool:
        return self._enabled

    # ------------------------------------------------------------------
    # 1. Scan a run for tool gaps
    # ------------------------------------------------------------------

    def scan_run_for_gaps(self, run_id: str) -> List[Dict[str, Any]]:
        """Identify tool gaps from execution telemetry and agent scratchpads.

        Queries:
        - execution_telemetry WHERE failure_class = 'TOOL_ERROR'
        - Agent scratchpad entries with category='dead_end' mentioning tools

        Returns list of gap dicts with description, context, frequency.
        """
        if not self._enabled:
            return []

        gaps: List[Dict[str, Any]] = []
        try:
            # 1. Query TOOL_ERROR failures from telemetry
            tool_error_rows = self._db.execute(sa_text("""
                SELECT et.command_id, et.target_endpoint, et.error_message,
                       et.agent_specialty, COUNT(*) AS occurrences
                FROM execution_telemetry et
                WHERE et.run_id = :rid
                  AND et.failure_class = 'TOOL_ERROR'
                  AND et.command_id IS NOT NULL
                GROUP BY et.command_id, et.target_endpoint, et.error_message,
                         et.agent_specialty
                ORDER BY COUNT(*) DESC
                LIMIT 30
            """), {"rid": run_id}).fetchall()

            for row in tool_error_rows:
                cmd_id = row[0] or ""
                endpoint = row[1] or ""
                error_msg = row[2] or ""
                specialty = row[3] or ""
                occurrences = row[4] or 1

                # Extract what tool was needed from the error
                tool_need = self._extract_tool_need(cmd_id, error_msg)
                if not tool_need:
                    continue

                gaps.append({
                    "gap_id": f"gap-{run_id[:8]}-{cmd_id[:20]}",
                    "description": tool_need,
                    "source": "tool_error",
                    "command_id": cmd_id,
                    "error_context": error_msg[:300],
                    "endpoint_pattern": self._generalize_endpoint(endpoint),
                    "agent_specialty": specialty,
                    "occurrences": occurrences,
                    "run_id": run_id,
                    "detected_at": time.time(),
                })

            # 2. Query agent scratchpad dead_end entries
            # Scratchpad notes are stored in execution_telemetry metadata
            # or as separate agent action entries
            scratchpad_rows = self._db.execute(sa_text("""
                SELECT et.command_id, et.error_message, et.agent_specialty,
                       et.target_endpoint
                FROM execution_telemetry et
                WHERE et.run_id = :rid
                  AND et.action_type = 'note'
                  AND (et.error_message ILIKE '%%dead_end%%'
                       OR et.error_message ILIKE '%%no tool%%'
                       OR et.error_message ILIKE '%%missing tool%%'
                       OR et.error_message ILIKE '%%need a tool%%'
                       OR et.error_message ILIKE '%%tool not available%%')
                LIMIT 20
            """), {"rid": run_id}).fetchall()

            for row in scratchpad_rows:
                note_content = row[1] or ""
                specialty = row[2] or ""
                endpoint = row[3] or ""

                tool_need = self._extract_tool_need_from_note(note_content)
                if not tool_need:
                    continue

                gaps.append({
                    "gap_id": f"gap-{run_id[:8]}-note-{len(gaps)}",
                    "description": tool_need,
                    "source": "agent_scratchpad",
                    "note_context": note_content[:300],
                    "endpoint_pattern": self._generalize_endpoint(endpoint),
                    "agent_specialty": specialty,
                    "occurrences": 1,
                    "run_id": run_id,
                    "detected_at": time.time(),
                })

            # Persist gaps
            if gaps:
                self._persist_gaps(gaps)
                logger.info(
                    "ToolGapDetector: found %d gaps in run %s",
                    len(gaps), run_id[:8],
                )

        except Exception as exc:
            logger.warning(
                "ToolGapDetector: scan failed for run %s: %s",
                run_id[:8], exc,
            )
            try:
                self._db.rollback()
            except Exception:
                pass

        return gaps

    # ------------------------------------------------------------------
    # 2. Aggregate gaps across runs
    # ------------------------------------------------------------------

    def aggregate_gaps(self) -> List[Dict[str, Any]]:
        """Load all gaps from client_memory, group by similarity, prioritize.

        Returns gaps that have been seen in 3+ runs as high-priority.
        Grouping is by normalized description similarity.
        """
        if not self._enabled:
            return []

        all_gaps = self._load_persisted_gaps()
        if not all_gaps:
            return []

        # Group by normalized description
        groups: Dict[str, List[Dict]] = defaultdict(list)
        for gap in all_gaps:
            key = self._normalize_description(gap.get("description", ""))
            if key:
                groups[key].append(gap)

        # Filter to high-priority (3+ runs)
        high_priority: List[Dict[str, Any]] = []
        for desc_key, gap_group in groups.items():
            run_ids = set(g.get("run_id", "") for g in gap_group if g.get("run_id"))
            if len(run_ids) < _MIN_RUNS_FOR_HIGH_PRIORITY:
                continue

            # Merge group into a single aggregate gap
            total_occurrences = sum(g.get("occurrences", 1) for g in gap_group)
            specialties = list(set(
                g.get("agent_specialty", "") for g in gap_group
                if g.get("agent_specialty")
            ))

            high_priority.append({
                "description": gap_group[0].get("description", desc_key),
                "normalized_key": desc_key,
                "runs_seen": len(run_ids),
                "total_occurrences": total_occurrences,
                "specialties": specialties,
                "source_gaps": [g.get("gap_id", "") for g in gap_group[:10]],
                "first_seen": min(g.get("detected_at", 0) for g in gap_group),
                "last_seen": max(g.get("detected_at", 0) for g in gap_group),
                "priority": "high" if len(run_ids) >= 5 else "medium",
            })

        high_priority.sort(key=lambda g: g["runs_seen"], reverse=True)

        if high_priority:
            logger.info(
                "ToolGapDetector: %d high-priority gaps across %d total gaps",
                len(high_priority), len(all_gaps),
            )

        return high_priority

    # ------------------------------------------------------------------
    # 3. Generate runner spec via LLM
    # ------------------------------------------------------------------

    def generate_runner_spec(self, gap: Dict[str, Any]) -> str:
        """Generate a Python runner spec for a detected tool gap.

        Uses LLM to fill in the BaseRunner template with appropriate
        command construction and output parsing logic. Falls back to
        a template stub if no LLM is available.

        Saves the spec to ``proposed_runners/`` directory.

        Returns the generated Python code.
        """
        if not self._enabled:
            return ""

        description = gap.get("description", "unknown tool")
        runs_seen = gap.get("runs_seen", 0)

        # Derive tool name and class name
        tool_name = self._derive_tool_name(description)
        class_name = "".join(
            word.capitalize() for word in tool_name.replace("-", "_").split("_")
        ) + "Runner"

        if self._llm:
            spec = self._generate_with_llm(gap, tool_name, class_name)
        else:
            # Fallback: use template stub
            spec = _BASE_RUNNER_TEMPLATE.format(
                tool_name=tool_name,
                gap_description=description[:200],
                runs_seen=runs_seen,
                generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                class_name=class_name,
            )

        # Save to proposed_runners directory
        self._save_spec(tool_name, spec)

        return spec

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _extract_tool_need(self, command_id: str, error_msg: str) -> str:
        """Extract a tool need description from a TOOL_ERROR."""
        if not error_msg:
            return ""

        # Common patterns indicating missing capability
        patterns = [
            r"(?:command|tool|binary)\s+(?:not found|not available|missing):\s*(\S+)",
            r"No (?:runner|handler|executor) for\s+(\S+)",
            r"(?:unsupported|unknown) (?:tool|command|scanner):\s*(\S+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, error_msg, re.IGNORECASE)
            if match:
                return f"Missing tool: {match.group(1)} (command: {command_id})"

        # Generic fallback
        if len(error_msg) > 20:
            return f"Tool error in {command_id}: {error_msg[:100]}"

        return ""

    def _extract_tool_need_from_note(self, note_content: str) -> str:
        """Extract a tool need from an agent's dead_end scratchpad note."""
        if not note_content:
            return ""

        # Look for mentions of needed tools
        patterns = [
            r"need(?:ed|s)?\s+(?:a\s+)?tool\s+(?:for|to)\s+(.+?)(?:\.|$)",
            r"no\s+tool\s+(?:for|to|available\s+for)\s+(.+?)(?:\.|$)",
            r"missing\s+(?:capability|tool)\s+(?:for|to)\s+(.+?)(?:\.|$)",
            r"dead.?end.*?(?:because|due to)\s+(.+?)(?:\.|$)",
        ]
        for pattern in patterns:
            match = re.search(pattern, note_content, re.IGNORECASE)
            if match:
                return f"Agent requested: {match.group(1).strip()[:150]}"

        # Fallback: use the note itself if it's about tools
        if any(kw in note_content.lower() for kw in ["tool", "scanner", "binary"]):
            return f"Agent dead_end: {note_content[:150]}"

        return ""

    def _normalize_description(self, description: str) -> str:
        """Normalize a gap description for grouping similar gaps."""
        if not description:
            return ""
        # Lowercase, remove run-specific IDs, collapse whitespace
        normalized = description.lower().strip()
        normalized = re.sub(r'[0-9a-f]{8,}', '', normalized)
        normalized = re.sub(r'\s+', ' ', normalized)
        # Take first 80 chars as the grouping key
        return normalized[:80]

    @staticmethod
    def _generalize_endpoint(endpoint: str) -> str:
        """Generalize an endpoint URL for cross-run matching."""
        if not endpoint:
            return ""
        endpoint = endpoint.split("?")[0]
        endpoint = re.sub(
            r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}',
            '{uuid}', endpoint, flags=re.IGNORECASE,
        )
        endpoint = re.sub(r'/\d+(?=/|$)', '/{id}', endpoint)
        return endpoint

    def _derive_tool_name(self, description: str) -> str:
        """Derive a tool name from a gap description."""
        # Try to extract a specific tool name
        match = re.search(r'(?:Missing tool|tool):\s*(\S+)', description, re.IGNORECASE)
        if match:
            name = match.group(1).strip("():,.").lower()
            return re.sub(r'[^a-z0-9_-]', '_', name)

        # Fallback: generate from first few words
        words = re.findall(r'[a-z]+', description.lower())
        name = "_".join(words[:3]) if words else "unknown_tool"
        return name[:30]

    def _generate_with_llm(
        self, gap: Dict[str, Any], tool_name: str, class_name: str,
    ) -> str:
        """Use LLM to generate a runner implementation."""
        try:
            prompt = f"""Generate a Python runner class for a security testing tool.

TOOL NEED: {gap.get('description', '')}
SPECIALTIES NEEDING IT: {', '.join(gap.get('specialties', []))}
RUNS SEEN IN: {gap.get('runs_seen', 0)}

The runner must:
1. Extend BaseRunner (imported from apps.workers.runners.base)
2. Implement build_command(run_id, target, params) -> List[str]
3. Implement parse_output(stdout, stderr, exit_code) -> Dict[str, Any]
4. Use __init__ to call super().__init__(tool_name="{tool_name}", max_runtime_sec=0, output_cap_kb=1024)
5. Include proper error handling and logging
6. Parse findings into a list of dicts with keys: type, severity, target, description, evidence

Class name: {class_name}
Tool name: {tool_name}

Return ONLY the Python code, no markdown formatting."""

            response = self._llm.chat(
                messages=[
                    {"role": "system", "content": (
                        "You are a security tool developer generating Python runner "
                        "classes for an autonomous security testing platform. "
                        "Write clean, production-quality code."
                    )},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )

            content = response if isinstance(response, str) else getattr(response, "content", str(response))

            # Strip thinking tags if present
            if "<think>" in content:
                content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()

            # Strip markdown code fences if present
            content = re.sub(r'^```python\s*\n?', '', content, flags=re.MULTILINE)
            content = re.sub(r'\n?```\s*$', '', content, flags=re.MULTILINE)

            if len(content) < 100:
                logger.warning("ToolGapDetector: LLM spec too short, using template")
                return _BASE_RUNNER_TEMPLATE.format(
                    tool_name=tool_name,
                    gap_description=gap.get("description", "")[:200],
                    runs_seen=gap.get("runs_seen", 0),
                    generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                    class_name=class_name,
                )

            return content

        except Exception as exc:
            logger.warning("ToolGapDetector: LLM generation failed: %s", exc)
            return _BASE_RUNNER_TEMPLATE.format(
                tool_name=tool_name,
                gap_description=gap.get("description", "")[:200],
                runs_seen=gap.get("runs_seen", 0),
                generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                class_name=class_name,
            )

    def _save_spec(self, tool_name: str, spec: str) -> None:
        """Save a generated runner spec to the proposed_runners directory."""
        try:
            os.makedirs(_PROPOSED_RUNNERS_DIR, exist_ok=True)
            filepath = os.path.join(_PROPOSED_RUNNERS_DIR, f"{tool_name}_runner.py")
            with open(filepath, "w") as f:
                f.write(spec)
            logger.info("ToolGapDetector: saved spec to %s", filepath)
        except Exception as exc:
            logger.warning("ToolGapDetector: failed to save spec: %s", exc)

    def _persist_gaps(self, new_gaps: List[Dict[str, Any]]) -> None:
        """Persist detected gaps to client_memory, merging with existing."""
        try:
            existing = self._load_persisted_gaps()

            # Deduplicate by gap_id
            existing_ids: set = {g.get("gap_id", "") for g in existing}
            for gap in new_gaps:
                if gap.get("gap_id", "") not in existing_ids:
                    existing.append(gap)

            # Cap at 500 gaps
            existing = existing[-500:]
            value = json.dumps(existing, default=str)

            self._db.execute(sa_text("""
                INSERT INTO client_memory (customer_id, memory_key, memory_value, updated_at)
                VALUES ('__system__', :key, :val, NOW())
                ON CONFLICT (customer_id, memory_key)
                DO UPDATE SET memory_value = :val, updated_at = NOW()
            """), {"key": _CLIENT_MEMORY_KEY, "val": value})
            self._db.commit()
        except Exception as exc:
            logger.debug("ToolGapDetector: gap persist failed: %s", exc)
            try:
                self._db.rollback()
            except Exception:
                pass

    def _load_persisted_gaps(self) -> List[Dict[str, Any]]:
        """Load persisted gaps from client_memory."""
        try:
            row = self._db.execute(sa_text("""
                SELECT memory_value FROM client_memory
                WHERE memory_key = :key
                LIMIT 1
            """), {"key": _CLIENT_MEMORY_KEY}).fetchone()

            if row and row[0]:
                data = json.loads(row[0]) if isinstance(row[0], str) else row[0]
                if isinstance(data, list):
                    return data
        except Exception as exc:
            logger.debug("ToolGapDetector: gap load failed: %s", exc)
            try:
                self._db.rollback()
            except Exception:
                pass
        return []
