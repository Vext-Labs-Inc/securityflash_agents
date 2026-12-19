"""Outcome logger — records per-run success/failure patterns for learning.

Writes structured JSONL to S3 or local file for analysis.
Used by the strategist to learn which tool sequences work best.
"""
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_OUTCOME_LOG_PATH = os.getenv("OUTCOME_LOG_PATH", "/tmp/vext-outcomes.jsonl")


def log_run_outcome(
    run_id: str,
    status: str,
    objective: str,
    scope_targets: List[str],
    tool_executions: List[Dict[str, Any]],
    browser_findings: List[Dict[str, Any]],
    reasoning_rounds: int,
    duration_sec: Optional[float] = None,
    score: Optional[float] = None,
) -> None:
    """Log a structured run outcome for future learning."""
    # Build tool sequence (what was run in what order)
    # NOTE: We deliberately omit target URLs and customer-specific data from the
    # tool sequence to keep the outcome log safe for cross-run learning.
    tool_sequence = []
    for ex in tool_executions:
        tool_sequence.append({
            "tool": ex.get("tool") or ex.get("tool_name", "?"),
            "status": ex.get("status", "?"),
            "duration_sec": ex.get("duration_sec"),
        })

    # Identify successful patterns
    successful_tools = [t for t in tool_sequence if t["status"] == "SUCCESS"]
    failed_tools = [t for t in tool_sequence if t["status"] != "SUCCESS"]

    # Identify what types of findings were discovered
    finding_types = list(set(f.get("type", "unknown") for f in browser_findings))

    outcome = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "status": status,
        # Omit objective and scope_targets to keep customer data out of learning logs
        "duration_sec": duration_sec,
        "score": score,
        "stats": {
            "total_tools": len(tool_sequence),
            "successful_tools": len(successful_tools),
            "failed_tools": len(failed_tools),
            "browser_findings": len(browser_findings),
            "finding_types": finding_types,
            "reasoning_rounds": reasoning_rounds,
        },
        "tool_sequence": tool_sequence,
        "successful_patterns": _extract_patterns(successful_tools),
        "failure_patterns": _extract_patterns(failed_tools),
        # Only store finding types, not full content (customer data protection)
        "findings_summary": [{"type": f.get("type", "unknown")} for f in browser_findings[:10]],
    }

    try:
        with open(_OUTCOME_LOG_PATH, "a") as f:
            f.write(json.dumps(outcome) + "\n")
        logger.info("Logged outcome for run %s: %s (score=%s)", run_id, status, score)
    except Exception as e:
        logger.warning("Failed to log outcome: %s", e)


def _extract_patterns(tools: List[Dict[str, Any]]) -> List[str]:
    """Extract tool name sequences as patterns."""
    if not tools:
        return []
    return [t["tool"] for t in tools]


def load_recent_outcomes(limit: int = 50) -> List[Dict[str, Any]]:
    """Load recent outcomes for strategist context."""
    outcomes = []
    try:
        if not os.path.exists(_OUTCOME_LOG_PATH):
            return []
        with open(_OUTCOME_LOG_PATH) as f:
            lines = f.readlines()
        for line in lines[-limit:]:
            try:
                outcomes.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                continue
    except Exception as e:
        logger.warning("Failed to load outcomes: %s", e)
    return outcomes


def build_learning_context(outcomes: List[Dict[str, Any]]) -> str:
    """Build a learning context string from past outcomes for the strategist."""
    if not outcomes:
        return "No past run data available."

    completed = [o for o in outcomes if o.get("status") == "COMPLETED"]
    if not completed:
        return "No completed runs available for learning."

    # Aggregate stats
    total = len(completed)
    scored = [o for o in completed if o.get("score") is not None]
    avg_score = sum(o["score"] for o in scored) / len(scored) if scored else 0

    # Most effective tool sequences
    tool_success_counts: Dict[str, int] = {}
    tool_fail_counts: Dict[str, int] = {}
    for o in completed:
        for t in o.get("successful_patterns", []):
            tool_success_counts[t] = tool_success_counts.get(t, 0) + 1
        for t in o.get("failure_patterns", []):
            tool_fail_counts[t] = tool_fail_counts.get(t, 0) + 1

    # Sort by success count
    best_tools = sorted(tool_success_counts.items(), key=lambda x: x[1], reverse=True)[:10]
    worst_tools = sorted(tool_fail_counts.items(), key=lambda x: x[1], reverse=True)[:5]

    # Finding types discovered
    all_finding_types: Dict[str, int] = {}
    for o in completed:
        for ft in o.get("stats", {}).get("finding_types", []):
            all_finding_types[ft] = all_finding_types.get(ft, 0) + 1

    lines = [
        f"## Learning from {total} Past Runs",
        f"Average score: {avg_score:.0%}" if scored else "",
        "",
        "### Most Effective Tools (by success count):",
    ]
    for tool, count in best_tools:
        lines.append(f"- {tool}: {count} successes")

    if worst_tools:
        lines.append("")
        lines.append("### Tools That Often Fail:")
        for tool, count in worst_tools:
            lines.append(f"- {tool}: {count} failures")

    if all_finding_types:
        lines.append("")
        lines.append("### Finding Types Discovered:")
        for ft, count in sorted(all_finding_types.items(), key=lambda x: x[1], reverse=True):
            lines.append(f"- {ft}: {count} times")

    # Recent high-scoring run tool sequences
    high_score_runs = sorted(scored, key=lambda o: o.get("score", 0), reverse=True)[:3]
    if high_score_runs:
        lines.append("")
        lines.append("### Best Run Tool Sequences:")
        for o in high_score_runs:
            seq = " → ".join(o.get("successful_patterns", [])[:8])
            lines.append(f"- Score {o['score']:.0%}: {seq}")

    return "\n".join(lines)
