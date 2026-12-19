"""
Compressed Episode Replay — Signal-dense cross-run learnings from validated findings.

Instead of raw client_memory entries (noisy), this module queries training_traces
joined with finding_outcomes to extract only the tool chains that led to VALIDATED
findings. Each chain is compressed into a compact "episode summary" (~200 bytes)
that agents can use to reproduce proven attacks on similar targets.

Feature flag: VEXT_EPISODE_REPLAY_ENABLED (default "true")
"""
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import text as sa_text
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

EPISODE_REPLAY_ENABLED = os.getenv(
    "VEXT_EPISODE_REPLAY_ENABLED", "true"
).lower() in ("true", "1", "yes")

# Max episodes to include in cross-run learnings
MAX_EPISODES = 15
# Max training traces to scan per customer
MAX_TRACES = 100
# Max recent runs to look back
MAX_RUNS_LOOKBACK = 20
# Max chars for the episode replay section
MAX_SECTION_CHARS = 3072

# Severity ranking for episode prioritization
_SEVERITY_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}


@dataclass
class EpisodeSummary:
    """Compressed representation of a validated finding's discovery path."""
    finding_type: str           # e.g. "sql_injection", "xss_stored"
    severity: str               # critical/high/medium/low
    target_pattern: str         # generalized endpoint, e.g. /api/users/{id}
    tool_chain: List[str]       # ordered command_ids: ["web.crawl", "vuln.sqli"]
    key_parameters: Dict[str, str]  # e.g. {"param": "id", "payload_hint": "' OR 1=1--"}
    entry_point: str            # "browser", "cli_tool", "chain"
    adaptation_rounds: int      # how many adaptation cycles were needed
    run_id: str                 # source run
    created_at: str             # ISO timestamp

    def format_compact(self, index: int) -> str:
        """Format as a single compact line (~200 bytes)."""
        chain_str = "\u2192".join(self.tool_chain[:5]) if self.tool_chain else "unknown"
        params_str = ", ".join(
            f"{k}={v}" for k, v in list(self.key_parameters.items())[:3]
        )
        if params_str:
            params_str = f" ({params_str})"
        rounds_str = f", {self.adaptation_rounds} rounds" if self.adaptation_rounds > 0 else ""
        return (
            f"[{index}] {self.finding_type.upper()} @{self.target_pattern} "
            f"via {chain_str}{params_str}{rounds_str} [{self.severity.upper()}]"
        )


def build_episode_replay(db: Session, customer_id: str, limit: int = MAX_EPISODES) -> str:
    """Build compressed episode replay from validated findings.

    Queries training_traces joined with findings and finding_outcomes
    for this customer's recent runs. Extracts tool chains that led to
    validated findings and compresses into episode summaries.

    Args:
        db: SQLAlchemy session
        customer_id: Customer ID to query
        limit: Max episodes to return

    Returns:
        Formatted text section for AGENT_CROSS_RUN_LEARNINGS, or "" if disabled/empty.
    """
    if not EPISODE_REPLAY_ENABLED:
        return ""

    try:
        episodes = _query_validated_episodes(db, customer_id)
        if not episodes:
            return ""

        # Rank by severity (critical first) then recency
        episodes.sort(key=lambda e: (
            _SEVERITY_RANK.get(e.severity.lower(), 4),
            e.created_at,  # secondary: recent first (reversed below)
        ))
        # For same severity, prefer recent
        episodes = episodes[:limit]

        lines = []
        for i, ep in enumerate(episodes, 1):
            lines.append(ep.format_compact(i))

        section = (
            "=== PROVEN ATTACK EPISODES (validated findings from prior runs) ===\n"
            + "\n".join(lines)
        )

        # Cap section size
        if len(section) > MAX_SECTION_CHARS:
            section = section[:MAX_SECTION_CHARS]

        logger.info(
            "Episode replay for customer %s: %d episodes, %d chars",
            customer_id[:8] if customer_id else "?", len(episodes), len(section),
        )
        return section

    except Exception as e:
        logger.debug("Failed to build episode replay: %s", e)
        try:
            db.rollback()
        except Exception:
            pass
        return ""


def _query_validated_episodes(db: Session, customer_id: str) -> List[EpisodeSummary]:
    """Query DB for validated findings and their associated training traces."""

    # Step 1: Get validated findings with their discovery paths
    rows = db.execute(sa_text("""
        SELECT DISTINCT ON (f.id)
            f.id AS finding_id,
            f.run_id,
            CAST(f.severity AS TEXT) AS severity,
            CAST(f.category AS TEXT) AS finding_type,
            f.affected_target,
            fo.discovery_path,
            f.created_at
        FROM findings f
        JOIN finding_outcomes fo ON fo.finding_id = f.id
        WHERE fo.validated = true
          AND f.run_id IN (
              SELECT id FROM runs
              WHERE customer_id = :cid
              ORDER BY created_at DESC
              LIMIT :max_runs
          )
        ORDER BY f.id, f.created_at DESC
        LIMIT :max_findings
    """), {
        "cid": customer_id,
        "max_runs": MAX_RUNS_LOOKBACK,
        "max_findings": MAX_TRACES,
    }).fetchall()

    if not rows:
        return []

    # Step 2: For each finding, try to get training traces with tool calls
    finding_ids = [str(r[0]) for r in rows]
    finding_map = {}
    for r in rows:
        finding_map[str(r[0])] = {
            "run_id": str(r[1]),
            "severity": r[2] or "medium",
            "finding_type": r[3] or "unknown",
            "affected_target": r[4] or "",
            "discovery_path": r[5],
            "created_at": str(r[6]) if r[6] else "",
        }

    # Query traces associated with these findings
    trace_rows = db.execute(sa_text("""
        SELECT finding_id, agent_id, tool_calls_raw, decision_raw, outcome_raw,
               trace_kind, created_at
        FROM training_traces
        WHERE finding_id = ANY(:fids)
          AND (tool_calls_raw IS NOT NULL OR decision_raw IS NOT NULL)
        ORDER BY finding_id, created_at ASC
        LIMIT :max_traces
    """), {
        "fids": finding_ids,
        "max_traces": MAX_TRACES * 3,
    }).fetchall()

    # Group traces by finding_id
    traces_by_finding: Dict[str, List[Dict]] = {}
    for tr in trace_rows:
        fid = str(tr[0])
        if fid not in traces_by_finding:
            traces_by_finding[fid] = []
        traces_by_finding[fid].append({
            "agent_id": tr[1],
            "tool_calls_raw": tr[2],
            "decision_raw": tr[3],
            "outcome_raw": tr[4],
            "trace_kind": tr[5],
            "created_at": str(tr[6]) if tr[6] else "",
        })

    # Step 3: Compress each finding into an episode summary
    episodes = []
    for fid, finfo in finding_map.items():
        traces = traces_by_finding.get(fid, [])
        episode = _compress_to_episode(finfo, traces)
        if episode:
            episodes.append(episode)

    return episodes


def _compress_to_episode(
    finding_info: Dict[str, Any],
    traces: List[Dict],
) -> Optional[EpisodeSummary]:
    """Compress a finding and its traces into an episode summary."""

    # Extract tool chain from traces
    tool_chain = []
    key_params: Dict[str, str] = {}
    entry_point = "unknown"
    adaptation_rounds = 0

    for trace in traces:
        # Extract from tool_calls_raw
        tc = trace.get("tool_calls_raw")
        if tc:
            if isinstance(tc, str):
                try:
                    tc = json.loads(tc)
                except (json.JSONDecodeError, ValueError):
                    tc = None
            if isinstance(tc, list):
                for call in tc:
                    if isinstance(call, dict):
                        cmd = call.get("command_id") or call.get("name") or call.get("tool", "")
                        if cmd and cmd not in tool_chain:
                            tool_chain.append(cmd)
                        # Extract key parameters
                        args = call.get("arguments") or call.get("params") or {}
                        if isinstance(args, dict):
                            for k in ("param", "parameter", "url", "payload", "target"):
                                if k in args and args[k]:
                                    val = str(args[k])[:50]
                                    key_params[k] = val

        # Extract from decision_raw
        dec = trace.get("decision_raw")
        if dec:
            if isinstance(dec, str):
                try:
                    dec = json.loads(dec)
                except (json.JSONDecodeError, ValueError):
                    dec = None
            if isinstance(dec, dict):
                action_type = dec.get("action_type", "")
                if action_type in ("browser", "cli_tool", "shell"):
                    entry_point = action_type
                cmd = dec.get("command_id") or dec.get("chosen_tool", "")
                if cmd and cmd not in tool_chain:
                    tool_chain.append(cmd)
                ar = dec.get("adaptation_round", 0)
                if isinstance(ar, int) and ar > adaptation_rounds:
                    adaptation_rounds = ar

    # Also try discovery_path from finding_outcomes
    dp = finding_info.get("discovery_path")
    if dp and not tool_chain:
        if isinstance(dp, str):
            try:
                dp = json.loads(dp)
            except (json.JSONDecodeError, ValueError):
                dp = None
        if isinstance(dp, dict):
            chain = dp.get("tool_chain") or dp.get("tools_used") or []
            if isinstance(chain, list):
                tool_chain = [str(t) for t in chain[:5]]
            ep = dp.get("entry_point", "")
            if ep:
                entry_point = ep

    # Generalize the target endpoint
    target_pattern = _generalize_endpoint(finding_info.get("affected_target", ""))

    return EpisodeSummary(
        finding_type=finding_info.get("finding_type", "unknown").lower(),
        severity=finding_info.get("severity", "medium").lower(),
        target_pattern=target_pattern,
        tool_chain=tool_chain,
        key_parameters=key_params,
        entry_point=entry_point,
        adaptation_rounds=adaptation_rounds,
        run_id=finding_info.get("run_id", ""),
        created_at=finding_info.get("created_at", ""),
    )


def _generalize_endpoint(target: str) -> str:
    """Generalize a specific endpoint to a pattern.

    /api/users/42       -> /api/users/{id}
    /products/abc-123   -> /products/{slug}
    /v2/items/5/reviews -> /v2/items/{id}/reviews
    """
    if not target:
        return "/"

    # Extract path from full URL if needed
    if "://" in target:
        from urllib.parse import urlparse
        try:
            target = urlparse(target).path or "/"
        except Exception:
            pass

    # Replace numeric path segments with {id}
    target = re.sub(r'/\d+(?=/|$)', '/{id}', target)
    # Replace UUID-like segments
    target = re.sub(
        r'/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}',
        '/{uuid}', target, flags=re.IGNORECASE,
    )
    # Replace slug-like segments (word-number patterns)
    target = re.sub(r'/[a-zA-Z]+-\d+(?=/|$)', '/{slug}', target)

    # Truncate long paths
    if len(target) > 60:
        target = target[:57] + "..."

    return target
