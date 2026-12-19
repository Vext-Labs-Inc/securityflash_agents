"""
VEXT Brain - Trajectory Builder

Extracts (state, action, reward) trajectories from production database
for offline RL training of the hierarchical policy network.

Data flow:
  execution_telemetry + agent_decisions + finding_outcomes + technique_nodes/edges
    → grouped by (run_id, agent_id)
    → sorted by timestamp
    → state encoded via state_encoder
    → rewards shaped via reward_shaper
    → technique graphs built for GNN training
    → exported to Parquet on S3
"""

import logging
import hashlib
from datetime import datetime
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Iterator, Tuple

import numpy as np

from ml.rl.state_encoder import (
    RawState, encode_state, encode_action,
    RAW_STATE_DIM, NUM_ACTIONS, NUM_ACTION_TYPES,
)
from ml.rl.reward_shaper import (
    compute_trajectory_rewards, StepReward, FindingReward, GAMMA,
)
from ml.rl.technique_graph_gnn import (
    TechniqueGraphData, GraphNode, GraphEdge, build_graph_from_db_rows,
)

logger = logging.getLogger(__name__)


@dataclass
class Timestep:
    """A single timestep in a trajectory."""
    state: np.ndarray           # (RAW_STATE_DIM,)
    action_type_idx: int        # index into ACTION_TYPE_VOCAB
    tool_idx: int               # index into ACTION_VOCAB
    reward: float               # shaped intermediate reward
    return_to_go: float         # discounted return from this step onward
    target_endpoint: str = ""
    timestamp: Optional[datetime] = None


@dataclass
class Trajectory:
    """A complete agent trajectory from one run."""
    run_id: str
    agent_id: str
    timesteps: List[Timestep] = field(default_factory=list)
    technique_graph: Optional[TechniqueGraphData] = None
    total_return: float = 0.0
    num_findings: int = 0
    num_validated: int = 0

    @property
    def length(self) -> int:
        return len(self.timesteps)


@dataclass
class TrajectoryBatch:
    """Batch of trajectories for training."""
    trajectories: List[Trajectory] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class TrajectoryBuilder:
    """
    Builds trajectories from database records.

    Usage:
        builder = TrajectoryBuilder(db_adapter)
        for batch in builder.iter_trajectories(config):
            for traj in batch.trajectories:
                dataset.add(traj)
    """

    def __init__(self, db_adapter):
        """
        Args:
            db_adapter: DatabaseAdapter instance for querying DB.
        """
        self.db = db_adapter

    def iter_trajectories(
        self,
        min_date: Optional[datetime] = None,
        max_date: Optional[datetime] = None,
        min_trajectory_length: int = 5,
        max_trajectory_length: int = 500,
        batch_size: int = 50,
    ) -> Iterator[TrajectoryBatch]:
        """
        Stream trajectories from the database.

        Queries execution_telemetry, groups by (run_id, agent_id),
        builds states/actions/rewards, and yields batches.

        Args:
            min_date: Start date for trajectory extraction.
            max_date: End date for trajectory extraction.
            min_trajectory_length: Skip trajectories shorter than this.
            max_trajectory_length: Truncate trajectories longer than this.
            batch_size: Number of trajectories per batch.

        Yields:
            TrajectoryBatch objects.
        """
        with self.db.get_session() as session:
            # Get all (run_id, agent_id) pairs with enough steps
            pairs = self._get_trajectory_pairs(
                session, min_date, max_date, min_trajectory_length,
            )
            logger.info("Found %d trajectory pairs", len(pairs))

            batch = TrajectoryBatch()

            for run_id, agent_id in pairs:
                try:
                    traj = self._build_single_trajectory(
                        session, run_id, agent_id, max_trajectory_length,
                    )
                    if traj and traj.length >= min_trajectory_length:
                        batch.trajectories.append(traj)

                    if len(batch.trajectories) >= batch_size:
                        batch.metadata = {
                            "count": len(batch.trajectories),
                            "avg_length": np.mean([t.length for t in batch.trajectories]),
                            "avg_return": np.mean([t.total_return for t in batch.trajectories]),
                        }
                        yield batch
                        batch = TrajectoryBatch()

                except Exception as e:
                    logger.warning("Failed to build trajectory (%s, %s): %s", run_id, agent_id, e)

            # Yield remaining
            if batch.trajectories:
                batch.metadata = {
                    "count": len(batch.trajectories),
                    "avg_length": np.mean([t.length for t in batch.trajectories]),
                    "avg_return": np.mean([t.total_return for t in batch.trajectories]),
                }
                yield batch

    def _get_trajectory_pairs(
        self,
        session,
        min_date: Optional[datetime],
        max_date: Optional[datetime],
        min_length: int,
    ) -> List[Tuple[str, str]]:
        """Get (run_id, agent_id) pairs with enough execution steps."""
        from sqlalchemy import text

        query = """
        SELECT run_id, agent_id, COUNT(*) as step_count
        FROM agent_decisions
        WHERE agent_id IS NOT NULL
        """
        params: Dict[str, Any] = {}

        if min_date:
            query += " AND created_at >= :min_date"
            params["min_date"] = min_date
        if max_date:
            query += " AND created_at <= :max_date"
            params["max_date"] = max_date

        query += " GROUP BY run_id, agent_id"
        query += " HAVING COUNT(*) >= :min_length"
        params["min_length"] = min_length

        query += " ORDER BY run_id, agent_id"

        result = session.execute(text(query), params)
        return [(str(row.run_id), row.agent_id) for row in result]

    def _build_single_trajectory(
        self,
        session,
        run_id: str,
        agent_id: str,
        max_length: int,
    ) -> Optional[Trajectory]:
        """Build a single trajectory from agent_decisions records."""
        from sqlalchemy import text

        # 1. Fetch agent decisions (ordered by time)
        decisions_query = """
        SELECT
            decision_type, chosen_tool, tool_arguments,
            success, error_message, execution_time_ms,
            confidence, findings_from_decision,
            was_optimal, created_at
        FROM agent_decisions
        WHERE run_id = :run_id AND agent_id = :agent_id
        ORDER BY created_at ASC
        LIMIT :max_length
        """
        decision_rows = session.execute(text(decisions_query), {
            "run_id": run_id, "agent_id": agent_id, "max_length": max_length,
        }).fetchall()

        if not decision_rows:
            return None

        # 2. Fetch findings for this run (for terminal rewards)
        findings_query = """
        SELECT f.id as finding_id, f.severity, f.validation_status, f.created_at
        FROM findings f
        WHERE f.run_id = :run_id
        """
        findings_rows = session.execute(text(findings_query), {"run_id": run_id}).fetchall()

        # 3. Fetch technique graph for this run
        graph_data = self._fetch_technique_graph(session, run_id)

        # 4. Convert agent_decisions to step dicts
        # Map chosen_tool to (action_type, command_id) format
        steps = []
        for row in decision_rows:
            action_type, command_id = self._parse_tool_name(row.chosen_tool or "")
            # v93: Handle NULL success — most agent_decisions log the decision
            # at decision time, not after execution. Use confidence as proxy:
            #   success=True  → explicitly confirmed
            #   success=False → explicitly failed
            #   success=None  → unknown, use confidence > 0.5 as proxy
            if row.success is not None:
                step_success = bool(row.success)
            elif row.confidence is not None and row.confidence > 0.5:
                step_success = True
            else:
                step_success = None  # truly unknown

            step = {
                "action_type": action_type,
                "command_id": command_id,
                "target_url": "",
                "target_endpoint": self._extract_endpoint(row.tool_arguments),
                "parameters": row.tool_arguments if isinstance(row.tool_arguments, dict) else {},
                "success": step_success if step_success is not None else False,
                "success_known": step_success is not None,
                "exit_code": 0 if step_success else (1 if step_success is False else -1),
                "http_status": None,
                "failure_class": self._classify_failure(row.error_message) if step_success is False else None,
                "failure_signals": {},
                "adaptation_round": 0,
                "parent_failure_class": "",
                "execution_time_sec": float(row.execution_time_ms or 0) / 1000.0,
                "response_body_preview": "",
                "stderr_preview": row.error_message or "",
                "created_at": row.created_at,
            }
            steps.append(step)

        # 5. Build finding outcome map and step assignments
        finding_outcomes = {}
        finding_step_map = {}
        for frow in findings_rows:
            fid = str(frow.finding_id)
            finding_outcomes[fid] = {
                "validated": frow.validation_status == "VALIDATED" if hasattr(frow, "validation_status") else False,
                "outcome_type": "true_positive" if (hasattr(frow, "validation_status") and frow.validation_status == "VALIDATED") else "unknown",
                "severity_confirmed": str(frow.severity) if frow.severity else None,
                "bounty_payout_usd": None,
            }
            # Assign finding to the step closest in time
            if frow.created_at:
                best_idx = self._find_closest_step(steps, frow.created_at)
                finding_step_map[fid] = best_idx

        # 6. Compute rewards
        step_rewards, finding_rewards, returns = compute_trajectory_rewards(
            steps, finding_outcomes, finding_step_map, gamma=GAMMA,
        )

        # 7. Build state vectors and trajectory
        trajectory = Trajectory(
            run_id=run_id,
            agent_id=agent_id,
            technique_graph=graph_data,
        )

        raw_state = RawState()
        seen_endpoints = set()
        tool_counts: Dict[str, Tuple[int, int]] = {}

        for i, step in enumerate(steps):
            # Update running state
            self._update_raw_state(raw_state, step, steps[:i], seen_endpoints, tool_counts)

            # Encode state
            state_vec = encode_state(raw_state)

            # Encode action
            action_type_idx, tool_idx = encode_action(
                step["action_type"], step["command_id"],
            )

            timestep = Timestep(
                state=state_vec,
                action_type_idx=action_type_idx,
                tool_idx=tool_idx,
                reward=step_rewards[i].total if i < len(step_rewards) else 0.0,
                return_to_go=returns[i] if i < len(returns) else 0.0,
                target_endpoint=step["target_endpoint"],
                timestamp=step.get("created_at"),
            )
            trajectory.timesteps.append(timestep)

            # Track seen endpoints
            if step["target_endpoint"]:
                seen_endpoints.add(step["target_endpoint"])

        # Set trajectory metadata
        trajectory.total_return = returns[0] if returns else 0.0
        trajectory.num_findings = len(finding_outcomes)
        trajectory.num_validated = sum(
            1 for o in finding_outcomes.values()
            if o.get("outcome_type") == "true_positive"
        )

        return trajectory

    def _update_raw_state(
        self,
        raw: RawState,
        current_step: Dict,
        previous_steps: List[Dict],
        seen_endpoints: set,
        tool_counts: Dict[str, Tuple[int, int]],
    ):
        """Update RawState incrementally from the current step."""
        # Update action history (keep last 10)
        action_summary = {
            "action_type": current_step["action_type"],
            "command_id": current_step["command_id"],
            "success": current_step["success"],
        }
        raw.recent_actions = (raw.recent_actions + [action_summary])[-10:]

        # Update per-tool success counts
        cmd = current_step["command_id"]
        if cmd:
            s, t = tool_counts.get(cmd, (0, 0))
            t += 1
            if current_step["success"]:
                s += 1
            tool_counts[cmd] = (s, t)
            raw.tool_success_counts = dict(tool_counts)

        # Update endpoint context
        ep = current_step["target_endpoint"]
        if ep:
            raw.current_endpoint = ep
            raw.endpoint_action_count = sum(
                1 for s in previous_steps if s.get("target_endpoint") == ep
            ) + 1
            raw.endpoint_has_params = "?" in ep or "=" in ep
            raw.endpoint_depth = ep.count("/")

            # Failure classes on this endpoint
            fc = current_step.get("failure_class")
            if fc:
                raw.endpoint_failure_classes[fc] = raw.endpoint_failure_classes.get(fc, 0) + 1
            if current_step["success"]:
                raw.endpoint_success_count += 1

        # Update discovery state
        raw.unique_domains = len(set(
            s.get("target_url", "").split("/")[2] if len(s.get("target_url", "").split("/")) > 2 else ""
            for s in previous_steps
        ) - {""})
        raw.unique_params = len(seen_endpoints)

        # Update HTTP code distribution
        status = current_step.get("http_status")
        if status:
            bucket = f"{status // 100}xx"
            raw.http_code_dist[bucket] = raw.http_code_dist.get(bucket, 0) + 1

        # WAF detection
        fc = current_step.get("failure_class", "")
        if fc == "WAF_BLOCK":
            raw.waf_detected = True
            signals = current_step.get("failure_signals") or {}
            waf = signals.get("waf_vendor", "")
            if waf:
                raw.waf_vendor = waf

    def _fetch_technique_graph(self, session, run_id: str) -> Optional[TechniqueGraphData]:
        """Fetch technique graph nodes and edges for a run."""
        from sqlalchemy import text

        nodes_query = """
        SELECT technique_id, action_type, command_id, target_endpoint,
               success, failure_class, adaptation_round, http_status,
               confidence, validation_outcome
        FROM technique_nodes
        WHERE run_id = :run_id
        ORDER BY created_at ASC
        """
        edges_query = """
        SELECT from_technique, to_technique, reason, confidence_delta
        FROM technique_edges
        WHERE run_id = :run_id
        """

        try:
            nodes_rows = [dict(r._mapping) for r in session.execute(text(nodes_query), {"run_id": run_id})]
            edges_rows = [dict(r._mapping) for r in session.execute(text(edges_query), {"run_id": run_id})]

            if not nodes_rows:
                return None

            return build_graph_from_db_rows(nodes_rows, edges_rows)
        except Exception as e:
            logger.debug("No technique graph for run %s: %s", run_id, e)
            return None

    @staticmethod
    def _parse_tool_name(chosen_tool: str) -> Tuple[str, str]:
        """
        Parse chosen_tool string into (action_type, command_id).

        Examples:
            "browser.navigate" → ("browser", "navigate")
            "cli.vuln.xss" → ("cli_tool", "vuln.xss")
            "cli.api.endpoint_probe" → ("cli_tool", "api.endpoint_probe")
            "paramspider" → ("cli_tool", "paramspider")
            "note.idle" → ("wait", "idle")
        """
        if not chosen_tool:
            return ("cli_tool", "unknown")

        tool = chosen_tool.strip()

        if tool.startswith("browser."):
            return ("browser", tool.split(".", 1)[1])
        elif tool.startswith("cli."):
            return ("cli_tool", tool.split(".", 1)[1])
        elif tool.startswith("note."):
            return ("wait", tool.split(".", 1)[1])
        elif tool.startswith("shell."):
            return ("shell", tool.split(".", 1)[1])
        elif tool in ("analyze", "research"):
            return (tool, tool)
        else:
            # Bare tool name (e.g., "paramspider", "amass")
            return ("cli_tool", tool)

    @staticmethod
    def _extract_endpoint(tool_arguments) -> str:
        """Extract target endpoint from tool_arguments JSON."""
        if not tool_arguments:
            return ""
        if isinstance(tool_arguments, str):
            try:
                import json
                tool_arguments = json.loads(tool_arguments)
            except (json.JSONDecodeError, TypeError):
                return ""
        if isinstance(tool_arguments, dict):
            return (
                tool_arguments.get("target_endpoint", "")
                or tool_arguments.get("url", "")
                or tool_arguments.get("target", "")
                or tool_arguments.get("base_url", "")
                or ""
            )
        return ""

    @staticmethod
    def _classify_failure(error_message: Optional[str]) -> Optional[str]:
        """Classify failure from error message text."""
        if not error_message:
            return None
        msg = error_message.lower()
        if "waf" in msg or "403" in msg or "blocked" in msg:
            return "WAF_BLOCK"
        if "rate limit" in msg or "429" in msg:
            return "RATE_LIMIT"
        if "timeout" in msg:
            return "TIMEOUT"
        if "auth" in msg or "401" in msg or "unauthorized" in msg:
            return "AUTH_BARRIER"
        if "sanitiz" in msg or "escaped" in msg:
            return "SANITIZATION"
        return "UNKNOWN"

    def _find_closest_step(self, steps: List[Dict], target_time: datetime) -> int:
        """Find the step index closest in time to target_time."""
        best_idx = 0
        best_diff = float("inf")
        for i, step in enumerate(steps):
            step_time = step.get("created_at")
            if step_time:
                diff = abs((step_time - target_time).total_seconds())
                if diff < best_diff:
                    best_diff = diff
                    best_idx = i
        return best_idx


def export_trajectories_to_parquet(
    trajectories: List[Trajectory],
    output_path: str,
):
    """
    Export trajectories to Parquet format for training.

    Args:
        trajectories: List of Trajectory objects.
        output_path: Path to write Parquet file.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    records = []
    for traj in trajectories:
        for i, ts in enumerate(traj.timesteps):
            records.append({
                "run_id": traj.run_id,
                "agent_id": traj.agent_id,
                "step_idx": i,
                "state": ts.state.tobytes(),
                "state_dim": len(ts.state),
                "action_type_idx": ts.action_type_idx,
                "tool_idx": ts.tool_idx,
                "reward": ts.reward,
                "return_to_go": ts.return_to_go,
                "target_endpoint": ts.target_endpoint,
                "trajectory_length": traj.length,
                "total_return": traj.total_return,
                "num_findings": traj.num_findings,
                "num_validated": traj.num_validated,
            })

    if not records:
        logger.warning("No records to export")
        return

    table = pa.Table.from_pylist(records)
    pq.write_table(table, output_path, compression="snappy")
    logger.info("Exported %d timesteps from %d trajectories to %s",
                len(records), len(trajectories), output_path)
