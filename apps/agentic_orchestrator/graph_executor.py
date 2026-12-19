"""
GraphExecutor - Dispatches tasks from an ExecutionGraph.

Replaces _ensure_phase_tasks + _process_tool_phase when the execution graph
feature is enabled (VEXT_EXECUTION_GRAPH_ENABLED=true).

The executor manages a tick-based dispatch loop:
  1. Check completions — poll swarm_tasks_v2 for terminal states
  2. Handle fan-outs — spawn child nodes from completed parent output
  3. Dispatch ready nodes — respect concurrency limits
  4. Persist graph state to Redis

Replan triggers are surfaced to the caller when conditions warrant
re-running the attack planner (WAF blocks, high failure rate, deadlock).
"""

import json
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional

from sqlalchemy import text as sa_text

from apps.agentic_orchestrator.execution_graph import (
    ExecutionGraph,
    GraphNode,
    NodeStatus,
)

logger = logging.getLogger(__name__)


class GraphExecutor:
    """Tick-based executor that dispatches tasks from an ExecutionGraph."""

    def __init__(
        self,
        run_id: str,
        graph: ExecutionGraph,
        redis_client=None,
    ):
        self.run_id = run_id
        self.graph = graph
        self._redis = redis_client
        self._enabled = os.getenv(
            "VEXT_EXECUTION_GRAPH_ENABLED", "false"
        ).lower() in ("true", "1", "yes")
        self._redis_key = f"exec_graph:{run_id}"
        self._waf_block_count = 0
        self._max_concurrent = int(
            os.getenv("GRAPH_MAX_CONCURRENT_NODES", "6")
        )

    # ------------------------------------------------------------------
    # Main dispatch cycle
    # ------------------------------------------------------------------

    def tick(
        self,
        db,
        dispatch_fn: Callable[[GraphNode], Optional[str]],
    ) -> int:
        """Run one dispatch cycle. Returns the number of nodes dispatched.

        Args:
            db: SQLAlchemy session (raw SQL only, no ORM models).
            dispatch_fn: Callable that receives a GraphNode, creates a
                SwarmTaskEnhanced + launches a pod, and returns the task_id
                (or None on failure).
        """
        if not self._enabled:
            logger.debug(
                "GraphExecutor disabled for run %s — skipping tick",
                self.run_id,
            )
            return 0

        # 1. Poll completed tasks and update graph node statuses
        completed_ids = self._check_completions(db)
        if completed_ids:
            logger.info(
                "run=%s graph_executor: %d nodes completed: %s",
                self.run_id,
                len(completed_ids),
                completed_ids,
            )

        # 2. Handle fan-out expansion from completed nodes
        fan_out_count = self._handle_fan_outs()
        if fan_out_count > 0:
            logger.info(
                "run=%s graph_executor: created %d fan-out child nodes",
                self.run_id,
                fan_out_count,
            )

        # 3. Collect ready nodes from the graph
        ready_nodes = self.graph.get_ready_nodes()

        # 4. Cap at max_concurrent minus currently running
        running_count = sum(
            1
            for n in self.graph.nodes.values()
            if n.status in (NodeStatus.DISPATCHED, NodeStatus.RUNNING)
        )
        slots_available = max(0, self._max_concurrent - running_count)
        nodes_to_dispatch = ready_nodes[:slots_available]

        if ready_nodes and slots_available == 0:
            logger.debug(
                "run=%s graph_executor: %d ready but 0 slots (running=%d, max=%d)",
                self.run_id,
                len(ready_nodes),
                running_count,
                self._max_concurrent,
            )

        # 5. Dispatch each ready node
        dispatched = 0
        for node in nodes_to_dispatch:
            try:
                task_id = dispatch_fn(node)
                if task_id:
                    node.status = NodeStatus.DISPATCHED
                    node.metadata["swarm_task_id"] = task_id
                    node.metadata["dispatched_at"] = time.time()
                    dispatched += 1
                    logger.info(
                        "run=%s graph_executor: dispatched node=%s tool=%s task=%s",
                        self.run_id,
                        node.node_id,
                        node.tool_id,
                        task_id,
                    )
                else:
                    logger.warning(
                        "run=%s graph_executor: dispatch_fn returned None for node=%s",
                        self.run_id,
                        node.node_id,
                    )
            except Exception:
                logger.exception(
                    "run=%s graph_executor: failed to dispatch node=%s",
                    self.run_id,
                    node.node_id,
                )

        # 6. Persist graph state to Redis
        self.persist()

        # 7. Return dispatched count
        if dispatched > 0:
            logger.info(
                "run=%s graph_executor tick: dispatched=%d completed=%d fan_out=%d ready=%d slots=%d",
                self.run_id,
                dispatched,
                len(completed_ids),
                fan_out_count,
                len(ready_nodes),
                slots_available,
            )
        return dispatched

    # ------------------------------------------------------------------
    # Completion checking
    # ------------------------------------------------------------------

    def _check_completions(self, db) -> List[str]:
        """Poll swarm_tasks_v2 for completed tasks and update graph nodes.

        Returns list of completed node IDs.
        """
        # Collect all dispatched/running nodes that have a swarm_task_id
        task_to_node: Dict[str, GraphNode] = {}
        for node in self.graph.nodes.values():
            if node.status in (NodeStatus.DISPATCHED, NodeStatus.RUNNING):
                task_id = node.metadata.get("swarm_task_id")
                if task_id:
                    task_to_node[task_id] = node

        if not task_to_node:
            return []

        task_ids = list(task_to_node.keys())

        try:
            rows = db.execute(
                sa_text(
                    "SELECT id, status, output_artifacts "
                    "FROM swarm_tasks_v2 "
                    "WHERE id = ANY(:ids)"
                ),
                {"ids": task_ids},
            ).fetchall()
        except Exception:
            logger.exception(
                "run=%s graph_executor: failed to query swarm_tasks_v2",
                self.run_id,
            )
            try:
                db.rollback()
            except Exception:
                pass
            return []

        terminal_statuses = {"SUCCESS", "FAILED", "TIMEOUT", "ERROR"}
        completed_node_ids: List[str] = []

        for row in rows:
            task_id = str(row[0])
            task_status = str(row[1]).upper()
            output_artifacts = row[2]

            if task_status not in terminal_statuses:
                # Update node to RUNNING if task is in progress
                node = task_to_node.get(task_id)
                if node and node.status == NodeStatus.DISPATCHED and task_status == "RUNNING":
                    node.status = NodeStatus.RUNNING
                continue

            node = task_to_node.get(task_id)
            if not node:
                continue

            # Parse output artifacts
            result_data = None
            if output_artifacts:
                if isinstance(output_artifacts, str):
                    try:
                        result_data = json.loads(output_artifacts)
                    except (json.JSONDecodeError, TypeError):
                        result_data = {"raw": output_artifacts}
                elif isinstance(output_artifacts, dict):
                    result_data = output_artifacts

            # Check for WAF blocks in output
            if result_data and self._detect_waf_block(result_data):
                self._waf_block_count += 1

            # Update graph node status
            if task_status == "SUCCESS":
                self.graph.mark_completed(node.node_id, result=result_data)
            else:
                error_msg = f"Task {task_id} ended with status {task_status}"
                if result_data and isinstance(result_data, dict):
                    error_msg = result_data.get("error", error_msg)
                self.graph.mark_failed(node.node_id, error=error_msg)

            node.metadata["completed_at"] = time.time()
            node.metadata["task_status"] = task_status
            completed_node_ids.append(node.node_id)

        return completed_node_ids

    # ------------------------------------------------------------------
    # Fan-out handling
    # ------------------------------------------------------------------

    def _handle_fan_outs(self) -> int:
        """Expand fan-out nodes from completed parents.

        For completed nodes that produce list-like output (e.g., discovered
        URLs from a crawl), create child GraphNodes with per-item input.

        Returns the count of newly created child nodes.
        """
        new_count = 0

        for node in list(self.graph.nodes.values()):
            if node.status != NodeStatus.COMPLETED:
                continue

            # Check if this node has fan_out dependents defined
            fan_out_cfg = node.metadata.get("fan_out")
            if not fan_out_cfg:
                continue

            # Only fan out once
            if node.metadata.get("fan_out_expanded"):
                continue

            # Extract items from result
            items = self._extract_fan_out_items(node)
            if not items:
                node.metadata["fan_out_expanded"] = True
                continue

            max_parallel = fan_out_cfg.get("max_parallel", 10)
            child_tool = fan_out_cfg.get("tool_id", node.tool_id)
            child_priority = fan_out_cfg.get("priority", node.priority)

            items_to_process = items[:max_parallel]

            for i, item in enumerate(items_to_process):
                child_id = f"{node.node_id}_fanout_{i}"
                child_input = dict(node.input_params) if node.input_params else {}
                if isinstance(item, dict):
                    child_input.update(item)
                elif isinstance(item, str):
                    child_input["target"] = item

                child_node = GraphNode(
                    node_id=child_id,
                    tool_id=child_tool,
                    input_params=child_input,
                    dependencies=[node.node_id],
                    priority=child_priority,
                    metadata={
                        "fan_out_parent": node.node_id,
                        "fan_out_index": i,
                    },
                )
                child_node.status = NodeStatus.READY
                self.graph.add_node(child_node)
                new_count += 1

            node.metadata["fan_out_expanded"] = True
            logger.info(
                "run=%s graph_executor: fan-out from node=%s created %d children (tool=%s)",
                self.run_id,
                node.node_id,
                len(items_to_process),
                child_tool,
            )

        return new_count

    def _extract_fan_out_items(self, node: GraphNode) -> List[Any]:
        """Extract list items from a completed node's result for fan-out."""
        result = node.result
        if not result:
            return []

        # Try common output patterns
        if isinstance(result, list):
            return result

        if isinstance(result, dict):
            # Check known list keys
            for key in ("urls", "endpoints", "targets", "hosts", "items", "discovered"):
                if key in result and isinstance(result[key], list):
                    return result[key]

            # Check for stdout with newline-delimited items
            stdout = result.get("stdout", "")
            if isinstance(stdout, str) and "\n" in stdout:
                lines = [
                    line.strip()
                    for line in stdout.strip().split("\n")
                    if line.strip()
                ]
                if len(lines) > 1:
                    return lines

        return []

    # ------------------------------------------------------------------
    # Replan detection
    # ------------------------------------------------------------------

    def should_replan(self) -> Optional[str]:
        """Check if conditions warrant replanning the execution graph.

        Returns:
            A trigger string describing the reason, or None if no replan needed.
        """
        # Check WAF detection from Redis slate
        if self._redis:
            try:
                slate_key = f"slate:{self.run_id}"
                waf_detected = self._redis.hget(slate_key, "waf_detected")
                if waf_detected and waf_detected not in ("0", "false", ""):
                    return "waf_detected"
            except Exception:
                logger.debug(
                    "run=%s graph_executor: failed to read slate from Redis",
                    self.run_id,
                )

        # Check high failure rate (>50% of terminal nodes failed)
        progress = self.graph.get_progress()
        total_terminal = progress.get("completed", 0) + progress.get("failed", 0)
        if total_terminal > 4:
            failure_rate = progress.get("failed", 0) / total_terminal
            if failure_rate > 0.5:
                return "high_failure_rate"

        # Check for deadlock — no dispatches possible but graph not complete
        ready_count = len(self.graph.get_ready_nodes())
        running_count = sum(
            1
            for n in self.graph.nodes.values()
            if n.status in (NodeStatus.DISPATCHED, NodeStatus.RUNNING)
        )
        total = progress.get("total", 0)
        done = total_terminal

        if total > 0 and done < total and ready_count == 0 and running_count == 0:
            return "deadlock"

        return None

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def persist(self):
        """Serialize graph to JSON and store in Redis with 4-hour TTL."""
        if not self._redis:
            logger.debug(
                "run=%s graph_executor: no Redis client — skipping persist",
                self.run_id,
            )
            return

        try:
            graph_data = self.graph.to_dict()
            payload = json.dumps(
                {
                    "run_id": self.run_id,
                    "graph": graph_data,
                    "waf_block_count": self._waf_block_count,
                    "persisted_at": time.time(),
                },
                default=str,
            )
            self._redis.set(self._redis_key, payload, ex=14400)
        except Exception:
            logger.exception(
                "run=%s graph_executor: failed to persist graph to Redis",
                self.run_id,
            )

    @classmethod
    def restore(
        cls,
        run_id: str,
        redis_client,
    ) -> Optional["GraphExecutor"]:
        """Load a previously persisted GraphExecutor from Redis.

        Returns:
            A GraphExecutor instance, or None if not found or deserialization fails.
        """
        if not redis_client:
            return None

        redis_key = f"exec_graph:{run_id}"
        try:
            raw = redis_client.get(redis_key)
            if not raw:
                return None

            data = json.loads(raw)
            graph_data = data.get("graph")
            if not graph_data:
                logger.warning(
                    "run=%s graph_executor: persisted data missing 'graph' key",
                    run_id,
                )
                return None

            graph = ExecutionGraph.from_dict(graph_data)
            executor = cls(
                run_id=run_id,
                graph=graph,
                redis_client=redis_client,
            )
            executor._waf_block_count = data.get("waf_block_count", 0)

            logger.info(
                "run=%s graph_executor: restored from Redis (persisted_at=%s)",
                run_id,
                data.get("persisted_at"),
            )
            return executor

        except (json.JSONDecodeError, TypeError) as exc:
            logger.warning(
                "run=%s graph_executor: failed to deserialize from Redis: %s",
                run_id,
                exc,
            )
            return None
        except Exception:
            logger.exception(
                "run=%s graph_executor: unexpected error restoring from Redis",
                run_id,
            )
            return None

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def get_stats(self) -> Dict[str, Any]:
        """Return current execution stats for monitoring/logging."""
        progress = self.graph.get_progress()
        ready_nodes = self.graph.get_ready_nodes()

        total = progress.get("total", 0)
        completed = progress.get("completed", 0)
        failed = progress.get("failed", 0)

        is_complete = (
            total > 0
            and (completed + failed) >= total
            and len(ready_nodes) == 0
            and all(
                n.status not in (NodeStatus.DISPATCHED, NodeStatus.RUNNING)
                for n in self.graph.nodes.values()
            )
        )

        return {
            **progress,
            "waf_block_count": self._waf_block_count,
            "is_complete": is_complete,
            "ready_count": len(ready_nodes),
            "max_concurrent": self._max_concurrent,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_waf_block(result: dict) -> bool:
        """Heuristic check for WAF block indicators in task output."""
        waf_keywords = ("waf", "blocked", "403", "rate limit", "captcha", "firewall")
        text = json.dumps(result).lower()
        return any(kw in text for kw in waf_keywords)
