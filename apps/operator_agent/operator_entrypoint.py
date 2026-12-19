"""
Operator Agent entrypoint.

Long-running pod that claims OPERATOR_CHAIN tasks and executes
entire tool chains locally. Falls back to single SCAN_WEB tasks
for backward compatibility.

Usage:
    python -m apps.operator_agent.operator_entrypoint

Env vars:
    RUN_ID                      — Required: run UUID
    CONTROL_PLANE_INTERNAL_URL  — Required: API base URL
    INTERNAL_SERVICE_TOKEN      — Required: auth token
    AGENT_POLL_INTERVAL_SEC     — Poll interval (default 2)
    AGENT_IDLE_TIMEOUT_SEC      — Exit after N idle seconds (default 120)
"""
import logging
import os
import sys
import time
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from apps.clients.control_plane_client import ControlPlaneClient
from .tool_chains import CHAINS, ChainStep, StepResult
from .local_executor import LocalExecutor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("operator_agent")

POLL_INTERVAL = float(os.getenv("AGENT_POLL_INTERVAL_SEC", "2"))
IDLE_TIMEOUT = int(os.getenv("AGENT_IDLE_TIMEOUT_SEC", "120"))
HEARTBEAT_INTERVAL = 10


# ---------------------------------------------------------------------------
# Heartbeat
# ---------------------------------------------------------------------------

def _start_heartbeat_thread(
    client: ControlPlaneClient,
    run_id: str,
    agent_id: str,
    state: Dict[str, Any],
) -> threading.Thread:
    """Background heartbeat every HEARTBEAT_INTERVAL seconds."""

    def _loop():
        consecutive_failures = 0
        max_failures = int(os.getenv("HEARTBEAT_MAX_FAILURES", "5"))
        while state.get("running", True):
            try:
                client.send_heartbeat(
                    run_id=run_id,
                    agent_id=agent_id,
                    status=state.get("status", "IDLE"),
                    current_task_id=state.get("current_task_id"),
                    stats_json={
                        "tasks_completed": state.get("tasks_completed", 0),
                        "chains_completed": state.get("chains_completed", 0),
                        "steps_completed": state.get("steps_completed", 0),
                    },
                )
                if consecutive_failures > 0:
                    logger.info("Heartbeat recovered after %d failures", consecutive_failures)
                consecutive_failures = 0
            except Exception as exc:
                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    logger.error("Heartbeat failed %d+ times: %s", max_failures, exc)
                    state["should_exit"] = True
                    state["exit_reason"] = "heartbeat_failures"
                elif consecutive_failures >= 3:
                    logger.warning("Heartbeat failed %d times: %s", consecutive_failures, exc)
            time.sleep(HEARTBEAT_INTERVAL)

    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    return t


# ---------------------------------------------------------------------------
# Chain execution
# ---------------------------------------------------------------------------

def _execute_chain(
    executor: LocalExecutor,
    chain_name: str,
    chain: List[ChainStep],
    base_url: str,
    host: str,
    scope_domains: List[str],
) -> Dict[str, Any]:
    """Execute a full tool chain and return aggregated results.

    Returns dict with:
        chain_name, base_url, steps (list of step results),
        chain_context, overall_status
    """
    chain_context: Dict[str, Any] = {"base_url": base_url}
    step_results: List[Dict[str, Any]] = []
    any_success = False

    for i, step in enumerate(chain):
        logger.info(
            "Executing chain %s: step %d/%d %s",
            chain_name, i + 1, len(chain), step.cmd,
        )

        result = executor.execute_step(
            step=step,
            chain_context=chain_context,
            base_url=base_url,
            host=host,
            scope_domains=scope_domains,
        )

        step_results.append({
            "cmd": result.cmd,
            "status": result.status,
            "success": result.success,
            "stdout": result.stdout[:50000] if result.stdout else "",  # cap per-step
            "stderr": result.stderr[:10000] if result.stderr else "",
            "exit_code": result.exit_code,
            "execution_time_sec": result.execution_time_sec,
            "artifacts": result.artifacts,
            "error_message": result.error_message,
            "output_items": len(result.parsed_output) if isinstance(result.parsed_output, list) else 0,
        })

        if result.success:
            any_success = True

        # Abort chain on required step failure
        if not result.success and not step.optional:
            logger.warning(
                "Required step %s failed (%s), aborting chain %s",
                step.cmd, result.status, chain_name,
            )
            break

    overall_status = "SUCCESS" if any_success else "ERROR"

    return {
        "chain_name": chain_name,
        "base_url": base_url,
        "steps": step_results,
        "chain_context": {
            k: (v[:100] if isinstance(v, list) else v)
            for k, v in chain_context.items()
            if k != "base_url"
        },
        "overall_status": overall_status,
    }


# ---------------------------------------------------------------------------
# Legacy single-tool execution (fallback)
# ---------------------------------------------------------------------------

def _execute_single_tool(task: Dict[str, Any], client: ControlPlaneClient) -> Dict[str, Any]:
    """Execute a single CLI tool task (backward compat with unified agent)."""
    from apps.unified_agent_entrypoint import _execute_cli_tool

    task_id = str(task["id"])
    command_id = task.get("command_id")
    input_params = task.get("input_params", {})

    execution = {
        "id": task_id,
        "run_id": task.get("run_id", os.getenv("RUN_ID", "")),
        "tool_name": command_id or task.get("task_type", "unknown"),
        "input": input_params,
    }
    return _execute_cli_tool(execution, client)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main() -> None:
    run_id = os.getenv("RUN_ID")
    if not run_id:
        logger.error("RUN_ID environment variable is required")
        sys.exit(1)

    client = ControlPlaneClient()
    executor = LocalExecutor()
    agent_id = f"operator-{uuid.uuid4().hex[:8]}"
    logger.info("Operator agent %s started for run %s", agent_id, run_id)

    # Register
    try:
        client.register_agent_for_run(
            run_id=run_id,
            agent_id=agent_id,
            agent_metadata={
                "type": "operator_agent",
                "hostname": os.getenv("HOSTNAME", "unknown"),
                "version": "1.0",
                "capabilities": ["cli_tools", "tool_chains"],
            },
        )
        logger.info("Registered operator: %s", agent_id)
    except Exception as exc:
        logger.warning("Failed to register with swarm: %s", exc)

    agent_state: Dict[str, Any] = {
        "running": True,
        "status": "IDLE",
        "current_task_id": None,
        "tasks_completed": 0,
        "chains_completed": 0,
        "steps_completed": 0,
    }

    _start_heartbeat_thread(client, run_id, agent_id, agent_state)

    idle_since: Optional[float] = None

    while True:
        if agent_state.get("should_exit"):
            logger.warning("Exiting due to: %s", agent_state.get("exit_reason", "unknown"))
            break

        # 1. Try to claim an OPERATOR_CHAIN task first
        tasks = []
        try:
            tasks = client.claim_v2_tasks(
                run_id, agent_id, max_tasks=1,
                task_types=["OPERATOR_CHAIN"],
            )
        except Exception as exc:
            logger.warning("Failed to claim chain tasks: %s", exc)

        # 2. Fallback to single CLI-tool tasks (never claim BROWSE_OPERATOR — those
        #    need the unified agent which has BrowserAgentLoop + Playwright)
        if not tasks:
            try:
                tasks = client.claim_v2_tasks(
                    run_id, agent_id, max_tasks=1,
                    task_types=["SCAN_WEB"],
                )
            except Exception as exc:
                logger.warning("Failed to claim fallback tasks: %s", exc)
                time.sleep(POLL_INTERVAL)
                continue

        if not tasks:
            # Check run status
            try:
                run = client.get_run(run_id)
                run_status = run.get("status", "").upper()
                if run_status not in ("QUEUED", "RUNNING"):
                    logger.info("Run %s is %s, operator exiting", run_id, run_status)
                    break
            except Exception:
                pass

            agent_state["status"] = "IDLE"
            agent_state["current_task_id"] = None
            if idle_since is None:
                idle_since = time.time()
            elif time.time() - idle_since > IDLE_TIMEOUT:
                logger.info("Idle timeout (%ds), operator exiting", IDLE_TIMEOUT)
                break

            time.sleep(POLL_INTERVAL)
            continue

        # Reset idle timer
        idle_since = None
        task = tasks[0]
        task_id = str(task["id"])
        task_type = task.get("task_type", "unknown")
        input_params = task.get("input_params", {})

        agent_state["status"] = "WORKING"
        agent_state["current_task_id"] = task_id

        if task_type == "OPERATOR_CHAIN":
            # ---- Chain execution ----
            chain_name = input_params.get("chain", "")
            chain = CHAINS.get(chain_name)
            if not chain:
                logger.error("Unknown chain: %s", chain_name)
                try:
                    client.complete_v2_task(
                        run_id=run_id, task_id=task_id,
                        status="ERROR",
                        error_message=f"Unknown chain: {chain_name}",
                    )
                except Exception:
                    pass
                agent_state["tasks_completed"] += 1
                continue

            base_url = input_params.get("base_url", "")
            scope_domains = input_params.get("scope_domains", [])
            host = base_url.split("://")[-1].split("/")[0].split(":")[0] if base_url else ""

            logger.info(
                "Executing chain %s (%d steps) against %s",
                chain_name, len(chain), base_url,
            )

            chain_result = _execute_chain(
                executor=executor,
                chain_name=chain_name,
                chain=chain,
                base_url=base_url,
                host=host,
                scope_domains=scope_domains,
            )

            # Report aggregated results
            try:
                client.complete_v2_task(
                    run_id=run_id,
                    task_id=task_id,
                    status=chain_result["overall_status"],
                    output=chain_result,
                )
                logger.info(
                    "Chain %s completed: %s (%d steps)",
                    chain_name, chain_result["overall_status"],
                    len(chain_result["steps"]),
                )
            except Exception as exc:
                logger.error("Failed to report chain completion: %s", exc)

            agent_state["chains_completed"] += 1
            agent_state["steps_completed"] += len(chain_result["steps"])

        else:
            # ---- Single tool execution (fallback) ----
            command_id = task.get("command_id", task_type)
            logger.info("Executing single tool: %s (task %s)", command_id, task_id)

            result = _execute_single_tool(task, client)

            try:
                client.complete_v2_task(
                    run_id=run_id,
                    task_id=task_id,
                    status=result.get("status", "ERROR"),
                    output=result.get("output"),
                    error_message=result.get("error_detail"),
                )
                logger.info("Single tool %s → %s", command_id, result.get("status"))
            except Exception as exc:
                logger.error("Failed to report task completion: %s", exc)

        agent_state["tasks_completed"] += 1

    # Cleanup
    agent_state["running"] = False
    agent_state["status"] = "STOPPED"
    try:
        client.send_heartbeat(run_id=run_id, agent_id=agent_id, status="STOPPED")
    except Exception:
        pass
    logger.info("Operator agent exiting for run %s", run_id)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("Operator agent interrupted")
    except Exception as exc:
        logger.error("Operator agent crashed: %s", exc, exc_info=True)
        sys.exit(1)
