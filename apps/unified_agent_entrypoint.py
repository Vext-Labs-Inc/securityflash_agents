"""
Unified Agent Pod Entrypoint.
# Build trigger: 2026-02-07 v2 - Fix BROWSE_OPERATOR task type handling

Long-running agent pod that polls for REQUESTED ToolExecutions,
executes them (CLI tools via subprocess OR browser actions via Playwright),
and reports results back to the control plane.

One pod per run. Stays alive until the run is finalized or idle timeout.
"""
import asyncio
import logging
import os
import sys
import time
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from apps.clients.control_plane_client import ControlPlaneClient
from apps.agentic_orchestrator.tool_registry import get_tool_contract
from apps.agentic_orchestrator.command_registry import (
    COMMAND_CONTRACTS,
    get_command,
    RunnerType,
)
from apps.agentic_orchestrator.redaction import redact_message, redact_meta
from apps.agents.session_events_client import create_session_client

# Training data capture (fire-and-forget, best-effort)
_training_client = None

def _get_training_client():
    """Lazy-init TrainingDataClient from env vars."""
    global _training_client
    if _training_client is not None:
        return _training_client
    base_url = os.getenv("CONTROL_PLANE_INTERNAL_URL", "")
    token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
    if not base_url or not token:
        return None
    try:
        from apps.agentic_orchestrator.training_capture import TrainingDataClient
        _training_client = TrainingDataClient(base_url=base_url, internal_token=token)
        return _training_client
    except Exception as exc:
        logger.debug("Training capture not available: %s", exc)
        return None

# Mapping from command_id to actual CLI runner name
# Commands use semantic names (web.crawl) while runners use tool names (katana)
COMMAND_TO_RUNNER = {
    # Web scanning
    "web.crawl": "katana",
    "web.dast_scan": "nuclei",
    "web.directory_brute": "gobuster",
    "web.param_discovery": "arjun",
    "web.js_endpoints": "linkfinder",
    # API testing
    "api.endpoint_probe": "httpx",
    "api.fuzz": "ffuf",
    "api.route_brute": "kiterunner",
    # HTTP aliases (LLM often generates these instead of api.endpoint_probe)
    "http.probe": "httpx",
    "http.get": "httpx",
    "http.post": "httpx",
    "http.post_file_upload": "httpx",
    # DNS/Subdomain
    "dns.subdomain_enum": "subfinder",
    "dns.resolve": "dnsx",
    # Port scanning
    "network.port_scan": "nmap",
    "network.fast_scan": "naabu",
    # SSL/TLS
    "ssl.analyze": "sslyze",
    "ssl.test": "testssl",
    # Vulnerability specific
    "vuln.sqli": "sqlmap",
    "vuln.wordpress": "wpscan",
    "vuln.xss": "dalfox",
    "vuln.cmdi": "commix",
    "vuln.crlf": "crlfuzz",
    "vuln.jwt": "jwt_tool",
    # SAST / code analysis
    "sast.semgrep": "semgrep",
    "sast.bandit": "bandit",
    # Secret detection
    "secret.trufflehog": "trufflehog",
    "secret.js_secrets": "secretfinder",
    # Supply chain scanning
    "supply_chain.trivy": "trivy",
    # Kali-image tools (only available on Kali agents)
    "exploit.metasploit": "metasploit",
    "capture.tshark": "tshark",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("unified_agent")

POLL_INTERVAL = float(os.getenv("AGENT_POLL_INTERVAL_SEC", "2"))
IDLE_TIMEOUT = int(os.getenv("AGENT_IDLE_TIMEOUT_SEC", "120"))
HEARTBEAT_INTERVAL = 10  # seconds


def _start_heartbeat_thread(client: ControlPlaneClient, run_id: str, agent_id: str, state: Dict[str, Any]) -> threading.Thread:
    """Background thread that sends heartbeats every HEARTBEAT_INTERVAL seconds.

    Implements escalation:
    - 1-2 failures: debug log only
    - 3-4 failures: warning log
    - 5+ failures: error log + trigger agent exit
    """
    def _heartbeat_loop():
        consecutive_failures = 0
        max_failures_before_exit = int(os.getenv("HEARTBEAT_MAX_FAILURES", "5"))

        while state.get("running", True):
            try:
                client.send_heartbeat(
                    run_id=run_id,
                    agent_id=agent_id,
                    status=state.get("status", "IDLE"),
                    current_task_id=state.get("current_task_id"),
                    stats_json={
                        "tasks_completed": state.get("tasks_completed", 0),
                        "tasks_succeeded": state.get("tasks_succeeded", 0),
                        "tasks_failed": state.get("tasks_failed", 0),
                    },
                )
                # Reset on success
                if consecutive_failures > 0:
                    logger.info("Heartbeat recovered after %d failures", consecutive_failures)
                consecutive_failures = 0
            except Exception as exc:
                consecutive_failures += 1
                if consecutive_failures >= max_failures_before_exit:
                    logger.error(
                        "Heartbeat failed %d+ times, agent may be orphaned: %s",
                        max_failures_before_exit, exc
                    )
                    # Signal main loop to exit - agent is likely orphaned
                    state["should_exit"] = True
                    state["exit_reason"] = "heartbeat_failures"
                elif consecutive_failures >= 3:
                    logger.warning(
                        "Heartbeat failed %d times (will exit at %d): %s",
                        consecutive_failures, max_failures_before_exit, exc
                    )
                else:
                    logger.debug("Heartbeat failed (%d): %s", consecutive_failures, exc)
            time.sleep(HEARTBEAT_INTERVAL)

    t = threading.Thread(target=_heartbeat_loop, daemon=True)
    t.start()
    return t


def _execute_cli_tool(execution: Dict[str, Any], client: ControlPlaneClient) -> Dict[str, Any]:
    """Execute a CLI tool via the existing runner framework.

    Supports both:
    - New command registry (web.crawl, aws.inventory, etc.)
    - Legacy tool registry (httpx, nuclei, etc.)
    """
    from apps.workers.runners.runner_factory import RunnerFactory

    tool_name = execution["tool_name"]
    tool_input = execution.get("input") or {}
    run_id = execution["run_id"]
    execution_id = str(execution["id"])

    # Try command registry first (new SwarmManager commands)
    command_contract = get_command(tool_name)
    if command_contract:
        # Validate input using command contract
        valid, reason = command_contract.validate_input(tool_input)
        if not valid:
            return {
                "status": "BLOCKED",
                "error_detail": reason,
                "ended_at": datetime.now(timezone.utc).isoformat(),
            }

        # Map command to actual runner
        runner_name = COMMAND_TO_RUNNER.get(tool_name)
        if not runner_name:
            return {
                "status": "BLOCKED",
                "error_detail": f"No runner mapping for command: {tool_name}",
                "ended_at": datetime.now(timezone.utc).isoformat(),
            }

        runner = RunnerFactory.get_runner(runner_name)
        if not runner:
            return {
                "status": "ERROR",
                "error_detail": f"Runner not available: {runner_name}",
                "ended_at": datetime.now(timezone.utc).isoformat(),
            }

        # Build runner input using command contract
        runner_input = command_contract.build_runner_input(tool_input)
        logger.info("Executing command %s via runner %s", tool_name, runner_name)

    else:
        # Fall back to legacy tool registry
        tool_contract = get_tool_contract(tool_name)
        if not tool_contract:
            return {
                "status": "BLOCKED",
                "error_detail": f"Unknown command/tool: {tool_name}",
                "ended_at": datetime.now(timezone.utc).isoformat(),
            }

        valid, reason = tool_contract.validate_input(tool_input)
        if not valid:
            return {
                "status": "BLOCKED",
                "error_detail": reason,
                "ended_at": datetime.now(timezone.utc).isoformat(),
            }

        runner = RunnerFactory.get_runner(tool_contract.runner)
        if not runner:
            return {
                "status": "ERROR",
                "error_detail": f"Runner not available: {tool_contract.runner}",
                "ended_at": datetime.now(timezone.utc).isoformat(),
            }

        runner_input = tool_contract.build_runner_input(tool_input)
        logger.info("Executing legacy tool %s", tool_name)

    # Emit session events for UI
    session_client = create_session_client(run_id=run_id, execution_id=execution_id)
    session_client.emit_session_start(session_type="tool", tool_name=tool_name, execution_id=execution_id)

    started_at = datetime.now(timezone.utc)
    result = runner.run(runner_input)
    ended_at = datetime.now(timezone.utc)
    duration_ms = int((ended_at - started_at).total_seconds() * 1000)

    session_client.emit_terminal(
        output=result.stdout or result.stderr or f"{tool_name} completed",
        command=tool_name,
        exit_code=result.exit_code,
    )
    session_client.emit_session_end(
        reason="tool_complete" if result.success else "tool_error",
        final_status="SUCCESS" if result.success else "ERROR",
    )

    output = redact_meta({
        "stdout": result.stdout,
        "stderr": result.stderr,
        "exit_code": result.exit_code,
        "execution_time_sec": result.execution_time_sec,
    })

    status = "SUCCESS" if result.success else "ERROR"
    if result.exit_code == 124 or (result.error_message and "timeout" in result.error_message.lower()):
        status = "TIMEOUT"

    log_lines = (result.stdout or "").splitlines()[:50]

    # Training data capture: log tool execution decision
    tc = _get_training_client()
    if tc:
        try:
            has_findings = bool(result.stdout and any(
                kw in result.stdout.lower() for kw in ["vulnerability", "finding", "critical", "high", "cve-"]
            ))
            tc.log_decision(
                run_id=run_id,
                chosen_tool=tool_name,
                tool_arguments=tool_input,
                reasoning=f"CLI tool execution: {tool_name}",
                state_snapshot={
                    "exit_code": result.exit_code,
                    "duration_ms": duration_ms,
                    "status": status,
                    "stdout_lines": len((result.stdout or "").splitlines()),
                },
                confidence=1.0 if status == "SUCCESS" else 0.0,
            )
        except Exception:
            pass  # Fire-and-forget

    return {
        "status": status,
        "output": output,
        "error_detail": result.error_message,
        "ended_at": ended_at.isoformat(),
        "duration_ms": duration_ms,
        "log_lines": log_lines,
    }


def _execute_browser_agent(execution: Dict[str, Any], client: ControlPlaneClient) -> Dict[str, Any]:
    """Execute an autonomous browser agent action."""
    tool_input = execution.get("input") or {}
    goal = tool_input.get("goal", "Security assessment")
    start_url = tool_input.get("start_url", "")
    max_iterations = tool_input.get("max_iterations")
    run_id = execution["run_id"]
    execution_id = str(execution["id"])

    if not start_url:
        return {
            "status": "BLOCKED",
            "error_detail": "browser_agent requires start_url",
            "ended_at": datetime.now(timezone.utc).isoformat(),
        }

    # Get scope: prefer scope from input_params (set by SwarmManager), fall back to run object
    scope = tool_input.get("scope") or {}
    if not scope:
        try:
            run = client.get_run(run_id)
            scope = run.get("scope") or {}
        except Exception:
            scope = {}
    # Last resort: derive scope from start_url domain
    if not scope:
        from urllib.parse import urlparse
        parsed = urlparse(start_url)
        if parsed.hostname:
            scope = {"allowed_domains": [parsed.hostname]}

    # Initialize LLM for browser reasoning
    try:
        from apps.llm.provider_factory import LLMProviderFactory
        llm = LLMProviderFactory.create_provider()
    except Exception as exc:
        return {
            "status": "ERROR",
            "error_detail": f"Failed to initialize LLM for browser agent: {exc}",
            "ended_at": datetime.now(timezone.utc).isoformat(),
        }

    from apps.unified_agent.browser_loop import BrowserAgentLoop

    session_client = create_session_client(run_id=run_id, execution_id=execution_id)
    session_client.emit_session_start(session_type="browser", tool_name="browser_agent", execution_id=execution_id)

    started_at = datetime.now(timezone.utc)

    loop = BrowserAgentLoop(
        llm=llm,
        client=client,
        run_id=run_id,
        execution_id=execution_id,
        scope=scope,
        session_client=session_client,
    )

    # Run async browser loop (pass playbook + findings context for training loop)
    playbook = tool_input.get("playbook")
    findings_context = tool_input.get("findings_context")
    result = asyncio.run(loop.run(goal=goal, start_url=start_url,
                                   max_iterations=max_iterations,
                                   playbook=playbook,
                                   findings_context=findings_context))

    ended_at = datetime.now(timezone.utc)
    duration_ms = int((ended_at - started_at).total_seconds() * 1000)

    status = result.get("status", "ERROR")
    session_client.emit_session_end(
        reason="browser_complete" if status == "SUCCESS" else "browser_error",
        final_status=status,
    )

    # Training data capture: log browser agent session
    tc = _get_training_client()
    if tc:
        try:
            browser_findings = result.get("findings", [])
            tc.log_decision(
                run_id=run_id,
                chosen_tool="browser_agent",
                tool_arguments={"goal": goal[:500], "start_url": start_url, "max_iterations": max_iterations},
                reasoning=f"Browser agent session: {result.get('iterations', 0)} iterations, {len(browser_findings)} findings",
                state_snapshot={
                    "status": status,
                    "duration_ms": duration_ms,
                    "iterations": result.get("iterations", 0),
                    "screenshots": result.get("screenshots_count", 0),
                    "findings_count": len(browser_findings),
                },
                confidence=1.0 if browser_findings else 0.5,
            )
        except Exception:
            pass  # Fire-and-forget

    return {
        "status": status,
        "output": {
            "findings": result.get("findings", []),
            "screenshots_count": result.get("screenshots_count", 0),
            "iterations": result.get("iterations", 0),
            "action_history": result.get("action_history", []),
            "final_url": result.get("final_url", ""),
        },
        "error_detail": result.get("error_detail"),
        "ended_at": ended_at.isoformat(),
        "duration_ms": duration_ms,
    }


def main() -> None:
    run_id = os.getenv("RUN_ID")
    if not run_id:
        logger.error("RUN_ID environment variable is required")
        sys.exit(1)

    client = ControlPlaneClient()
    agent_id = f"unified-{uuid.uuid4().hex[:8]}"
    specialization_id = os.getenv("SPECIALIZATION_ID", "")
    logger.info(
        "Unified agent %s started for run %s [spec=%s]",
        agent_id, run_id, specialization_id or "base",
    )

    # Register with the swarm system so the UI can see us
    try:
        metadata = {
            "type": "unified_agent",
            "hostname": os.getenv("HOSTNAME", "unknown"),
            "version": "2.2",
            "capabilities": ["cli_tools", "browser_agent"],
        }
        run_profile = os.getenv("RUN_PROFILE", "").strip()
        stack_id = os.getenv("CTF_STACK_ID", "").strip()
        if run_profile:
            metadata["run_profile"] = run_profile
        if stack_id:
            metadata["stack_id"] = stack_id
        if specialization_id:
            metadata["specialization_id"] = specialization_id
            # Resolve division from taxonomy (best-effort)
            try:
                from apps.unified_agent.division_taxonomy import get_specialization
                spec = get_specialization(specialization_id)
                if spec:
                    metadata["division"] = spec.division.value
            except Exception:
                pass

        client.register_agent_for_run(
            run_id=run_id,
            agent_id=agent_id,
            agent_metadata=metadata,
        )
        logger.info("Registered as attacker: %s [spec=%s]", agent_id, specialization_id or "base")
    except Exception as exc:
        logger.warning("Failed to register with swarm: %s", exc)

    # Shared state for heartbeat thread
    agent_state: Dict[str, Any] = {
        "running": True,
        "status": "IDLE",
        "current_task_id": None,
        "tasks_completed": 0,
        "tasks_succeeded": 0,
        "tasks_failed": 0,
    }

    # Start heartbeat background thread
    _start_heartbeat_thread(client, run_id, agent_id, agent_state)

    idle_since: Optional[float] = None

    # Check if we should use V2 tasks (SwarmManager mode)
    use_v2_tasks = os.getenv("USE_V2_TASKS", "true").lower() in ("true", "1", "yes")
    logger.info("Using V2 tasks (swarm_tasks_v2): %s", use_v2_tasks)

    while True:
        # Check if heartbeat thread signaled us to exit
        if agent_state.get("should_exit"):
            logger.warning("Agent exiting due to: %s", agent_state.get("exit_reason", "unknown"))
            break

        # Poll for tasks - use V2 or legacy based on env
        try:
            if use_v2_tasks:
                # SwarmManager mode: claim V2 tasks
                # Only claim types we can handle — OPERATOR_CHAIN tasks
                # are for operator_agent pods (tool chain execution).
                tasks = client.claim_v2_tasks(
                    run_id, agent_id, max_tasks=1,
                    task_types=["SCAN_WEB", "SCAN_API", "SCAN_CLOUD", "BROWSE_OPERATOR", "BROWSER"],
                )
            else:
                # Legacy mode: poll tool_executions
                tasks = client.get_pending_executions(run_id)
        except Exception as exc:
            logger.warning("Failed to poll for tasks: %s", exc)
            time.sleep(POLL_INTERVAL)
            continue

        if not tasks:
            # Check if run is still active
            try:
                run = client.get_run(run_id)
                run_status = run.get("status", "").upper()
                if run_status not in ("QUEUED", "RUNNING"):
                    logger.info("Run %s is %s, agent exiting", run_id, run_status)
                    break
            except Exception as exc:
                logger.warning("Failed to check run status: %s", exc)

            # Track idle time
            agent_state["status"] = "IDLE"
            agent_state["current_task_id"] = None
            if idle_since is None:
                idle_since = time.time()
            elif time.time() - idle_since > IDLE_TIMEOUT:
                logger.info("Idle timeout (%ds) reached, agent exiting", IDLE_TIMEOUT)
                break

            time.sleep(POLL_INTERVAL)
            continue

        # Reset idle timer
        idle_since = None

        for task in tasks:
            if use_v2_tasks:
                # V2 task format
                task_id = str(task["id"])
                task_type = task.get("task_type", "unknown")
                command_id = task.get("command_id")
                input_params = task.get("input_params", {})

                logger.info("Executing V2 task: %s (id=%s, type=%s)", command_id or task_type, task_id, task_type)

                # Update agent state
                agent_state["status"] = "WORKING"
                agent_state["current_task_id"] = task_id

                # Execute based on task type
                if task_type == "OPERATOR_CHAIN":
                    # Chain tasks must be handled by operator_agent pods — skip
                    logger.warning("Unified agent cannot execute OPERATOR_CHAIN task %s — skipping", task_id)
                    result = {
                        "status": "ERROR",
                        "error_detail": "OPERATOR_CHAIN tasks require operator_agent pod",
                    }
                elif task_type in ("BROWSER", "BROWSE_OPERATOR"):
                    # Browser task - includes both BROWSER and BROWSE_OPERATOR types
                    logger.info("BROWSE_OPERATOR input_params keys=%s start_url=%s",
                                list(input_params.keys()) if input_params else "NONE",
                                input_params.get("start_url", "MISSING") if input_params else "NONE")
                    execution = {
                        "id": task_id,
                        "run_id": run_id,
                        "tool_name": "browser_agent",
                        "input": input_params,
                    }
                    result = _execute_browser_agent(execution, client)
                else:
                    # CLI tool task
                    execution = {
                        "id": task_id,
                        "run_id": run_id,
                        "tool_name": command_id or task_type,
                        "input": input_params,
                    }
                    result = _execute_cli_tool(execution, client)

                # Report completion via V2 API
                try:
                    client.complete_v2_task(
                        run_id=run_id,
                        task_id=task_id,
                        status=result.get("status", "ERROR"),
                        output=result.get("output"),
                        error_message=result.get("error_detail"),
                    )
                    logger.info("Completed V2 task: %s → %s", task_id, result.get("status"))
                except Exception as exc:
                    logger.error("Failed to report V2 task completion for %s: %s", task_id, exc)

            else:
                # Legacy tool_execution format
                execution_id = str(task["id"])
                tool_name = task["tool_name"]

                logger.info("Executing: %s (id=%s)", tool_name, execution_id)

                # Update agent state for UI
                agent_state["status"] = "WORKING"
                agent_state["current_task_id"] = execution_id

                # Claim execution
                try:
                    client.start_tool_execution(execution_id, {
                        "started_at": datetime.now(timezone.utc).isoformat(),
                    })
                except Exception as exc:
                    logger.warning("Failed to claim execution %s: %s", execution_id, exc)
                    continue

                # Execute
                if tool_name == "browser_agent":
                    result = _execute_browser_agent(task, client)
                else:
                    result = _execute_cli_tool(task, client)

                # Report completion
                try:
                    client.complete_tool_execution(execution_id, result)
                    logger.info("Completed: %s → %s", tool_name, result.get("status"))
                except Exception as exc:
                    logger.error("Failed to report completion for %s: %s", execution_id, exc)

            # Update stats
            agent_state["tasks_completed"] += 1
            if result.get("status") == "SUCCESS":
                agent_state["tasks_succeeded"] += 1
            else:
                agent_state["tasks_failed"] += 1

    # Cleanup
    agent_state["running"] = False
    agent_state["status"] = "STOPPED"
    try:
        client.send_heartbeat(run_id=run_id, agent_id=agent_id, status="STOPPED")
    except Exception:
        pass
    logger.info("Unified agent exiting for run %s", run_id)


if __name__ == "__main__":
    main()
