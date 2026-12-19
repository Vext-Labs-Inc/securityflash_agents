"""
httpx tool wrapper - containerized execution.

Safe execution:
- Only GET/POST methods
- Containerized with hardened Docker flags
- Output captured to /work and capped
"""
from typing import Dict, Any, List
from apps.workers.container_runner import run_tool_container
from apps.workers.tool_registry import get_tool_spec, validate_tool_arguments


def run_httpx_safe(
    arguments: List[str],
    target: str,
    timeout_sec: int = 30,
    execution_id: str | None = None,
) -> Dict[str, Any]:
    """
    Execute httpx with safety constraints.

    MUST-FIX D: Resource limits
    - Timeout: 30s (kills runaway processes)
    - Output cap: 50KB (prevents memory exhaustion)
    - No shell=True (prevents injection)

    Args:
        arguments: httpx command arguments
        target: Target URL
        timeout_sec: Timeout in seconds (default 30)

    Returns:
        Execution result dict with status, stdout, stderr, returncode
    """
    # Validate method (only GET/POST allowed)
    method = "GET"  # Default
    if "-m" in arguments or "--method" in arguments or "-method" in arguments:
        try:
            if "-m" in arguments:
                method_idx = arguments.index("-m")
            elif "--method" in arguments:
                method_idx = arguments.index("--method")
            else:
                method_idx = arguments.index("-method")
            method = arguments[method_idx + 1].upper()
        except (IndexError, ValueError):
            pass

    if method not in ["GET", "POST"]:
        return {
            "status": "FAILED",
            "reason": f"Method {method} not allowed (only GET/POST)",
            "stdout": "",
            "stderr": f"Rejected: method {method} not in allowlist",
            "returncode": -1
        }

    allowed, reason = validate_tool_arguments("httpx", arguments)
    if not allowed:
        return {
            "status": "FAILED",
            "reason": reason,
            "stdout": "",
            "stderr": reason,
            "returncode": -1,
        }

    # Build command
    cmd_args = ["httpx"] + arguments

    # Ensure target is included
    if target not in cmd_args:
        cmd_args.append(target)

    tool_spec = get_tool_spec("httpx")
    if not tool_spec:
        return {
            "status": "FAILED",
            "reason": "httpx tool spec missing",
            "stdout": "",
            "stderr": "Tool registry missing httpx",
            "returncode": -1,
        }

    result = run_tool_container(
        execution_id=execution_id or "httpx-unknown",
        tool_name="httpx",
        image=tool_spec.image_tag,
        args=cmd_args[1:],
        timeout_sec=min(timeout_sec, tool_spec.max_runtime_sec),
        cpu=1.0,
        mem="512m",
        target=target,
        output_cap_kb=tool_spec.output_cap_kb,
    )
    result["command_args"] = cmd_args
    result["execution_id"] = execution_id
    return result
