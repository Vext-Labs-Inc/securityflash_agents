"""
nmap tool wrapper - containerized execution.

Safe execution:
- Only safe flags allowed (-sV, -O, -p, -A, -Pn)
- Containerized with hardened Docker flags
- Greppable output forced to /work
"""
from typing import Dict, Any, List
from apps.workers.container_runner import run_tool_container
from apps.workers.tool_registry import get_tool_spec, validate_tool_arguments


def run_nmap_safe(
    arguments: List[str],
    target: str,
    timeout_sec: int = 30,
    execution_id: str | None = None,
) -> Dict[str, Any]:
    """
    Execute nmap with safety constraints.

    MUST-FIX D: Resource limits
    - Timeout: 30s (kills runaway scans)
    - Output cap: 50KB (prevents memory exhaustion)
    - Flag whitelist: Only safe reconnaissance flags
    - No shell=True (prevents injection)

    Args:
        arguments: nmap command arguments
        target: Target to scan
        timeout_sec: Timeout in seconds (default 30)

    Returns:
        Execution result dict with status, stdout, stderr, returncode
    """
    allowed, reason = validate_tool_arguments("nmap", arguments)
    if not allowed:
        return {
            "status": "FAILED",
            "reason": reason,
            "stdout": "",
            "stderr": reason,
            "returncode": -1,
        }

    # Build command
    cmd_args = ["nmap"] + arguments

    # Ensure target is included
    if target not in cmd_args:
        cmd_args.append(target)

    # Force greppable output to /work
    if "-oG" in cmd_args:
        og_index = cmd_args.index("-oG")
        del cmd_args[og_index: og_index + 2]
    cmd_args.extend(["-oG", "/work/nmap.gnmap"])

    tool_spec = get_tool_spec("nmap")
    if not tool_spec:
        return {
            "status": "FAILED",
            "reason": "nmap tool spec missing",
            "stdout": "",
            "stderr": "Tool registry missing nmap",
            "returncode": -1,
        }

    result = run_tool_container(
        execution_id=execution_id or "nmap-unknown",
        tool_name="nmap",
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
