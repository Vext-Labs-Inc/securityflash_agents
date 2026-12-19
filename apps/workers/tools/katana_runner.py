"""
katana tool wrapper - containerized execution.
"""
from typing import Dict, Any, List
from apps.workers.container_runner import run_tool_container
from apps.workers.tool_registry import get_tool_spec, validate_tool_arguments


def run_katana_safe(
    arguments: List[str],
    target: str,
    timeout_sec: int = 180,
    execution_id: str | None = None,
) -> Dict[str, Any]:
    allowed, reason = validate_tool_arguments("katana", arguments)
    if not allowed:
        return {
            "status": "FAILED",
            "reason": reason,
            "stdout": "",
            "stderr": reason,
            "returncode": -1,
        }

    tool_spec = get_tool_spec("katana")
    if not tool_spec:
        return {
            "status": "FAILED",
            "reason": "katana tool spec missing",
            "stdout": "",
            "stderr": "Tool registry missing katana",
            "returncode": -1,
        }

    cmd_args = ["katana", "-u", target] + arguments
    if "-o" in cmd_args:
        o_index = cmd_args.index("-o")
        del cmd_args[o_index: o_index + 2]
    cmd_args.extend(["-o", "/work/katana.txt"])

    result = run_tool_container(
        execution_id=execution_id or "katana-unknown",
        tool_name="katana",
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
