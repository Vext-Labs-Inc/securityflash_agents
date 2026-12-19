"""
ffuf tool wrapper - containerized execution.
"""
from typing import Dict, Any, List
from apps.workers.container_runner import run_tool_container
from apps.workers.tool_registry import get_tool_spec, validate_tool_arguments


def run_ffuf_safe(
    arguments: List[str],
    target: str,
    timeout_sec: int = 180,
    execution_id: str | None = None,
) -> Dict[str, Any]:
    allowed, reason = validate_tool_arguments("ffuf", arguments)
    if not allowed:
        return {
            "status": "FAILED",
            "reason": reason,
            "stdout": "",
            "stderr": reason,
            "returncode": -1,
        }

    tool_spec = get_tool_spec("ffuf")
    if not tool_spec:
        return {
            "status": "FAILED",
            "reason": "ffuf tool spec missing",
            "stdout": "",
            "stderr": "Tool registry missing ffuf",
            "returncode": -1,
        }

    cmd_args = ["ffuf", "-u", target] + arguments
    if "-o" in cmd_args:
        o_index = cmd_args.index("-o")
        del cmd_args[o_index: o_index + 2]
    if "-of" in cmd_args:
        of_index = cmd_args.index("-of")
        del cmd_args[of_index: of_index + 2]

    if "-w" not in cmd_args:
        cmd_args.extend(["-w", "/opt/wordlists/common.txt"])

    cmd_args.extend(["-o", "/work/ffuf.json", "-of", "json"])

    result = run_tool_container(
        execution_id=execution_id or "ffuf-unknown",
        tool_name="ffuf",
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
