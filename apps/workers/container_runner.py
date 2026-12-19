"""
Containerized tool execution for SecurityFlash workers.

Each execution runs inside an ephemeral, hardened Docker container with a
dedicated work directory mounted at /work. Standard output and error are
captured to files inside the work directory for evidence collection.
"""
from __future__ import annotations

import hashlib
import logging
import os
import shutil
import subprocess
from datetime import datetime
from typing import Dict, Any, List, Optional


WORK_BASE_DIR = "/tmp/securityflash/work"
DEFAULT_PIDS_LIMIT = 256

logger = logging.getLogger("container_runner")


def _sha256_file(path: str) -> str:
    sha256 = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def _collect_artifacts(workdir: str, exclude: Optional[set[str]] = None) -> List[Dict[str, str]]:
    artifacts: List[Dict[str, str]] = []
    exclusions = exclude or set()
    for root, _, files in os.walk(workdir):
        for filename in files:
            if filename in exclusions or filename.startswith("."):
                continue
            path = os.path.join(root, filename)
            if not os.path.isfile(path):
                continue
            artifacts.append({"path": path, "sha256": _sha256_file(path)})
    return artifacts


def _parse_tool_version(stdout_text: str) -> Optional[str]:
    for line in stdout_text.splitlines():
        if line.startswith("tool_version="):
            return line.split("=", 1)[1].strip()
    return None


def _check_docker_available() -> Optional[str]:
    if shutil.which("docker") is None:
        return "Docker CLI not found. Install Docker Desktop and ensure `docker` is in PATH."
    try:
        subprocess.run(
            ["docker", "info"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=5,
        )
    except Exception as exc:  # noqa: BLE001
        return f"Docker daemon unavailable: {exc}"
    return None


def _inspect_image_digest(image: str) -> Optional[str]:
    try:
        result = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", image],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            text=True,
        )
    except Exception:  # noqa: BLE001
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def run_tool_container(
    *,
    execution_id: str,
    tool_name: str,
    image: str,
    args: List[str],
    timeout_sec: int,
    cpu: float,
    mem: str,
    target: str,
    output_cap_kb: int,
    workdir: Optional[str] = None,
    pids_limit: int = DEFAULT_PIDS_LIMIT,
) -> Dict[str, Any]:
    """
    Execute a tool inside a hardened Docker container.

    Returns:
        Dict with status, stdout, stderr, returncode, artifacts, meta
    """
    docker_error = _check_docker_available()
    if docker_error:
        return {
            "status": "FAILED",
            "reason": docker_error,
            "stdout": "",
            "stderr": docker_error,
            "returncode": -1,
            "artifacts": [],
            "meta": {},
        }

    image_digest = _inspect_image_digest(image)
    if not image_digest:
        reason = (
            f"Tool image {image} not found. "
            "Run securityflash/scripts/build_tool_images.sh to build local images."
        )
        return {
            "status": "FAILED",
            "reason": reason,
            "stdout": "",
            "stderr": reason,
            "returncode": -1,
            "artifacts": [],
            "meta": {},
        }

    default_workdir = os.path.join(WORK_BASE_DIR, execution_id)
    if workdir and workdir != default_workdir:
        logger.warning(
            "Ignoring custom workdir; enforcing standard execution path",
            extra={"execution_id": execution_id, "workdir": workdir},
        )
    execution_workdir = default_workdir
    os.makedirs(execution_workdir, exist_ok=True)

    stdout_path = os.path.join(execution_workdir, "stdout.txt")
    stderr_path = os.path.join(execution_workdir, "stderr.txt")
    cid_path = os.path.join(execution_workdir, "container.cid")

    container_name = f"sf_{tool_name}_{execution_id}"
    start_time = datetime.utcnow()
    logger.info(
        "Starting container execution",
        extra={
            "execution_id": execution_id,
            "tool": tool_name,
            "image": image,
            "container_name": container_name,
            "args": args,
            "start_time": start_time.isoformat(),
        },
    )

    docker_cmd = [
        "docker",
        "run",
        "--rm",
        "--name",
        container_name,
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit",
        str(pids_limit),
        "--cpus",
        str(cpu),
        "--memory",
        mem,
        "--workdir",
        "/work",
        "--mount",
        f"type=bind,src={execution_workdir},dst=/work",
        "--env",
        "HOME=/work",
        "--cidfile",
        cid_path,
        image,
    ] + args

    returncode = -1
    status = "FAILED"
    reason = None
    try:
        with open(stdout_path, "wb") as stdout_handle, open(stderr_path, "wb") as stderr_handle:
            result = subprocess.run(
                docker_cmd,
                stdout=stdout_handle,
                stderr=stderr_handle,
                check=False,
                timeout=timeout_sec,
            )
            returncode = result.returncode
            status = "EXECUTED" if returncode == 0 else "FAILED"
    except subprocess.TimeoutExpired:
        reason = f"Command exceeded {timeout_sec}s timeout"
        status = "FAILED"
        returncode = -1
        subprocess.run(["docker", "rm", "-f", container_name], check=False)
    except Exception as exc:  # noqa: BLE001
        reason = f"Execution error: {exc}"
        status = "FAILED"
        returncode = -1

    container_id = None
    if os.path.exists(cid_path):
        with open(cid_path, "r", encoding="utf-8") as handle:
            container_id = handle.read().strip()
        os.remove(cid_path)

    stdout_text = ""
    stderr_text = ""
    if os.path.exists(stdout_path):
        with open(stdout_path, "r", encoding="utf-8", errors="ignore") as handle:
            stdout_text = handle.read()
    if os.path.exists(stderr_path):
        with open(stderr_path, "r", encoding="utf-8", errors="ignore") as handle:
            stderr_text = handle.read()

    output_cap = output_cap_kb * 1024
    stdout_text = stdout_text[:output_cap]
    stderr_text = stderr_text[: min(output_cap, 5 * 1024)]

    tool_version = _parse_tool_version(stdout_text)
    artifacts = _collect_artifacts(execution_workdir, exclude={"container.cid"})
    end_time = datetime.utcnow()

    logger.info(
        "Container execution finished",
        extra={
            "execution_id": execution_id,
            "tool": tool_name,
            "container_id": container_id,
            "status": status,
            "returncode": returncode,
            "duration_sec": (end_time - start_time).total_seconds(),
        },
    )

    result_payload = {
        "status": status,
        "stdout": stdout_text,
        "stderr": stderr_text,
        "returncode": returncode,
        "artifacts": artifacts,
        "meta": {
            "image_digest": image_digest,
            "tool_version": tool_version,
            "container_id": container_id,
            "image": image,
            "tool": tool_name,
            "target": target,
            "started_at": start_time.isoformat(),
            "finished_at": end_time.isoformat(),
        },
    }
    if reason:
        result_payload["reason"] = reason
    return result_payload
