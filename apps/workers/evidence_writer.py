"""
Evidence writer - creates evidence records after tool execution.
"""
import hashlib
import json
import os
from datetime import datetime
from typing import Dict, Any, List, Optional
from apps.workers.storage.minio_store import MinIOStore
import requests


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: str) -> str:
    sha256 = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def write_evidence(
    run_id: str,
    tool_used: str,
    tool_result: Dict[str, Any],
    action_spec: Dict[str, Any],
    api_base_url: str,
    tenant_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Write evidence after tool execution.

    Steps:
    1. Compute SHA256 hash of stdout
    2. Write artifact to MinIO
    3. Create Evidence record via API
    4. Return evidence details

    Args:
        run_id: Run ID
        tool_used: Tool name (httpx, nmap)
        tool_result: Result from tool runner
        action_spec: ActionSpec that was executed
        api_base_url: Control Plane API base URL

    Returns:
        Evidence response dict
    """
    # Create evidence artifact manifest
    artifact_manifest = {
        "tool_used": tool_used,
        "tool_version": tool_result.get("meta", {}).get("tool_version"),
        "target": action_spec.get("target"),
        "arguments": action_spec.get("arguments"),
        "timestamp": datetime.utcnow().isoformat(),
        "returncode": tool_result.get("returncode"),
        "stdout": tool_result.get("stdout"),
        "stderr": tool_result.get("stderr"),
        "status": tool_result.get("status"),
        "model_attribution": None,  # Tools don't use LLM
        "execution_id": tool_result.get("execution_id"),
        "image_digest": tool_result.get("meta", {}).get("image_digest"),
        "command_args": tool_result.get("command_args"),
        "artifacts": [],
    }

    # Write to MinIO
    minio_store = MinIOStore()
    evidence_id = hashlib.sha256(f"{run_id}:{datetime.utcnow().isoformat()}".encode()).hexdigest()[:16]

    artifacts: List[Dict[str, Any]] = []
    for artifact in tool_result.get("artifacts", []):
        path = artifact.get("path")
        if not path or not os.path.exists(path):
            continue
        filename = os.path.basename(path)
        artifact_hash = _sha256_file(path)
        artifact_uri = minio_store.write_artifact_file(run_id, evidence_id, filename, path, tenant_id=tenant_id, tool_name=tool_used)
        artifacts.append(
            {
                "path": path,
                "filename": filename,
                "sha256": artifact_hash,
                "uri": artifact_uri,
            }
        )

    artifact_manifest["artifacts"] = artifacts

    artifact_json = json.dumps(artifact_manifest, sort_keys=True)
    manifest_hash = _sha256_bytes(artifact_json.encode())
    manifest_uri = minio_store.write_evidence(run_id, evidence_id, artifact_manifest, tenant_id=tenant_id, tool_name=tool_used)

    # Create Evidence record via API
    evidence_data = {
        "evidence_type": "command_output",
        "artifact_uri": manifest_uri,
        "artifact_hash": manifest_hash,
        "generated_by": "worker",
        "metadata": {
            "tool_used": tool_used,
            "timestamp": artifact_manifest["timestamp"],
            "returncode": tool_result.get("returncode"),
            "model_attribution": None,
            "artifacts": artifacts,
            "artifact_types": _artifact_types_for_tool(tool_used),
            "image_digest": tool_result.get("meta", {}).get("image_digest"),
            "tool_version": tool_result.get("meta", {}).get("tool_version"),
            "command_args": tool_result.get("command_args"),
            "execution_id": tool_result.get("execution_id"),
            "stdout_path": next((a["path"] for a in artifacts if a["filename"] == "stdout.txt"), None),
            "stderr_path": next((a["path"] for a in artifacts if a["filename"] == "stderr.txt"), None),
        }
    }

    response = requests.post(
        f"{api_base_url}/runs/{run_id}/evidence",
        json=evidence_data
    )

    if response.status_code != 201:
        raise Exception(f"Failed to create evidence record: {response.text}")

    return response.json()


def _artifact_types_for_tool(tool_name: str) -> List[str]:
    mapping = {
        "httpx": ["http_response_pair", "header_snapshot"],
        "nuclei": ["scanner_output"],
        "sqlmap": ["injection_assessment"],
        "nikto": ["scanner_output"],
        "wpscan": ["scanner_output"],
        "sslyze": ["tls_report"],
        "testssl": ["tls_report"],
        "nmap": ["port_scan"],
        "masscan": ["port_scan"],
        "naabu": ["port_scan"],
        "katana": ["url_discovery"],
        "hakrawler": ["url_discovery"],
        "gospider": ["url_discovery"],
        "gau": ["url_discovery"],
        "waybackurls": ["url_discovery"],
        "arjun": ["parameter_discovery"],
        "paramspider": ["parameter_discovery"],
        "subfinder": ["domain_discovery"],
        "amass": ["domain_discovery"],
        "dnsx": ["domain_discovery"],
    }
    return mapping.get(tool_name, ["tool_output"])
