"""Operator Shell Server - gated command execution inside operator pods."""
from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import time
import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple
from uuid import uuid4

import aiohttp
from aiohttp import web

from apps.agentic_orchestrator.redaction import redact_message
from apps.workers.storage.minio_store import MinIOStore


@dataclass
class OperatorSessionState:
    run_id: str
    agent_id: str
    session_id: str
    cwd: str
    env: Dict[str, str]
    seq: int = 0


class OperatorShellServer:
    def __init__(self) -> None:
        self.run_id = os.getenv("RUN_ID")
        if not self.run_id:
            raise RuntimeError("RUN_ID is required for operator shell server")
        self.agent_id = os.getenv("OPERATOR_AGENT_ID") or f"operator-{uuid4().hex[:8]}"
        self.workdir = os.getenv("OPERATOR_SHELL_WORKDIR", "/work")
        self.port = int(os.getenv("OPERATOR_SHELL_PORT", "8088"))
        self.max_runtime_sec = int(os.getenv("OPERATOR_SHELL_MAX_RUNTIME_SEC", "300"))
        self.rewrite_to_broker = os.getenv("OPERATOR_SHELL_REWRITE_TO_BROKER", "false").lower() == "true"
        self.use_pty = os.getenv("OPERATOR_SHELL_USE_PTY", "true").lower() == "true"

        base_url = os.getenv("CONTROL_PLANE_INTERNAL_URL", "").rstrip("/")
        if base_url.endswith("/api/v1"):
            self.base_url = base_url
        elif base_url:
            self.base_url = f"{base_url}/api/v1"
        else:
            self.base_url = ""

        self.internal_token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
        if not self.base_url or not self.internal_token:
            raise RuntimeError("CONTROL_PLANE_INTERNAL_URL and INTERNAL_SERVICE_TOKEN are required")

        self._session: Optional[OperatorSessionState] = None
        self._lock: Optional[asyncio.Lock] = None
        self._http: Optional[aiohttp.ClientSession] = None

    async def start(self) -> None:
        Path(self.workdir).mkdir(parents=True, exist_ok=True)
        self._http = aiohttp.ClientSession(
            headers={"X-Internal-Token": self.internal_token, "Content-Type": "application/json"},
            timeout=aiohttp.ClientTimeout(total=30),
        )
        self._lock = asyncio.Lock()
        await self._create_operator_session()
        app = web.Application()
        app.add_routes([
            web.post("/execute", self._handle_execute),
            web.get("/health", self._handle_health),
        ])
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", self.port)
        await site.start()
        while True:
            await asyncio.sleep(3600)

    async def _create_operator_session(self) -> None:
        payload = {
            "run_id": self.run_id,
            "agent_id": self.agent_id,
            "session_metadata": {
                "cwd": self.workdir,
                "host": os.getenv("HOSTNAME", "operator"),
                "started_at": datetime.now(timezone.utc).isoformat(),
            },
        }
        async with self._http.post(f"{self.base_url}/operator-sessions", json=payload) as resp:
            if resp.status >= 300:
                text = await resp.text()
                raise RuntimeError(f"Failed to create operator session: {resp.status} {text}")
            data = await resp.json()
        self._session = OperatorSessionState(
            run_id=self.run_id,
            agent_id=self.agent_id,
            session_id=data["id"],
            cwd=self.workdir,
            env=dict(os.environ),
        )
        await self._emit_event("meta", f"session_started:{data['id']}")

    async def _emit_event(self, event_type: str, data: Optional[str]) -> None:
        if not self._session:
            return
        self._session.seq += 1
        payload = {
            "event_type": event_type,
            "data": redact_message(data) if isinstance(data, str) else data,
            "sequence_number": self._session.seq,
        }
        async with self._http.post(
            f"{self.base_url}/operator-sessions/{self._session.session_id}/events",
            json=payload,
        ) as resp:
            if resp.status >= 300:
                await resp.text()

    async def _handle_health(self, request: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "run_id": self.run_id, "agent_id": self.agent_id})

    async def _handle_execute(self, request: web.Request) -> web.Response:
        body = await request.json()
        command = str(body.get("command", "")).strip()
        if not command:
            return web.json_response({"status": "error", "error": "command_required"}, status=400)

        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            return await self._execute_command(body, command)

    async def _execute_command(self, body: dict, command: str) -> web.Response:
        if not self._session:
            return web.json_response({"status": "error", "error": "session_not_initialized"}, status=500)

        cwd = body.get("cwd") or self._session.cwd
        env_override = body.get("environment") or {}
        reasoning = body.get("reasoning") or ""
        expected_outcome = body.get("expected_outcome") or ""
        risk_hint = body.get("risk_hint")

        # Build shell action for correction gate
        shell_action = {
            "type": "shell",
            "run_id": self.run_id,
            "agent_id": self.agent_id,
            "cwd": cwd,
            "command": command,
            "reasoning": reasoning,
            "environment": env_override,
            "expected_outcome": expected_outcome,
            "risk_hint": risk_hint,
        }

        decision = await self._call_correction_gate(shell_action)
        await self._emit_event("stdin", command)

        if decision["decision"] == "BLOCK":
            reason = decision.get("block_reason") or "blocked"
            await self._emit_event("meta", f"blocked:{reason}")
            return web.json_response({"status": "BLOCK", "reason": reason, "decision": decision}, status=403)

        exec_command = decision.get("corrected_command") or command
        if decision["decision"] == "CORRECT":
            await self._emit_event("meta", f"corrected:{exec_command}")

        if self.rewrite_to_broker:
            brokered = await self._maybe_broker_command(exec_command)
            if brokered:
                await self._emit_event("meta", f"brokered:{brokered.get('tool_name')}")
                return web.json_response(brokered)

        # Handle built-ins for state
        handled = await self._handle_shell_state(exec_command)
        if handled:
            return web.json_response({"status": "PASS", "handled": True, "cwd": self._session.cwd})

        # Execute command
        stdout, stderr, exit_code, status = await asyncio.to_thread(
            self._run_subprocess,
            exec_command,
            cwd,
            env_override,
        )

        if stdout:
            for line in stdout.splitlines():
                await self._emit_event("stdout", line)
        if stderr:
            for line in stderr.splitlines():
                await self._emit_event("stderr", line)

        artifact_info = await asyncio.to_thread(self._store_artifacts, exec_command, stdout, stderr, exit_code, status)
        if artifact_info:
            await self._register_evidence(artifact_info)
            await self._emit_event("meta", f"artifact:{artifact_info.get('artifact_uri')}")

        return web.json_response(
            {
                "status": status,
                "exit_code": exit_code,
                "stdout": redact_message(stdout),
                "stderr": redact_message(stderr),
                "artifact": artifact_info,
            }
        )

    async def _handle_shell_state(self, command: str) -> bool:
        # Simple cd handling
        cd_match = re.match(r"^cd\s+([^;&|]+)$", command.strip())
        if cd_match:
            target = cd_match.group(1).strip().strip('"').strip("'")
            new_path = Path(self._session.cwd) / target if not target.startswith("/") else Path(target)
            new_path = new_path.resolve()
            if str(new_path).startswith(self.workdir) or str(new_path).startswith("/tmp"):
                self._session.cwd = str(new_path)
                await self._emit_event("meta", f"cwd:{self._session.cwd}")
                return True
            await self._emit_event("meta", f"cwd_blocked:{new_path}")
            return True

        export_match = re.match(r"^export\s+([A-Za-z_][A-Za-z0-9_]*)=(.*)$", command.strip())
        if export_match:
            key = export_match.group(1)
            value = export_match.group(2).strip().strip('"').strip("'")
            self._session.env[key] = value
            await self._emit_event("meta", f"env_set:{key}")
            return True

        assign_match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)=(.+)$", command.strip())
        if assign_match and " " not in command.strip():
            key = assign_match.group(1)
            value = assign_match.group(2).strip().strip('"').strip("'")
            self._session.env[key] = value
            await self._emit_event("meta", f"env_set:{key}")
            return True

        return False

    def _run_subprocess(self, command: str, cwd: str, env_override: Dict[str, str]) -> Tuple[str, str, int, str]:
        env = dict(self._session.env)
        env.update({k: str(v) for k, v in env_override.items()})
        env = {k: v for k, v in env.items() if v is not None}
        cwd = cwd if cwd else self._session.cwd
        if not (cwd.startswith(self.workdir) or cwd.startswith("/tmp")):
            cwd = self._session.cwd

        started = time.time()
        if self.use_pty:
            import os as _os
            import pty as _pty
            import select as _select

            master_fd, slave_fd = _pty.openpty()
            proc = subprocess.Popen(
                command,
                shell=True,
                executable="/bin/bash",
                cwd=cwd,
                env=env,
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
            )
            _os.close(slave_fd)
            output_chunks = []
            timed_out = False
            while True:
                if time.time() - started > self.max_runtime_sec:
                    timed_out = True
                    proc.kill()
                    break
                rlist, _, _ = _select.select([master_fd], [], [], 0.1)
                if master_fd in rlist:
                    try:
                        data = _os.read(master_fd, 4096)
                    except OSError:
                        data = b""
                    if not data:
                        if proc.poll() is not None:
                            break
                        continue
                    output_chunks.append(data)
                if proc.poll() is not None and not rlist:
                    break
            _os.close(master_fd)
            combined = b"".join(output_chunks).decode(errors="replace")
            status = "TIMEOUT" if timed_out else ("PASS" if proc.returncode == 0 else "ERROR")
            return combined, "", proc.returncode or 0, status

        proc = subprocess.Popen(
            command,
            shell=True,
            executable="/bin/bash",
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=self.max_runtime_sec)
            status = "PASS" if proc.returncode == 0 else "ERROR"
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate()
            status = "TIMEOUT"
        stdout = stdout or ""
        stderr = stderr or ""
        return stdout, stderr, proc.returncode or 0, status

    async def _call_correction_gate(self, shell_action: dict) -> dict:
        async with self._http.post(f"{self.base_url}/corrections/shell", json=shell_action) as resp:
            if resp.status >= 300:
                text = await resp.text()
                return {"decision": "BLOCK", "block_reason": f"correction_error:{resp.status}", "detail": text}
            return await resp.json()

    async def _maybe_broker_command(self, command: str) -> Optional[dict]:
        try:
            import shlex
            tokens = shlex.split(command)
        except Exception:
            return None
        if not tokens:
            return None
        tool = tokens[0]
        target = None
        flag_map = {
            "httpx": ["-u"],
            "nuclei": ["-u"],
            "sqlmap": ["-u"],
            "nikto": ["-h"],
            "wpscan": ["--url"],
            "amass": ["-d"],
            "gospider": ["-s"],
            "hakrawler": ["-u"],
            "paramspider": ["-d"],
            "arjun": ["-u"],
        }
        if tool not in flag_map:
            return None
        flags = flag_map[tool]
        for idx, token in enumerate(tokens):
            if token in flags and idx + 1 < len(tokens):
                target = tokens[idx + 1]
                break
        if not target and len(tokens) >= 2:
            target = tokens[1]
        if not target:
            return None

        tool_request = {
            "tool_name": tool,
            "target": target,
            "run_id": self.run_id,
            "tenant_id": None,
            "asset_id": None,
            "scope_policy_id": None,
            "constraints": {},
            "artifacts": {},
            "justification": "operator_shell_rewrite",
        }
        payload = {"tool_request": tool_request}
        async with self._http.post(f"{self.base_url}/tool-executions/create", json=payload) as resp:
            if resp.status >= 300:
                await resp.text()
                return None
            data = await resp.json()
        return {
            "status": "BROKERED",
            "tool_name": tool,
            "target": target,
            "tool_execution_id": data.get("id"),
        }

    def _store_artifacts(self, command: str, stdout: str, stderr: str, exit_code: int, status: str) -> Optional[dict]:
        try:
            redacted_stdout = redact_message(stdout)
            redacted_stderr = redact_message(stderr)
            artifact_dir = Path(self.workdir) / "artifacts"
            artifact_dir.mkdir(parents=True, exist_ok=True)
            evidence_id = uuid4().hex[:16]

            stdout_path = artifact_dir / f"{evidence_id}_stdout.txt"
            stderr_path = artifact_dir / f"{evidence_id}_stderr.txt"
            stdout_path.write_text(redacted_stdout)
            stderr_path.write_text(redacted_stderr)

            store = MinIOStore()
            artifacts = []
            stdout_uri = store.write_artifact_file(self.run_id, evidence_id, stdout_path.name, str(stdout_path), tool_name="operator_shell")
            stderr_uri = store.write_artifact_file(self.run_id, evidence_id, stderr_path.name, str(stderr_path), tool_name="operator_shell")
            artifacts.append({"filename": stdout_path.name, "uri": stdout_uri})
            artifacts.append({"filename": stderr_path.name, "uri": stderr_uri})

            manifest = {
                "command": redact_message(command),
                "exit_code": exit_code,
                "status": status,
                "artifacts": artifacts,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "agent_id": self.agent_id,
            }
            manifest_json = json.dumps(manifest, sort_keys=True)
            manifest_hash = hashlib.sha256(manifest_json.encode("utf-8")).hexdigest()
            manifest_uri = store.write_evidence(self.run_id, evidence_id, manifest, tool_name="operator_shell")
            return {
                "artifact_uri": manifest_uri,
                "artifact_hash": manifest_hash,
                "evidence_id": evidence_id,
                "metadata": {
                    "tool_used": "operator_shell",
                    "command": manifest.get("command"),
                    "exit_code": exit_code,
                    "status": status,
                    "artifacts": artifacts,
                },
            }
        except Exception:
            return None

    async def _register_evidence(self, artifact_info: dict) -> None:
        payload = {
            "evidence_type": "operator_shell_output",
            "artifact_uri": artifact_info.get("artifact_uri"),
            "artifact_hash": artifact_info.get("artifact_hash"),
            "generated_by": f"operator:{self.agent_id}",
            "metadata": artifact_info.get("metadata") or {},
        }
        async with self._http.post(f"{self.base_url}/runs/{self.run_id}/evidence", json=payload) as resp:
            if resp.status >= 300:
                await resp.text()


def main() -> None:
    server = OperatorShellServer()
    asyncio.run(server.start())


if __name__ == "__main__":
    main()
