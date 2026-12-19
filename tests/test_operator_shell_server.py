import asyncio
import json
import os
import sys
from pathlib import Path

# Ensure securityflash_agents package root is on path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apps.operator_shell_server import OperatorShellServer, OperatorSessionState


def _setup_env():
    os.environ.setdefault("RUN_ID", "00000000-0000-0000-0000-000000000001")
    os.environ.setdefault("CONTROL_PLANE_INTERNAL_URL", "http://control-plane")
    os.environ.setdefault("INTERNAL_SERVICE_TOKEN", "test-token")
    os.environ.setdefault("OPERATOR_SHELL_WORKDIR", "/tmp")
    os.environ.setdefault("OPERATOR_SHELL_USE_PTY", "false")


def _make_server():
    _setup_env()
    server = OperatorShellServer()
    server._session = OperatorSessionState(
        run_id=os.environ["RUN_ID"],
        agent_id="operator-test",
        session_id="session-1",
        cwd="/tmp",
        env=dict(os.environ),
    )
    async def _noop_event(*args, **kwargs):
        return None
    server._emit_event = _noop_event  # type: ignore
    server._store_artifacts = lambda *args, **kwargs: None  # type: ignore
    async def _noop_register(*args, **kwargs):
        return None
    server._register_evidence = _noop_register  # type: ignore
    return server


def test_operator_shell_block_prevents_execution():
    server = _make_server()

    async def _blocked(_):
        return {"decision": "BLOCK", "block_reason": "out_of_scope"}

    server._call_correction_gate = _blocked  # type: ignore

    async def run():
        resp = await server._execute_command({"command": "echo hi"}, "echo hi")
        assert resp.status == 403
        data = json.loads(resp.text)
        assert data["status"] == "BLOCK"

    asyncio.run(run())


def test_operator_shell_correct_executes_rewrite():
    server = _make_server()

    async def _correct(_):
        return {"decision": "CORRECT", "corrected_command": "echo corrected"}

    server._call_correction_gate = _correct  # type: ignore

    async def run():
        resp = await server._execute_command({"command": "echo hi"}, "echo hi")
        data = json.loads(resp.text)
        assert data["status"] in {"PASS", "ERROR"}
        assert "corrected" in data.get("stdout", "")

    asyncio.run(run())


def test_operator_shell_pass_executes_command():
    server = _make_server()

    async def _pass(_):
        return {"decision": "PASS"}

    server._call_correction_gate = _pass  # type: ignore

    async def run():
        resp = await server._execute_command({"command": "echo hello"}, "echo hello")
        data = json.loads(resp.text)
        assert data["status"] in {"PASS", "ERROR"}
        assert "hello" in data.get("stdout", "")

    asyncio.run(run())
