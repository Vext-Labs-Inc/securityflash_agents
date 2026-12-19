import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "apps" / "policy" / "runtime_config.py"


def _load_runtime_config():
    spec = importlib.util.spec_from_file_location("securityflash_agents_runtime_config", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def _reload_runtime_config(monkeypatch, **env):
    for key in (
        "VEXT_BRAIN_MODE",
        "VEXT_BRAIN_CANARY_PERCENT",
        "VEXT_BRAIN_MODEL_PATH",
        "VEXT_BRAIN_ALLOWED_PHASES",
        "VEXT_POLICY_ENGINE_ENABLED",
        "VEXT_POLICY_SHADOW_MODE",
        "VEXT_POLICY_CANARY_PERCENT",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return _load_runtime_config()


def test_canary_mode_keeps_non_canary_agents_in_shadow(monkeypatch):
    mod = _reload_runtime_config(
        monkeypatch,
        VEXT_BRAIN_MODE="canary",
        VEXT_BRAIN_CANARY_PERCENT="0",
    )

    assert mod.effective_brain_mode("agent-123") == ("shadow", "control")
    assert mod.POLICY_ENGINE_ENABLED is True
    assert mod.EXPERIMENTAL_RUNTIME_ENABLED is False


def test_canary_action_allowlist_blocks_exploit_actions(monkeypatch):
    mod = _reload_runtime_config(
        monkeypatch,
        VEXT_BRAIN_MODE="canary",
        VEXT_BRAIN_CANARY_PERCENT="100",
        VEXT_BRAIN_ALLOWED_PHASES="ACTIVE_RECON,WEB_APPLICATION_TESTING",
    )

    assert mod.effective_brain_mode("agent-123") == ("canary", "canary")
    assert mod.action_allowed_for_mode("canary", "ACTIVE_RECON", "cli_tool", "recon.http_get") is True
    assert mod.action_allowed_for_mode("canary", "ACTIVE_RECON", "cli_tool", "vuln.sqlmap") is False
    assert mod.action_allowed_for_mode("canary", "WEB_APPLICATION_TESTING", "browser", "navigate") is True
    assert mod.action_allowed_for_mode("canary", "POST_EXPLOIT", "cli_tool", "recon.http_get") is False
