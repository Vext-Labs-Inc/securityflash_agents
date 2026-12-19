"""
Runtime configuration for the production Brain path.

This module is the single place that translates the public control
surface into the lower-level flags used inside the agent runtime.
"""
from __future__ import annotations

import hashlib
import os
from typing import Tuple

SUPPORTED_BRAIN_MODES = {"disabled", "shadow", "canary", "active"}
DEFAULT_ALLOWED_PHASES = {
    "PASSIVE_RECON",
    "ACTIVE_RECON",
    "ENUMERATION",
    "VULNERABILITY_SCANNING",
    "WEB_APPLICATION_TESTING",
    "AUTHENTICATION_TESTING",
    "AUTHORIZATION_TESTING",
    "API_TESTING",
}
SAFE_BROWSER_ACTIONS = {
    "navigate",
    "fill_form",
    "click_element",
    "upload_file",
    "check_source",
    "screenshot",
    "javascript_eval",
    "intercept_request",
}
SAFE_TOOL_PREFIXES = (
    "dns.",
    "web.",
    "recon.",
    "ssl.",
    "cms.",
    "code.",
    "network.",
)
BLOCKED_CANARY_PREFIXES = (
    "vuln.",
    "auth.brute_force",
    "auth.default_creds",
)


def _truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"true", "1", "yes", "on"}


def _normalize_mode() -> str:
    configured = str(os.getenv("VEXT_BRAIN_MODE", "")).strip().lower()
    if configured in SUPPORTED_BRAIN_MODES:
        return configured
    if _truthy(os.getenv("VEXT_POLICY_ENGINE_ENABLED")):
        return "shadow" if _truthy(os.getenv("VEXT_POLICY_SHADOW_MODE")) else "active"
    return "disabled"


BRAIN_MODE = _normalize_mode()
BRAIN_CANARY_PERCENT = int(
    os.getenv("VEXT_BRAIN_CANARY_PERCENT", os.getenv("VEXT_POLICY_CANARY_PERCENT", "0")) or "0"
)
BRAIN_MODEL_PATH = (
    os.getenv("VEXT_BRAIN_MODEL_PATH")
    or os.getenv("VEXT_POLICY_MODEL_PATH")
    or "/models/vext-brain-v1"
)
RAW_ALLOWED_PHASES = os.getenv("VEXT_BRAIN_ALLOWED_PHASES", "")
ALLOWED_PHASES = {
    item.strip().upper()
    for item in RAW_ALLOWED_PHASES.split(",")
    if item.strip()
} or DEFAULT_ALLOWED_PHASES

POLICY_ENGINE_ENABLED = BRAIN_MODE != "disabled"
SHADOW_MODE = BRAIN_MODE == "shadow"
WORLD_MODEL_ENABLED = BRAIN_MODE in {"shadow", "canary", "active"}
EXPERIMENTAL_RUNTIME_ENABLED = BRAIN_MODE == "active"


def agent_in_canary(agent_id: str, canary_pct: int | None = None) -> bool:
    pct = BRAIN_CANARY_PERCENT if canary_pct is None else canary_pct
    if pct >= 100:
        return True
    if pct <= 0 or not agent_id:
        return False
    digest = hashlib.sha256(agent_id.encode()).hexdigest()
    return int(digest[:8], 16) % 100 < pct


def effective_brain_mode(agent_id: str = "") -> Tuple[str, str]:
    if BRAIN_MODE == "canary":
        return ("canary", "canary") if agent_in_canary(agent_id) else ("shadow", "control")
    if BRAIN_MODE == "shadow":
        return "shadow", "shadow"
    if BRAIN_MODE == "active":
        return "active", "active"
    return "disabled", "disabled"


def phase_is_allowed(phase: str | None) -> bool:
    if not phase:
        return True
    return phase.strip().upper() in ALLOWED_PHASES


def action_allowed_for_mode(mode: str, phase: str | None, action_type: str, tool_name: str) -> bool:
    if mode == "disabled":
        return False
    if mode == "shadow":
        return False
    if not phase_is_allowed(phase):
        return False
    if mode == "active":
        return True

    normalized_tool = (tool_name or "").strip().lower()
    normalized_action = (action_type or "").strip().lower()

    if normalized_action == "browser":
        return True
    if normalized_tool in SAFE_BROWSER_ACTIONS:
        return True
    if any(normalized_tool.startswith(prefix) for prefix in BLOCKED_CANARY_PREFIXES):
        return False
    return any(normalized_tool.startswith(prefix) for prefix in SAFE_TOOL_PREFIXES)
