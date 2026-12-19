"""
Tool allowlist

Extended to include NeuroSploit for autonomous recon while still enforcing a
tight, enumerated list of allowed modules. This mirrors the governance model
from xBow-style agentic execution: only pre-approved tools/modules can run.
"""
import os
from typing import List
from apps.workers.tool_registry import get_tool_spec, get_allowed_tools as registry_allowed_tools


def _manual_only_enabled() -> bool:
    return os.getenv("SECURITYFLASH_ENABLE_MANUAL_ONLY_TOOLS", "false").lower() in {"1", "true", "yes"}


def is_tool_allowed(tool: str) -> bool:
    """Check if tool is in allowlist."""

    spec = get_tool_spec(tool)
    if not spec:
        return False
    if spec.manual_only and not _manual_only_enabled():
        return False
    return True


def get_allowed_tools() -> list[str]:
    """Get list of allowed tools."""

    return registry_allowed_tools(allow_manual_only=_manual_only_enabled())


def get_neurosploit_allowed_modules() -> List[str]:
    """Return configured NeuroSploit modules permitted for execution.

    Modules are read from the ``NEUROSPLOIT_ALLOWED_MODULES`` environment variable
    (comma-separated). A conservative default restricts execution to safe recon
    modules only.
    """

    configured = os.getenv(
        "NEUROSPLOIT_ALLOWED_MODULES",
        "recon/portscan,recon/webscan"
    )
    return [m.strip() for m in configured.split(",") if m.strip()]
