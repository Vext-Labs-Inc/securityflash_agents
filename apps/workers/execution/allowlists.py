"""
Tool allowlists and validation for safe execution.
"""
from typing import Dict, List, Set, Optional
import re

# Safe recon tools (can run automatically)
SAFE_RECON_TOOLS: Set[str] = {
    "httpx",
    "gau",
    "gospider",
    "hakrawler",
    "waybackurls",
    "paramspider",
    "arjun",
    "amass",
    "masscan",
    "sslyze",
    "testssl",
    "nuclei",
    "nikto",
    "wpscan",
}

# Dangerous tools (require explicit approval)
DANGEROUS_TOOLS: Set[str] = {
    "sqlmap",
}

# Tool-specific argument allowlists
TOOL_ARG_ALLOWLISTS: Dict[str, Set[str]] = {
    "httpx": {
        "-title",
        "-status-code",
        "-tech-detect",
        "-follow-redirects",
        "-timeout",
        "-retries",
    },
    "masscan": {
        "-p",   # Port specification
        "--rate",
    },
}

# Forbidden argument patterns (security)
FORBIDDEN_ARG_PATTERNS: List[re.Pattern] = [
    re.compile(r"[\$`;|&<>]"),  # Shell metacharacters
    re.compile(r"\.\./"),       # Path traversal
    re.compile(r"rm\s+-rf"),    # Dangerous commands
    re.compile(r"mkfs"),        # Filesystem operations
]


def is_tool_allowed(tool: str) -> bool:
    """Check if a tool is in the safe allowlist."""
    return tool.lower() in SAFE_RECON_TOOLS


def is_tool_dangerous(tool: str) -> bool:
    """Check if a tool requires explicit approval."""
    return tool.lower() in DANGEROUS_TOOLS


def validate_tool_args(tool: str, args: List[str]) -> tuple[bool, Optional[str]]:
    """
    Validate tool arguments against allowlist.
    
    Returns:
        (is_valid, error_message)
    """
    tool_lower = tool.lower()
    
    # Check for forbidden patterns
    for arg in args:
        for pattern in FORBIDDEN_ARG_PATTERNS:
            if pattern.search(arg):
                return False, f"Forbidden pattern in argument: {arg}"
    
    # Tool-specific validation
    if tool_lower in TOOL_ARG_ALLOWLISTS:
        allowed = TOOL_ARG_ALLOWLISTS[tool_lower]
        for arg in args:
            # Allow flags and their values
            if arg.startswith("-"):
                flag = arg.split("=")[0] if "=" in arg else arg
                if flag not in allowed:
                    return False, f"Flag {flag} not allowed for {tool}"
    
    return True, None


def requires_approval(tool: str) -> bool:
    """Check if tool execution requires explicit approval."""
    return is_tool_dangerous(tool)
