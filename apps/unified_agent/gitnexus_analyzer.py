"""
GitNexus Analyzer — Code knowledge-graph analysis for VEXT security agents.

Clones target repositories, builds a structural knowledge graph using GitNexus
CLI (or falls back to tree-sitter Python bindings), and exposes methods for
agents to query attack surface, data flows, vulnerable patterns, and impact.

Entry points for agent integration:
  - Programmatic: instantiate ``GitNexusAnalyzer`` and call methods directly.
  - Tool definitions: ``TOOL_DEFINITIONS`` list at module level provides
    OpenAI function-calling compatible schemas for LLM-driven invocation.

Feature flag: VEXT_GITNEXUS_ENABLED (default false).

Safety:
  - Repos cloned into ephemeral temp directories, cleaned up after analysis.
  - Maximum clone size enforced (500 MB default).
  - All subprocess calls have hard timeouts.
  - No code from the cloned repository is executed.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

GITNEXUS_ENABLED = os.getenv(
    "VEXT_GITNEXUS_ENABLED", "false"
).lower() in ("true", "1", "yes")

_MAX_REPO_SIZE_MB = int(os.getenv("VEXT_GITNEXUS_MAX_REPO_MB", "500"))
_CLONE_TIMEOUT_S = int(os.getenv("VEXT_GITNEXUS_CLONE_TIMEOUT", "120"))
_INDEX_TIMEOUT_S = int(os.getenv("VEXT_GITNEXUS_INDEX_TIMEOUT", "300"))
_QUERY_TIMEOUT_S = int(os.getenv("VEXT_GITNEXUS_QUERY_TIMEOUT", "60"))
_GIT_DEPTH = int(os.getenv("VEXT_GITNEXUS_GIT_DEPTH", "1"))

# GitNexus CLI binary — expected to be installed via npm
_GITNEXUS_BIN = os.getenv("GITNEXUS_BIN", "gitnexus")

# ---------------------------------------------------------------------------
# Severity enum for pattern findings
# ---------------------------------------------------------------------------


class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class Symbol:
    """A code symbol (function, class, variable) with location info."""
    name: str
    kind: str  # function, class, method, variable, endpoint
    file_path: str
    line: int
    end_line: int = 0
    language: str = ""
    module: str = ""
    signature: str = ""
    doc: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PatternMatch:
    """A matched vulnerable pattern with severity and context."""
    pattern_type: str
    severity: str
    file_path: str
    line: int
    end_line: int = 0
    symbol: str = ""
    snippet: str = ""
    description: str = ""
    confidence: float = 0.0  # 0.0 to 1.0
    cwe_id: str = ""
    remediation: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DataFlowEdge:
    """An edge in the data-flow / call graph."""
    source_symbol: str
    source_file: str
    source_line: int
    target_symbol: str
    target_file: str
    target_line: int
    relationship: str  # calls, reads, writes, passes_to, returns_to
    data_label: str = ""  # description of what data flows

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EntryPoint:
    """An HTTP handler or other external-facing entry point."""
    route: str
    method: str  # GET, POST, etc.
    handler_function: str
    file_path: str
    line: int
    parameters: List[str] = field(default_factory=list)
    auth_required: bool = False
    framework: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ImpactResult:
    """Blast-radius analysis for a vulnerable symbol."""
    symbol: str
    file_path: str
    direct_callers: int = 0
    transitive_callers: int = 0
    entry_points_reached: int = 0
    data_stores_affected: int = 0
    entry_point_routes: List[str] = field(default_factory=list)
    caller_chain: List[Dict[str, Any]] = field(default_factory=list)
    risk_score: float = 0.0  # 0.0 to 10.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SecurityMap:
    """Full security-focused analysis of a repository."""
    repo_url: str
    total_symbols: int = 0
    total_files: int = 0
    languages: List[str] = field(default_factory=list)
    entry_points: List[Dict[str, Any]] = field(default_factory=list)
    auth_flows: List[Dict[str, Any]] = field(default_factory=list)
    data_stores: List[Dict[str, Any]] = field(default_factory=list)
    crypto_usage: List[Dict[str, Any]] = field(default_factory=list)
    third_party_deps: List[Dict[str, Any]] = field(default_factory=list)
    vulnerable_patterns: List[Dict[str, Any]] = field(default_factory=list)
    communities: List[Dict[str, Any]] = field(default_factory=list)
    analysis_duration_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Vulnerability pattern definitions for tree-sitter fallback
# ---------------------------------------------------------------------------

# Each entry: (pattern_type, severity, cwe_id, description, regex_patterns_by_language, remediation)
_VULN_PATTERNS: List[Dict[str, Any]] = [
    {
        "type": "sql_injection",
        "severity": Severity.HIGH,
        "cwe": "CWE-89",
        "description": "Potential SQL injection via string concatenation or format strings in queries",
        "remediation": "Use parameterized queries or prepared statements",
        "patterns": {
            "python": [
                r'(?:execute|cursor\.execute|\.raw|\.extra)\s*\(\s*(?:f[\'"]|[\'"].*%s|.*\.format\()',
                r'(?:SELECT|INSERT|UPDATE|DELETE)\s+.*\+\s*(?:request\.|params\.|args\.|input)',
                r'sql\s*=\s*(?:f[\'"]|[\'"].*%[sd])',
            ],
            "javascript": [
                r'(?:query|execute|raw)\s*\(\s*(?:`[^`]*\$\{|[\'"].*\+)',
                r'(?:SELECT|INSERT|UPDATE|DELETE)\s+.*\+\s*(?:req\.|params\.|body\.)',
            ],
            "java": [
                r'(?:Statement|prepareStatement|createQuery)\s*\(\s*[\'"].*\+',
                r'String\s+(?:sql|query)\s*=\s*[\'"].*\+',
            ],
            "php": [
                r'(?:mysql_query|mysqli_query|pg_query)\s*\(\s*[\'"].*\.\s*\$',
                r'\$(?:sql|query)\s*=\s*[\'"].*\.\s*\$_(?:GET|POST|REQUEST)',
            ],
            "ruby": [
                r'(?:where|find_by_sql|execute)\s*\(\s*[\'"].*#\{',
                r'\.order\s*\(\s*params\[',
            ],
            "go": [
                r'(?:Query|Exec|QueryRow)\s*\(\s*(?:fmt\.Sprintf|[\'"].*\+)',
                r'sql\s*:?=\s*(?:fmt\.Sprintf|[\'"].*\+)',
            ],
        },
    },
    {
        "type": "command_injection",
        "severity": Severity.CRITICAL,
        "cwe": "CWE-78",
        "description": "Potential OS command injection via unsanitized input in system calls",
        "remediation": "Use parameterized APIs (subprocess with list args) instead of shell=True",
        "patterns": {
            "python": [
                r'os\.(?:system|popen)\s*\(.*(?:request|input|params|args|format|f[\'"])',
                r'subprocess\.(?:call|run|Popen|check_output)\s*\(.*shell\s*=\s*True',
                r'eval\s*\(\s*(?:request|input|params)',
                r'exec\s*\(\s*(?:request|input|params)',
            ],
            "javascript": [
                r'(?:child_process\.exec|execSync|spawnSync)\s*\(.*(?:req\.|params\.|body\.)',
                r'eval\s*\(\s*(?:req\.|params\.|body\.)',
            ],
            "java": [
                r'Runtime\.getRuntime\(\)\.exec\s*\(.*(?:request|param|input)',
                r'ProcessBuilder\s*\(.*(?:request|param|input)',
            ],
            "php": [
                r'(?:exec|system|passthru|shell_exec|popen)\s*\(.*\$_(?:GET|POST|REQUEST)',
                r'(?:eval|assert)\s*\(\s*\$_(?:GET|POST|REQUEST)',
            ],
            "ruby": [
                r'(?:system|exec|`|%x)\s*(?:\(|\{).*(?:params|request)',
            ],
            "go": [
                r'exec\.Command\s*\(.*(?:r\.(?:Form|URL)|params)',
            ],
        },
    },
    {
        "type": "xss",
        "severity": Severity.MEDIUM,
        "cwe": "CWE-79",
        "description": "Potential cross-site scripting via unescaped output rendering",
        "remediation": "Use context-aware output encoding; avoid innerHTML and dangerouslySetInnerHTML",
        "patterns": {
            "python": [
                r'(?:Markup|mark_safe|safe)\s*\(.*(?:request|input|params)',
                r'render_template_string\s*\(.*(?:request|input|params)',
                r'\|safe\b',
            ],
            "javascript": [
                r'\.innerHTML\s*=\s*(?![\'\"]\s*$)',
                r'dangerouslySetInnerHTML\s*',
                r'document\.write\s*\(',
                r'\.html\s*\(\s*(?:req\.|params\.|data\.)',
            ],
            "java": [
                r'\.getWriter\(\)\.(?:print|write)\s*\(.*(?:request\.getParameter|input)',
                r'out\.println\s*\(.*request\.getParameter',
            ],
            "php": [
                r'echo\s+\$_(?:GET|POST|REQUEST)\[',
                r'print\s+\$_(?:GET|POST|REQUEST)\[',
            ],
            "ruby": [
                r'\.html_safe',
                r'raw\s+(?:params|request)',
            ],
        },
    },
    {
        "type": "crypto_weakness",
        "severity": Severity.MEDIUM,
        "cwe": "CWE-327",
        "description": "Use of weak or broken cryptographic algorithm",
        "remediation": "Use SHA-256+ for hashing, AES-GCM for encryption; avoid MD5, SHA1, DES, ECB",
        "patterns": {
            "_universal": [
                r'\bMD5\b',
                r'\bmd5\s*\(',
                r'\bSHA1\b',
                r'\bsha1\s*\(',
                r'\bDES\b',
                r'\bECB\b',
                r'\bRC4\b',
                r'\bRC2\b',
                r'\bBlowfish\b',
            ],
            "python": [
                r'hashlib\.(?:md5|sha1)\s*\(',
                r'DES\.new\s*\(',
                r'AES\.new\s*\([^)]*MODE_ECB',
            ],
            "javascript": [
                r'createHash\s*\(\s*[\'"](?:md5|sha1)[\'"]\)',
                r'createCipheriv?\s*\(\s*[\'"](?:des|rc4|blowfish)',
            ],
            "java": [
                r'MessageDigest\.getInstance\s*\(\s*[\'"](?:MD5|SHA-1)[\'"]\)',
                r'Cipher\.getInstance\s*\(\s*[\'"](?:DES|AES/ECB)',
            ],
        },
    },
    {
        "type": "hardcoded_secrets",
        "severity": Severity.HIGH,
        "cwe": "CWE-798",
        "description": "Hardcoded credential, API key, or secret token in source code",
        "remediation": "Move secrets to environment variables or a secrets manager",
        "patterns": {
            "_universal": [
                r'(?:password|passwd|pwd)\s*=\s*[\'"][^\'"]{8,}[\'"]',
                r'(?:api_key|apikey|api_secret|secret_key|access_key)\s*=\s*[\'"][^\'"]{8,}[\'"]',
                r'(?:AKIA[0-9A-Z]{16})',  # AWS access key
                r'(?:ghp_[a-zA-Z0-9]{36})',  # GitHub PAT
                r'(?:sk-[a-zA-Z0-9]{32,})',  # OpenAI / Stripe secret key
                r'(?:-----BEGIN\s+(?:RSA\s+)?PRIVATE\s+KEY-----)',
                r'(?:Bearer\s+[a-zA-Z0-9\-._~+/]+=*)',
                r'(?:token|jwt|auth)\s*=\s*[\'"][a-zA-Z0-9\-._~+/]{20,}[\'"]',
            ],
        },
    },
    {
        "type": "deserialization",
        "severity": Severity.HIGH,
        "cwe": "CWE-502",
        "description": "Unsafe deserialization of untrusted data",
        "remediation": "Avoid deserializing untrusted input; use safe alternatives (json.loads, dataclasses)",
        "patterns": {
            "python": [
                r'pickle\.(?:loads?|Unpickler)\s*\(',
                r'yaml\.(?:load|unsafe_load)\s*\((?!.*Loader\s*=\s*yaml\.SafeLoader)',
                r'marshal\.loads?\s*\(',
                r'shelve\.open\s*\(',
            ],
            "javascript": [
                r'(?:unserialize|deserialize)\s*\(\s*(?:req\.|params\.|body\.)',
                r'JSON\.parse\s*\(\s*(?:req\.|params\.|body\.)',
            ],
            "java": [
                r'ObjectInputStream\s*\(',
                r'XMLDecoder\s*\(',
                r'readObject\s*\(',
                r'fromXML\s*\(.*(?:request|input|param)',
            ],
            "php": [
                r'unserialize\s*\(\s*\$_(?:GET|POST|REQUEST)',
            ],
            "ruby": [
                r'Marshal\.load\s*\(',
                r'YAML\.load\s*\((?!.*safe)',
            ],
        },
    },
    {
        "type": "path_traversal",
        "severity": Severity.HIGH,
        "cwe": "CWE-22",
        "description": "Potential path traversal via user-controlled file paths",
        "remediation": "Validate and canonicalize file paths; use an allowlist of permitted directories",
        "patterns": {
            "python": [
                r'open\s*\(.*(?:request|input|params|args|filename)',
                r'send_file\s*\(.*(?:request|input|params)',
                r'os\.path\.join\s*\(.*(?:request|input|params)',
            ],
            "javascript": [
                r'(?:readFileSync|readFile|createReadStream)\s*\(.*(?:req\.|params\.|body\.)',
                r'path\.(?:join|resolve)\s*\(.*(?:req\.|params\.|body\.)',
                r'res\.sendFile\s*\(.*(?:req\.|params\.|body\.)',
            ],
            "java": [
                r'new\s+File\s*\(.*(?:request\.getParameter|input)',
                r'Paths\.get\s*\(.*(?:request|param|input)',
            ],
            "php": [
                r'(?:include|require|fopen|file_get_contents)\s*\(.*\$_(?:GET|POST|REQUEST)',
            ],
        },
    },
    {
        "type": "auth_bypass",
        "severity": Severity.HIGH,
        "cwe": "CWE-287",
        "description": "Authentication check that may be bypassed or is conditionally skipped",
        "remediation": "Enforce authentication at middleware level; avoid conditional auth skips",
        "patterns": {
            "python": [
                r'if\s+.*(?:is_admin|is_authenticated|logged_in)\s*(?:==|is)\s*(?:True|False|None)',
                r'@(?:login_required|auth_required).*\n.*@(?:csrf_exempt|no_auth)',
                r'if\s+.*\.get\s*\(\s*[\'"](?:admin|debug|test)[\'"]',
            ],
            "javascript": [
                r'if\s*\(\s*(?:!req\.user|!req\.session|!isAuthenticated)',
                r'(?:skipAuth|noAuth|bypassAuth)\s*(?:=\s*true|:\s*true)',
                r'if\s*\(\s*(?:req\.headers|req\.query)\s*\[.*(?:admin|debug)',
            ],
            "java": [
                r'\.permitAll\s*\(\s*\)',
                r'@(?:PermitAll|Unsecured)',
                r'if\s*\(.*\.equals\s*\(\s*[\'"]admin[\'"]',
            ],
            "php": [
                r'\$_SESSION\s*\[\s*[\'"](?:is_admin|role)[\'"].*==\s*[\'"]',
            ],
        },
    },
]

# ---------------------------------------------------------------------------
# Language detection helpers
# ---------------------------------------------------------------------------

_EXTENSION_TO_LANG: Dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "javascript",
    ".tsx": "javascript",
    ".mjs": "javascript",
    ".java": "java",
    ".php": "php",
    ".rb": "ruby",
    ".go": "go",
    ".rs": "rust",
    ".c": "c",
    ".cpp": "cpp",
    ".h": "c",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".swift": "swift",
    ".kt": "kotlin",
    ".scala": "scala",
}

# Framework-specific route patterns for entry-point detection
_ROUTE_PATTERNS: Dict[str, List[re.Pattern]] = {
    "python": [
        re.compile(
            r'@(?:app|router|blueprint|api)\.(?:route|get|post|put|delete|patch|api_route)\s*\(\s*[\'"]([^\'"]+)[\'"]',
            re.IGNORECASE,
        ),
        # Django URL patterns
        re.compile(
            r'(?:path|re_path|url)\s*\(\s*[\'"]([^\'"]+)[\'"]',
        ),
    ],
    "javascript": [
        re.compile(
            r'(?:app|router)\.(?:get|post|put|delete|patch|all|use)\s*\(\s*[\'"]([^\'"]+)[\'"]',
            re.IGNORECASE,
        ),
        # Next.js/Nuxt.js file-based routing detected by file path
    ],
    "java": [
        re.compile(
            r'@(?:GetMapping|PostMapping|PutMapping|DeleteMapping|RequestMapping)\s*\(\s*(?:value\s*=\s*)?[\'"]([^\'"]+)[\'"]',
        ),
    ],
    "php": [
        re.compile(
            r'Route::(?:get|post|put|delete|patch|any)\s*\(\s*[\'"]([^\'"]+)[\'"]',
        ),
    ],
    "ruby": [
        re.compile(
            r'(?:get|post|put|delete|patch)\s+[\'"]([^\'"]+)[\'"]',
        ),
    ],
    "go": [
        re.compile(
            r'\.(?:HandleFunc|Handle|Get|Post|Put|Delete)\s*\(\s*[\'"]([^\'"]+)[\'"]',
        ),
    ],
}

# Function call patterns for building call graphs (fallback without GitNexus)
_CALL_PATTERNS: Dict[str, re.Pattern] = {
    "python": re.compile(r'(?:^|\s)def\s+(\w+)\s*\(', re.MULTILINE),
    "javascript": re.compile(
        r'(?:function\s+(\w+)\s*\(|(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?(?:function|\([^)]*\)\s*=>))',
        re.MULTILINE,
    ),
    "java": re.compile(
        r'(?:public|private|protected|static|\s)+[\w<>\[\]]+\s+(\w+)\s*\(',
        re.MULTILINE,
    ),
    "go": re.compile(r'func\s+(?:\([^)]*\)\s+)?(\w+)\s*\(', re.MULTILINE),
    "php": re.compile(r'function\s+(\w+)\s*\(', re.MULTILINE),
    "ruby": re.compile(r'def\s+(\w+)', re.MULTILINE),
}


# ---------------------------------------------------------------------------
# Helper: run subprocess with timeout
# ---------------------------------------------------------------------------


async def _run_subprocess(
    cmd: List[str],
    timeout: int,
    cwd: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
) -> Tuple[int, str, str]:
    """Run a subprocess asynchronously with a hard timeout.

    Returns (exit_code, stdout, stderr).  On timeout returns (-1, "", error_msg).
    """
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
            env=env,
        )
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(), timeout=timeout,
        )
        return (
            proc.returncode or 0,
            stdout_bytes.decode("utf-8", errors="replace")[:500_000],
            stderr_bytes.decode("utf-8", errors="replace")[:100_000],
        )
    except asyncio.TimeoutError:
        try:
            proc.kill()  # type: ignore[union-attr]
        except Exception:
            pass
        return -1, "", f"Subprocess timed out after {timeout}s"
    except FileNotFoundError:
        return -1, "", f"Command not found: {cmd[0]}"
    except Exception as exc:
        return -1, "", f"Subprocess error: {exc}"


def _run_subprocess_sync(
    cmd: List[str],
    timeout: int,
    cwd: Optional[str] = None,
) -> Tuple[int, str, str]:
    """Synchronous subprocess helper (used during clone where async is unnecessary)."""
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
        )
        return (
            proc.returncode,
            proc.stdout[:500_000],
            proc.stderr[:100_000],
        )
    except subprocess.TimeoutExpired:
        return -1, "", f"Subprocess timed out after {timeout}s"
    except FileNotFoundError:
        return -1, "", f"Command not found: {cmd[0]}"
    except Exception as exc:
        return -1, "", f"Subprocess error: {exc}"


# ---------------------------------------------------------------------------
# GitNexus CLI wrapper
# ---------------------------------------------------------------------------


class _GitNexusCLI:
    """Thin wrapper over the GitNexus Node.js CLI.

    If GitNexus is not installed, all methods return None and the analyzer
    falls back to tree-sitter / regex-based analysis.
    """

    def __init__(self) -> None:
        self._available: Optional[bool] = None

    @property
    def available(self) -> bool:
        if self._available is None:
            self._available = self._check_available()
        return self._available

    def _check_available(self) -> bool:
        try:
            proc = subprocess.run(
                [_GITNEXUS_BIN, "--version"],
                capture_output=True, text=True, timeout=10,
            )
            if proc.returncode == 0:
                logger.info("GitNexus CLI available: %s", proc.stdout.strip())
                return True
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        logger.info("GitNexus CLI not available — will use tree-sitter/regex fallback")
        return False

    async def index(self, repo_dir: str) -> Optional[Dict[str, Any]]:
        """Run ``gitnexus index <dir> --format json`` and return parsed output."""
        if not self.available:
            return None
        code, stdout, stderr = await _run_subprocess(
            [_GITNEXUS_BIN, "index", repo_dir, "--format", "json"],
            timeout=_INDEX_TIMEOUT_S,
            cwd=repo_dir,
        )
        if code != 0:
            logger.warning("GitNexus index failed (exit %d): %s", code, stderr[:300])
            return None
        return self._parse_json(stdout)

    async def query_cypher(self, repo_dir: str, cypher: str) -> Optional[List[Dict[str, Any]]]:
        """Execute a Cypher query against the indexed repo."""
        if not self.available:
            return None
        code, stdout, stderr = await _run_subprocess(
            [_GITNEXUS_BIN, "query", "--cypher", cypher, "--format", "json"],
            timeout=_QUERY_TIMEOUT_S,
            cwd=repo_dir,
        )
        if code != 0:
            logger.warning("GitNexus query failed (exit %d): %s", code, stderr[:300])
            return None
        parsed = self._parse_json(stdout)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict) and "results" in parsed:
            return parsed["results"]
        return [parsed] if parsed else None

    async def symbols(self, repo_dir: str) -> Optional[List[Dict[str, Any]]]:
        """List all symbols in the repo."""
        if not self.available:
            return None
        code, stdout, stderr = await _run_subprocess(
            [_GITNEXUS_BIN, "symbols", repo_dir, "--format", "json"],
            timeout=_QUERY_TIMEOUT_S,
            cwd=repo_dir,
        )
        if code != 0:
            return None
        parsed = self._parse_json(stdout)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict) and "symbols" in parsed:
            return parsed["symbols"]
        return None

    async def callers(self, repo_dir: str, symbol: str) -> Optional[List[Dict[str, Any]]]:
        """Find all callers of a symbol."""
        return await self.query_cypher(
            repo_dir,
            f"MATCH (caller)-[:CALLS]->(target {{name: '{symbol}'}}) RETURN caller",
        )

    async def callees(self, repo_dir: str, symbol: str) -> Optional[List[Dict[str, Any]]]:
        """Find all callees of a symbol."""
        return await self.query_cypher(
            repo_dir,
            f"MATCH (source {{name: '{symbol}'}})-[:CALLS]->(callee) RETURN callee",
        )

    @staticmethod
    def _parse_json(raw: str) -> Optional[Any]:
        """Extract and parse JSON from CLI output (may have non-JSON preamble)."""
        raw = raw.strip()
        # Try direct parse first
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass
        # Try to find JSON array or object
        for start_char, end_char in [("[", "]"), ("{", "}")]:
            start = raw.find(start_char)
            if start == -1:
                continue
            end = raw.rfind(end_char)
            if end > start:
                try:
                    return json.loads(raw[start:end + 1])
                except json.JSONDecodeError:
                    continue
        return None


# Singleton
_gitnexus_cli = _GitNexusCLI()


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class GitNexusAnalyzer:
    """Code knowledge-graph analyzer for VEXT security agents.

    Clones a target repository, indexes it with GitNexus CLI (or falls back
    to regex/tree-sitter analysis), and provides methods for querying attack
    surface, data flows, vulnerable patterns, and blast-radius impact.

    Usage::

        analyzer = GitNexusAnalyzer()
        summary = await analyzer.analyze_repository("https://github.com/org/repo")
        surface = await analyzer.find_attack_surface("https://github.com/org/repo")
        vulns = await analyzer.find_vulnerable_patterns("sql_injection")

    All methods are async-safe and clean up temp directories after use.
    """

    def __init__(self, work_dir: Optional[str] = None) -> None:
        # Optional persistent work directory (skips clone if repo already present)
        self._work_dir = work_dir
        # Cache: repo_url -> (temp_dir_path, index_data)
        self._repo_cache: Dict[str, Tuple[str, Optional[Dict[str, Any]]]] = {}
        self._cli = _gitnexus_cli

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def cleanup(self) -> None:
        """Remove all cached temp directories."""
        for repo_url, (repo_dir, _) in list(self._repo_cache.items()):
            try:
                if repo_dir.startswith(tempfile.gettempdir()):
                    shutil.rmtree(repo_dir, ignore_errors=True)
            except Exception:
                pass
        self._repo_cache.clear()

    def __del__(self) -> None:
        self.cleanup()

    # ------------------------------------------------------------------
    # Clone + index
    # ------------------------------------------------------------------

    async def _ensure_repo(self, repo_url: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Clone and index a repository, returning (repo_dir, index_data).

        Results are cached so repeated calls with the same URL skip clone.
        """
        if repo_url in self._repo_cache:
            return self._repo_cache[repo_url]

        repo_dir = await self._clone_repo(repo_url)
        index_data = await self._index_repo(repo_dir)
        self._repo_cache[repo_url] = (repo_dir, index_data)
        return repo_dir, index_data

    async def _clone_repo(self, repo_url: str) -> str:
        """Clone a repository into a temp directory.

        Raises RuntimeError on failure.
        """
        base = self._work_dir or tempfile.mkdtemp(prefix="vext_gitnexus_")
        repo_name = self._repo_name_from_url(repo_url)
        dest = os.path.join(base, repo_name)

        if os.path.isdir(os.path.join(dest, ".git")):
            logger.info("GitNexus: repo already cloned at %s", dest)
            return dest

        os.makedirs(base, exist_ok=True)

        cmd = [
            "git", "clone",
            "--depth", str(_GIT_DEPTH),
            "--single-branch",
            "--no-tags",
            repo_url,
            dest,
        ]

        logger.info("GitNexus: cloning %s (depth=%d)", repo_url, _GIT_DEPTH)
        code, stdout, stderr = _run_subprocess_sync(cmd, timeout=_CLONE_TIMEOUT_S)

        if code != 0:
            raise RuntimeError(
                f"git clone failed (exit {code}): {stderr[:500]}"
            )

        # Size check
        repo_size_mb = self._dir_size_mb(dest)
        if repo_size_mb > _MAX_REPO_SIZE_MB:
            shutil.rmtree(dest, ignore_errors=True)
            raise RuntimeError(
                f"Repository too large: {repo_size_mb:.0f} MB "
                f"(limit: {_MAX_REPO_SIZE_MB} MB)"
            )

        logger.info("GitNexus: cloned %s (%.1f MB)", repo_url, repo_size_mb)
        return dest

    async def _index_repo(self, repo_dir: str) -> Optional[Dict[str, Any]]:
        """Index a repo with GitNexus CLI.  Returns None if CLI unavailable."""
        return await self._cli.index(repo_dir)

    # ------------------------------------------------------------------
    # Public API: analyze_repository
    # ------------------------------------------------------------------

    async def analyze_repository(self, repo_url: str) -> Dict[str, Any]:
        """Clone, index, and return a high-level summary.

        Returns dict with: entry_points, total_symbols, languages, communities,
        files_analyzed, index_source.
        """
        start = time.monotonic()
        repo_dir, index_data = await self._ensure_repo(repo_url)

        if index_data:
            # GitNexus CLI produced structured index
            result = {
                "repo_url": repo_url,
                "index_source": "gitnexus",
                "total_symbols": index_data.get("total_symbols", 0),
                "total_files": index_data.get("total_files", 0),
                "languages": index_data.get("languages", []),
                "communities": index_data.get("communities", []),
                "entry_points": index_data.get("entry_points", []),
                "analysis_duration_s": round(time.monotonic() - start, 2),
            }
        else:
            # Fallback: regex-based analysis
            files = self._collect_source_files(repo_dir)
            languages = list({self._detect_language(f) for f in files} - {""})
            entry_points = await self._find_entry_points_regex(repo_dir, files)
            symbols = self._count_symbols_regex(repo_dir, files)

            result = {
                "repo_url": repo_url,
                "index_source": "regex_fallback",
                "total_symbols": symbols,
                "total_files": len(files),
                "languages": sorted(languages),
                "communities": [],
                "entry_points": [ep.to_dict() for ep in entry_points],
                "analysis_duration_s": round(time.monotonic() - start, 2),
            }

        logger.info(
            "GitNexus: analyzed %s — %d symbols, %d files, %d entry points (%.1fs)",
            repo_url,
            result["total_symbols"],
            result["total_files"],
            len(result["entry_points"]),
            result["analysis_duration_s"],
        )
        return result

    # ------------------------------------------------------------------
    # Public API: find_attack_surface
    # ------------------------------------------------------------------

    async def find_attack_surface(self, repo_url: str) -> List[Dict[str, Any]]:
        """Find all HTTP handlers, API endpoints, and user-input processing functions.

        Returns a list of dicts with route, method, handler, file, line, parameters.
        """
        repo_dir, index_data = await self._ensure_repo(repo_url)

        # Try GitNexus Cypher query first
        if self._cli.available:
            cypher = (
                "MATCH (ep)-[:HANDLES]->(route) "
                "WHERE ep.kind = 'endpoint' OR ep.kind = 'handler' "
                "RETURN ep, route"
            )
            results = await self._cli.query_cypher(repo_dir, cypher)
            if results:
                return [self._normalize_endpoint(r) for r in results]

        # Fallback: regex-based entry-point detection
        files = self._collect_source_files(repo_dir)
        entry_points = await self._find_entry_points_regex(repo_dir, files)

        # Also find user-input processing (request.form, request.args, req.body, etc.)
        input_handlers = self._find_input_handlers(repo_dir, files)

        surface = [ep.to_dict() for ep in entry_points]
        surface.extend(input_handlers)
        return surface

    # ------------------------------------------------------------------
    # Public API: trace_data_flow
    # ------------------------------------------------------------------

    async def trace_data_flow(
        self,
        symbol: str,
        direction: str = "callers",
        repo_url: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Trace the call chain from/to a symbol.

        Args:
            symbol: Function or method name to trace.
            direction: "callers" (who calls this?) or "callees" (what does this call?).
            repo_url: Repository URL. Uses last analyzed repo if None.

        Returns list of DataFlowEdge dicts.
        """
        if repo_url is None and self._repo_cache:
            repo_url = next(iter(self._repo_cache))
        if repo_url is None:
            return [{"error": "No repository loaded. Call analyze_repository first."}]

        repo_dir, _ = await self._ensure_repo(repo_url)

        # Try GitNexus CLI
        if self._cli.available:
            if direction == "callers":
                results = await self._cli.callers(repo_dir, symbol)
            else:
                results = await self._cli.callees(repo_dir, symbol)
            if results:
                return [self._normalize_flow_edge(r, symbol, direction) for r in results]

        # Fallback: grep-based call tracing
        return self._trace_calls_regex(repo_dir, symbol, direction)

    # ------------------------------------------------------------------
    # Public API: find_vulnerable_patterns
    # ------------------------------------------------------------------

    async def find_vulnerable_patterns(
        self,
        pattern_type: str,
        repo_url: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Search for known dangerous code patterns.

        Supported pattern_type values:
            sql_injection, command_injection, xss, crypto_weakness,
            hardcoded_secrets, deserialization, path_traversal, auth_bypass

        Returns list of PatternMatch dicts with severity, file_path, line,
        snippet, confidence, cwe_id, remediation.
        """
        if repo_url is None and self._repo_cache:
            repo_url = next(iter(self._repo_cache))
        if repo_url is None:
            return [{"error": "No repository loaded. Call analyze_repository first."}]

        repo_dir, _ = await self._ensure_repo(repo_url)

        # Find matching pattern definition
        pattern_def = None
        for pd in _VULN_PATTERNS:
            if pd["type"] == pattern_type:
                pattern_def = pd
                break

        if pattern_def is None:
            return [{"error": f"Unknown pattern_type: {pattern_type}. Supported: {[p['type'] for p in _VULN_PATTERNS]}"}]

        # Try GitNexus Cypher for structural patterns
        if self._cli.available:
            cypher_results = await self._query_vuln_pattern_cypher(
                repo_dir, pattern_type, pattern_def,
            )
            if cypher_results:
                return cypher_results

        # Fallback: regex scan
        files = self._collect_source_files(repo_dir)
        return self._scan_patterns_regex(repo_dir, files, pattern_def)

    # ------------------------------------------------------------------
    # Public API: impact_analysis
    # ------------------------------------------------------------------

    async def impact_analysis(
        self,
        symbol: str,
        repo_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Calculate the blast radius of a vulnerable function.

        Given a function name, determines:
        - How many other functions call it (directly and transitively)
        - How many HTTP entry points can reach it
        - What data stores it touches
        - Overall risk score (0-10)
        """
        if repo_url is None and self._repo_cache:
            repo_url = next(iter(self._repo_cache))
        if repo_url is None:
            return {"error": "No repository loaded. Call analyze_repository first."}

        repo_dir, _ = await self._ensure_repo(repo_url)

        # Try GitNexus for full graph traversal
        if self._cli.available:
            impact = await self._impact_via_gitnexus(repo_dir, symbol)
            if impact:
                return impact

        # Fallback: regex-based impact estimation
        return self._impact_regex(repo_dir, symbol)

    # ------------------------------------------------------------------
    # Public API: generate_security_map
    # ------------------------------------------------------------------

    async def generate_security_map(self, repo_url: str) -> Dict[str, Any]:
        """Full security-focused analysis of a repository.

        Combines: entry points, auth flows, data stores, crypto usage,
        third-party dependencies, and top vulnerable patterns.
        """
        start = time.monotonic()
        repo_dir, index_data = await self._ensure_repo(repo_url)
        files = self._collect_source_files(repo_dir)

        # Run all analyses
        entry_points = await self.find_attack_surface(repo_url)

        # Scan all pattern types
        all_vulns: List[Dict[str, Any]] = []
        for pd in _VULN_PATTERNS:
            matches = await self.find_vulnerable_patterns(pd["type"], repo_url)
            # Filter out error dicts
            all_vulns.extend(m for m in matches if "error" not in m)

        # Sort by severity priority
        severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
        all_vulns.sort(key=lambda v: severity_order.get(v.get("severity", "info"), 5))

        # Detect auth flows
        auth_flows = self._detect_auth_flows(repo_dir, files)

        # Detect data stores
        data_stores = self._detect_data_stores(repo_dir, files)

        # Detect crypto usage
        crypto_usage = [v for v in all_vulns if v.get("pattern_type") == "crypto_weakness"]
        # Remove crypto from general vulns to avoid duplication
        non_crypto_vulns = [v for v in all_vulns if v.get("pattern_type") != "crypto_weakness"]

        # Parse dependencies
        deps = self._parse_dependencies(repo_dir)

        languages = list({self._detect_language(f) for f in files} - {""})

        sec_map = SecurityMap(
            repo_url=repo_url,
            total_symbols=self._count_symbols_regex(repo_dir, files),
            total_files=len(files),
            languages=sorted(languages),
            entry_points=entry_points[:100],
            auth_flows=auth_flows[:50],
            data_stores=data_stores[:50],
            crypto_usage=crypto_usage[:50],
            third_party_deps=deps[:200],
            vulnerable_patterns=non_crypto_vulns[:200],
            analysis_duration_s=round(time.monotonic() - start, 2),
        )

        logger.info(
            "GitNexus: security map for %s — %d entry points, %d vulns, "
            "%d deps (%.1fs)",
            repo_url, len(entry_points), len(all_vulns), len(deps),
            sec_map.analysis_duration_s,
        )
        return sec_map.to_dict()

    # ------------------------------------------------------------------
    # Public API: cypher_query
    # ------------------------------------------------------------------

    async def cypher_query(
        self,
        query: str,
        repo_url: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Execute a raw Cypher query against the knowledge graph.

        Requires GitNexus CLI. Returns empty list if CLI is unavailable.
        """
        if not self._cli.available:
            return [{"error": "GitNexus CLI not available. Install via: npm install -g gitnexus"}]

        if repo_url is None and self._repo_cache:
            repo_url = next(iter(self._repo_cache))
        if repo_url is None:
            return [{"error": "No repository loaded. Call analyze_repository first."}]

        repo_dir, _ = await self._ensure_repo(repo_url)
        results = await self._cli.query_cypher(repo_dir, query)
        return results or []

    # ------------------------------------------------------------------
    # Fallback: regex-based entry point detection
    # ------------------------------------------------------------------

    async def _find_entry_points_regex(
        self, repo_dir: str, files: List[str],
    ) -> List[EntryPoint]:
        """Scan source files for HTTP route definitions."""
        entry_points: List[EntryPoint] = []

        for fpath in files:
            lang = self._detect_language(fpath)
            if not lang:
                continue

            patterns = _ROUTE_PATTERNS.get(lang, [])
            if not patterns:
                continue

            try:
                content = Path(fpath).read_text(errors="replace")
            except Exception:
                continue

            lines = content.splitlines()
            for line_no, line in enumerate(lines, start=1):
                for pattern in patterns:
                    m = pattern.search(line)
                    if m:
                        route = m.group(1)
                        method = self._extract_http_method(line, lang)
                        handler = self._extract_handler_name(lines, line_no, lang)
                        params = self._extract_route_params(route)
                        rel_path = os.path.relpath(fpath, repo_dir)

                        entry_points.append(EntryPoint(
                            route=route,
                            method=method,
                            handler_function=handler,
                            file_path=rel_path,
                            line=line_no,
                            parameters=params,
                            auth_required=self._check_auth_decorator(lines, line_no),
                            framework=self._detect_framework(content, lang),
                        ))

        return entry_points

    def _find_input_handlers(
        self, repo_dir: str, files: List[str],
    ) -> List[Dict[str, Any]]:
        """Find functions that process user input directly."""
        input_patterns = {
            "python": [
                re.compile(r'(?:request\.(?:form|args|json|data|files|values|get_json)\b)'),
                re.compile(r'(?:request\.GET|request\.POST|request\.body)\b'),
            ],
            "javascript": [
                re.compile(r'req\.(?:body|query|params|headers|cookies)\b'),
            ],
            "java": [
                re.compile(r'request\.getParameter\s*\('),
                re.compile(r'@RequestBody|@RequestParam|@PathVariable'),
            ],
            "php": [
                re.compile(r'\$_(?:GET|POST|REQUEST|COOKIE|FILES)\b'),
            ],
        }

        results: List[Dict[str, Any]] = []
        seen_files: set = set()

        for fpath in files:
            lang = self._detect_language(fpath)
            patterns = input_patterns.get(lang, [])
            if not patterns:
                continue

            try:
                content = Path(fpath).read_text(errors="replace")
            except Exception:
                continue

            rel_path = os.path.relpath(fpath, repo_dir)
            lines = content.splitlines()
            for line_no, line in enumerate(lines, start=1):
                for pattern in patterns:
                    if pattern.search(line):
                        if rel_path not in seen_files:
                            seen_files.add(rel_path)
                        results.append({
                            "type": "input_handler",
                            "file_path": rel_path,
                            "line": line_no,
                            "snippet": line.strip()[:200],
                            "language": lang,
                        })

            if len(results) > 500:
                break

        return results[:500]

    # ------------------------------------------------------------------
    # Fallback: regex-based pattern scanning
    # ------------------------------------------------------------------

    def _scan_patterns_regex(
        self,
        repo_dir: str,
        files: List[str],
        pattern_def: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Scan files with vulnerability regex patterns."""
        matches: List[Dict[str, Any]] = []
        pattern_type = pattern_def["type"]
        severity = pattern_def["severity"]
        if isinstance(severity, Severity):
            severity = severity.value
        cwe = pattern_def["cwe"]
        description = pattern_def["description"]
        remediation = pattern_def["remediation"]
        lang_patterns = pattern_def["patterns"]

        for fpath in files:
            lang = self._detect_language(fpath)

            # Collect applicable regex patterns: language-specific + universal
            applicable: List[str] = []
            if lang and lang in lang_patterns:
                applicable.extend(lang_patterns[lang])
            if "_universal" in lang_patterns:
                applicable.extend(lang_patterns["_universal"])
            if not applicable:
                continue

            try:
                content = Path(fpath).read_text(errors="replace")
            except Exception:
                continue

            lines = content.splitlines()
            rel_path = os.path.relpath(fpath, repo_dir)

            for regex_str in applicable:
                try:
                    regex = re.compile(regex_str, re.IGNORECASE | re.MULTILINE)
                except re.error:
                    continue

                for m in regex.finditer(content):
                    # Calculate line number from match position
                    line_no = content[:m.start()].count("\n") + 1
                    snippet_line = lines[line_no - 1] if line_no <= len(lines) else ""

                    # Confidence heuristic: more specific matches get higher confidence
                    confidence = 0.6
                    if any(kw in snippet_line.lower() for kw in ("request", "input", "param", "user")):
                        confidence = 0.8
                    if any(kw in snippet_line.lower() for kw in ("eval", "exec", "system", "pickle")):
                        confidence = 0.9

                    # Determine enclosing function name
                    enclosing = self._find_enclosing_function(lines, line_no, lang)

                    matches.append(PatternMatch(
                        pattern_type=pattern_type,
                        severity=severity,
                        file_path=rel_path,
                        line=line_no,
                        symbol=enclosing,
                        snippet=snippet_line.strip()[:300],
                        description=description,
                        confidence=confidence,
                        cwe_id=cwe,
                        remediation=remediation,
                    ).to_dict())

            if len(matches) > 500:
                break

        # Deduplicate by (file, line, pattern_type)
        seen: set = set()
        deduped: List[Dict[str, Any]] = []
        for m in matches:
            key = (m["file_path"], m["line"], m["pattern_type"])
            if key not in seen:
                seen.add(key)
                deduped.append(m)

        return deduped[:500]

    # ------------------------------------------------------------------
    # Fallback: regex-based call tracing
    # ------------------------------------------------------------------

    def _trace_calls_regex(
        self,
        repo_dir: str,
        symbol: str,
        direction: str,
    ) -> List[Dict[str, Any]]:
        """Grep for function calls to/from a symbol."""
        files = self._collect_source_files(repo_dir)
        edges: List[Dict[str, Any]] = []

        if direction == "callers":
            # Find files that call this symbol
            call_re = re.compile(
                rf"""\b{re.escape(symbol)}\s*\(""", re.MULTILINE,
            )
        else:
            # Find what this symbol calls: first locate the function body, then
            # extract calls from it
            call_re = None

        for fpath in files:
            try:
                content = Path(fpath).read_text(errors="replace")
            except Exception:
                continue

            lines = content.splitlines()
            rel_path = os.path.relpath(fpath, repo_dir)
            lang = self._detect_language(fpath)

            if direction == "callers" and call_re is not None:
                for m in call_re.finditer(content):
                    line_no = content[:m.start()].count("\n") + 1
                    caller = self._find_enclosing_function(lines, line_no, lang)
                    if caller and caller != symbol:
                        edges.append(DataFlowEdge(
                            source_symbol=caller,
                            source_file=rel_path,
                            source_line=line_no,
                            target_symbol=symbol,
                            target_file="",
                            target_line=0,
                            relationship="calls",
                        ).to_dict())
            elif direction == "callees":
                # Find the function definition and scan its body for calls
                func_body = self._extract_function_body(content, symbol, lang)
                if func_body:
                    body_text, body_start_line = func_body
                    # Extract all function-call-like patterns
                    callee_re = re.compile(r'\b(\w+)\s*\(')
                    for m in callee_re.finditer(body_text):
                        callee = m.group(1)
                        # Skip language keywords
                        if callee in ("if", "for", "while", "return", "print",
                                      "def", "class", "import", "from", "with",
                                      "try", "except", "raise", "assert", "yield",
                                      "new", "var", "let", "const", "function"):
                            continue
                        callee_line = body_text[:m.start()].count("\n") + body_start_line
                        edges.append(DataFlowEdge(
                            source_symbol=symbol,
                            source_file=rel_path,
                            source_line=body_start_line,
                            target_symbol=callee,
                            target_file="",
                            target_line=callee_line,
                            relationship="calls",
                        ).to_dict())

            if len(edges) > 200:
                break

        # Deduplicate
        seen: set = set()
        deduped: List[Dict[str, Any]] = []
        for e in edges:
            key = (e["source_symbol"], e["target_symbol"], e["source_file"])
            if key not in seen:
                seen.add(key)
                deduped.append(e)

        return deduped

    # ------------------------------------------------------------------
    # Fallback: regex-based impact analysis
    # ------------------------------------------------------------------

    def _impact_regex(self, repo_dir: str, symbol: str) -> Dict[str, Any]:
        """Estimate blast radius using grep-based analysis."""
        files = self._collect_source_files(repo_dir)

        # Find all direct callers
        callers = self._trace_calls_regex(repo_dir, symbol, "callers")
        direct_caller_names = {c["source_symbol"] for c in callers}

        # Transitive callers: one more hop
        transitive_callers: set = set()
        for caller_name in list(direct_caller_names)[:20]:
            indirect = self._trace_calls_regex(repo_dir, caller_name, "callers")
            transitive_callers.update(c["source_symbol"] for c in indirect)
        transitive_callers -= direct_caller_names
        transitive_callers.discard(symbol)

        # Count entry points that reach this symbol
        all_callers = direct_caller_names | transitive_callers | {symbol}
        entry_points_reached: List[str] = []

        for fpath in files:
            lang = self._detect_language(fpath)
            patterns = _ROUTE_PATTERNS.get(lang, [])
            if not patterns:
                continue
            try:
                content = Path(fpath).read_text(errors="replace")
            except Exception:
                continue

            lines = content.splitlines()
            for line_no, line in enumerate(lines, start=1):
                for pattern in patterns:
                    m = pattern.search(line)
                    if m:
                        route = m.group(1)
                        handler = self._extract_handler_name(lines, line_no, lang)
                        if handler in all_callers:
                            entry_points_reached.append(route)

        # Risk score: more callers + more entry points = higher risk
        risk = min(10.0, (
            len(direct_caller_names) * 1.0
            + len(transitive_callers) * 0.5
            + len(entry_points_reached) * 2.0
        ))

        # Find symbol file location
        symbol_file = ""
        for fpath in files:
            try:
                content = Path(fpath).read_text(errors="replace")
            except Exception:
                continue
            if re.search(rf'(?:def|function|func)\s+{re.escape(symbol)}\b', content):
                symbol_file = os.path.relpath(fpath, repo_dir)
                break

        return ImpactResult(
            symbol=symbol,
            file_path=symbol_file,
            direct_callers=len(direct_caller_names),
            transitive_callers=len(transitive_callers),
            entry_points_reached=len(entry_points_reached),
            data_stores_affected=0,
            entry_point_routes=entry_points_reached[:20],
            caller_chain=[
                {"symbol": c, "relationship": "direct_caller"}
                for c in sorted(direct_caller_names)[:20]
            ] + [
                {"symbol": c, "relationship": "transitive_caller"}
                for c in sorted(transitive_callers)[:20]
            ],
            risk_score=round(risk, 1),
        ).to_dict()

    # ------------------------------------------------------------------
    # GitNexus Cypher helpers
    # ------------------------------------------------------------------

    async def _query_vuln_pattern_cypher(
        self,
        repo_dir: str,
        pattern_type: str,
        pattern_def: Dict[str, Any],
    ) -> Optional[List[Dict[str, Any]]]:
        """Use GitNexus Cypher to find structural vulnerability patterns."""
        # Map pattern types to Cypher queries
        cypher_map: Dict[str, str] = {
            "sql_injection": (
                "MATCH (func)-[:CALLS]->(db_call) "
                "WHERE db_call.name IN ['execute', 'query', 'raw', 'extra'] "
                "AND (func)-[:READS]->(input {kind: 'user_input'}) "
                "RETURN func, db_call"
            ),
            "command_injection": (
                "MATCH (func)-[:CALLS]->(cmd) "
                "WHERE cmd.name IN ['system', 'exec', 'popen', 'Popen', 'check_output'] "
                "RETURN func, cmd"
            ),
            "deserialization": (
                "MATCH (func)-[:CALLS]->(deser) "
                "WHERE deser.name IN ['loads', 'load', 'Unpickler', 'readObject'] "
                "RETURN func, deser"
            ),
            "path_traversal": (
                "MATCH (func)-[:CALLS]->(file_op) "
                "WHERE file_op.name IN ['open', 'readFile', 'sendFile', 'readFileSync'] "
                "AND (func)-[:READS]->(input {kind: 'user_input'}) "
                "RETURN func, file_op"
            ),
        }

        cypher = cypher_map.get(pattern_type)
        if not cypher:
            return None

        results = await self._cli.query_cypher(repo_dir, cypher)
        if not results:
            return None

        severity = pattern_def["severity"]
        if isinstance(severity, Severity):
            severity = severity.value

        return [
            PatternMatch(
                pattern_type=pattern_type,
                severity=severity,
                file_path=r.get("file", r.get("func", {}).get("file", "")),
                line=r.get("line", r.get("func", {}).get("line", 0)),
                symbol=r.get("name", r.get("func", {}).get("name", "")),
                snippet=r.get("snippet", ""),
                description=pattern_def["description"],
                confidence=0.85,
                cwe_id=pattern_def["cwe"],
                remediation=pattern_def["remediation"],
            ).to_dict()
            for r in results
        ]

    async def _impact_via_gitnexus(
        self, repo_dir: str, symbol: str,
    ) -> Optional[Dict[str, Any]]:
        """Use GitNexus graph traversal for impact analysis."""
        # Direct callers
        direct = await self._cli.callers(repo_dir, symbol) or []

        # Transitive: BFS via Cypher
        transitive_cypher = (
            f"MATCH path = (entry)-[:CALLS*2..5]->(target {{name: '{symbol}'}}) "
            f"RETURN DISTINCT entry, length(path) as depth "
            f"ORDER BY depth LIMIT 50"
        )
        transitive = await self._cli.query_cypher(repo_dir, transitive_cypher) or []

        # Entry points reaching the symbol
        ep_cypher = (
            f"MATCH path = (ep)-[:CALLS*1..8]->(target {{name: '{symbol}'}}) "
            f"WHERE ep.kind = 'endpoint' OR ep.kind = 'handler' "
            f"RETURN ep.route as route, ep.name as handler, length(path) as depth "
            f"LIMIT 20"
        )
        eps = await self._cli.query_cypher(repo_dir, ep_cypher) or []

        risk = min(10.0, len(direct) * 1.0 + len(transitive) * 0.3 + len(eps) * 2.0)

        return ImpactResult(
            symbol=symbol,
            file_path="",
            direct_callers=len(direct),
            transitive_callers=len(transitive),
            entry_points_reached=len(eps),
            entry_point_routes=[e.get("route", "") for e in eps if e.get("route")],
            caller_chain=[
                {"symbol": c.get("name", ""), "relationship": "direct_caller"}
                for c in direct[:20]
            ],
            risk_score=round(risk, 1),
        ).to_dict()

    # ------------------------------------------------------------------
    # Auth flow detection
    # ------------------------------------------------------------------

    def _detect_auth_flows(
        self, repo_dir: str, files: List[str],
    ) -> List[Dict[str, Any]]:
        """Detect authentication and authorization patterns."""
        auth_patterns = [
            re.compile(r'(?:login|authenticate|sign_?in|log_?in)\s*[(\{]', re.I),
            re.compile(r'(?:jwt|token|session|cookie)\.(?:sign|verify|decode|create)', re.I),
            re.compile(r'(?:bcrypt|argon2|scrypt|pbkdf2)', re.I),
            re.compile(r'(?:oauth|openid|saml|ldap|sso)', re.I),
            re.compile(r'@(?:login_required|auth_required|requires_auth|Authenticated)', re.I),
            re.compile(r'(?:permission|role|rbac|acl|authorize)', re.I),
        ]

        results: List[Dict[str, Any]] = []

        for fpath in files:
            try:
                content = Path(fpath).read_text(errors="replace")
            except Exception:
                continue

            rel_path = os.path.relpath(fpath, repo_dir)
            lines = content.splitlines()

            for pattern in auth_patterns:
                for m in pattern.finditer(content):
                    line_no = content[:m.start()].count("\n") + 1
                    results.append({
                        "type": "auth_flow",
                        "file_path": rel_path,
                        "line": line_no,
                        "snippet": lines[line_no - 1].strip()[:200] if line_no <= len(lines) else "",
                        "matched": m.group(0),
                    })

            if len(results) > 200:
                break

        # Deduplicate by file + line
        seen: set = set()
        deduped: List[Dict[str, Any]] = []
        for r in results:
            key = (r["file_path"], r["line"])
            if key not in seen:
                seen.add(key)
                deduped.append(r)

        return deduped[:50]

    # ------------------------------------------------------------------
    # Data store detection
    # ------------------------------------------------------------------

    def _detect_data_stores(
        self, repo_dir: str, files: List[str],
    ) -> List[Dict[str, Any]]:
        """Detect database connections, ORMs, and file storage usage."""
        store_patterns = [
            re.compile(r'(?:DATABASE_URL|SQLALCHEMY|DATABASES|mongoose\.connect|sequelize|prisma|typeorm)', re.I),
            re.compile(r'(?:CREATE\s+TABLE|ALTER\s+TABLE|DROP\s+TABLE)', re.I),
            re.compile(r'(?:redis|memcached|elasticsearch|mongo)\s*[.(]', re.I),
            re.compile(r'(?:S3|s3_client|boto3|aws_s3|storage\.bucket)', re.I),
            re.compile(r'(?:sqlite|postgresql|mysql|mariadb|mssql)', re.I),
        ]

        results: List[Dict[str, Any]] = []

        for fpath in files:
            try:
                content = Path(fpath).read_text(errors="replace")
            except Exception:
                continue

            rel_path = os.path.relpath(fpath, repo_dir)
            lines = content.splitlines()

            for pattern in store_patterns:
                for m in pattern.finditer(content):
                    line_no = content[:m.start()].count("\n") + 1
                    results.append({
                        "type": "data_store",
                        "file_path": rel_path,
                        "line": line_no,
                        "snippet": lines[line_no - 1].strip()[:200] if line_no <= len(lines) else "",
                        "store_type": m.group(0).strip(),
                    })

            if len(results) > 200:
                break

        seen: set = set()
        deduped: List[Dict[str, Any]] = []
        for r in results:
            key = (r["file_path"], r["line"])
            if key not in seen:
                seen.add(key)
                deduped.append(r)

        return deduped[:50]

    # ------------------------------------------------------------------
    # Dependency parsing
    # ------------------------------------------------------------------

    def _parse_dependencies(self, repo_dir: str) -> List[Dict[str, Any]]:
        """Parse third-party dependencies from manifest files."""
        deps: List[Dict[str, Any]] = []

        # Python: requirements.txt, pyproject.toml, setup.py
        for req_file in ("requirements.txt", "requirements-dev.txt", "requirements-prod.txt"):
            req_path = os.path.join(repo_dir, req_file)
            if os.path.isfile(req_path):
                try:
                    for line in Path(req_path).read_text(errors="replace").splitlines():
                        line = line.strip()
                        if line and not line.startswith("#") and not line.startswith("-"):
                            parts = re.split(r"[><=~!;]", line, maxsplit=1)
                            name = parts[0].strip()
                            version = parts[1].strip() if len(parts) > 1 else "unknown"
                            if name:
                                deps.append({
                                    "name": name,
                                    "version": version,
                                    "ecosystem": "pypi",
                                    "source_file": req_file,
                                })
                except Exception:
                    pass

        # Node.js: package.json
        pkg_path = os.path.join(repo_dir, "package.json")
        if os.path.isfile(pkg_path):
            try:
                pkg = json.loads(Path(pkg_path).read_text(errors="replace"))
                for dep_type in ("dependencies", "devDependencies"):
                    for name, version in (pkg.get(dep_type) or {}).items():
                        deps.append({
                            "name": name,
                            "version": version,
                            "ecosystem": "npm",
                            "source_file": "package.json",
                            "dev": dep_type == "devDependencies",
                        })
            except (json.JSONDecodeError, Exception):
                pass

        # Go: go.mod
        gomod_path = os.path.join(repo_dir, "go.mod")
        if os.path.isfile(gomod_path):
            try:
                in_require = False
                for line in Path(gomod_path).read_text(errors="replace").splitlines():
                    line = line.strip()
                    if line.startswith("require"):
                        in_require = True
                        continue
                    if line == ")":
                        in_require = False
                        continue
                    if in_require and line:
                        parts = line.split()
                        if len(parts) >= 2:
                            deps.append({
                                "name": parts[0],
                                "version": parts[1],
                                "ecosystem": "go",
                                "source_file": "go.mod",
                            })
            except Exception:
                pass

        # Java: pom.xml (simple extraction)
        pom_path = os.path.join(repo_dir, "pom.xml")
        if os.path.isfile(pom_path):
            try:
                content = Path(pom_path).read_text(errors="replace")
                dep_re = re.compile(
                    r"<dependency>\s*<groupId>([^<]+)</groupId>\s*<artifactId>([^<]+)</artifactId>\s*(?:<version>([^<]+)</version>)?",
                    re.DOTALL,
                )
                for m in dep_re.finditer(content):
                    deps.append({
                        "name": f"{m.group(1)}:{m.group(2)}",
                        "version": m.group(3) or "unknown",
                        "ecosystem": "maven",
                        "source_file": "pom.xml",
                    })
            except Exception:
                pass

        # Ruby: Gemfile
        gemfile_path = os.path.join(repo_dir, "Gemfile")
        if os.path.isfile(gemfile_path):
            try:
                gem_re = re.compile(r'gem\s+[\'"](\w[\w-]*)[\'"](?:\s*,\s*[\'"]([^\'"]+)[\'"])?')
                for line in Path(gemfile_path).read_text(errors="replace").splitlines():
                    m = gem_re.search(line)
                    if m:
                        deps.append({
                            "name": m.group(1),
                            "version": m.group(2) or "unknown",
                            "ecosystem": "rubygems",
                            "source_file": "Gemfile",
                        })
            except Exception:
                pass

        return deps

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------

    @staticmethod
    def _collect_source_files(repo_dir: str) -> List[str]:
        """Collect all source files, excluding vendor/node_modules/test fixtures."""
        skip_dirs = {
            "node_modules", "vendor", ".git", "__pycache__", ".tox",
            ".venv", "venv", "env", ".mypy_cache", ".pytest_cache",
            "dist", "build", "target", ".next", ".nuxt", "coverage",
        }
        source_exts = set(_EXTENSION_TO_LANG.keys())
        files: List[str] = []

        for root, dirs, filenames in os.walk(repo_dir, topdown=True):
            # Prune skipped directories
            dirs[:] = [d for d in dirs if d not in skip_dirs]
            for fname in filenames:
                ext = os.path.splitext(fname)[1].lower()
                if ext in source_exts:
                    files.append(os.path.join(root, fname))
                    if len(files) > 10_000:
                        return files

        return files

    @staticmethod
    def _detect_language(fpath: str) -> str:
        ext = os.path.splitext(fpath)[1].lower()
        return _EXTENSION_TO_LANG.get(ext, "")

    @staticmethod
    def _repo_name_from_url(url: str) -> str:
        parsed = urlparse(url)
        path = parsed.path.rstrip("/")
        name = path.rsplit("/", 1)[-1]
        if name.endswith(".git"):
            name = name[:-4]
        return name or "repo"

    @staticmethod
    def _dir_size_mb(path: str) -> float:
        total = 0
        for root, _dirs, filenames in os.walk(path):
            for f in filenames:
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
        return total / (1024 * 1024)

    @staticmethod
    def _extract_http_method(line: str, lang: str) -> str:
        """Extract HTTP method from a route definition line."""
        line_lower = line.lower()
        for method in ("get", "post", "put", "delete", "patch", "options", "head"):
            if f".{method}" in line_lower or f"@{method}" in line_lower:
                return method.upper()
        if "route" in line_lower:
            # Check for methods= parameter
            m = re.search(r'methods\s*=\s*\[([^\]]+)\]', line, re.I)
            if m:
                return m.group(1).replace("'", "").replace('"', "").strip().upper()
        return "GET"

    @staticmethod
    def _extract_handler_name(
        lines: List[str], route_line: int, lang: str,
    ) -> str:
        """Extract the handler function name from the line after a route decorator."""
        # Look at the next few lines for a function definition
        for offset in range(0, 5):
            idx = route_line - 1 + offset
            if idx >= len(lines):
                break
            line = lines[idx]
            m = re.search(r'(?:def|function|func|async\s+def)\s+(\w+)', line)
            if m:
                return m.group(1)
        return ""

    @staticmethod
    def _extract_route_params(route: str) -> List[str]:
        """Extract path parameters from a route string like /api/{id}/items/:name."""
        params: List[str] = []
        # {param} style
        params.extend(re.findall(r'\{(\w+)\}', route))
        # :param style
        params.extend(re.findall(r':(\w+)', route))
        # <param> style (Flask)
        params.extend(re.findall(r'<(?:\w+:)?(\w+)>', route))
        return params

    @staticmethod
    def _check_auth_decorator(lines: List[str], route_line: int) -> bool:
        """Check if nearby decorators indicate authentication is required."""
        auth_keywords = ("login_required", "auth_required", "requires_auth",
                         "authenticated", "jwt_required", "token_required",
                         "permission_required", "IsAuthenticated")
        start = max(0, route_line - 5)
        end = min(len(lines), route_line + 2)
        context = " ".join(lines[start:end])
        return any(kw in context for kw in auth_keywords)

    @staticmethod
    def _detect_framework(content: str, lang: str) -> str:
        """Detect the web framework from imports/requires."""
        framework_signals: Dict[str, List[Tuple[str, str]]] = {
            "python": [
                ("flask", "Flask"), ("django", "Django"), ("fastapi", "FastAPI"),
                ("tornado", "Tornado"), ("aiohttp", "aiohttp"), ("sanic", "Sanic"),
            ],
            "javascript": [
                ("express", "Express"), ("koa", "Koa"), ("fastify", "Fastify"),
                ("hapi", "Hapi"), ("next", "Next.js"), ("nuxt", "Nuxt"),
                ("nest", "NestJS"),
            ],
            "java": [
                ("springframework", "Spring"), ("javax.ws.rs", "JAX-RS"),
                ("io.micronaut", "Micronaut"),
            ],
            "php": [
                ("laravel", "Laravel"), ("symfony", "Symfony"),
                ("codeigniter", "CodeIgniter"),
            ],
            "ruby": [
                ("sinatra", "Sinatra"), ("rails", "Rails"),
            ],
            "go": [
                ("gin-gonic", "Gin"), ("gorilla/mux", "Gorilla"),
                ("echo", "Echo"), ("fiber", "Fiber"),
            ],
        }

        for signal, name in framework_signals.get(lang, []):
            if signal in content.lower():
                return name
        return ""

    @staticmethod
    def _find_enclosing_function(
        lines: List[str], target_line: int, lang: str,
    ) -> str:
        """Walk backwards from target_line to find the enclosing function name."""
        func_re = _CALL_PATTERNS.get(lang)
        if not func_re:
            func_re = re.compile(r'(?:def|function|func)\s+(\w+)')

        for i in range(target_line - 1, max(target_line - 100, -1), -1):
            if i < 0 or i >= len(lines):
                continue
            m = func_re.search(lines[i])
            if m:
                # Return first non-None group
                for g in m.groups():
                    if g:
                        return g
        return ""

    @staticmethod
    def _extract_function_body(
        content: str, func_name: str, lang: str,
    ) -> Optional[Tuple[str, int]]:
        """Extract the body of a function by name. Returns (body_text, start_line)."""
        lines = content.splitlines()

        # Find the function definition line
        func_pattern = re.compile(
            rf'(?:def|function|func|async\s+def)\s+{re.escape(func_name)}\s*\(',
        )

        for i, line in enumerate(lines):
            if func_pattern.search(line):
                start_line = i + 1
                # For Python: collect lines with deeper indentation
                if lang == "python":
                    base_indent = len(line) - len(line.lstrip())
                    body_lines: List[str] = []
                    for j in range(i + 1, min(i + 200, len(lines))):
                        l = lines[j]
                        if l.strip() == "":
                            body_lines.append(l)
                            continue
                        indent = len(l) - len(l.lstrip())
                        if indent <= base_indent:
                            break
                        body_lines.append(l)
                    if body_lines:
                        return "\n".join(body_lines), start_line
                else:
                    # For brace languages: count braces
                    brace_count = 0
                    started = False
                    body_lines_b: List[str] = []
                    for j in range(i, min(i + 300, len(lines))):
                        l = lines[j]
                        brace_count += l.count("{") - l.count("}")
                        if "{" in l:
                            started = True
                        if started:
                            body_lines_b.append(l)
                        if started and brace_count <= 0:
                            break
                    if body_lines_b:
                        return "\n".join(body_lines_b), start_line

        return None

    def _count_symbols_regex(self, repo_dir: str, files: List[str]) -> int:
        """Count total function/class definitions across all files."""
        count = 0
        for fpath in files:
            lang = self._detect_language(fpath)
            pattern = _CALL_PATTERNS.get(lang)
            if not pattern:
                continue
            try:
                content = Path(fpath).read_text(errors="replace")
                count += len(pattern.findall(content))
            except Exception:
                pass
        return count

    @staticmethod
    def _normalize_endpoint(raw: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize a GitNexus endpoint result to a standard dict."""
        ep = raw.get("ep", raw)
        route_obj = raw.get("route", {})
        return {
            "route": route_obj.get("path", ep.get("route", "")),
            "method": ep.get("method", "GET"),
            "handler_function": ep.get("name", ""),
            "file_path": ep.get("file", ""),
            "line": ep.get("line", 0),
            "parameters": ep.get("parameters", []),
            "framework": ep.get("framework", ""),
        }

    @staticmethod
    def _normalize_flow_edge(
        raw: Dict[str, Any], symbol: str, direction: str,
    ) -> Dict[str, Any]:
        """Normalize a GitNexus call-graph result to a DataFlowEdge dict."""
        node = raw.get("caller", raw.get("callee", raw))
        if direction == "callers":
            return DataFlowEdge(
                source_symbol=node.get("name", ""),
                source_file=node.get("file", ""),
                source_line=node.get("line", 0),
                target_symbol=symbol,
                target_file="",
                target_line=0,
                relationship="calls",
            ).to_dict()
        else:
            return DataFlowEdge(
                source_symbol=symbol,
                source_file="",
                source_line=0,
                target_symbol=node.get("name", ""),
                target_file=node.get("file", ""),
                target_line=node.get("line", 0),
                relationship="calls",
            ).to_dict()


# ---------------------------------------------------------------------------
# OpenAI function-calling compatible tool definitions
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "gitnexus_analyze_repository",
            "description": (
                "Clone a target repository, build a code knowledge graph, and return "
                "a summary including entry points, total symbols, languages detected, "
                "and code communities. Use this as the first step before other "
                "GitNexus operations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "repo_url": {
                        "type": "string",
                        "description": "Git repository URL to analyze (HTTPS or SSH).",
                    },
                },
                "required": ["repo_url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gitnexus_find_attack_surface",
            "description": (
                "Find all HTTP handlers, API endpoints, and user-input processing "
                "functions in a repository. Returns routes, methods, handler names, "
                "file paths, and line numbers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "repo_url": {
                        "type": "string",
                        "description": "Git repository URL to analyze.",
                    },
                },
                "required": ["repo_url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gitnexus_trace_data_flow",
            "description": (
                "Trace the call chain from or to a symbol (function/method). "
                "Use direction='callers' to find what calls this function "
                "(useful for finding injection paths from entry points). "
                "Use direction='callees' to find what this function calls "
                "(useful for understanding side effects)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "Function or method name to trace.",
                    },
                    "direction": {
                        "type": "string",
                        "enum": ["callers", "callees"],
                        "description": "Trace direction: 'callers' or 'callees'.",
                        "default": "callers",
                    },
                    "repo_url": {
                        "type": "string",
                        "description": "Git repository URL. Optional if a repo was already analyzed.",
                    },
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gitnexus_find_vulnerable_patterns",
            "description": (
                "Search a repository for known dangerous code patterns. Returns "
                "matches with severity, file path, line number, code snippet, "
                "confidence score, CWE ID, and remediation guidance."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern_type": {
                        "type": "string",
                        "enum": [
                            "sql_injection",
                            "command_injection",
                            "xss",
                            "crypto_weakness",
                            "hardcoded_secrets",
                            "deserialization",
                            "path_traversal",
                            "auth_bypass",
                        ],
                        "description": "Type of vulnerability pattern to search for.",
                    },
                    "repo_url": {
                        "type": "string",
                        "description": "Git repository URL. Optional if a repo was already analyzed.",
                    },
                },
                "required": ["pattern_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gitnexus_impact_analysis",
            "description": (
                "Calculate the blast radius of a vulnerable function. Determines "
                "how many callers depend on it (directly and transitively), how many "
                "HTTP entry points can reach it, and assigns a risk score 0-10."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "Name of the vulnerable function to analyze.",
                    },
                    "repo_url": {
                        "type": "string",
                        "description": "Git repository URL. Optional if a repo was already analyzed.",
                    },
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gitnexus_generate_security_map",
            "description": (
                "Generate a comprehensive security-focused analysis of a repository. "
                "Covers: entry points, authentication flows, data stores, crypto usage, "
                "third-party dependencies, and all vulnerability patterns. "
                "This is the most thorough analysis — use for initial recon of a target's codebase."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "repo_url": {
                        "type": "string",
                        "description": "Git repository URL to analyze.",
                    },
                },
                "required": ["repo_url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gitnexus_cypher_query",
            "description": (
                "Execute a raw Cypher query against the code knowledge graph. "
                "Requires GitNexus CLI. Use for advanced structural queries like: "
                "'MATCH (a)-[:CALLS]->(b) WHERE b.name = \"eval\" RETURN a'. "
                "The graph contains nodes for functions, classes, variables, and "
                "endpoints with edges for CALLS, READS, WRITES, IMPORTS relationships."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Cypher query string.",
                    },
                    "repo_url": {
                        "type": "string",
                        "description": "Git repository URL. Optional if a repo was already analyzed.",
                    },
                },
                "required": ["query"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Convenience: dispatch tool call by name
# ---------------------------------------------------------------------------


async def dispatch_tool_call(
    analyzer: GitNexusAnalyzer,
    tool_name: str,
    arguments: Dict[str, Any],
) -> Any:
    """Dispatch an OpenAI function-calling tool invocation to the analyzer.

    This bridges the gap between LLM tool-call JSON and the analyzer methods,
    so the agent runtime can call::

        result = await dispatch_tool_call(analyzer, "gitnexus_find_attack_surface", {"repo_url": "..."})

    Returns the method's result (dict or list of dicts).
    """
    dispatch_map = {
        "gitnexus_analyze_repository": lambda a: analyzer.analyze_repository(a["repo_url"]),
        "gitnexus_find_attack_surface": lambda a: analyzer.find_attack_surface(a["repo_url"]),
        "gitnexus_trace_data_flow": lambda a: analyzer.trace_data_flow(
            symbol=a["symbol"],
            direction=a.get("direction", "callers"),
            repo_url=a.get("repo_url"),
        ),
        "gitnexus_find_vulnerable_patterns": lambda a: analyzer.find_vulnerable_patterns(
            pattern_type=a["pattern_type"],
            repo_url=a.get("repo_url"),
        ),
        "gitnexus_impact_analysis": lambda a: analyzer.impact_analysis(
            symbol=a["symbol"],
            repo_url=a.get("repo_url"),
        ),
        "gitnexus_generate_security_map": lambda a: analyzer.generate_security_map(a["repo_url"]),
        "gitnexus_cypher_query": lambda a: analyzer.cypher_query(
            query=a["query"],
            repo_url=a.get("repo_url"),
        ),
    }

    handler = dispatch_map.get(tool_name)
    if handler is None:
        return {"error": f"Unknown tool: {tool_name}. Available: {list(dispatch_map.keys())}"}

    try:
        return await handler(arguments)
    except Exception as exc:
        logger.exception("GitNexus tool %s failed", tool_name)
        return {"error": f"{tool_name} failed: {exc}"}
