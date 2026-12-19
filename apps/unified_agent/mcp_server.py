"""
Model Context Protocol (MCP) server for VEXT pentesting tools.

Exposes VEXT security tools, resources, and prompts via the MCP standard
interface for integration with IBM and other MCP-compatible frameworks.

Feature flag: VEXT_MCP_ENABLED (default false).
"""
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("vext.mcp_server")

VEXT_MCP_ENABLED = os.environ.get("VEXT_MCP_ENABLED", "false").lower() in (
    "true",
    "1",
    "yes",
)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class MCPToolDefinition:
    """MCP-compliant tool definition with JSON Schema for inputs/outputs."""

    name: str
    description: str
    input_schema: Dict = field(default_factory=dict)
    output_schema: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
            "outputSchema": self.output_schema,
        }


@dataclass
class MCPResourceDefinition:
    """MCP-compliant resource definition."""

    uri: str
    name: str
    description: str
    mime_type: str

    def to_dict(self) -> Dict:
        return {
            "uri": self.uri,
            "name": self.name,
            "description": self.description,
            "mimeType": self.mime_type,
        }


@dataclass
class MCPPromptDefinition:
    """MCP-compliant prompt template definition."""

    name: str
    description: str
    arguments: List[Dict] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "description": self.description,
            "arguments": self.arguments,
        }


@dataclass
class MCPToolResult:
    """Structured result from an MCP tool execution."""

    content: str
    is_error: bool = False
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "content": [{"type": "text", "text": self.content}],
            "isError": self.is_error,
            "metadata": self.metadata,
        }


@dataclass
class MCPResourceContent:
    """Content returned when reading an MCP resource."""

    uri: str
    mime_type: str
    text: str

    def to_dict(self) -> Dict:
        return {
            "uri": self.uri,
            "mimeType": self.mime_type,
            "text": self.text,
        }


# ---------------------------------------------------------------------------
# Tool definitions — JSON Schemas for each VEXT pentesting tool
# ---------------------------------------------------------------------------

_TOOL_DEFINITIONS: List[MCPToolDefinition] = [
    MCPToolDefinition(
        name="nuclei_scan",
        description=(
            "Run Nuclei vulnerability scanner against a target URL. "
            "Supports template-based detection of CVEs, misconfigurations, "
            "and security weaknesses."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Target URL or hostname to scan.",
                },
                "templates": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Specific template IDs to run. Empty = all.",
                },
                "severity": {
                    "type": "string",
                    "enum": ["info", "low", "medium", "high", "critical"],
                    "description": "Minimum severity filter.",
                },
                "rate_limit": {
                    "type": "integer",
                    "description": "Max requests per second.",
                    "default": 150,
                },
            },
            "required": ["target"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "findings": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "template_id": {"type": "string"},
                            "severity": {"type": "string"},
                            "matched_at": {"type": "string"},
                            "extracted_results": {"type": "array"},
                        },
                    },
                },
                "stats": {"type": "object"},
            },
        },
    ),
    MCPToolDefinition(
        name="sqlmap_scan",
        description=(
            "Run SQLMap to detect and exploit SQL injection vulnerabilities. "
            "Supports various injection techniques and DBMS fingerprinting."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Target URL with injectable parameter.",
                },
                "data": {
                    "type": "string",
                    "description": "POST data string (e.g. 'user=test&pass=test').",
                },
                "cookie": {
                    "type": "string",
                    "description": "HTTP cookie header value.",
                },
                "level": {
                    "type": "integer",
                    "enum": [1, 2, 3, 4, 5],
                    "description": "Test level (1-5, higher = more payloads).",
                    "default": 1,
                },
                "risk": {
                    "type": "integer",
                    "enum": [1, 2, 3],
                    "description": "Risk level (1-3, higher = more aggressive).",
                    "default": 1,
                },
                "technique": {
                    "type": "string",
                    "description": "Injection techniques (B=Boolean, T=Time, U=Union, E=Error, S=Stacked).",
                },
            },
            "required": ["url"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "vulnerable": {"type": "boolean"},
                "injection_points": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "parameter": {"type": "string"},
                            "technique": {"type": "string"},
                            "dbms": {"type": "string"},
                        },
                    },
                },
                "stdout": {"type": "string"},
            },
        },
    ),
    MCPToolDefinition(
        name="dalfox_xss",
        description=(
            "Run DalFox XSS scanner to find reflected and stored cross-site "
            "scripting vulnerabilities with DOM analysis."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Target URL with parameters to test.",
                },
                "data": {
                    "type": "string",
                    "description": "POST body for testing POST-based XSS.",
                },
                "cookie": {
                    "type": "string",
                    "description": "HTTP cookie header value.",
                },
                "blind": {
                    "type": "string",
                    "description": "Blind XSS callback URL.",
                },
                "custom_payload": {
                    "type": "string",
                    "description": "File path or inline custom XSS payload.",
                },
            },
            "required": ["url"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "vulnerabilities": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string"},
                            "payload": {"type": "string"},
                            "evidence": {"type": "string"},
                        },
                    },
                },
                "stdout": {"type": "string"},
            },
        },
    ),
    MCPToolDefinition(
        name="gobuster_enum",
        description=(
            "Run Gobuster for directory and file brute-forcing on a web "
            "server to discover hidden paths and resources."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Base URL to enumerate.",
                },
                "wordlist": {
                    "type": "string",
                    "description": "Path to wordlist file.",
                    "default": "/usr/share/wordlists/dirb/common.txt",
                },
                "extensions": {
                    "type": "string",
                    "description": "Comma-separated file extensions to try.",
                },
                "status_codes": {
                    "type": "string",
                    "description": "Status codes to include (e.g. '200,301,302').",
                    "default": "200,204,301,302,307,401,403",
                },
                "threads": {
                    "type": "integer",
                    "description": "Number of concurrent threads.",
                    "default": 10,
                },
            },
            "required": ["url"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "paths": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "status": {"type": "integer"},
                            "size": {"type": "integer"},
                        },
                    },
                },
            },
        },
    ),
    MCPToolDefinition(
        name="subfinder_recon",
        description=(
            "Run Subfinder for passive subdomain enumeration using multiple "
            "data sources (crt.sh, Shodan, VirusTotal, etc.)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "domain": {
                    "type": "string",
                    "description": "Root domain to enumerate subdomains for.",
                },
                "sources": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Specific data sources to query.",
                },
                "recursive": {
                    "type": "boolean",
                    "description": "Enable recursive subdomain enumeration.",
                    "default": False,
                },
                "max_time": {
                    "type": "integer",
                    "description": "Maximum runtime in seconds.",
                    "default": 300,
                },
            },
            "required": ["domain"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "subdomains": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "count": {"type": "integer"},
            },
        },
    ),
    MCPToolDefinition(
        name="naabu_portscan",
        description=(
            "Run Naabu for fast TCP/SYN port scanning to discover open "
            "ports on target hosts."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "host": {
                    "type": "string",
                    "description": "Target host or CIDR range.",
                },
                "ports": {
                    "type": "string",
                    "description": "Port range (e.g. '80,443,8000-9000' or 'top-1000').",
                    "default": "top-1000",
                },
                "scan_type": {
                    "type": "string",
                    "enum": ["syn", "connect"],
                    "description": "Scan technique to use.",
                    "default": "connect",
                },
                "rate": {
                    "type": "integer",
                    "description": "Packets per second.",
                    "default": 1000,
                },
            },
            "required": ["host"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "open_ports": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "host": {"type": "string"},
                            "port": {"type": "integer"},
                        },
                    },
                },
            },
        },
    ),
    MCPToolDefinition(
        name="katana_crawl",
        description=(
            "Run Katana web crawler for comprehensive endpoint discovery "
            "with JavaScript parsing and headless browser support."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Starting URL for the crawl.",
                },
                "depth": {
                    "type": "integer",
                    "description": "Maximum crawl depth.",
                    "default": 3,
                },
                "js_crawl": {
                    "type": "boolean",
                    "description": "Enable JavaScript file parsing.",
                    "default": True,
                },
                "headless": {
                    "type": "boolean",
                    "description": "Use headless browser for JS rendering.",
                    "default": False,
                },
                "scope_filter": {
                    "type": "string",
                    "description": "Regex to filter in-scope URLs.",
                },
            },
            "required": ["url"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "urls": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "js_files": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "forms": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "action": {"type": "string"},
                            "method": {"type": "string"},
                            "inputs": {"type": "array"},
                        },
                    },
                },
            },
        },
    ),
    MCPToolDefinition(
        name="httpx_probe",
        description=(
            "Run httpx to probe HTTP servers for status codes, titles, "
            "technologies, and response metadata."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "targets": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of URLs or hosts to probe.",
                },
                "follow_redirects": {
                    "type": "boolean",
                    "description": "Follow HTTP redirects.",
                    "default": True,
                },
                "tech_detect": {
                    "type": "boolean",
                    "description": "Enable technology detection.",
                    "default": True,
                },
                "status_code": {
                    "type": "boolean",
                    "description": "Display status code.",
                    "default": True,
                },
                "title": {
                    "type": "boolean",
                    "description": "Display page title.",
                    "default": True,
                },
            },
            "required": ["targets"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "results": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string"},
                            "status_code": {"type": "integer"},
                            "title": {"type": "string"},
                            "technologies": {"type": "array"},
                            "content_length": {"type": "integer"},
                        },
                    },
                },
            },
        },
    ),
    MCPToolDefinition(
        name="arjun_params",
        description=(
            "Run Arjun to discover hidden HTTP parameters on endpoints "
            "using smart heuristics and response diffing."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Target URL to discover parameters on.",
                },
                "method": {
                    "type": "string",
                    "enum": ["GET", "POST", "JSON"],
                    "description": "HTTP method for parameter injection.",
                    "default": "GET",
                },
                "wordlist": {
                    "type": "string",
                    "description": "Custom parameter wordlist path.",
                },
                "headers": {
                    "type": "object",
                    "description": "Custom HTTP headers as key-value pairs.",
                },
                "rate_limit": {
                    "type": "integer",
                    "description": "Delay between requests in seconds.",
                    "default": 0,
                },
            },
            "required": ["url"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "parameters": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "method": {"type": "string"},
                            "reason": {"type": "string"},
                        },
                    },
                },
            },
        },
    ),
    MCPToolDefinition(
        name="commix_injection",
        description=(
            "Run Commix to detect and exploit OS command injection "
            "vulnerabilities with multiple injection techniques."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Target URL with injectable parameter.",
                },
                "data": {
                    "type": "string",
                    "description": "POST data with injection point.",
                },
                "cookie": {
                    "type": "string",
                    "description": "HTTP cookie header value.",
                },
                "level": {
                    "type": "integer",
                    "enum": [1, 2, 3],
                    "description": "Test level (1-3).",
                    "default": 1,
                },
                "technique": {
                    "type": "string",
                    "description": "Injection technique (c=classic, e=eval, t=time).",
                },
            },
            "required": ["url"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "vulnerable": {"type": "boolean"},
                "injection_points": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "parameter": {"type": "string"},
                            "technique": {"type": "string"},
                            "payload": {"type": "string"},
                        },
                    },
                },
                "stdout": {"type": "string"},
            },
        },
    ),
]

# Map MCP tool name → VEXT command ID used by LocalExecutor / RunnerFactory
_TOOL_NAME_TO_COMMAND: Dict[str, str] = {
    "nuclei_scan": "web.nuclei_scan",
    "sqlmap_scan": "web.sql_injection",
    "dalfox_xss": "web.xss_scan",
    "gobuster_enum": "web.directory_brute",
    "subfinder_recon": "dns.subdomain_enum",
    "naabu_portscan": "network.port_scan",
    "katana_crawl": "web.crawl",
    "httpx_probe": "web.http_probe",
    "arjun_params": "web.param_discovery",
    "commix_injection": "web.command_injection",
}

# ---------------------------------------------------------------------------
# Resource definitions
# ---------------------------------------------------------------------------

_RESOURCE_DEFINITIONS: List[MCPResourceDefinition] = [
    MCPResourceDefinition(
        uri="pentesting://endpoints",
        name="Discovered Endpoints",
        description=(
            "All endpoints discovered during the current run, including "
            "URLs, parameters, HTTP methods, and response metadata."
        ),
        mime_type="application/json",
    ),
    MCPResourceDefinition(
        uri="pentesting://findings",
        name="Current Findings",
        description=(
            "Vulnerability findings from the current run with severity, "
            "evidence, and validation status."
        ),
        mime_type="application/json",
    ),
    MCPResourceDefinition(
        uri="pentesting://technique_graph",
        name="Technique Graph",
        description=(
            "Attack technique graph showing nodes (techniques attempted), "
            "edges (progression paths), and success/failure metadata."
        ),
        mime_type="application/json",
    ),
    MCPResourceDefinition(
        uri="pentesting://world_state",
        name="World State",
        description=(
            "Entity graph representing discovered assets: hosts, services, "
            "technologies, credentials, and their relationships."
        ),
        mime_type="application/json",
    ),
]

# ---------------------------------------------------------------------------
# Prompt definitions
# ---------------------------------------------------------------------------

_PROMPT_DEFINITIONS: List[MCPPromptDefinition] = [
    MCPPromptDefinition(
        name="pentesting/analyze_endpoint",
        description=(
            "Analyze a discovered endpoint for potential vulnerabilities. "
            "Returns a prioritized list of attack vectors with rationale."
        ),
        arguments=[
            {
                "name": "url",
                "description": "The endpoint URL to analyze.",
                "required": True,
            },
            {
                "name": "method",
                "description": "HTTP method (GET, POST, PUT, etc.).",
                "required": False,
            },
            {
                "name": "parameters",
                "description": "JSON list of known parameters.",
                "required": False,
            },
            {
                "name": "technologies",
                "description": "Detected technology stack (e.g. 'PHP 8.1, Apache 2.4').",
                "required": False,
            },
        ],
    ),
    MCPPromptDefinition(
        name="pentesting/exploit_finding",
        description=(
            "Plan exploitation steps for a confirmed or suspected finding. "
            "Returns ordered tool invocations and expected outcomes."
        ),
        arguments=[
            {
                "name": "finding_type",
                "description": "Vulnerability class (e.g. 'sqli', 'xss', 'cmdi').",
                "required": True,
            },
            {
                "name": "endpoint",
                "description": "Affected endpoint URL.",
                "required": True,
            },
            {
                "name": "evidence",
                "description": "Current evidence supporting the finding.",
                "required": False,
            },
            {
                "name": "constraints",
                "description": "Known constraints (WAF, rate limits, etc.).",
                "required": False,
            },
        ],
    ),
]


# ---------------------------------------------------------------------------
# VEXTMCPServer
# ---------------------------------------------------------------------------


class VEXTMCPServer:
    """MCP server exposing VEXT pentesting tools, resources, and prompts.

    Integrates with the existing LocalExecutor for in-process tool execution
    and reads run state from Redis for resource queries.
    """

    def __init__(self, run_id: str, redis_url: Optional[str] = None) -> None:
        self.run_id = run_id
        self._redis_url = redis_url or os.environ.get(
            "REDIS_URL", "redis://localhost:6379"
        )
        self._redis = None
        self._executor = None
        self._tool_index: Dict[str, MCPToolDefinition] = {
            t.name: t for t in _TOOL_DEFINITIONS
        }
        self._resource_index: Dict[str, MCPResourceDefinition] = {
            r.uri: r for r in _RESOURCE_DEFINITIONS
        }
        logger.info(
            "VEXTMCPServer initialised for run=%s (%d tools, %d resources, %d prompts)",
            run_id,
            len(self._tool_index),
            len(self._resource_index),
            len(_PROMPT_DEFINITIONS),
        )

    # -- lazy helpers -------------------------------------------------------

    def _get_redis(self):
        """Lazy Redis connection."""
        if self._redis is None:
            try:
                import redis as redis_lib

                self._redis = redis_lib.Redis.from_url(
                    self._redis_url, decode_responses=True, socket_timeout=5
                )
                self._redis.ping()
            except Exception as exc:
                logger.warning("Redis unavailable: %s", exc)
                self._redis = None
        return self._redis

    def _get_executor(self):
        """Lazy LocalExecutor initialisation."""
        if self._executor is None:
            try:
                from apps.operator_agent.local_executor import LocalExecutor

                self._executor = LocalExecutor()
            except Exception as exc:
                logger.error("Failed to initialise LocalExecutor: %s", exc)
                raise
        return self._executor

    # -- MCP: tools ---------------------------------------------------------

    def get_tool_definitions(self) -> List[MCPToolDefinition]:
        """Return all available VEXT tools as MCP-compliant definitions."""
        return list(_TOOL_DEFINITIONS)

    def execute_tool(self, tool_name: str, arguments: Dict) -> MCPToolResult:
        """Execute a VEXT tool and return a structured MCP result.

        Maps the MCP tool name to the internal VEXT command ID and runs it
        via LocalExecutor for in-process execution (~2ms overhead).
        """
        if not VEXT_MCP_ENABLED:
            return MCPToolResult(
                content="MCP server is disabled. Set VEXT_MCP_ENABLED=true.",
                is_error=True,
                metadata={"tool": tool_name},
            )

        if tool_name not in self._tool_index:
            return MCPToolResult(
                content=f"Unknown tool: {tool_name}",
                is_error=True,
                metadata={"available_tools": list(self._tool_index.keys())},
            )

        command_id = _TOOL_NAME_TO_COMMAND.get(tool_name)
        if not command_id:
            return MCPToolResult(
                content=f"No command mapping for tool: {tool_name}",
                is_error=True,
                metadata={"tool": tool_name},
            )

        start = time.monotonic()
        try:
            executor = self._get_executor()

            # Build a minimal task dict that LocalExecutor understands.
            target = (
                arguments.get("target")
                or arguments.get("url")
                or arguments.get("host")
                or arguments.get("domain")
                or ""
            )
            # For httpx_probe, targets is a list — join into newline-delimited
            if tool_name == "httpx_probe" and "targets" in arguments:
                target = "\n".join(arguments["targets"])

            task = {
                "command_id": command_id,
                "target": target,
                "params": {
                    k: v
                    for k, v in arguments.items()
                    if k not in ("target", "url", "host", "domain", "targets")
                },
            }

            result = executor.execute(task)
            elapsed = time.monotonic() - start

            stdout = result.get("stdout", "") if isinstance(result, dict) else str(result)
            exit_code = result.get("exit_code", -1) if isinstance(result, dict) else -1

            # Nuclei exit code 1 means "no findings" — not an error
            is_error = exit_code not in (0, 1) if tool_name == "nuclei_scan" else exit_code != 0

            return MCPToolResult(
                content=stdout,
                is_error=is_error,
                metadata={
                    "tool": tool_name,
                    "command_id": command_id,
                    "exit_code": exit_code,
                    "elapsed_seconds": round(elapsed, 3),
                    "run_id": self.run_id,
                },
            )
        except Exception as exc:
            elapsed = time.monotonic() - start
            logger.exception("MCP tool execution failed: %s", tool_name)
            return MCPToolResult(
                content=f"Execution error: {exc}",
                is_error=True,
                metadata={
                    "tool": tool_name,
                    "command_id": command_id,
                    "elapsed_seconds": round(elapsed, 3),
                    "run_id": self.run_id,
                },
            )

    # -- MCP: resources -----------------------------------------------------

    def get_resource_definitions(self) -> List[MCPResourceDefinition]:
        """Return all available MCP resource definitions."""
        return list(_RESOURCE_DEFINITIONS)

    def read_resource(self, resource_uri: str) -> MCPResourceContent:
        """Read a resource by URI, pulling live data from Redis."""
        if not VEXT_MCP_ENABLED:
            return MCPResourceContent(
                uri=resource_uri,
                mime_type="text/plain",
                text="MCP server is disabled. Set VEXT_MCP_ENABLED=true.",
            )

        if resource_uri not in self._resource_index:
            return MCPResourceContent(
                uri=resource_uri,
                mime_type="text/plain",
                text=f"Unknown resource URI: {resource_uri}",
            )

        defn = self._resource_index[resource_uri]

        try:
            data = self._read_resource_data(resource_uri)
            return MCPResourceContent(
                uri=resource_uri,
                mime_type=defn.mime_type,
                text=json.dumps(data, default=str),
            )
        except Exception as exc:
            logger.exception("Failed to read resource: %s", resource_uri)
            return MCPResourceContent(
                uri=resource_uri,
                mime_type="text/plain",
                text=f"Error reading resource: {exc}",
            )

    def _read_resource_data(self, uri: str) -> Any:
        """Fetch resource data from Redis based on URI."""
        r = self._get_redis()
        if r is None:
            return {"error": "Redis unavailable", "run_id": self.run_id}

        run_id = self.run_id

        if uri == "pentesting://endpoints":
            raw = r.smembers(f"disc:{run_id}:endpoints") or set()
            return {"run_id": run_id, "endpoints": sorted(raw), "count": len(raw)}

        if uri == "pentesting://findings":
            raw = r.lrange(f"disc:{run_id}:findings", 0, -1) or []
            findings = []
            for item in raw:
                try:
                    findings.append(json.loads(item))
                except (json.JSONDecodeError, TypeError):
                    findings.append({"raw": item})
            return {"run_id": run_id, "findings": findings, "count": len(findings)}

        if uri == "pentesting://technique_graph":
            node_keys = r.keys(f"tech_graph:{run_id}:node:*") or []
            nodes = []
            for key in node_keys:
                data = r.hgetall(key)
                if data:
                    nodes.append(data)
            edge_keys = r.keys(f"tech_graph:{run_id}:edge:*") or []
            edges = []
            for key in edge_keys:
                data = r.hgetall(key)
                if data:
                    edges.append(data)
            return {
                "run_id": run_id,
                "nodes": nodes,
                "edges": edges,
                "node_count": len(nodes),
                "edge_count": len(edges),
            }

        if uri == "pentesting://world_state":
            raw = r.get(f"world_state:{run_id}") or "{}"
            try:
                state = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                state = {"raw": raw}
            state["run_id"] = run_id
            return state

        return {"error": f"No handler for resource: {uri}"}

    # -- MCP: prompts -------------------------------------------------------

    def get_prompt_definitions(self) -> List[MCPPromptDefinition]:
        """Return pre-built prompt template definitions."""
        return list(_PROMPT_DEFINITIONS)
