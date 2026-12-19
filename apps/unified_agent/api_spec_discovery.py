"""
API Specification Auto-Discovery — Probe common API documentation endpoints and parse specs.

Autonomous agents use this to discover API surface area before fuzzing. When a target
exposes OpenAPI/Swagger docs or a GraphQL introspection endpoint, this module extracts
a structured endpoint map that gets injected into the agent's hypothesis prompt.

Supported formats:
- OpenAPI 2.0 (Swagger)
- OpenAPI 3.0 / 3.1
- GraphQL introspection

Feature flag: VEXT_API_SPEC_DISCOVERY_ENABLED (default false)
"""
import json
import logging
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin

logger = logging.getLogger(__name__)

API_SPEC_DISCOVERY_ENABLED = os.getenv(
    "VEXT_API_SPEC_DISCOVERY_ENABLED", "false"
).lower() in ("true", "1", "yes")


# ── Data Structures ──────────────────────────────────────────


@dataclass
class EndpointParameter:
    """A single parameter on an API endpoint."""

    name: str
    location: str  # query, header, path, cookie, body
    param_type: str  # string, integer, boolean, object, array, etc.
    required: bool = False
    description: str = ""
    example: Optional[str] = None


@dataclass
class DiscoveredEndpoint:
    """A single API endpoint extracted from a specification."""

    path: str  # /api/v1/users/{id}
    method: str  # GET, POST, PUT, DELETE, etc.
    parameters: List[EndpointParameter] = field(default_factory=list)
    auth_required: bool = False
    content_types: List[str] = field(default_factory=list)
    source: str = "openapi"  # openapi, graphql
    operation_id: str = ""
    summary: str = ""
    tags: List[str] = field(default_factory=list)


# ── Probe Paths ──────────────────────────────────────────────

OPENAPI_PROBE_PATHS = [
    "/openapi.json",
    "/swagger.json",
    "/swagger/v1/swagger.json",
    "/api-docs",
    "/v2/api-docs",
    "/v3/api-docs",
    "/.well-known/openapi.json",
    "/api/openapi.json",
    "/docs/openapi.json",
]

GRAPHQL_PROBE_PATHS = [
    "/graphql",
    "/graphql/",
    "/api/graphql",
    "/v1/graphql",
]

GRAPHQL_INTROSPECTION_QUERY = """
query IntrospectionQuery {
  __schema {
    queryType { name }
    mutationType { name }
    types {
      name
      kind
      fields {
        name
        args {
          name
          type {
            name
            kind
            ofType { name kind }
          }
          defaultValue
        }
        type {
          name
          kind
          ofType { name kind }
        }
      }
    }
  }
}
""".strip()


# ── OpenAPI Parsing ──────────────────────────────────────────


def _parse_openapi_spec(spec: Dict[str, Any]) -> List[DiscoveredEndpoint]:
    """Parse an OpenAPI 2.0 or 3.x spec dict into DiscoveredEndpoint list.

    Handles both Swagger 2.0 (paths + definitions) and OpenAPI 3.x (paths + components).
    Gracefully skips malformed entries.
    """
    endpoints: List[DiscoveredEndpoint] = []
    paths = spec.get("paths", {})

    if not isinstance(paths, dict):
        logger.warning("OpenAPI spec has non-dict 'paths' — skipping")
        return endpoints

    # Detect version for auth scheme detection
    is_v2 = spec.get("swagger", "").startswith("2")
    global_security = spec.get("security", [])
    security_definitions = (
        spec.get("securityDefinitions", {})
        if is_v2
        else spec.get("components", {}).get("securitySchemes", {})
    )

    for path, path_item in paths.items():
        if not isinstance(path_item, dict):
            continue

        # Path-level parameters apply to all methods
        path_level_params = _parse_parameters(path_item.get("parameters", []))

        for method in ("get", "post", "put", "patch", "delete", "head", "options"):
            operation = path_item.get(method)
            if not isinstance(operation, dict):
                continue

            # Merge path-level and operation-level parameters
            op_params = _parse_parameters(operation.get("parameters", []))
            merged_params = _merge_parameters(path_level_params, op_params)

            # Extract request body params for OpenAPI 3.x
            request_body = operation.get("requestBody", {})
            body_params, body_content_types = _parse_request_body(request_body)
            merged_params.extend(body_params)

            # Content types: from produces (v2) or requestBody (v3)
            content_types = body_content_types
            if is_v2:
                content_types = operation.get("produces", spec.get("produces", []))

            # Auth required: operation-level security overrides global
            op_security = operation.get("security", global_security)
            auth_required = _has_security(op_security, security_definitions)

            endpoints.append(
                DiscoveredEndpoint(
                    path=path,
                    method=method.upper(),
                    parameters=merged_params,
                    auth_required=auth_required,
                    content_types=content_types if isinstance(content_types, list) else [],
                    source="openapi",
                    operation_id=operation.get("operationId", ""),
                    summary=operation.get("summary", ""),
                    tags=operation.get("tags", []),
                )
            )

    logger.info("Parsed %d endpoints from OpenAPI spec", len(endpoints))
    return endpoints


def _parse_parameters(params: Any) -> List[EndpointParameter]:
    """Parse a list of OpenAPI parameter objects."""
    if not isinstance(params, list):
        return []

    result: List[EndpointParameter] = []
    for p in params:
        if not isinstance(p, dict):
            continue

        # Skip $ref parameters (would need full resolver — out of scope)
        if "$ref" in p:
            continue

        schema = p.get("schema", {})
        param_type = p.get("type", schema.get("type", "string"))

        result.append(
            EndpointParameter(
                name=p.get("name", ""),
                location=p.get("in", "query"),
                param_type=str(param_type),
                required=bool(p.get("required", False)),
                description=p.get("description", ""),
                example=str(p.get("example", schema.get("example", ""))) or None,
            )
        )
    return result


def _parse_request_body(
    request_body: Any,
) -> tuple[List[EndpointParameter], List[str]]:
    """Extract parameters and content types from an OpenAPI 3.x requestBody."""
    params: List[EndpointParameter] = []
    content_types: List[str] = []

    if not isinstance(request_body, dict):
        return params, content_types

    content = request_body.get("content", {})
    if not isinstance(content, dict):
        return params, content_types

    content_types = list(content.keys())
    body_required = bool(request_body.get("required", False))

    # Extract properties from the first content type schema
    for media_type, media_obj in content.items():
        if not isinstance(media_obj, dict):
            continue
        schema = media_obj.get("schema", {})
        if not isinstance(schema, dict):
            continue

        properties = schema.get("properties", {})
        required_fields = set(schema.get("required", []))

        if isinstance(properties, dict):
            for prop_name, prop_schema in properties.items():
                if not isinstance(prop_schema, dict):
                    continue
                params.append(
                    EndpointParameter(
                        name=prop_name,
                        location="body",
                        param_type=prop_schema.get("type", "string"),
                        required=body_required and prop_name in required_fields,
                        description=prop_schema.get("description", ""),
                        example=str(prop_schema.get("example", "")) or None,
                    )
                )
        break  # Only parse the first content type

    return params, content_types


def _merge_parameters(
    path_params: List[EndpointParameter], op_params: List[EndpointParameter]
) -> List[EndpointParameter]:
    """Merge path-level and operation-level parameters (operation wins on conflict)."""
    by_key = {}
    for p in path_params:
        by_key[(p.name, p.location)] = p
    for p in op_params:
        by_key[(p.name, p.location)] = p
    return list(by_key.values())


def _has_security(
    security: Any, security_definitions: Dict[str, Any]
) -> bool:
    """Determine if an operation requires authentication.

    An empty security array [] means explicitly NO auth required.
    A non-empty array means at least one security scheme is needed.
    """
    if not isinstance(security, list):
        return False
    if len(security) == 0:
        return False

    # Check if any non-empty security requirement exists
    for requirement in security:
        if isinstance(requirement, dict) and len(requirement) > 0:
            return True
    return False


# ── GraphQL Parsing ──────────────────────────────────────────


def _parse_graphql_introspection(data: Dict[str, Any]) -> List[DiscoveredEndpoint]:
    """Parse a GraphQL introspection response into DiscoveredEndpoint list.

    Maps GraphQL queries/mutations to pseudo-REST endpoints for uniform handling.
    Each field on Query/Mutation type becomes one DiscoveredEndpoint.
    """
    endpoints: List[DiscoveredEndpoint] = []

    schema_data = data.get("data", data).get("__schema", {})
    if not schema_data:
        logger.warning("GraphQL introspection response missing __schema")
        return endpoints

    query_type_name = (schema_data.get("queryType") or {}).get("name", "Query")
    mutation_type_name = (schema_data.get("mutationType") or {}).get("name", "Mutation")

    types_list = schema_data.get("types", [])
    if not isinstance(types_list, list):
        return endpoints

    types_by_name = {t.get("name"): t for t in types_list if isinstance(t, dict)}

    for type_name, gql_method in [
        (query_type_name, "GET"),
        (mutation_type_name, "POST"),
    ]:
        type_def = types_by_name.get(type_name)
        if not type_def or not isinstance(type_def.get("fields"), list):
            continue

        for gql_field in type_def["fields"]:
            if not isinstance(gql_field, dict):
                continue

            field_name = gql_field.get("name", "")
            if not field_name or field_name.startswith("__"):
                continue

            params: List[EndpointParameter] = []
            for arg in gql_field.get("args", []):
                if not isinstance(arg, dict):
                    continue

                arg_type = arg.get("type", {})
                type_str = _resolve_graphql_type(arg_type)
                is_required = arg_type.get("kind") == "NON_NULL"

                params.append(
                    EndpointParameter(
                        name=arg.get("name", ""),
                        location="body",
                        param_type=type_str,
                        required=is_required,
                    )
                )

            # Represent as /graphql?operation=<field_name>
            endpoints.append(
                DiscoveredEndpoint(
                    path=f"/graphql#{field_name}",
                    method=gql_method,
                    parameters=params,
                    auth_required=False,  # Cannot determine from introspection alone
                    content_types=["application/json"],
                    source="graphql",
                    operation_id=field_name,
                    summary=f"GraphQL {'query' if gql_method == 'GET' else 'mutation'}: {field_name}",
                )
            )

    logger.info("Parsed %d endpoints from GraphQL introspection", len(endpoints))
    return endpoints


def _resolve_graphql_type(type_obj: Any) -> str:
    """Resolve a GraphQL type reference to a human-readable string."""
    if not isinstance(type_obj, dict):
        return "unknown"

    kind = type_obj.get("kind", "")
    name = type_obj.get("name", "")

    if name:
        return name

    of_type = type_obj.get("ofType", {})
    if kind == "NON_NULL":
        return f"{_resolve_graphql_type(of_type)}!"
    if kind == "LIST":
        return f"[{_resolve_graphql_type(of_type)}]"

    return of_type.get("name", "unknown") if isinstance(of_type, dict) else "unknown"


# ── Discovery Orchestration ──────────────────────────────────


async def discover_api_specs(
    base_url: str, timeout: int = 10
) -> List[DiscoveredEndpoint]:
    """Probe a target for API specifications and return discovered endpoints.

    Tries common OpenAPI/Swagger paths and GraphQL introspection endpoints.
    Returns an empty list if the feature flag is disabled or no specs are found.

    Args:
        base_url: The target base URL (e.g., "https://api.example.com").
        timeout: HTTP request timeout in seconds per probe.

    Returns:
        Combined list of DiscoveredEndpoint from all discovered specs.
    """
    if not API_SPEC_DISCOVERY_ENABLED:
        logger.debug("API spec discovery disabled (VEXT_API_SPEC_DISCOVERY_ENABLED=false)")
        return []

    try:
        import httpx
    except ImportError:
        logger.warning("httpx not available — API spec discovery skipped")
        return []

    # Normalize base URL
    base_url = base_url.rstrip("/")
    all_endpoints: List[DiscoveredEndpoint] = []

    async with httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=True,
        verify=False,  # Target may use self-signed certs
        headers={"User-Agent": "Mozilla/5.0 (compatible; SecurityScanner/1.0)"},
    ) as client:
        # Probe OpenAPI/Swagger endpoints
        openapi_endpoints = await _probe_openapi(client, base_url)
        all_endpoints.extend(openapi_endpoints)

        # Probe GraphQL endpoints
        graphql_endpoints = await _probe_graphql(client, base_url)
        all_endpoints.extend(graphql_endpoints)

    if all_endpoints:
        logger.info(
            "API spec discovery found %d endpoints on %s (openapi=%d, graphql=%d)",
            len(all_endpoints),
            base_url,
            len(openapi_endpoints),
            len(graphql_endpoints),
        )
    else:
        logger.debug("API spec discovery found no specs on %s", base_url)

    return all_endpoints


async def _probe_openapi(client: Any, base_url: str) -> List[DiscoveredEndpoint]:
    """Probe common OpenAPI/Swagger documentation paths."""
    for path in OPENAPI_PROBE_PATHS:
        url = urljoin(base_url + "/", path.lstrip("/"))
        try:
            resp = await client.get(url)
            if resp.status_code != 200:
                continue

            # Try to parse as JSON
            try:
                spec = resp.json()
            except Exception:
                continue

            if not isinstance(spec, dict):
                continue

            # Validate it looks like an OpenAPI/Swagger spec
            if not (
                spec.get("openapi", "").startswith("3")
                or spec.get("swagger", "").startswith("2")
                or "paths" in spec
            ):
                continue

            logger.info("Found OpenAPI spec at %s", url)
            return _parse_openapi_spec(spec)

        except Exception as e:
            logger.debug("OpenAPI probe failed for %s: %s", url, e)
            continue

    return []


async def _probe_graphql(client: Any, base_url: str) -> List[DiscoveredEndpoint]:
    """Probe common GraphQL endpoints with introspection query."""
    for path in GRAPHQL_PROBE_PATHS:
        url = urljoin(base_url + "/", path.lstrip("/"))
        try:
            resp = await client.post(
                url,
                json={"query": GRAPHQL_INTROSPECTION_QUERY},
                headers={"Content-Type": "application/json"},
            )
            if resp.status_code != 200:
                continue

            try:
                data = resp.json()
            except Exception:
                continue

            if not isinstance(data, dict):
                continue

            # Validate it looks like a GraphQL introspection response
            schema_key = data.get("data", data)
            if not isinstance(schema_key, dict) or "__schema" not in schema_key:
                continue

            logger.info("Found GraphQL introspection at %s", url)
            return _parse_graphql_introspection(data)

        except Exception as e:
            logger.debug("GraphQL probe failed for %s: %s", url, e)
            continue

    return []


# ── Prompt Formatting ────────────────────────────────────────


def format_for_hypothesis_injection(endpoints: List[DiscoveredEndpoint]) -> str:
    """Format discovered endpoints as a concise string for LLM prompt injection.

    Produces a compact text block suitable for inclusion in agent hypothesis prompts.
    Groups endpoints by tag/source and highlights auth requirements and parameters.

    Args:
        endpoints: List of DiscoveredEndpoint from discover_api_specs().

    Returns:
        Formatted string ready for prompt injection, or empty string if no endpoints.
    """
    if not endpoints:
        return ""

    lines = ["[DISCOVERED API SURFACE]"]

    # Group by source
    openapi_eps = [e for e in endpoints if e.source == "openapi"]
    graphql_eps = [e for e in endpoints if e.source == "graphql"]

    if openapi_eps:
        lines.append(f"OpenAPI endpoints ({len(openapi_eps)}):")
        for ep in openapi_eps:
            auth_marker = " [AUTH]" if ep.auth_required else ""
            param_summary = _format_param_summary(ep.parameters)
            summary_text = f" — {ep.summary}" if ep.summary else ""
            lines.append(f"  {ep.method} {ep.path}{auth_marker}{param_summary}{summary_text}")

    if graphql_eps:
        lines.append(f"GraphQL operations ({len(graphql_eps)}):")
        for ep in graphql_eps:
            param_summary = _format_param_summary(ep.parameters)
            lines.append(f"  {ep.operation_id}{param_summary}")

    # Cap at 4KB to avoid blowing up context
    result = "\n".join(lines)
    if len(result) > 4096:
        result = result[:4090] + "\n[...]"

    return result


def _format_param_summary(params: List[EndpointParameter]) -> str:
    """Format parameters as a compact summary string."""
    if not params:
        return ""

    parts: List[str] = []
    for p in params:
        required_marker = "*" if p.required else ""
        parts.append(f"{p.name}{required_marker}:{p.location}")

    return " (" + ", ".join(parts) + ")"


def endpoints_to_dicts(endpoints: List[DiscoveredEndpoint]) -> List[Dict[str, Any]]:
    """Serialize endpoints to plain dicts for JSON storage or Redis publishing."""
    return [asdict(ep) for ep in endpoints]
