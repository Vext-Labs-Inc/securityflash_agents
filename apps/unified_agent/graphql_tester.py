"""
VEXT Brain - GraphQL Security Tester

Detects GraphQL endpoints via introspection queries, maps the schema,
and generates targeted mutation/query fuzz tests for common GraphQL
vulnerabilities.

Feature flag: VEXT_GRAPHQL_TESTING_ENABLED (default true)

Tested vuln types:
  - GraphQL introspection enabled (info disclosure)
  - Batching/alias-based DoS
  - Nested query depth DoS
  - Authorization bypass via direct field access
  - Injection via user-controlled arguments
  - Debug mode / verbose errors enabled
"""

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urljoin

logger = logging.getLogger(__name__)

GRAPHQL_TESTING_ENABLED = os.getenv(
    "VEXT_GRAPHQL_TESTING_ENABLED", "true"
).lower() in ("true", "1")

# Common GraphQL endpoint paths to probe
GRAPHQL_PATHS = [
    "/graphql",
    "/graphql/v1",
    "/api/graphql",
    "/v1/graphql",
    "/gql",
    "/query",
    "/graphiql",
    "/altair",
    "/playground",
]

# Full introspection query
INTROSPECTION_QUERY = """
query IntrospectionQuery {
  __schema {
    queryType { name }
    mutationType { name }
    types {
      kind
      name
      fields {
        name
        args {
          name
          type { kind name ofType { kind name ofType { kind name } } }
        }
        type { kind name ofType { kind name ofType { kind name } } }
      }
    }
  }
}
""".strip()

# Lightweight introspection probe (faster, less noisy)
INTROSPECTION_PROBE = '{"query": "{ __schema { queryType { name } } }"}'


@dataclass
class GQLField:
    """A GraphQL field with its arguments."""
    name: str
    return_type: str
    args: List[Dict[str, str]] = field(default_factory=list)
    is_sensitive: bool = False  # fields like password, token, secret


@dataclass
class GQLType:
    """A GraphQL type with its fields."""
    name: str
    kind: str  # OBJECT, INPUT_OBJECT, ENUM, etc.
    fields: List[GQLField] = field(default_factory=list)


@dataclass
class GQLSchema:
    """Parsed GraphQL schema."""
    endpoint: str
    query_type: str = "Query"
    mutation_type: str = "Mutation"
    types: List[GQLType] = field(default_factory=list)
    queries: List[GQLField] = field(default_factory=list)
    mutations: List[GQLField] = field(default_factory=list)

    @property
    def total_fields(self) -> int:
        return len(self.queries) + len(self.mutations)


@dataclass
class GQLFinding:
    """GraphQL vulnerability finding."""
    vuln_type: str
    title: str
    severity: str
    endpoint: str
    evidence: str
    query_used: str
    response_snippet: str


# Sensitive field name patterns
SENSITIVE_FIELDS = re.compile(
    r"(password|passwd|secret|token|api_?key|private|credit_?card|ssn|"
    r"session|auth|bearer|hash|salt|otp|mfa|admin|role|permission)",
    re.IGNORECASE,
)


class GraphQLTester:
    """
    GraphQL security tester.

    Lifecycle:
      1. discover_endpoints() probes for GraphQL endpoints
      2. introspect() fetches and parses schema
      3. run_tests() executes security tests
      4. Findings returned for persistence
    """

    def __init__(self) -> None:
        self._schemas: Dict[str, GQLSchema] = {}
        self._findings: List[GQLFinding] = []
        self._enabled = GRAPHQL_TESTING_ENABLED
        self._tested_endpoints: Set[str] = set()

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    async def discover_and_test(
        self,
        base_url: str,
        http_client: Any,
        timeout: int = 10,
    ) -> List[GQLFinding]:
        """
        Full pipeline: discover GraphQL endpoints, introspect, and test.

        Args:
            base_url: Target base URL.
            http_client: httpx.AsyncClient or similar with .post()/.get() methods.
            timeout: Request timeout in seconds.

        Returns:
            List of GQLFinding objects.
        """
        if not self._enabled:
            return []

        findings = []

        # Phase 1: Discover GraphQL endpoints
        endpoints = await self._discover_endpoints(base_url, http_client, timeout)
        if not endpoints:
            logger.debug("No GraphQL endpoints found at %s", base_url)
            return []

        for endpoint in endpoints:
            if endpoint in self._tested_endpoints:
                continue
            self._tested_endpoints.add(endpoint)

            # Phase 2: Introspect
            schema = await self._introspect(endpoint, http_client, timeout)
            if schema:
                self._schemas[endpoint] = schema

                # Finding: Introspection enabled
                findings.append(GQLFinding(
                    vuln_type="graphql_introspection",
                    title=f"GraphQL Introspection Enabled at {endpoint}",
                    severity="low",
                    endpoint=endpoint,
                    evidence=f"Schema exposed: {schema.total_fields} fields ({len(schema.queries)} queries, {len(schema.mutations)} mutations)",
                    query_used=INTROSPECTION_QUERY[:200],
                    response_snippet=f"Types: {[t.name for t in schema.types[:10]]}",
                ))

                # Phase 3: Run security tests
                test_findings = await self._run_tests(endpoint, schema, http_client, timeout)
                findings.extend(test_findings)

        self._findings.extend(findings)
        logger.info("GraphQL testing complete: %d findings from %d endpoints",
                     len(findings), len(endpoints))
        return findings

    async def _discover_endpoints(
        self, base_url: str, client: Any, timeout: int
    ) -> List[str]:
        """Probe common paths for GraphQL endpoints."""
        found = []
        for path in GRAPHQL_PATHS:
            url = urljoin(base_url.rstrip("/") + "/", path.lstrip("/"))
            try:
                resp = await client.post(
                    url,
                    content=INTROSPECTION_PROBE,
                    headers={"Content-Type": "application/json"},
                    timeout=timeout,
                )
                if resp.status_code == 200:
                    body = resp.text
                    if "__schema" in body or "queryType" in body or '"data"' in body:
                        found.append(url)
                        logger.info("GraphQL endpoint found: %s", url)
            except Exception:
                continue
        return found

    async def _introspect(
        self, endpoint: str, client: Any, timeout: int
    ) -> Optional[GQLSchema]:
        """Run full introspection query and parse schema."""
        try:
            resp = await client.post(
                endpoint,
                json={"query": INTROSPECTION_QUERY},
                headers={"Content-Type": "application/json"},
                timeout=timeout,
            )
            if resp.status_code != 200:
                return None

            data = resp.json()
            schema_data = data.get("data", {}).get("__schema", {})
            if not schema_data:
                return None

            return self._parse_schema(endpoint, schema_data)

        except Exception as e:
            logger.debug("Introspection failed for %s: %s", endpoint, e)
            return None

    def _parse_schema(self, endpoint: str, schema_data: Dict) -> GQLSchema:
        """Parse introspection response into GQLSchema."""
        query_type_name = (schema_data.get("queryType") or {}).get("name", "Query")
        mutation_type_name = (schema_data.get("mutationType") or {}).get("name", "Mutation")

        schema = GQLSchema(
            endpoint=endpoint,
            query_type=query_type_name,
            mutation_type=mutation_type_name,
        )

        for type_data in schema_data.get("types", []):
            type_name = type_data.get("name", "")
            if type_name.startswith("__"):
                continue  # Skip introspection types

            gql_type = GQLType(
                name=type_name,
                kind=type_data.get("kind", "OBJECT"),
            )

            for field_data in type_data.get("fields") or []:
                field_name = field_data.get("name", "")
                return_type = self._resolve_type(field_data.get("type", {}))
                args = [
                    {
                        "name": arg.get("name", ""),
                        "type": self._resolve_type(arg.get("type", {})),
                    }
                    for arg in field_data.get("args") or []
                ]

                gql_field = GQLField(
                    name=field_name,
                    return_type=return_type,
                    args=args,
                    is_sensitive=bool(SENSITIVE_FIELDS.search(field_name)),
                )
                gql_type.fields.append(gql_field)

                # Classify as query or mutation
                if type_name == query_type_name:
                    schema.queries.append(gql_field)
                elif type_name == mutation_type_name:
                    schema.mutations.append(gql_field)

            schema.types.append(gql_type)

        return schema

    @staticmethod
    def _resolve_type(type_info: Dict) -> str:
        """Resolve GraphQL type to a readable string."""
        kind = type_info.get("kind", "")
        name = type_info.get("name", "")
        if name:
            return name
        of_type = type_info.get("ofType", {})
        if of_type:
            inner = of_type.get("name", "")
            if kind == "NON_NULL":
                return f"{inner}!"
            if kind == "LIST":
                return f"[{inner}]"
            return inner or kind
        return kind

    async def _run_tests(
        self, endpoint: str, schema: GQLSchema, client: Any, timeout: int
    ) -> List[GQLFinding]:
        """Run security tests against a discovered GraphQL endpoint."""
        findings = []

        # Test 1: Sensitive field exposure
        findings.extend(self._test_sensitive_fields(endpoint, schema))

        # Test 2: Batching DoS
        batch_finding = await self._test_batch_dos(endpoint, schema, client, timeout)
        if batch_finding:
            findings.append(batch_finding)

        # Test 3: Deep nesting DoS
        depth_finding = await self._test_depth_dos(endpoint, schema, client, timeout)
        if depth_finding:
            findings.append(depth_finding)

        # Test 4: Injection via arguments
        injection_findings = await self._test_injection(endpoint, schema, client, timeout)
        findings.extend(injection_findings)

        # Test 5: Debug mode / verbose errors
        debug_finding = await self._test_debug_mode(endpoint, client, timeout)
        if debug_finding:
            findings.append(debug_finding)

        return findings

    def _test_sensitive_fields(self, endpoint: str, schema: GQLSchema) -> List[GQLFinding]:
        """Check for exposed sensitive fields in the schema."""
        findings = []
        sensitive_fields = []

        for gql_type in schema.types:
            for field in gql_type.fields:
                if field.is_sensitive:
                    sensitive_fields.append(f"{gql_type.name}.{field.name}")

        if sensitive_fields:
            findings.append(GQLFinding(
                vuln_type="graphql_sensitive_fields",
                title=f"Sensitive Fields Exposed in GraphQL Schema at {endpoint}",
                severity="medium",
                endpoint=endpoint,
                evidence=f"Sensitive fields found: {sensitive_fields[:20]}",
                query_used=INTROSPECTION_QUERY[:100],
                response_snippet=str(sensitive_fields[:10]),
            ))

        return findings

    async def _test_batch_dos(
        self, endpoint: str, schema: GQLSchema, client: Any, timeout: int
    ) -> Optional[GQLFinding]:
        """Test if batching/aliasing allows resource exhaustion."""
        if not schema.queries:
            return None

        # Pick a query with no required args
        query_field = None
        for q in schema.queries:
            required_args = [a for a in q.args if a["type"].endswith("!")]
            if not required_args:
                query_field = q
                break

        if not query_field:
            query_field = schema.queries[0]

        # Generate batch query with 100 aliases
        aliases = [f'a{i}: {query_field.name}' for i in range(100)]
        batch_query = "query { " + " ".join(aliases) + " }"

        try:
            resp = await client.post(
                endpoint,
                json={"query": batch_query},
                headers={"Content-Type": "application/json"},
                timeout=timeout,
            )
            if resp.status_code == 200 and '"data"' in resp.text:
                return GQLFinding(
                    vuln_type="graphql_batch_dos",
                    title=f"GraphQL Batching DoS at {endpoint}",
                    severity="medium",
                    endpoint=endpoint,
                    evidence="Server processed 100 aliased queries in a single request without rate limiting",
                    query_used=batch_query[:200],
                    response_snippet=resp.text[:300],
                )
        except Exception as e:
            logger.debug("Batch DoS test failed: %s", e)

        return None

    async def _test_depth_dos(
        self, endpoint: str, schema: GQLSchema, client: Any, timeout: int
    ) -> Optional[GQLFinding]:
        """Test if deeply nested queries are allowed (depth limit bypass)."""
        # Build a deeply nested query (10 levels)
        # Find a type that references itself or another queryable type
        if not schema.queries:
            return None

        # Simple depth test with __typename
        nested = "{ __typename " * 10 + "}" * 10
        depth_query = f"query {nested}"

        try:
            resp = await client.post(
                endpoint,
                json={"query": depth_query},
                headers={"Content-Type": "application/json"},
                timeout=timeout,
            )
            if resp.status_code == 200 and "error" not in resp.text.lower():
                return GQLFinding(
                    vuln_type="graphql_depth_dos",
                    title=f"No Query Depth Limit at {endpoint}",
                    severity="low",
                    endpoint=endpoint,
                    evidence="Server accepted deeply nested query (10 levels) without depth limiting",
                    query_used=depth_query[:200],
                    response_snippet=resp.text[:300],
                )
        except Exception as e:
            logger.debug("Depth DoS test failed: %s", e)

        return None

    async def _test_injection(
        self, endpoint: str, schema: GQLSchema, client: Any, timeout: int
    ) -> List[GQLFinding]:
        """Test for injection via query arguments."""
        findings = []
        injection_payloads = [
            ("sqli", "' OR 1=1--"),
            ("sqli", "1 UNION SELECT NULL--"),
            ("xss", "<script>alert(1)</script>"),
            ("ssti", "{{7*7}}"),
            ("nosql", '{"$gt": ""}'),
        ]

        # Test mutations and queries with string args
        for field in (schema.mutations + schema.queries)[:10]:
            string_args = [a for a in field.args if "String" in a.get("type", "")]
            if not string_args:
                continue

            for vuln_type, payload in injection_payloads:
                arg_name = string_args[0]["name"]
                query = f'mutation {{ {field.name}({arg_name}: "{payload}") {{ __typename }} }}'
                if field in schema.queries:
                    query = f'query {{ {field.name}({arg_name}: "{payload}") {{ __typename }} }}'

                try:
                    resp = await client.post(
                        endpoint,
                        json={"query": query},
                        headers={"Content-Type": "application/json"},
                        timeout=timeout,
                    )
                    body = resp.text
                    # Check for error messages revealing injection
                    if any(re.search(p, body, re.IGNORECASE) for p in [
                        r"syntax error", r"mysql|postgres|sqlite",
                        r"BSON|MongoError", r"<script>alert",
                        r"49",  # 7*7 SSTI result
                    ]):
                        findings.append(GQLFinding(
                            vuln_type=f"graphql_{vuln_type}_injection",
                            title=f"GraphQL {vuln_type.upper()} Injection via {field.name}.{arg_name}",
                            severity="high",
                            endpoint=endpoint,
                            evidence=f"Injection indicator found in response for {vuln_type} payload",
                            query_used=query[:200],
                            response_snippet=body[:300],
                        ))
                        break  # One finding per field

                except Exception:
                    continue

        return findings

    async def _test_debug_mode(
        self, endpoint: str, client: Any, timeout: int
    ) -> Optional[GQLFinding]:
        """Test if debug mode is enabled (verbose error messages)."""
        # Send an intentionally malformed query
        bad_query = '{"query": "{ __BAD_FIELD_THAT_DOES_NOT_EXIST }"}'

        try:
            resp = await client.post(
                endpoint,
                content=bad_query,
                headers={"Content-Type": "application/json"},
                timeout=timeout,
            )
            body = resp.text.lower()
            debug_indicators = [
                "stack", "trace", "debug", "file:", "line:",
                ".py", ".js", ".ts", "node_modules",
                "internal server", "exception",
            ]
            if any(indicator in body for indicator in debug_indicators):
                return GQLFinding(
                    vuln_type="graphql_debug_mode",
                    title=f"GraphQL Debug Mode Enabled at {endpoint}",
                    severity="low",
                    endpoint=endpoint,
                    evidence="Verbose error messages with debug information returned",
                    query_used=bad_query,
                    response_snippet=resp.text[:500],
                )
        except Exception:
            pass

        return None

    def format_schema_for_agents(self, endpoint: str) -> str:
        """
        Format a discovered GraphQL schema as a concise string for
        injection into agent prompts / hypothesis generation.
        """
        schema = self._schemas.get(endpoint)
        if not schema:
            return ""

        lines = [f"## GraphQL Schema: {endpoint}"]
        lines.append(f"Queries: {len(schema.queries)}, Mutations: {len(schema.mutations)}")

        if schema.queries:
            lines.append("\n### Queries:")
            for q in schema.queries[:20]:
                args_str = ", ".join(f"{a['name']}: {a['type']}" for a in q.args[:5])
                lines.append(f"  - {q.name}({args_str}) -> {q.return_type}")

        if schema.mutations:
            lines.append("\n### Mutations:")
            for m in schema.mutations[:20]:
                args_str = ", ".join(f"{a['name']}: {a['type']}" for a in m.args[:5])
                lines.append(f"  - {m.name}({args_str}) -> {m.return_type}")

        sensitive = []
        for t in schema.types:
            for f in t.fields:
                if f.is_sensitive:
                    sensitive.append(f"{t.name}.{f.name}")
        if sensitive:
            lines.append(f"\n### Sensitive Fields: {sensitive[:10]}")

        return "\n".join(lines)

    def get_stats(self) -> Dict[str, Any]:
        """Return testing statistics."""
        return {
            "enabled": self._enabled,
            "endpoints_discovered": len(self._schemas),
            "total_fields": sum(s.total_fields for s in self._schemas.values()),
            "findings_count": len(self._findings),
        }
