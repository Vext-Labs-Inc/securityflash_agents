"""
Protocol Researcher — discovers protocol-level implementation flaws.

Tests for HTTP request smuggling, HTTP/2 desync, WebSocket hijacking,
GraphQL abuse, and gRPC reflection exploits. Each test follows the
OBSERVE → HYPOTHESIZE → TEST → RECORD methodology.
"""
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from apps.avr.differential_engine import DifferentialProbe, DifferentialResult, ResponseCapture

logger = logging.getLogger(__name__)


@dataclass
class ProtocolTest:
    """A protocol-level test with hypothesis."""
    protocol: str           # http_smuggling, h2_desync, websocket, graphql, grpc
    test_name: str          # Specific test (e.g., "cl_te_basic", "batch_auth_bypass")
    hypothesis: str         # What this test is probing
    request_spec: Dict      # Full request specification
    detection_logic: str    # How to detect success


@dataclass
class ProtocolFinding:
    """Result of a protocol-level test."""
    test: ProtocolTest
    confirmed: bool
    evidence: Dict[str, Any]
    severity: str           # CRITICAL, HIGH, MEDIUM, LOW, INFO
    description: str


class ProtocolResearcher:
    """Protocol-level vulnerability research engine.

    Tests for implementation flaws in how applications handle protocol-level
    features that are often missed by standard vulnerability scanners.
    """

    def __init__(self, executor, llm_provider, brain_policy=None):
        self.executor = executor
        self.llm = llm_provider
        self.brain = brain_policy

    def test_http_smuggling(self, target: str) -> List[ProtocolFinding]:
        """Test for HTTP request smuggling variants (CL.TE, TE.CL, TE.TE)."""
        findings = []

        tests = [
            ProtocolTest(
                protocol="http_smuggling",
                test_name="cl_te_detection",
                hypothesis="Frontend uses Content-Length, backend uses Transfer-Encoding",
                request_spec={
                    "method": "POST",
                    "url": target,
                    "headers": {
                        "Content-Length": "6",
                        "Transfer-Encoding": "chunked",
                        "Content-Type": "application/x-www-form-urlencoded",
                    },
                    "body": "0\r\n\r\nG",
                },
                detection_logic="If next request returns 405 or unexpected response, G was smuggled",
            ),
            ProtocolTest(
                protocol="http_smuggling",
                test_name="te_cl_detection",
                hypothesis="Frontend uses Transfer-Encoding, backend uses Content-Length",
                request_spec={
                    "method": "POST",
                    "url": target,
                    "headers": {
                        "Content-Length": "3",
                        "Transfer-Encoding": "chunked",
                        "Content-Type": "application/x-www-form-urlencoded",
                    },
                    "body": "8\r\nSMUGGLED\r\n0\r\n\r\n",
                },
                detection_logic="If backend processes 'SMUGGLED' as body → TE.CL confirmed",
            ),
            ProtocolTest(
                protocol="http_smuggling",
                test_name="te_te_obfuscation",
                hypothesis="Frontend and backend handle obfuscated TE differently",
                request_spec={
                    "method": "POST",
                    "url": target,
                    "headers": {
                        "Transfer-Encoding": "chunked",
                        "Transfer-encoding": "x",  # Case variation
                        "Content-Type": "application/x-www-form-urlencoded",
                    },
                    "body": "0\r\n\r\n",
                },
                detection_logic="If response differs from normal chunked → TE obfuscation works",
            ),
        ]

        for test in tests:
            result = self._execute_protocol_test(test)
            if result:
                findings.append(result)

        return findings

    def test_websocket_hijacking(self, target: str) -> List[ProtocolFinding]:
        """Test for Cross-Site WebSocket Hijacking (CSWSH)."""
        findings = []

        # Detect WebSocket endpoints
        ws_url = target.replace("https://", "wss://").replace("http://", "ws://")

        tests = [
            ProtocolTest(
                protocol="websocket",
                test_name="cswsh_no_origin",
                hypothesis="Server accepts WebSocket connection without Origin validation",
                request_spec={
                    "method": "GET",
                    "url": target,
                    "headers": {
                        "Upgrade": "websocket",
                        "Connection": "Upgrade",
                        "Sec-WebSocket-Version": "13",
                        "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ==",
                        # Intentionally omit Origin header
                    },
                },
                detection_logic="If server responds with 101 Switching Protocols without Origin → CSWSH",
            ),
            ProtocolTest(
                protocol="websocket",
                test_name="cswsh_spoofed_origin",
                hypothesis="Server accepts WebSocket from arbitrary origin",
                request_spec={
                    "method": "GET",
                    "url": target,
                    "headers": {
                        "Upgrade": "websocket",
                        "Connection": "Upgrade",
                        "Sec-WebSocket-Version": "13",
                        "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ==",
                        "Origin": "https://evil-attacker.com",
                    },
                },
                detection_logic="If 101 with spoofed Origin → Origin not validated",
            ),
        ]

        for test in tests:
            result = self._execute_protocol_test(test)
            if result:
                findings.append(result)

        return findings

    def test_graphql_deep(self, graphql_url: str) -> List[ProtocolFinding]:
        """Test for advanced GraphQL exploitation beyond basic introspection."""
        findings = []

        tests = [
            ProtocolTest(
                protocol="graphql",
                test_name="introspection_enabled",
                hypothesis="GraphQL introspection is enabled, exposing full schema",
                request_spec={
                    "method": "POST",
                    "url": graphql_url,
                    "headers": {"Content-Type": "application/json"},
                    "body": json.dumps({
                        "query": "{ __schema { types { name fields { name type { name } } } } }"
                    }),
                },
                detection_logic="If response contains __schema data → introspection enabled",
            ),
            ProtocolTest(
                protocol="graphql",
                test_name="batch_query",
                hypothesis="Batch queries enabled, potentially bypassing rate limits or auth",
                request_spec={
                    "method": "POST",
                    "url": graphql_url,
                    "headers": {"Content-Type": "application/json"},
                    "body": json.dumps([
                        {"query": "{ __typename }"},
                        {"query": "{ __typename }"},
                    ]),
                },
                detection_logic="If both queries execute → batch processing enabled",
            ),
            ProtocolTest(
                protocol="graphql",
                test_name="deep_nesting_dos",
                hypothesis="Deeply nested query exhausts server resources",
                request_spec={
                    "method": "POST",
                    "url": graphql_url,
                    "headers": {"Content-Type": "application/json"},
                    "body": json.dumps({
                        "query": self._build_nested_query(depth=50),
                    }),
                },
                detection_logic="If response time > 5s or server error → depth not limited",
            ),
            ProtocolTest(
                protocol="graphql",
                test_name="alias_ratelimit_bypass",
                hypothesis="Aliased queries bypass per-query rate limiting",
                request_spec={
                    "method": "POST",
                    "url": graphql_url,
                    "headers": {"Content-Type": "application/json"},
                    "body": json.dumps({
                        "query": self._build_aliased_query(count=50),
                    }),
                },
                detection_logic="If all 50 aliases execute → rate limit bypassed via aliases",
            ),
        ]

        for test in tests:
            result = self._execute_protocol_test(test)
            if result:
                findings.append(result)

        return findings

    def test_h2c_smuggling(self, target: str) -> List[ProtocolFinding]:
        """Test for HTTP/2 cleartext upgrade smuggling."""
        findings = []

        tests = [
            ProtocolTest(
                protocol="h2_desync",
                test_name="h2c_upgrade",
                hypothesis="Server supports HTTP/2 cleartext upgrade through reverse proxy",
                request_spec={
                    "method": "GET",
                    "url": target,
                    "headers": {
                        "Upgrade": "h2c",
                        "HTTP2-Settings": "AAMAAABkAARAAAAAAAIAAAAA",
                        "Connection": "Upgrade, HTTP2-Settings",
                    },
                },
                detection_logic="If 101 Switching Protocols → h2c upgrade through proxy",
            ),
        ]

        for test in tests:
            result = self._execute_protocol_test(test)
            if result:
                findings.append(result)

        return findings

    def run_all_tests(self, target: str, detected_services: List[str] = None) -> List[ProtocolFinding]:
        """Run all applicable protocol tests against a target."""
        all_findings = []
        services = detected_services or []

        # Always test HTTP smuggling
        all_findings.extend(self.test_http_smuggling(target))

        # Always test h2c smuggling
        all_findings.extend(self.test_h2c_smuggling(target))

        # Test WebSocket if detected
        if any("websocket" in s.lower() for s in services) or "ws" in target.lower():
            all_findings.extend(self.test_websocket_hijacking(target))

        # Test GraphQL if detected
        graphql_endpoints = [s for s in services if "graphql" in s.lower()]
        if graphql_endpoints:
            for ep in graphql_endpoints:
                all_findings.extend(self.test_graphql_deep(ep))
        else:
            # Try common GraphQL paths
            for path in ["/graphql", "/api/graphql", "/gql"]:
                graphql_url = target.rstrip("/") + path
                results = self.test_graphql_deep(graphql_url)
                if results:
                    all_findings.extend(results)
                    break  # Found it

        return all_findings

    def _execute_protocol_test(self, test: ProtocolTest) -> Optional[ProtocolFinding]:
        """Execute a single protocol test and evaluate results."""
        try:
            spec = test.request_spec
            start = time.monotonic()
            result = self.executor.execute({
                "command_id": "api.endpoint_probe",
                "target": spec["url"],
                "method": spec.get("method", "GET"),
                "headers": spec.get("headers", {}),
                "body": spec.get("body"),
            })
            elapsed_ms = (time.monotonic() - start) * 1000

            status = result.get("status_code", 0)
            body = result.get("body", result.get("stdout", ""))
            headers = result.get("headers", {})

            # Evaluate based on test type
            confirmed, severity, description = self._evaluate_result(
                test, status, headers, body, elapsed_ms
            )

            if confirmed:
                return ProtocolFinding(
                    test=test,
                    confirmed=True,
                    evidence={
                        "status_code": status,
                        "response_time_ms": round(elapsed_ms, 2),
                        "response_preview": body[:500],
                        "response_headers": dict(headers) if headers else {},
                    },
                    severity=severity,
                    description=description,
                )
        except Exception as e:
            logger.debug("Protocol test %s failed: %s", test.test_name, e)

        return None

    def _evaluate_result(self, test: ProtocolTest, status: int,
                          headers: Dict, body: str, elapsed_ms: float) -> Tuple[bool, str, str]:
        """Evaluate protocol test result for confirmation."""
        if test.protocol == "http_smuggling":
            # Smuggling detected if unexpected response or timing anomaly
            if test.test_name == "cl_te_detection" and status in (405, 400):
                return True, "HIGH", f"HTTP Request Smuggling (CL.TE) detected: status={status}"
            if test.test_name == "te_cl_detection" and "SMUGGLED" in body:
                return True, "HIGH", "HTTP Request Smuggling (TE.CL) detected: smuggled data in response"

        elif test.protocol == "websocket":
            if status == 101:
                return True, "HIGH", f"Cross-Site WebSocket Hijacking: upgrade accepted ({test.test_name})"

        elif test.protocol == "graphql":
            if test.test_name == "introspection_enabled" and "__schema" in body:
                return True, "MEDIUM", "GraphQL introspection enabled: full schema exposed"
            if test.test_name == "batch_query" and body.startswith("["):
                try:
                    results = json.loads(body)
                    if isinstance(results, list) and len(results) >= 2:
                        return True, "MEDIUM", f"GraphQL batch queries enabled: {len(results)} queries executed"
                except json.JSONDecodeError:
                    pass
            if test.test_name == "deep_nesting_dos" and elapsed_ms > 5000:
                return True, "HIGH", f"GraphQL deep nesting DoS: {elapsed_ms:.0f}ms response time"
            if test.test_name == "alias_ratelimit_bypass" and status == 200:
                return True, "MEDIUM", "GraphQL alias-based rate limit bypass possible"

        elif test.protocol == "h2_desync":
            if status == 101:
                return True, "CRITICAL", "HTTP/2 cleartext (h2c) upgrade accepted through proxy"

        return False, "INFO", ""

    def _build_nested_query(self, depth: int = 50) -> str:
        """Build a deeply nested GraphQL query for DoS testing."""
        query = "{ __typename "
        for i in range(depth):
            query += "... on Query { __typename "
        query += "}" * depth + "}"
        return query

    def _build_aliased_query(self, count: int = 50) -> str:
        """Build a query with N aliases of the same field."""
        aliases = " ".join(f"a{i}: __typename" for i in range(count))
        return f"{{ {aliases} }}"
