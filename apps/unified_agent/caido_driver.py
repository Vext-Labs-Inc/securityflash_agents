"""
Caido Driver — Interactive web security testing integration for VEXT agents.

Caido (https://caido.io) is a modern web security testing platform with a
GraphQL API for programmatic control. This driver wraps that API to provide
proxy management, request replay (Repeater), parameter fuzzing (Intruder),
sitemap retrieval, findings export, and multi-step test flow automation.

Entry points for agent integration:
  - Programmatic: instantiate ``CaidoDriver`` and call methods directly.
  - Tool definitions: ``TOOL_DEFINITIONS`` list at module level provides
    OpenAI function-calling compatible schemas for LLM-driven invocation.

Feature flag: VEXT_CAIDO_ENABLED (default false).

Safety:
  - Request/response bodies truncated at 10 KB to prevent memory issues.
  - All HTTP calls have hard timeouts (configurable).
  - Wordlists are built-in; no filesystem reads required.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CAIDO_ENABLED = os.getenv(
    "VEXT_CAIDO_ENABLED", "false"
).lower() in ("true", "1", "yes")

_CAIDO_API_URL = os.getenv("CAIDO_API_URL", "http://localhost:8080/graphql")
_REQUEST_TIMEOUT_S = int(os.getenv("VEXT_CAIDO_TIMEOUT", "30"))
_MAX_BODY_BYTES = 10 * 1024  # 10 KB truncation limit

# ---------------------------------------------------------------------------
# Built-in fuzzing wordlists
# ---------------------------------------------------------------------------

_WORDLISTS: Dict[str, List[str]] = {
    "common": [
        "' OR '1'='1", "\" OR \"1\"=\"1", "admin", "test", "<script>alert(1)</script>",
        "{{7*7}}", "${7*7}", "../../../etc/passwd", "%00", "null", "undefined",
        "-1", "0", "99999999", "true", "false", "[]", "{}", "",
    ],
    "sqli": [
        "' OR '1'='1", "' OR '1'='1'--", "' OR '1'='1'/*", "\" OR \"1\"=\"1",
        "1' ORDER BY 1--", "1' ORDER BY 100--", "1' UNION SELECT NULL--",
        "1' UNION SELECT NULL,NULL--", "1' UNION SELECT NULL,NULL,NULL--",
        "1; DROP TABLE users--", "' AND 1=1--", "' AND 1=2--",
        "' AND SLEEP(5)--", "' AND BENCHMARK(5000000,SHA1('test'))--",
        "1' AND (SELECT * FROM (SELECT(SLEEP(5)))a)--",
        "admin'--", "') OR ('1'='1", "' WAITFOR DELAY '0:0:5'--",
        "1; EXEC xp_cmdshell('whoami')--", "' OR 1=1 LIMIT 1--",
        "1' AND extractvalue(1,concat(0x7e,version()))--",
    ],
    "xss": [
        "<script>alert(1)</script>", "<img src=x onerror=alert(1)>",
        "<svg onload=alert(1)>", "javascript:alert(1)", "\"><script>alert(1)</script>",
        "'-alert(1)-'", "<body onload=alert(1)>", "<iframe src='javascript:alert(1)'>",
        "<details open ontoggle=alert(1)>", "<img src=x onerror=prompt(1)>",
        "<marquee onstart=alert(1)>", "<input onfocus=alert(1) autofocus>",
        "{{constructor.constructor('return alert(1)')()}}", "${alert(1)}",
        "<math><mtext><table><mglyph><svg><mtext><textarea><path d=\" onmouseover=alert(1)>",
        "'\"><img src=x onerror=alert(String.fromCharCode(88,83,83))>",
    ],
    "path_traversal": [
        "../../../etc/passwd", "....//....//....//etc/passwd",
        "..%2f..%2f..%2fetc%2fpasswd", "..%252f..%252f..%252fetc%252fpasswd",
        "..\\..\\..\\etc\\passwd", "%2e%2e%2f%2e%2e%2f%2e%2e%2fetc%2fpasswd",
        "..%c0%af..%c0%af..%c0%afetc/passwd", "..%ef%bc%8f..%ef%bc%8f..%ef%bc%8fetc/passwd",
        "/etc/passwd", "....//....//etc/shadow", "..%00/etc/passwd",
        "..;/..;/..;/etc/passwd", "..%5c..%5c..%5cetc%5cpasswd",
        "/proc/self/environ", "/proc/self/cmdline",
    ],
    "command_injection": [
        "; id", "| id", "|| id", "&& id", "$(id)", "`id`",
        "; cat /etc/passwd", "| cat /etc/passwd",
        "127.0.0.1; whoami", "127.0.0.1 && whoami", "127.0.0.1 | whoami",
        "$(whoami)", "`whoami`", "; sleep 5", "| sleep 5",
        "$((1+1))", ";{id,}", "a]b; id", "\nid", "\r\nid",
        "%0aid", "${IFS}id", ";$IFS`id`",
    ],
}

# ---------------------------------------------------------------------------
# Helper: truncate body content
# ---------------------------------------------------------------------------


def _truncate(text: Optional[str], limit: int = _MAX_BODY_BYTES) -> Optional[str]:
    """Truncate text to *limit* bytes, appending a marker if trimmed."""
    if text is None:
        return None
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated at {limit} bytes]"


# ---------------------------------------------------------------------------
# CaidoDriver
# ---------------------------------------------------------------------------


class CaidoDriver:
    """Wrapper around the Caido GraphQL API for programmatic security testing.

    Parameters
    ----------
    api_url:
        Full URL to the Caido GraphQL endpoint.
        Defaults to ``CAIDO_API_URL`` env var or ``http://localhost:8080/graphql``.
    timeout:
        Per-request timeout in seconds.
    """

    def __init__(
        self,
        api_url: str = _CAIDO_API_URL,
        timeout: int = _REQUEST_TIMEOUT_S,
    ) -> None:
        self._api_url = api_url
        self._timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    # -- lifecycle -----------------------------------------------------------

    async def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout),
                headers={"Content-Type": "application/json"},
            )
        return self._client

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    # -- GraphQL transport ---------------------------------------------------

    async def _graphql(
        self, query: str, variables: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Execute a GraphQL query/mutation against Caido and return the data payload."""
        client = await self._ensure_client()
        payload: Dict[str, Any] = {"query": query}
        if variables:
            payload["variables"] = variables

        resp = await client.post(self._api_url, json=payload)
        resp.raise_for_status()
        body = resp.json()

        if "errors" in body and body["errors"]:
            error_messages = "; ".join(e.get("message", str(e)) for e in body["errors"])
            raise RuntimeError(f"Caido GraphQL error: {error_messages}")

        return body.get("data", {})

    # -- public methods ------------------------------------------------------

    async def start_proxy(self, target_url: str, port: int = 8080) -> Dict[str, Any]:
        """Start / configure the Caido proxy for a target URL.

        Returns a dict with proxy connection details the browser or agent can
        use (host, port, upstream target).
        """
        logger.info("Configuring Caido proxy for %s on port %d", target_url, port)

        mutation = """
        mutation StartInterceptProxy($input: UpdateInterceptSettingsInput!) {
            updateInterceptSettings(input: $input) {
                settings {
                    isActive
                    port
                    scope {
                        allowlist
                    }
                }
            }
        }
        """
        variables = {
            "input": {
                "isActive": True,
                "port": port,
                "scope": {
                    "allowlist": [target_url],
                },
            },
        }

        try:
            data = await self._graphql(mutation, variables)
            settings = (data.get("updateInterceptSettings") or {}).get("settings", {})
            return {
                "status": "ok",
                "proxy_host": "127.0.0.1",
                "proxy_port": settings.get("port", port),
                "target_url": target_url,
                "is_active": settings.get("isActive", True),
                "scope": settings.get("scope", {}).get("allowlist", [target_url]),
                "usage": (
                    f"Set HTTP_PROXY=http://127.0.0.1:{port} and "
                    f"HTTPS_PROXY=http://127.0.0.1:{port} in agent/browser config."
                ),
            }
        except Exception as exc:
            logger.exception("Failed to start Caido proxy")
            return {"status": "error", "error": str(exc)}

    async def get_sitemap(self, target: str) -> Dict[str, Any]:
        """Retrieve the passively discovered sitemap for *target*.

        Returns unique URLs, parameters seen, and response status codes.
        """
        logger.info("Fetching Caido sitemap for %s", target)

        query = """
        query GetSitemap($scope: String!) {
            requests(
                filter: { scope: $scope }
                orderBy: { field: "created_at", direction: DESC }
                first: 2000
            ) {
                edges {
                    node {
                        id
                        method
                        url
                        path
                        query
                        statusCode
                        responseLength
                        createdAt
                    }
                }
                totalCount
            }
        }
        """
        try:
            data = await self._graphql(query, {"scope": target})
            edges = (data.get("requests") or {}).get("edges", [])
            total = (data.get("requests") or {}).get("totalCount", 0)

            urls: Dict[str, Dict[str, Any]] = {}
            for edge in edges:
                node = edge.get("node", {})
                path = node.get("path", "")
                method = node.get("method", "GET")
                key = f"{method} {path}"
                if key not in urls:
                    urls[key] = {
                        "method": method,
                        "path": path,
                        "url": node.get("url", ""),
                        "query_params": node.get("query", ""),
                        "status_codes": [],
                        "request_ids": [],
                    }
                urls[key]["status_codes"].append(node.get("statusCode"))
                urls[key]["request_ids"].append(node.get("id"))

            # Deduplicate status codes per endpoint
            for entry in urls.values():
                entry["status_codes"] = sorted(set(entry["status_codes"]))

            return {
                "target": target,
                "total_requests": total,
                "unique_endpoints": len(urls),
                "endpoints": list(urls.values()),
            }
        except Exception as exc:
            logger.exception("Failed to get sitemap")
            return {"target": target, "error": str(exc)}

    async def replay_request(
        self, request_id: str, modifications: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Replay a previously captured request, optionally modifying it.

        ``modifications`` can contain:
          - ``headers``: dict of header overrides
          - ``params``: dict of query-parameter overrides
          - ``body``: replacement request body (string)
          - ``method``: override HTTP method
          - ``path``: override request path

        Returns the replayed request and response data.
        """
        logger.info("Replaying request %s with modifications=%s", request_id, bool(modifications))

        mutation = """
        mutation ReplayRequest($input: ReplayRequestInput!) {
            replayRequest(input: $input) {
                request {
                    id
                    method
                    url
                    path
                    requestHeaders
                    requestBody
                    statusCode
                    responseHeaders
                    responseBody
                    responseLength
                    duration
                }
            }
        }
        """
        mod_input: Dict[str, Any] = {"requestId": request_id}
        if modifications:
            if "headers" in modifications:
                mod_input["headers"] = [
                    {"name": k, "value": v}
                    for k, v in modifications["headers"].items()
                ]
            if "params" in modifications:
                mod_input["queryParams"] = [
                    {"name": k, "value": v}
                    for k, v in modifications["params"].items()
                ]
            if "body" in modifications:
                mod_input["body"] = modifications["body"]
            if "method" in modifications:
                mod_input["method"] = modifications["method"]
            if "path" in modifications:
                mod_input["path"] = modifications["path"]

        try:
            data = await self._graphql(mutation, {"input": mod_input})
            req = (data.get("replayRequest") or {}).get("request", {})
            return {
                "status": "ok",
                "request_id": req.get("id"),
                "method": req.get("method"),
                "url": req.get("url"),
                "path": req.get("path"),
                "request_headers": req.get("requestHeaders"),
                "request_body": _truncate(req.get("requestBody")),
                "status_code": req.get("statusCode"),
                "response_headers": req.get("responseHeaders"),
                "response_body": _truncate(req.get("responseBody")),
                "response_length": req.get("responseLength"),
                "duration_ms": req.get("duration"),
            }
        except Exception as exc:
            logger.exception("Failed to replay request %s", request_id)
            return {"status": "error", "request_id": request_id, "error": str(exc)}

    async def fuzz_parameter(
        self,
        request_id: str,
        parameter: str,
        wordlist: str = "common",
    ) -> List[Dict[str, Any]]:
        """Fuzz a specific parameter on a captured request.

        Replays the request once per payload from the chosen wordlist,
        substituting *parameter* each time.  Returns a list of results with
        status codes and response metadata for anomaly detection.

        Built-in wordlists: ``sqli``, ``xss``, ``path_traversal``,
        ``command_injection``, ``common``.
        """
        payloads = _WORDLISTS.get(wordlist, _WORDLISTS["common"])
        logger.info(
            "Fuzzing param '%s' on request %s with %d payloads (wordlist=%s)",
            parameter, request_id, len(payloads), wordlist,
        )

        results: List[Dict[str, Any]] = []
        baseline: Optional[Dict[str, Any]] = None

        # Grab baseline first (original request replayed unmodified)
        try:
            baseline = await self.replay_request(request_id)
        except Exception:
            logger.warning("Could not get baseline for request %s", request_id)

        baseline_status = baseline.get("status_code") if baseline else None
        baseline_length = baseline.get("response_length") if baseline else None

        for idx, payload in enumerate(payloads):
            try:
                result = await self.replay_request(
                    request_id,
                    modifications={"params": {parameter: payload}},
                )
                status_code = result.get("status_code")
                resp_length = result.get("response_length")

                # Flag anomalies compared to baseline
                anomaly = False
                anomaly_reasons: List[str] = []
                if baseline_status and status_code != baseline_status:
                    anomaly = True
                    anomaly_reasons.append(
                        f"status changed {baseline_status} -> {status_code}"
                    )
                if baseline_length and resp_length and abs(resp_length - baseline_length) > 200:
                    anomaly = True
                    anomaly_reasons.append(
                        f"length delta {resp_length - baseline_length:+d} bytes"
                    )

                results.append({
                    "index": idx,
                    "payload": payload,
                    "status_code": status_code,
                    "response_length": resp_length,
                    "duration_ms": result.get("duration_ms"),
                    "anomaly": anomaly,
                    "anomaly_reasons": anomaly_reasons,
                    "response_body_snippet": _truncate(
                        result.get("response_body"), 1024
                    ),
                })
            except Exception as exc:
                results.append({
                    "index": idx,
                    "payload": payload,
                    "error": str(exc),
                    "anomaly": False,
                })

        anomaly_count = sum(1 for r in results if r.get("anomaly"))
        logger.info(
            "Fuzzing complete: %d/%d payloads returned anomalies",
            anomaly_count, len(results),
        )
        return results

    async def get_findings(self, severity: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get passive and active scan findings from Caido.

        Optionally filter by severity (``critical``, ``high``, ``medium``,
        ``low``, ``info``).
        """
        logger.info("Fetching Caido findings (severity=%s)", severity)

        query = """
        query GetFindings($severity: String) {
            findings(
                filter: { severity: $severity }
                orderBy: { field: "created_at", direction: DESC }
                first: 500
            ) {
                edges {
                    node {
                        id
                        title
                        description
                        severity
                        url
                        path
                        method
                        parameter
                        evidence
                        reporter
                        createdAt
                    }
                }
                totalCount
            }
        }
        """
        variables: Dict[str, Any] = {}
        if severity:
            variables["severity"] = severity.upper()

        try:
            data = await self._graphql(query, variables or None)
            edges = (data.get("findings") or {}).get("edges", [])
            total = (data.get("findings") or {}).get("totalCount", 0)

            findings = []
            for edge in edges:
                node = edge.get("node", {})
                findings.append({
                    "id": node.get("id"),
                    "title": node.get("title"),
                    "description": _truncate(node.get("description"), 2048),
                    "severity": node.get("severity"),
                    "url": node.get("url"),
                    "path": node.get("path"),
                    "method": node.get("method"),
                    "parameter": node.get("parameter"),
                    "evidence": _truncate(node.get("evidence"), 2048),
                    "reporter": node.get("reporter"),
                    "created_at": node.get("createdAt"),
                })

            return findings if findings else [{"message": f"No findings found (total={total})"}]
        except Exception as exc:
            logger.exception("Failed to fetch findings")
            return [{"error": str(exc)}]

    async def export_requests(
        self, filter: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Export captured HTTP requests/responses with optional filtering.

        ``filter`` keys:
          - ``url_pattern``: regex or substring to match against URLs
          - ``status_code``: exact status code (int) or range string e.g. ``"4xx"``
          - ``content_type``: response content-type substring (e.g. ``"json"``)
          - ``method``: HTTP method filter (e.g. ``"POST"``)
          - ``limit``: max number of requests to return (default 200)
        """
        f = filter or {}
        limit = f.get("limit", 200)
        logger.info("Exporting requests (filter=%s, limit=%d)", f, limit)

        # Build Caido-compatible filter
        caido_filter: Dict[str, Any] = {}
        if "url_pattern" in f:
            caido_filter["urlContains"] = f["url_pattern"]
        if "method" in f:
            caido_filter["method"] = f["method"]
        if "status_code" in f:
            sc = f["status_code"]
            if isinstance(sc, int):
                caido_filter["statusCode"] = sc
            elif isinstance(sc, str) and sc.endswith("xx"):
                # Range like "4xx" -> 400-499
                base = int(sc[0]) * 100
                caido_filter["statusCodeRange"] = {"min": base, "max": base + 99}
        if "content_type" in f:
            caido_filter["responseContentTypeContains"] = f["content_type"]

        query = """
        query ExportRequests($filter: RequestFilterInput, $first: Int!) {
            requests(
                filter: $filter
                orderBy: { field: "created_at", direction: DESC }
                first: $first
            ) {
                edges {
                    node {
                        id
                        method
                        url
                        path
                        query
                        requestHeaders
                        requestBody
                        statusCode
                        responseHeaders
                        responseBody
                        responseLength
                        responseContentType
                        duration
                        createdAt
                    }
                }
                totalCount
            }
        }
        """
        try:
            data = await self._graphql(
                query, {"filter": caido_filter or None, "first": limit}
            )
            edges = (data.get("requests") or {}).get("edges", [])

            requests = []
            for edge in edges:
                node = edge.get("node", {})
                requests.append({
                    "id": node.get("id"),
                    "method": node.get("method"),
                    "url": node.get("url"),
                    "path": node.get("path"),
                    "query": node.get("query"),
                    "request_headers": node.get("requestHeaders"),
                    "request_body": _truncate(node.get("requestBody")),
                    "status_code": node.get("statusCode"),
                    "response_headers": node.get("responseHeaders"),
                    "response_body": _truncate(node.get("responseBody")),
                    "response_length": node.get("responseLength"),
                    "content_type": node.get("responseContentType"),
                    "duration_ms": node.get("duration"),
                    "created_at": node.get("createdAt"),
                })

            return requests
        except Exception as exc:
            logger.exception("Failed to export requests")
            return [{"error": str(exc)}]

    async def automate_test_flow(self, steps: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Execute a multi-step test flow against the target.

        Each step is a dict with:
          - ``method``: HTTP method (GET, POST, etc.)
          - ``url``: Full URL to request
          - ``headers``: (optional) dict of headers
          - ``body``: (optional) request body string
          - ``extract``: (optional) dict mapping variable names to JSONPath
            expressions to extract from the response for use in later steps.
            Example: ``{"token": "$.data.token"}``
          - ``assert_status``: (optional) expected status code (int)
          - ``assert_contains``: (optional) string that must appear in response body
          - ``assert_not_contains``: (optional) string that must NOT appear in response body

        Variables extracted from earlier steps can be referenced in later steps
        using ``{{variable_name}}`` syntax in URLs, headers, and body.

        Returns an overall result with per-step outcomes.
        """
        logger.info("Automating test flow with %d steps", len(steps))
        client = await self._ensure_client()

        extracted_vars: Dict[str, str] = {}
        step_results: List[Dict[str, Any]] = []
        overall_passed = True

        for idx, step in enumerate(steps):
            step_name = step.get("name", f"step_{idx}")
            method = step.get("method", "GET").upper()

            # Substitute variables
            url = self._substitute_vars(step.get("url", ""), extracted_vars)
            headers = {
                k: self._substitute_vars(v, extracted_vars)
                for k, v in (step.get("headers") or {}).items()
            }
            body = step.get("body")
            if body:
                body = self._substitute_vars(body, extracted_vars)

            start_time = time.monotonic()
            try:
                resp = await client.request(
                    method, url, headers=headers, content=body
                )
                elapsed_ms = int((time.monotonic() - start_time) * 1000)
                resp_body = resp.text

                # Run assertions
                assertions: List[Dict[str, Any]] = []
                passed = True

                if "assert_status" in step:
                    expected = step["assert_status"]
                    ok = resp.status_code == expected
                    assertions.append({
                        "type": "status_code",
                        "expected": expected,
                        "actual": resp.status_code,
                        "passed": ok,
                    })
                    if not ok:
                        passed = False

                if "assert_contains" in step:
                    needle = step["assert_contains"]
                    ok = needle in resp_body
                    assertions.append({
                        "type": "body_contains",
                        "expected": needle,
                        "passed": ok,
                    })
                    if not ok:
                        passed = False

                if "assert_not_contains" in step:
                    needle = step["assert_not_contains"]
                    ok = needle not in resp_body
                    assertions.append({
                        "type": "body_not_contains",
                        "excluded": needle,
                        "passed": ok,
                    })
                    if not ok:
                        passed = False

                # Extract variables for downstream steps
                extractions: Dict[str, str] = {}
                if "extract" in step:
                    try:
                        resp_json = resp.json()
                    except Exception:
                        resp_json = None

                    for var_name, json_path in step["extract"].items():
                        value = self._extract_jsonpath(resp_json, json_path)
                        if value is not None:
                            extracted_vars[var_name] = str(value)
                            extractions[var_name] = str(value)

                if not passed:
                    overall_passed = False

                step_results.append({
                    "step": step_name,
                    "index": idx,
                    "method": method,
                    "url": url,
                    "status_code": resp.status_code,
                    "response_length": len(resp_body),
                    "response_body": _truncate(resp_body),
                    "duration_ms": elapsed_ms,
                    "assertions": assertions,
                    "passed": passed,
                    "extractions": extractions,
                })

            except Exception as exc:
                elapsed_ms = int((time.monotonic() - start_time) * 1000)
                overall_passed = False
                step_results.append({
                    "step": step_name,
                    "index": idx,
                    "method": method,
                    "url": url,
                    "error": str(exc),
                    "duration_ms": elapsed_ms,
                    "passed": False,
                })
                # Continue to next step even on failure

        return {
            "total_steps": len(steps),
            "passed": overall_passed,
            "steps_passed": sum(1 for s in step_results if s.get("passed")),
            "steps_failed": sum(1 for s in step_results if not s.get("passed")),
            "results": step_results,
            "extracted_variables": extracted_vars,
        }

    # -- private helpers -----------------------------------------------------

    @staticmethod
    def _substitute_vars(text: str, variables: Dict[str, str]) -> str:
        """Replace ``{{var}}`` placeholders with extracted variable values."""
        for name, value in variables.items():
            text = text.replace(f"{{{{{name}}}}}", value)
        return text

    @staticmethod
    def _extract_jsonpath(data: Any, path: str) -> Any:
        """Minimal JSONPath-style extraction supporting ``$.key.subkey`` syntax."""
        if data is None:
            return None
        parts = path.lstrip("$").strip(".").split(".")
        current = data
        for part in parts:
            if not part:
                continue
            if isinstance(current, dict):
                current = current.get(part)
            elif isinstance(current, list):
                try:
                    current = current[int(part)]
                except (ValueError, IndexError):
                    return None
            else:
                return None
            if current is None:
                return None
        return current


# ---------------------------------------------------------------------------
# OpenAI function-calling compatible tool definitions
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "caido_start_proxy",
            "description": (
                "Start or configure the Caido intercepting proxy for a target URL. "
                "Returns proxy host/port configuration that agents and browsers "
                "should use. All subsequent traffic through the proxy is captured "
                "for analysis, replay, and fuzzing."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target_url": {
                        "type": "string",
                        "description": "The target URL to scope the proxy to (e.g. 'https://target.example.com').",
                    },
                    "port": {
                        "type": "integer",
                        "description": "Proxy listen port. Default 8080.",
                        "default": 8080,
                    },
                },
                "required": ["target_url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "caido_get_sitemap",
            "description": (
                "Get the sitemap passively discovered by Caido's proxy. Returns "
                "all unique endpoints with their HTTP methods, URL paths, query "
                "parameters, and observed status codes. Useful for mapping the "
                "target's attack surface after browsing."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "Target scope string to filter sitemap results.",
                    },
                },
                "required": ["target"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "caido_replay_request",
            "description": (
                "Replay a previously captured HTTP request, optionally with "
                "modifications to headers, parameters, body, method, or path. "
                "Like Burp Suite's Repeater. Use request IDs from sitemap or "
                "export_requests results."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "request_id": {
                        "type": "string",
                        "description": "ID of the captured request to replay.",
                    },
                    "modifications": {
                        "type": "object",
                        "description": (
                            "Optional modifications: 'headers' (dict), 'params' (dict), "
                            "'body' (string), 'method' (string), 'path' (string)."
                        ),
                        "properties": {
                            "headers": {
                                "type": "object",
                                "description": "Header key-value overrides.",
                            },
                            "params": {
                                "type": "object",
                                "description": "Query parameter key-value overrides.",
                            },
                            "body": {
                                "type": "string",
                                "description": "Replacement request body.",
                            },
                            "method": {
                                "type": "string",
                                "description": "Override HTTP method (GET, POST, etc.).",
                            },
                            "path": {
                                "type": "string",
                                "description": "Override request path.",
                            },
                        },
                    },
                },
                "required": ["request_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "caido_fuzz_parameter",
            "description": (
                "Fuzz a specific parameter on a captured request using built-in "
                "payload wordlists. Like Burp Suite's Intruder. Sends one request "
                "per payload, compares responses to baseline, and flags anomalies "
                "(status code changes, significant length differences). "
                "Available wordlists: sqli, xss, path_traversal, command_injection, common."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "request_id": {
                        "type": "string",
                        "description": "ID of the captured request to use as template.",
                    },
                    "parameter": {
                        "type": "string",
                        "description": "Name of the query/body parameter to fuzz.",
                    },
                    "wordlist": {
                        "type": "string",
                        "enum": ["sqli", "xss", "path_traversal", "command_injection", "common"],
                        "description": "Payload wordlist to use. Default: 'common'.",
                        "default": "common",
                    },
                },
                "required": ["request_id", "parameter"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "caido_get_findings",
            "description": (
                "Get security findings from Caido's passive and active scanning. "
                "Returns vulnerability details including title, severity, URL, "
                "affected parameter, and evidence. Optionally filter by severity."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "severity": {
                        "type": "string",
                        "enum": ["critical", "high", "medium", "low", "info"],
                        "description": "Filter findings by severity level. Omit for all.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "caido_export_requests",
            "description": (
                "Export captured HTTP requests and responses from Caido with "
                "optional filtering by URL pattern, status code, content type, "
                "or HTTP method. Returns full request/response data (bodies "
                "truncated at 10KB)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filter": {
                        "type": "object",
                        "description": (
                            "Optional filter: 'url_pattern' (string), "
                            "'status_code' (int or '4xx'/'5xx'), "
                            "'content_type' (string like 'json'), "
                            "'method' (string like 'POST'), "
                            "'limit' (int, default 200)."
                        ),
                        "properties": {
                            "url_pattern": {"type": "string"},
                            "status_code": {},
                            "content_type": {"type": "string"},
                            "method": {"type": "string"},
                            "limit": {"type": "integer"},
                        },
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "caido_automate_test_flow",
            "description": (
                "Execute a multi-step test flow: login -> navigate -> test -> validate. "
                "Each step can make an HTTP request, assert on the response, and extract "
                "variables (like tokens) for use in subsequent steps. Supports variable "
                "substitution via {{variable_name}} syntax. Returns per-step pass/fail "
                "results and overall status."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "description": "Ordered list of test steps to execute.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {
                                    "type": "string",
                                    "description": "Human-readable step name.",
                                },
                                "method": {
                                    "type": "string",
                                    "description": "HTTP method (GET, POST, PUT, DELETE, etc.).",
                                    "default": "GET",
                                },
                                "url": {
                                    "type": "string",
                                    "description": "Full URL. May contain {{var}} placeholders.",
                                },
                                "headers": {
                                    "type": "object",
                                    "description": "Request headers. Values may contain {{var}} placeholders.",
                                },
                                "body": {
                                    "type": "string",
                                    "description": "Request body. May contain {{var}} placeholders.",
                                },
                                "extract": {
                                    "type": "object",
                                    "description": (
                                        "Variables to extract from JSON response. "
                                        "Keys are variable names, values are JSONPath "
                                        "expressions (e.g. '$.data.token')."
                                    ),
                                },
                                "assert_status": {
                                    "type": "integer",
                                    "description": "Expected HTTP status code.",
                                },
                                "assert_contains": {
                                    "type": "string",
                                    "description": "String that must appear in response body.",
                                },
                                "assert_not_contains": {
                                    "type": "string",
                                    "description": "String that must NOT appear in response body.",
                                },
                            },
                            "required": ["url"],
                        },
                    },
                },
                "required": ["steps"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Convenience: dispatch tool call by name
# ---------------------------------------------------------------------------


async def dispatch_tool_call(
    driver: CaidoDriver,
    tool_name: str,
    arguments: Dict[str, Any],
) -> Any:
    """Dispatch an OpenAI function-calling tool invocation to the Caido driver.

    This bridges the gap between LLM tool-call JSON and the driver methods,
    so the agent runtime can call::

        result = await dispatch_tool_call(driver, "caido_get_sitemap", {"target": "https://example.com"})

    Returns the method's result (dict or list of dicts).
    """
    dispatch_map = {
        "caido_start_proxy": lambda a: driver.start_proxy(
            target_url=a["target_url"],
            port=a.get("port", 8080),
        ),
        "caido_get_sitemap": lambda a: driver.get_sitemap(a["target"]),
        "caido_replay_request": lambda a: driver.replay_request(
            request_id=a["request_id"],
            modifications=a.get("modifications"),
        ),
        "caido_fuzz_parameter": lambda a: driver.fuzz_parameter(
            request_id=a["request_id"],
            parameter=a["parameter"],
            wordlist=a.get("wordlist", "common"),
        ),
        "caido_get_findings": lambda a: driver.get_findings(
            severity=a.get("severity"),
        ),
        "caido_export_requests": lambda a: driver.export_requests(
            filter=a.get("filter"),
        ),
        "caido_automate_test_flow": lambda a: driver.automate_test_flow(
            steps=a["steps"],
        ),
    }

    handler = dispatch_map.get(tool_name)
    if handler is None:
        return {"error": f"Unknown tool: {tool_name}. Available: {list(dispatch_map.keys())}"}

    try:
        return await handler(arguments)
    except Exception as exc:
        logger.exception("Caido tool %s failed", tool_name)
        return {"error": f"{tool_name} failed: {exc}"}
