"""
VEXT Brain - Behavioral Fuzzer

Tests business logic vulnerabilities by breaking expected application flows,
probing parameter boundaries, and manipulating transaction fields.

Integration: Wired into tool_chains.py as BehavioralFuzzChain, runs after
the enumeration phase when endpoint inventory is available.

Feature flag: VEXT_BEHAVIORAL_FUZZ_ENABLED (default true)

Tested vuln types:
  - Workflow order bypass (skip/reorder multi-step flows)
  - Parameter boundary violations (type confusion, overflow, null injection)
  - Price/quantity manipulation in e-commerce flows
  - Rate limit absence or bypass
  - Mass assignment (extra fields accepted in POST/PUT)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urljoin, urlparse

import httpx

logger = logging.getLogger(__name__)

BEHAVIORAL_FUZZ_ENABLED = os.getenv(
    "VEXT_BEHAVIORAL_FUZZ_ENABLED", "true"
).lower() in ("true", "1")

# Request timeout for individual fuzz probes (seconds)
_PROBE_TIMEOUT = int(os.getenv("BEHAVIORAL_FUZZ_TIMEOUT_S", "15"))

# Max concurrent requests per fuzz method
_MAX_CONCURRENCY = int(os.getenv("BEHAVIORAL_FUZZ_CONCURRENCY", "10"))


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class BehaviorAnomaly:
    """A single behavioral anomaly discovered during fuzzing."""
    endpoint: str
    test_type: str       # workflow_order, param_boundary, price_manipulation, rate_limit, mass_assignment
    expected: str
    actual: str
    severity: str        # info, low, medium, high, critical
    evidence: str


# ---------------------------------------------------------------------------
# Workflow detection patterns
# ---------------------------------------------------------------------------

# Common multi-step flows (ordered)
KNOWN_WORKFLOWS: List[Tuple[str, List[str]]] = [
    ("signup_flow", ["register", "signup", "verify", "confirm", "login"]),
    ("checkout_flow", ["cart", "add-to-cart", "checkout", "payment", "pay", "order"]),
    ("password_reset", ["forgot-password", "reset-password", "reset-token", "new-password"]),
    ("onboarding", ["create-account", "profile", "preferences", "complete"]),
    ("2fa_flow", ["login", "mfa", "2fa", "verify-otp", "totp"]),
    ("kyc_flow", ["identity", "upload-document", "verify-identity", "approved"]),
]

# E-commerce field names that may be manipulable
PRICE_FIELDS = [
    "price", "amount", "total", "subtotal", "unit_price", "item_price",
    "quantity", "qty", "count", "discount", "discount_code", "coupon",
    "coupon_code", "tax", "tax_rate", "shipping", "shipping_cost",
    "tip", "fee", "surcharge",
]

# Mass assignment fields to inject
MASS_ASSIGN_PAYLOADS: List[Dict[str, Any]] = [
    {"role": "admin"},
    {"is_admin": True},
    {"admin": True},
    {"is_staff": True},
    {"is_superuser": True},
    {"balance": 999999},
    {"credits": 999999},
    {"verified": True},
    {"email_verified": True},
    {"active": True},
    {"status": "active"},
    {"plan": "enterprise"},
    {"subscription": "premium"},
    {"permissions": ["*"]},
    {"privilege_level": 9999},
    {"discount_percent": 100},
]

# Boundary test values by inferred type
BOUNDARY_VALUES: Dict[str, List[Any]] = {
    "integer": [
        0, -1, -999999, 2147483647, 2147483648, -2147483649,
        9999999999999999, 1,
    ],
    "string": [
        "", " ", "A" * 10000, "null", "undefined", "true", "false",
        "\x00", "\n\r\n", "<script>alert(1)</script>",
        "' OR '1'='1", "${7*7}", "{{7*7}}",
    ],
    "type_confusion": [
        None, True, False, [], {}, 0, "",
        [None], {"__proto__": {}}, float("inf"),
    ],
}


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class BehavioralFuzzer:
    """
    Tests business logic vulnerabilities by fuzzing application behavior
    rather than raw inputs. All methods are async for parallelism.
    """

    def __init__(
        self,
        base_url: str,
        headers: Optional[Dict[str, str]] = None,
        cookies: Optional[Dict[str, str]] = None,
        scope_enforcer=None,
    ):
        self._base_url = base_url.rstrip("/")
        self._headers = headers or {}
        self._cookies = cookies or {}
        self._scope = scope_enforcer
        self._semaphore = asyncio.Semaphore(_MAX_CONCURRENCY)

    # ------------------------------------------------------------------
    # HTTP helper
    # ------------------------------------------------------------------

    async def _request(
        self,
        method: str,
        url: str,
        *,
        json_body: Any = None,
        data: Any = None,
        extra_headers: Optional[Dict[str, str]] = None,
        timeout: float = _PROBE_TIMEOUT,
    ) -> httpx.Response:
        """Fire a single probe request with concurrency limiting."""
        merged_headers = {**self._headers, **(extra_headers or {})}
        async with self._semaphore:
            async with httpx.AsyncClient(
                headers=merged_headers,
                cookies=self._cookies,
                timeout=timeout,
                follow_redirects=True,
                verify=False,
            ) as client:
                return await client.request(
                    method,
                    url,
                    json=json_body,
                    data=data,
                )

    # ------------------------------------------------------------------
    # 1. Workflow order fuzzing
    # ------------------------------------------------------------------

    async def fuzz_workflow_order(
        self,
        endpoints: List[str],
    ) -> List[BehaviorAnomaly]:
        """
        Discover multi-step flows from the endpoint list and attempt to
        skip or reorder steps to find business logic bypasses.
        """
        if not BEHAVIORAL_FUZZ_ENABLED:
            return []

        anomalies: List[BehaviorAnomaly] = []
        detected_flows = self._detect_workflows(endpoints)

        for flow_name, ordered_endpoints in detected_flows:
            if len(ordered_endpoints) < 2:
                continue

            # Strategy 1: skip intermediate steps (go straight to last)
            last_ep = ordered_endpoints[-1]
            try:
                resp = await self._request("POST", last_ep)
                if resp.status_code < 400:
                    anomalies.append(BehaviorAnomaly(
                        endpoint=last_ep,
                        test_type="workflow_order",
                        expected=f"Reject — step requires prior steps in {flow_name}",
                        actual=f"HTTP {resp.status_code} — accepted without prior steps",
                        severity="high",
                        evidence=f"Direct POST to final step {last_ep} returned {resp.status_code}. "
                                 f"Expected flow: {' -> '.join(ordered_endpoints)}",
                    ))
            except Exception as exc:
                logger.debug("[behavioral_fuzzer] workflow skip error: %s", exc)

            # Strategy 2: reverse order (hit steps backwards)
            for ep in reversed(ordered_endpoints[:-1]):
                try:
                    resp = await self._request("POST", ep)
                    if resp.status_code < 400:
                        anomalies.append(BehaviorAnomaly(
                            endpoint=ep,
                            test_type="workflow_order",
                            expected=f"Reject — out-of-order step in {flow_name}",
                            actual=f"HTTP {resp.status_code} — accepted out of order",
                            severity="medium",
                            evidence=f"Reversed-order POST to {ep} accepted (status {resp.status_code})",
                        ))
                except Exception:
                    pass

            # Strategy 3: repeat the same step twice
            if len(ordered_endpoints) >= 2:
                repeat_ep = ordered_endpoints[0]
                try:
                    await self._request("POST", repeat_ep)
                    resp = await self._request("POST", repeat_ep)
                    if resp.status_code < 400:
                        anomalies.append(BehaviorAnomaly(
                            endpoint=repeat_ep,
                            test_type="workflow_order",
                            expected="Reject or idempotent — duplicate step submission",
                            actual=f"HTTP {resp.status_code} — accepted duplicate step",
                            severity="low",
                            evidence=f"Duplicate POST to {repeat_ep} accepted both times",
                        ))
                except Exception:
                    pass

        return anomalies

    def _detect_workflows(
        self,
        endpoints: List[str],
    ) -> List[Tuple[str, List[str]]]:
        """Match endpoints against known workflow patterns."""
        results: List[Tuple[str, List[str]]] = []
        endpoint_lower = {ep: ep.lower() for ep in endpoints}

        for flow_name, keywords in KNOWN_WORKFLOWS:
            matched: List[Tuple[int, str]] = []
            for idx, keyword in enumerate(keywords):
                for ep, ep_low in endpoint_lower.items():
                    if keyword in ep_low:
                        matched.append((idx, ep))
                        break
            if len(matched) >= 2:
                matched.sort(key=lambda x: x[0])
                results.append((flow_name, [ep for _, ep in matched]))

        return results

    # ------------------------------------------------------------------
    # 2. Parameter boundary fuzzing
    # ------------------------------------------------------------------

    async def fuzz_parameter_boundaries(
        self,
        endpoint: str,
    ) -> List[BehaviorAnomaly]:
        """
        Test boundary conditions on an endpoint: negative numbers, zero,
        MAX_INT, empty strings, very long strings, null, type confusion.
        """
        if not BEHAVIORAL_FUZZ_ENABLED:
            return []

        anomalies: List[BehaviorAnomaly] = []

        # First, probe the endpoint to infer parameter names
        params = await self._infer_params(endpoint)
        if not params:
            logger.debug("[behavioral_fuzzer] no params inferred for %s", endpoint)
            return anomalies

        tasks = []
        for param_name, inferred_type in params.items():
            # Pick boundary values based on inferred type
            test_values: List[Any] = []
            if inferred_type in ("integer", "number"):
                test_values.extend(BOUNDARY_VALUES["integer"])
            elif inferred_type == "string":
                test_values.extend(BOUNDARY_VALUES["string"])
            # Always test type confusion
            test_values.extend(BOUNDARY_VALUES["type_confusion"])

            for val in test_values:
                tasks.append(self._probe_boundary(endpoint, param_name, val, inferred_type))

        results = await asyncio.gather(*tasks, return_exceptions=True)
        for r in results:
            if isinstance(r, BehaviorAnomaly):
                anomalies.append(r)

        return anomalies

    async def _probe_boundary(
        self,
        endpoint: str,
        param_name: str,
        value: Any,
        expected_type: str,
    ) -> Optional[BehaviorAnomaly]:
        """Send a single boundary value and check for anomalous behavior."""
        try:
            body = {param_name: value}
            resp = await self._request("POST", endpoint, json_body=body)

            # Detect anomalies: server errors, unexpected success, verbose errors
            is_anomaly = False
            severity = "low"
            detail = ""

            if resp.status_code >= 500:
                is_anomaly = True
                severity = "medium"
                detail = f"Server error with boundary value"
            elif resp.status_code < 400 and value is None:
                is_anomaly = True
                severity = "medium"
                detail = "Null value accepted without validation"
            elif resp.status_code < 400 and isinstance(value, list):
                is_anomaly = True
                severity = "medium"
                detail = f"Array accepted where {expected_type} expected"
            elif resp.status_code < 400 and isinstance(value, dict):
                is_anomaly = True
                severity = "medium"
                detail = f"Object accepted where {expected_type} expected"
            elif resp.status_code < 400 and isinstance(value, (int, float)):
                if value < 0:
                    is_anomaly = True
                    severity = "medium"
                    detail = f"Negative value ({value}) accepted"
                elif value > 2147483647:
                    is_anomaly = True
                    severity = "low"
                    detail = f"Value exceeding MAX_INT ({value}) accepted"

            # Check for stack traces / verbose errors in response
            resp_text = resp.text[:4096]
            if any(s in resp_text.lower() for s in [
                "traceback", "stacktrace", "exception", "internal server error",
                "syntax error", "segfault", "core dump",
            ]):
                is_anomaly = True
                severity = "medium"
                detail = "Verbose error / stack trace leaked"

            if is_anomaly:
                return BehaviorAnomaly(
                    endpoint=endpoint,
                    test_type="param_boundary",
                    expected=f"Reject or sanitize {param_name}={value!r} (type: {expected_type})",
                    actual=f"HTTP {resp.status_code} — {detail}",
                    severity=severity,
                    evidence=f"POST {endpoint} with {param_name}={value!r} → "
                             f"status={resp.status_code}, body_snippet={resp_text[:512]}",
                )
        except Exception as exc:
            logger.debug("[behavioral_fuzzer] boundary probe error: %s", exc)

        return None

    async def _infer_params(self, endpoint: str) -> Dict[str, str]:
        """
        Attempt to infer parameter names and types from the endpoint.
        Tries OPTIONS, an empty POST, and common param names.
        """
        params: Dict[str, str] = {}

        try:
            # Try OPTIONS to get allowed methods / hints
            resp = await self._request("OPTIONS", endpoint)
            # Some APIs return schema hints in OPTIONS response
        except Exception:
            pass

        try:
            # Empty POST — many APIs return field names in error message
            resp = await self._request("POST", endpoint, json_body={})
            if resp.status_code in (400, 422):
                text = resp.text.lower()
                # Look for field names in validation errors
                # Common patterns: "field 'name' is required", "missing: email"
                for match in re.finditer(r"['\"](\w+)['\"].*(?:required|missing|invalid)", text):
                    field_name = match.group(1)
                    if len(field_name) > 1 and field_name not in ("error", "message", "detail"):
                        # Guess type from field name
                        if any(n in field_name for n in ("id", "count", "num", "amount", "price", "qty", "age")):
                            params[field_name] = "integer"
                        else:
                            params[field_name] = "string"
        except Exception:
            pass

        # If no params inferred, try common field names
        if not params:
            params = {
                "id": "integer",
                "name": "string",
                "email": "string",
                "amount": "integer",
                "quantity": "integer",
            }

        return params

    # ------------------------------------------------------------------
    # 3. Price manipulation fuzzing
    # ------------------------------------------------------------------

    async def fuzz_price_manipulation(
        self,
        endpoint: str,
    ) -> List[BehaviorAnomaly]:
        """
        For e-commerce endpoints: modify price, quantity, discount, tax
        fields in cart/checkout requests to test server-side validation.
        """
        if not BEHAVIORAL_FUZZ_ENABLED:
            return []

        anomalies: List[BehaviorAnomaly] = []

        price_tests: List[Tuple[str, Any, str, str]] = [
            # (field, value, description, severity)
            ("price", 0, "Zero price", "critical"),
            ("price", -1, "Negative price", "critical"),
            ("price", 0.01, "Minimal price (1 cent)", "high"),
            ("price", 0.001, "Sub-cent price", "high"),
            ("quantity", -1, "Negative quantity", "critical"),
            ("quantity", 0, "Zero quantity", "medium"),
            ("quantity", 999999, "Excessive quantity", "medium"),
            ("discount", 100, "100% discount", "critical"),
            ("discount", 101, "Over 100% discount", "critical"),
            ("discount_code", "ADMIN100", "Guessed admin discount code", "high"),
            ("discount_code", "TEST", "Common test discount code", "medium"),
            ("discount_code", "' OR '1'='1", "SQLi in discount code", "high"),
            ("tax", 0, "Zero tax", "medium"),
            ("tax_rate", -1, "Negative tax rate", "high"),
            ("shipping", 0, "Zero shipping cost", "medium"),
            ("shipping_cost", -5, "Negative shipping cost", "high"),
            ("total", 0.01, "Overridden total", "critical"),
            ("subtotal", 0, "Zero subtotal override", "critical"),
            ("currency", "XXX", "Invalid currency code", "medium"),
        ]

        tasks = []
        for field_name, value, description, severity in price_tests:
            tasks.append(
                self._probe_price_field(endpoint, field_name, value, description, severity)
            )

        results = await asyncio.gather(*tasks, return_exceptions=True)
        for r in results:
            if isinstance(r, BehaviorAnomaly):
                anomalies.append(r)

        return anomalies

    async def _probe_price_field(
        self,
        endpoint: str,
        field_name: str,
        value: Any,
        description: str,
        severity: str,
    ) -> Optional[BehaviorAnomaly]:
        """Test a single price/quantity field manipulation."""
        try:
            body = {field_name: value}
            resp = await self._request("POST", endpoint, json_body=body)

            # Success with manipulated price field is an anomaly
            if resp.status_code < 400:
                resp_text = resp.text[:2048]
                # Check if the server echoed back our manipulated value
                value_accepted = str(value) in resp_text or (
                    isinstance(value, str) and value.lower() in resp_text.lower()
                )
                if value_accepted or resp.status_code in (200, 201):
                    return BehaviorAnomaly(
                        endpoint=endpoint,
                        test_type="price_manipulation",
                        expected=f"Reject {field_name}={value!r} ({description})",
                        actual=f"HTTP {resp.status_code} — server accepted manipulated value",
                        severity=severity,
                        evidence=f"POST {endpoint} with {field_name}={value!r} → "
                                 f"status={resp.status_code}, body_snippet={resp_text[:512]}",
                    )
        except Exception as exc:
            logger.debug("[behavioral_fuzzer] price probe error: %s", exc)

        return None

    # ------------------------------------------------------------------
    # 4. Rate limiting fuzzing
    # ------------------------------------------------------------------

    async def fuzz_rate_limiting(
        self,
        endpoint: str,
    ) -> List[BehaviorAnomaly]:
        """
        Test whether rate limits exist and if they can be bypassed via
        header manipulation, parameter variation, or method switching.
        """
        if not BEHAVIORAL_FUZZ_ENABLED:
            return []

        anomalies: List[BehaviorAnomaly] = []

        # Phase 1: Baseline — rapid-fire identical requests
        baseline_count = 50
        statuses: List[int] = []
        for _ in range(baseline_count):
            try:
                resp = await self._request("GET", endpoint, timeout=5)
                statuses.append(resp.status_code)
            except Exception:
                statuses.append(0)

        rate_limited = any(s == 429 for s in statuses)

        if not rate_limited:
            anomalies.append(BehaviorAnomaly(
                endpoint=endpoint,
                test_type="rate_limit",
                expected=f"Rate limit after {baseline_count} rapid requests",
                actual=f"No 429 responses in {baseline_count} requests (statuses: {set(statuses)})",
                severity="medium",
                evidence=f"Sent {baseline_count} GET requests to {endpoint} with no rate limiting detected",
            ))
            return anomalies

        # Phase 2: If rate limited, try bypasses
        bypass_headers: List[Tuple[str, Dict[str, str]]] = [
            ("X-Forwarded-For", {"X-Forwarded-For": "127.0.0.1"}),
            ("X-Real-IP", {"X-Real-IP": "10.0.0.1"}),
            ("X-Originating-IP", {"X-Originating-IP": "192.168.1.1"}),
            ("X-Client-IP", {"X-Client-IP": "172.16.0.1"}),
            ("X-Forwarded-Host", {"X-Forwarded-Host": "localhost"}),
            ("CF-Connecting-IP", {"CF-Connecting-IP": "1.1.1.1"}),
            ("True-Client-IP", {"True-Client-IP": "2.2.2.2"}),
        ]

        for header_name, headers in bypass_headers:
            bypass_statuses: List[int] = []
            for i in range(20):
                h = {k: v.replace("127.0.0.1", f"10.0.{i}.{i+1}") if "10." not in v else v
                     for k, v in headers.items()}
                try:
                    resp = await self._request("GET", endpoint, extra_headers=h, timeout=5)
                    bypass_statuses.append(resp.status_code)
                except Exception:
                    bypass_statuses.append(0)

            if not any(s == 429 for s in bypass_statuses) and any(s == 200 for s in bypass_statuses):
                anomalies.append(BehaviorAnomaly(
                    endpoint=endpoint,
                    test_type="rate_limit",
                    expected="Rate limit persists despite header manipulation",
                    actual=f"Rate limit bypassed using {header_name} header",
                    severity="high",
                    evidence=f"After being rate-limited, {header_name} spoofing "
                             f"restored access: statuses={set(bypass_statuses)}",
                ))

        # Phase 3: Method switching bypass (GET rate-limited, try POST)
        try:
            resp = await self._request("POST", endpoint, json_body={})
            if resp.status_code != 429 and resp.status_code < 500:
                anomalies.append(BehaviorAnomaly(
                    endpoint=endpoint,
                    test_type="rate_limit",
                    expected="Rate limit applies across HTTP methods",
                    actual=f"POST returned {resp.status_code} while GET was rate-limited",
                    severity="medium",
                    evidence=f"GET rate-limited (429) but POST returns {resp.status_code}",
                ))
        except Exception:
            pass

        return anomalies

    # ------------------------------------------------------------------
    # 5. Mass assignment fuzzing
    # ------------------------------------------------------------------

    async def fuzz_mass_assignment(
        self,
        endpoint: str,
    ) -> List[BehaviorAnomaly]:
        """
        Send extra fields (role=admin, is_admin=true, balance=999999) in
        POST/PUT requests to test if the server blindly accepts them.
        """
        if not BEHAVIORAL_FUZZ_ENABLED:
            return []

        anomalies: List[BehaviorAnomaly] = []

        # Get a baseline response to compare against
        try:
            baseline_resp = await self._request("POST", endpoint, json_body={})
            baseline_status = baseline_resp.status_code
            baseline_body = baseline_resp.text[:4096]
        except Exception:
            baseline_status = 0
            baseline_body = ""

        tasks = []
        for payload in MASS_ASSIGN_PAYLOADS:
            tasks.append(self._probe_mass_assign(endpoint, payload, baseline_status, baseline_body))

        results = await asyncio.gather(*tasks, return_exceptions=True)
        for r in results:
            if isinstance(r, BehaviorAnomaly):
                anomalies.append(r)

        # Also try PUT method
        put_tasks = []
        for payload in MASS_ASSIGN_PAYLOADS[:5]:  # Top 5 most impactful
            put_tasks.append(self._probe_mass_assign(
                endpoint, payload, baseline_status, baseline_body, method="PUT"
            ))

        put_results = await asyncio.gather(*put_tasks, return_exceptions=True)
        for r in put_results:
            if isinstance(r, BehaviorAnomaly):
                anomalies.append(r)

        return anomalies

    async def _probe_mass_assign(
        self,
        endpoint: str,
        extra_fields: Dict[str, Any],
        baseline_status: int,
        baseline_body: str,
        method: str = "POST",
    ) -> Optional[BehaviorAnomaly]:
        """Send a request with extra fields and check if they were accepted."""
        try:
            resp = await self._request(method, endpoint, json_body=extra_fields)
            resp_text = resp.text[:4096]

            # Signals that extra fields were accepted
            field_name = list(extra_fields.keys())[0]
            field_value = extra_fields[field_name]

            accepted = False
            detail = ""

            # Check if the field value appears in the response
            if str(field_value).lower() in resp_text.lower():
                accepted = True
                detail = f"Server echoed back {field_name}={field_value}"

            # Check if response differs significantly from baseline
            # (new fields in response, different status, etc.)
            if resp.status_code < 400 and resp.status_code != baseline_status and baseline_status >= 400:
                accepted = True
                detail = f"Extra field changed response from {baseline_status} to {resp.status_code}"

            # Check for the field name in a JSON response
            if resp.status_code < 400:
                try:
                    resp_json = resp.json()
                    if isinstance(resp_json, dict) and field_name in resp_json:
                        accepted = True
                        detail = f"Server included {field_name} in response JSON"
                except Exception:
                    pass

            if accepted:
                severity = "critical" if field_name in ("role", "is_admin", "admin", "is_superuser", "permissions") else "high"
                return BehaviorAnomaly(
                    endpoint=endpoint,
                    test_type="mass_assignment",
                    expected=f"Reject or ignore extra field {field_name}={field_value!r}",
                    actual=f"HTTP {resp.status_code} — {detail}",
                    severity=severity,
                    evidence=f"{method} {endpoint} with extra {extra_fields} → "
                             f"status={resp.status_code}, body_snippet={resp_text[:512]}",
                )
        except Exception as exc:
            logger.debug("[behavioral_fuzzer] mass assign probe error: %s", exc)

        return None
