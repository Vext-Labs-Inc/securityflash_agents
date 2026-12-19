"""
Differential Engine — discovers vulnerabilities by comparing application behavior
across carefully crafted input pairs.

Instead of testing known attack patterns, the differential engine:
1. Establishes baseline behavior with valid inputs
2. Generates probe pairs designed to reveal implementation flaws
3. Compares responses statistically (timing, size, headers, errors)
4. Reasons about anomalies to form testable hypotheses
"""
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class ResponseCapture:
    """Full capture of an HTTP response for comparison."""
    status_code: int
    headers: Dict[str, str]
    body_hash: str
    body_length: int
    response_time_ms: float
    error_messages: List[str]
    stack_traces: List[str]
    technology_hints: List[str]
    content_type: str
    set_cookies: List[str]

    @classmethod
    def from_raw(cls, status_code: int, headers: Dict[str, str],
                 body: str, response_time_ms: float) -> "ResponseCapture":
        """Create ResponseCapture from raw HTTP response components."""
        return cls(
            status_code=status_code,
            headers=headers,
            body_hash=hashlib.sha256(body.encode("utf-8", errors="replace")).hexdigest(),
            body_length=len(body),
            response_time_ms=response_time_ms,
            error_messages=cls._extract_errors(body),
            stack_traces=cls._extract_stack_traces(body),
            technology_hints=cls._extract_tech_hints(headers, body),
            content_type=headers.get("content-type", ""),
            set_cookies=[v for k, v in headers.items() if k.lower() == "set-cookie"],
        )

    @staticmethod
    def _extract_errors(body: str) -> List[str]:
        """Extract error messages from response body."""
        patterns = [
            r"(?i)(error|exception|warning|fatal):\s*(.{10,200})",
            r"(?i)(syntax error|parse error|type error|reference error)\b.{0,200}",
            r"(?i)(SQLSTATE\[\w+\]|ORA-\d+|mysql_|pg_query|sqlite3)",
            r"(?i)(stack\s*trace|traceback|at\s+\w+\.\w+\()",
        ]
        errors = []
        for pattern in patterns:
            matches = re.findall(pattern, body[:5000])
            for match in matches:
                error_text = match if isinstance(match, str) else " ".join(match)
                if error_text not in errors:
                    errors.append(error_text[:200])
        return errors[:10]

    @staticmethod
    def _extract_stack_traces(body: str) -> List[str]:
        """Extract stack traces from response body."""
        patterns = [
            r"(Traceback \(most recent call last\):.*?)(?:\n\n|\Z)",
            r"(at\s+[\w.$]+\([\w.]+:\d+\)(?:\s+at\s+[\w.$]+\([\w.]+:\d+\))+)",
            r"(File \"[^\"]+\", line \d+.*?)(?:\n\n|\Z)",
        ]
        traces = []
        for pattern in patterns:
            matches = re.findall(pattern, body[:10000], re.DOTALL)
            traces.extend(m[:500] for m in matches)
        return traces[:5]

    @staticmethod
    def _extract_tech_hints(headers: Dict[str, str], body: str) -> List[str]:
        """Infer technology from response headers and body."""
        hints = []
        server = headers.get("server", "").lower()
        powered_by = headers.get("x-powered-by", "").lower()
        if server:
            hints.append(f"server:{server}")
        if powered_by:
            hints.append(f"powered-by:{powered_by}")
        if "django" in body.lower() or "csrfmiddlewaretoken" in body:
            hints.append("framework:django")
        if "laravel" in body.lower() or "x-csrf-token" in body.lower():
            hints.append("framework:laravel")
        if "__next" in body or "/_next/" in body:
            hints.append("framework:nextjs")
        return hints


@dataclass
class DifferentialProbe:
    """A pair of requests designed to reveal behavioral differences."""
    endpoint: str
    method: str
    base_request: Dict[str, Any]
    variant_request: Dict[str, Any]
    diff_type: str          # type_confusion, boundary, encoding, auth_boundary, semantic
    hypothesis: str         # Why this probe might reveal a bug
    parameter_name: str     # Which parameter is being mutated
    priority: float = 0.5   # Brain-assigned priority (0.0-1.0)


@dataclass
class DifferentialResult:
    """Result of executing a differential probe."""
    probe: DifferentialProbe
    base_response: ResponseCapture
    variant_response: ResponseCapture
    anomaly_score: float
    anomaly_type: str       # timing_delta, size_delta, status_change, error_leak, header_change, none
    anomaly_details: Dict[str, Any]
    reasoning: Optional[str] = None
    brain_score: Optional[float] = None


class DifferentialEngine:
    """Compares application behavior across input pairs to detect novel vulnerabilities.

    The engine uses a three-tier scoring system:
    1. Statistical scoring (instant) — timing, size, status deltas
    2. Brain scoring (<5ms) — ONNX policy network fast-score
    3. LLM reasoning (slow) — deep analysis for high-score anomalies only
    """

    # Anomaly scoring thresholds
    TIMING_THRESHOLD_MS = 100
    SIZE_THRESHOLD_PCT = 0.20
    BRAIN_ESCALATION_THRESHOLD = 0.6
    PROBE_DELAY_MS = 50  # Delay between base and variant to avoid timing interference

    def __init__(self, executor, llm_provider, brain_policy=None):
        self.executor = executor
        self.llm = llm_provider
        self.brain = brain_policy
        self._probe_count = 0

    def generate_probes(self, endpoint: str, method: str, params: Dict[str, str],
                        tech_stack: List[str]) -> List[DifferentialProbe]:
        """Generate differential probe pairs using LLM reasoning.

        Uses a single batched LLM call to generate 10-20 probes per endpoint.
        Each probe has a hypothesis about what implementation flaw it might reveal.
        """
        prompt = f"""You are a vulnerability researcher generating differential analysis probes.

ENDPOINT: {method} {endpoint}
PARAMETERS: {json.dumps(params)}
TECHNOLOGY: {', '.join(tech_stack) if tech_stack else 'unknown'}

Generate 10-15 probe pairs. Each probe sends TWO requests to the same endpoint:
- base_request: a normal, valid request
- variant_request: a carefully mutated request designed to reveal a bug

PROBE CATEGORIES (include at least 2 from each):

1. TYPE CONFUSION: Change parameter types (string→array, string→object, int→float, bool→string)
2. BOUNDARY CROSSING: Null bytes, max-length values, empty vs null vs missing
3. ENCODING VARIANTS: URL encoding, double encoding, Unicode, mixed encoding
4. SEMANTIC INVERSION: Negative IDs, future dates, self-referential values
5. STRUCTURAL MUTATION: Deep JSON nesting, array size extremes, key collision

For each probe, provide:
- parameter_name: which parameter is mutated
- diff_type: category from above
- hypothesis: what bug this might reveal (be specific)
- base_request: {{params: {{...}}, headers: {{}}}}
- variant_request: {{params: {{...}}, headers: {{}}}}

Respond as JSON array of probe objects."""

        try:
            response = self.llm.generate(prompt, structured=True)
            probes_data = response if isinstance(response, list) else response.get("probes", [])
        except Exception as e:
            logger.warning("LLM probe generation failed: %s, using static probes", e)
            probes_data = self._generate_static_probes(params)

        probes = []
        for p in probes_data:
            try:
                probe = DifferentialProbe(
                    endpoint=endpoint,
                    method=method,
                    base_request=p.get("base_request", {"params": params}),
                    variant_request=p.get("variant_request", {"params": {}}),
                    diff_type=p.get("diff_type", "unknown"),
                    hypothesis=p.get("hypothesis", ""),
                    parameter_name=p.get("parameter_name", ""),
                )
                # Brain re-ranking if available
                if self.brain:
                    probe.priority = self.brain.predict_research_value({
                        "endpoint": endpoint,
                        "diff_type": probe.diff_type,
                        "tech_stack": tech_stack,
                    })
                probes.append(probe)
            except (KeyError, TypeError) as e:
                logger.debug("Skipping malformed probe: %s", e)

        # Sort by Brain priority (highest first)
        probes.sort(key=lambda p: p.priority, reverse=True)
        return probes

    def execute_probe(self, probe: DifferentialProbe) -> DifferentialResult:
        """Execute a differential probe: send both requests, compare responses."""
        self._probe_count += 1

        # Send base request
        base_start = time.monotonic()
        base_raw = self._send_request(probe.endpoint, probe.method, probe.base_request)
        base_time = (time.monotonic() - base_start) * 1000

        # Small delay to avoid timing interference
        time.sleep(self.PROBE_DELAY_MS / 1000)

        # Send variant request
        variant_start = time.monotonic()
        variant_raw = self._send_request(probe.endpoint, probe.method, probe.variant_request)
        variant_time = (time.monotonic() - variant_start) * 1000

        # Capture responses
        base_response = ResponseCapture.from_raw(
            base_raw.get("status_code", 0),
            base_raw.get("headers", {}),
            base_raw.get("body", ""),
            base_time,
        )
        variant_response = ResponseCapture.from_raw(
            variant_raw.get("status_code", 0),
            variant_raw.get("headers", {}),
            variant_raw.get("body", ""),
            variant_time,
        )

        # Score the anomaly
        anomaly_score, anomaly_type, anomaly_details = self.score_anomaly(base_response, variant_response)

        # Brain fast-score (if available)
        brain_score = None
        if self.brain and anomaly_score > 0.3:
            brain_score = self.brain.predict_anomaly_score({
                "timing_delta_ms": abs(variant_response.response_time_ms - base_response.response_time_ms),
                "size_delta_pct": abs(variant_response.body_length - base_response.body_length) / max(base_response.body_length, 1),
                "status_changed": base_response.status_code != variant_response.status_code,
                "new_errors": len(set(variant_response.error_messages) - set(base_response.error_messages)),
                "diff_type": probe.diff_type,
            })

        # LLM deep reasoning (only for high-score anomalies)
        reasoning = None
        effective_score = brain_score if brain_score is not None else anomaly_score
        if effective_score >= self.BRAIN_ESCALATION_THRESHOLD:
            reasoning = self._reason_about_anomaly(probe, base_response, variant_response, anomaly_details)

        return DifferentialResult(
            probe=probe,
            base_response=base_response,
            variant_response=variant_response,
            anomaly_score=anomaly_score,
            anomaly_type=anomaly_type,
            anomaly_details=anomaly_details,
            reasoning=reasoning,
            brain_score=brain_score,
        )

    def score_anomaly(self, base: ResponseCapture, variant: ResponseCapture) -> Tuple[float, str, Dict]:
        """Statistical scoring of behavioral difference between two responses."""
        score = 0.0
        anomaly_type = "none"
        details: Dict[str, Any] = {}

        # Timing delta
        timing_delta = abs(variant.response_time_ms - base.response_time_ms)
        if timing_delta > self.TIMING_THRESHOLD_MS:
            timing_score = min(timing_delta / 500.0, 1.0)
            if timing_score > score:
                score = timing_score
                anomaly_type = "timing_delta"
            details["timing_delta_ms"] = round(timing_delta, 2)

        # Size delta
        if base.body_length > 0:
            size_ratio = abs(variant.body_length - base.body_length) / base.body_length
            if size_ratio > self.SIZE_THRESHOLD_PCT:
                size_score = min(size_ratio / 0.5, 1.0)
                if size_score > score:
                    score = size_score
                    anomaly_type = "size_delta"
                details["size_ratio"] = round(size_ratio, 3)
                details["base_length"] = base.body_length
                details["variant_length"] = variant.body_length

        # Status code change
        if base.status_code != variant.status_code:
            status_score = 0.7
            if status_score > score:
                score = status_score
                anomaly_type = "status_change"
            details["base_status"] = base.status_code
            details["variant_status"] = variant.status_code

        # New error messages
        new_errors = list(set(variant.error_messages) - set(base.error_messages))
        if new_errors:
            error_score = 0.8
            if error_score > score:
                score = error_score
                anomaly_type = "error_leak"
            details["new_errors"] = new_errors

        # Stack trace leak (highest severity)
        new_traces = list(set(variant.stack_traces) - set(base.stack_traces))
        if new_traces:
            score = max(score, 0.9)
            anomaly_type = "error_leak"
            details["new_stack_traces"] = new_traces

        # Header changes
        new_headers = set(variant.headers.keys()) - set(base.headers.keys())
        if new_headers:
            header_score = 0.5
            if header_score > score:
                score = header_score
                anomaly_type = "header_change"
            details["new_headers"] = list(new_headers)

        return round(score, 3), anomaly_type, details

    def _reason_about_anomaly(self, probe: DifferentialProbe,
                               base: ResponseCapture, variant: ResponseCapture,
                               details: Dict) -> str:
        """Use LLM to reason about what an anomaly means."""
        prompt = f"""You are a security researcher analyzing a behavioral anomaly.

PROBE: {probe.method} {probe.endpoint}
MUTATION TYPE: {probe.diff_type}
PARAMETER: {probe.parameter_name}
HYPOTHESIS: {probe.hypothesis}

BASE RESPONSE: status={base.status_code}, size={base.body_length}, time={base.response_time_ms:.0f}ms
VARIANT RESPONSE: status={variant.status_code}, size={variant.body_length}, time={variant.response_time_ms:.0f}ms

ANOMALY DETAILS: {json.dumps(details)}

What does this behavioral difference tell us about the application's internals?
Is this a potential security vulnerability? If so, what kind?
What would you test next to confirm or deny?

Be specific and technical. Max 3 sentences."""

        try:
            return self.llm.generate(prompt)
        except Exception as e:
            return f"LLM reasoning failed: {e}"

    def _send_request(self, endpoint: str, method: str, request_spec: Dict) -> Dict:
        """Send an HTTP request via the executor."""
        params = request_spec.get("params", {})
        headers = request_spec.get("headers", {})

        try:
            result = self.executor.execute({
                "command_id": "api.endpoint_probe",
                "target": endpoint,
                "method": method,
                "params": params,
                "headers": headers,
            })
            return {
                "status_code": result.get("status_code", 0),
                "headers": result.get("headers", {}),
                "body": result.get("body", result.get("stdout", "")),
            }
        except Exception as e:
            logger.warning("Request to %s failed: %s", endpoint, e)
            return {"status_code": 0, "headers": {}, "body": str(e)}

    def _generate_static_probes(self, params: Dict[str, str]) -> List[Dict]:
        """Fallback static probes when LLM generation fails."""
        probes = []
        for name, value in params.items():
            # Type confusion: string → array
            probes.append({
                "parameter_name": name,
                "diff_type": "type_confusion",
                "hypothesis": f"Sending array for '{name}' may bypass type checking",
                "base_request": {"params": params},
                "variant_request": {"params": {**params, name: [value]}},
            })
            # Boundary: null byte
            probes.append({
                "parameter_name": name,
                "diff_type": "boundary_crossing",
                "hypothesis": f"Null byte in '{name}' may truncate at C-string boundary",
                "base_request": {"params": params},
                "variant_request": {"params": {**params, name: value + "%00extra"}},
            })
            # Encoding: double URL encode
            probes.append({
                "parameter_name": name,
                "diff_type": "encoding_variant",
                "hypothesis": f"Double-encoded '{name}' may bypass input validation",
                "base_request": {"params": params},
                "variant_request": {"params": {**params, name: value.replace("a", "%2561")}},
            })
        return probes[:15]

    @property
    def stats(self) -> Dict[str, int]:
        """Return engine statistics."""
        return {"probes_executed": self._probe_count}
