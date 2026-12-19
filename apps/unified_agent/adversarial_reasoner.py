"""
Adversarial Reasoner — Black-box code reconstruction and SAST-guided attack generation.

From black-box observations (HTTP responses, error traces, timing patterns),
this module:

1. Accumulates a ResponseCorpus per endpoint group
2. Extracts structural signals: stack frames, error classes, internal paths,
   library versions, ORM patterns, template markers
3. Calls CIPHER to reconstruct the most likely backend code for each endpoint
4. Runs CIPHER-as-SAST-auditor on the reconstructed code to predict vulnerabilities
5. Converts predicted vulnerabilities into concrete ActionPlan objects for the AGI loop

This is adversarial reasoning — thinking like the developer who wrote the code,
then thinking like the auditor who reviews it, then converting audit findings
into targeted exploitation.

Integrates with:
  - agi_loop.py — wired into _learn() (ingest) and _plan() (code hypothesis pipeline)
  - causal_reasoner.py — shares structural observations (CodePattern, RootCause)
  - defense_modeler.py — consumes WAF context to adjust payload generation
  - collab_board.py — publishes predicted vulns to swarm

Design invariants:
  - All CIPHER calls degrade gracefully: on timeout/error, skip (no fallback for reasoning)
  - ResponseCorpus is bounded: max 200 responses per endpoint group, FIFO eviction
  - Code hypothesis is cached: re-generated only when 10+ new observations arrive
  - No DB writes — everything is in-memory, training buffer captures via agi_loop
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

_CIPHER_URL = os.getenv("CIPHER_SIDECAR_URL", "http://localhost:8083")
_CIPHER_TIMEOUT = float(os.getenv("ADVERSARIAL_CIPHER_TIMEOUT", "20.0"))
_CIPHER_MODEL = os.getenv("CIPHER_MODEL", "vext/cipher-32b")

# Minimum responses before code hypothesis generation triggers
_MIN_RESPONSES_FOR_HYPOTHESIS = 20
# Maximum responses stored per endpoint group
_MAX_RESPONSES_PER_GROUP = 200
# Re-generate hypothesis after this many new observations
_HYPOTHESIS_REFRESH_THRESHOLD = 10


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ResponseSignal:
    """A single HTTP response observation with extracted structural signals."""
    timestamp: float = 0.0
    endpoint: str = ""
    method: str = "GET"
    status: int = 0
    response_time_ms: float = 0.0

    # Extracted signals
    stack_frames: List[str] = field(default_factory=list)
    error_classes: List[str] = field(default_factory=list)
    internal_paths: List[str] = field(default_factory=list)
    library_versions: Dict[str, str] = field(default_factory=dict)
    orm_patterns: List[str] = field(default_factory=list)
    template_markers: List[str] = field(default_factory=list)
    header_signals: Dict[str, str] = field(default_factory=dict)
    body_snippet: str = ""
    error_message: str = ""

    # Content type and structure hints
    content_type: str = ""
    response_structure: str = ""     # "json", "html", "xml", "text", "binary"

    # Input validation signals
    reflected_params: List[str] = field(default_factory=list)
    validation_errors: List[str] = field(default_factory=list)


@dataclass
class ResponseCorpus:
    """Accumulated response observations for an endpoint group."""
    group_prefix: str = ""           # e.g., "/api/v1/users"
    responses: List[ResponseSignal] = field(default_factory=list)

    # Aggregated signals (updated on each ingestion)
    all_stack_frames: List[str] = field(default_factory=list)
    all_error_classes: Set[str] = field(default_factory=set)
    all_internal_paths: Set[str] = field(default_factory=set)
    all_library_versions: Dict[str, str] = field(default_factory=dict)
    all_orm_patterns: Set[str] = field(default_factory=set)
    all_template_markers: Set[str] = field(default_factory=set)

    # Status code distribution
    status_distribution: Dict[int, int] = field(default_factory=lambda: defaultdict(int))

    # Timing statistics
    avg_response_time_ms: float = 0.0
    max_response_time_ms: float = 0.0

    # Hypothesis tracking
    last_hypothesis_at: float = 0.0
    observations_since_hypothesis: int = 0
    total_observations: int = 0


@dataclass
class CodeHypothesis:
    """Reconstructed backend code for an endpoint group."""
    hypothesis_id: str = ""
    endpoint_group: str = ""
    generated_at: float = 0.0

    # Reconstructed code
    code: str = ""
    language: str = ""               # "python", "javascript", "java", "php", "ruby"
    framework: str = ""              # "django", "express", "spring", "laravel", "rails"

    # Structural elements identified
    input_validation: Dict[str, str] = field(default_factory=dict)  # param -> validation_type
    db_queries: List[str] = field(default_factory=list)
    auth_checks: List[str] = field(default_factory=list)
    error_handlers: List[str] = field(default_factory=list)

    # Confidence and evidence
    confidence: float = 0.0
    evidence_count: int = 0
    key_evidence: List[str] = field(default_factory=list)


@dataclass
class PredictedVulnerability:
    """A vulnerability predicted by SAST analysis of reconstructed code."""
    vuln_id: str = ""
    vuln_type: str = ""              # "sqli", "xss", "ssrf", "idor", "path_traversal", etc.
    severity: str = "medium"         # "critical", "high", "medium", "low"
    confidence: float = 0.0

    # Location in reconstructed code
    code_line: str = ""
    code_context: str = ""

    # Exploitation details
    vulnerable_param: str = ""
    payload: str = ""
    explanation: str = ""

    # Mapping back to real endpoint
    target_endpoint: str = ""
    target_method: str = "GET"
    target_params: Dict[str, str] = field(default_factory=dict)

    # Source
    hypothesis_id: str = ""


# ---------------------------------------------------------------------------
# Signal extraction patterns
# ---------------------------------------------------------------------------

# Stack frame patterns for various languages
_STACK_FRAME_PATTERNS = [
    # Python
    re.compile(r'File "([^"]+)", line (\d+), in (\w+)'),
    # Java
    re.compile(r'at ([\w.$]+)\(([\w.]+):(\d+)\)'),
    # Node.js
    re.compile(r'at (\w+) \(([^:]+):(\d+):(\d+)\)'),
    # PHP
    re.compile(r'#\d+ ([^(]+)\((\d+)\): (.+)'),
    # Ruby
    re.compile(r'([^:]+):(\d+):in `([^\']+)\''),
]

# Error class patterns
_ERROR_CLASS_PATTERNS = [
    re.compile(r'(\w+Error): (.+)'),                    # Python/JS
    re.compile(r'(\w+Exception): (.+)'),                 # Java/Python
    re.compile(r'(?:Fatal|Warning|Notice): (.+) in'),    # PHP
    re.compile(r'(\w+RuntimeError): (.+)'),              # Generic
]

# Internal path patterns
_INTERNAL_PATH_PATTERNS = [
    re.compile(r'(/(?:app|home|var|opt|usr|srv|www)[/\w.-]+)'),
    re.compile(r'([A-Z]:\\[\w\\.-]+)'),                  # Windows paths
    re.compile(r'at .+\((/[\w/.-]+\.(?:py|js|ts|java|php|rb))'),
]

# Library version patterns
_LIBRARY_VERSION_PATTERNS = [
    re.compile(r'(Django)/([\d.]+)'),
    re.compile(r'(Express)/([\d.]+)'),
    re.compile(r'(Laravel)/([\d.]+)'),
    re.compile(r'(Spring|Spring Boot)[\s/]([\d.]+)'),
    re.compile(r'(Rails)/([\d.]+)'),
    re.compile(r'(Flask)/([\d.]+)'),
    re.compile(r'(ASP\.NET)/([\d.]+)'),
    re.compile(r'X-Powered-By:\s*(.+?)/([\d.]+)'),
    re.compile(r'Server:\s*(.+?)/([\d.]+)'),
]

# ORM and DB patterns
_ORM_PATTERNS = [
    re.compile(r'(SELECT|INSERT|UPDATE|DELETE)\s+', re.IGNORECASE),
    re.compile(r'(ActiveRecord|Eloquent|Sequelize|Hibernate|SQLAlchemy|Prisma)', re.IGNORECASE),
    re.compile(r'(?:pg|mysql|sqlite|mssql|mongodb)\.', re.IGNORECASE),
    re.compile(r'QuerySet|QueryBuilder|EntityManager', re.IGNORECASE),
]

# Template engine markers
_TEMPLATE_PATTERNS = [
    re.compile(r'\{\{.*?\}\}'),                          # Jinja2, Handlebars, Django
    re.compile(r'<%= .+? %>'),                           # ERB
    re.compile(r'<\?=.+?\?>'),                           # PHP short tags
    re.compile(r'\$\{.+?\}'),                            # JSP, Thymeleaf
    re.compile(r'@\{.+?\}'),                             # Play Framework
]


# ---------------------------------------------------------------------------
# AdversarialReasoner
# ---------------------------------------------------------------------------

class AdversarialReasoner:
    """
    Reconstructs backend code from black-box observations, then audits it.

    Wired into agi_loop.py:
      - _learn(): ingest every response via ingest_response()
      - _plan(): when Brain confidence is low AND 20+ responses accumulated
                 for an endpoint group, run the full pipeline:
                 build_code_hypothesis() -> analyze_hypothesis() -> generate_targeted_attacks()

    Usage:
        reasoner = AdversarialReasoner(run_id=..., agent_id=...)
        # In _learn():
        reasoner.ingest_response(endpoint, method, status, headers, body, ...)
        # In _plan():
        for group, corpus in reasoner.get_ready_groups():
            hypothesis = await reasoner.build_code_hypothesis(corpus)
            vulns = await reasoner.analyze_hypothesis(hypothesis)
            attacks = reasoner.generate_targeted_attacks(vulns)
    """

    def __init__(
        self,
        run_id: str = "",
        agent_id: str = "",
        redis_url: str = "",
        collab_board=None,
    ):
        self._run_id = run_id
        self._agent_id = agent_id
        self._redis_url = redis_url
        self._collab_board = collab_board

        # Endpoint group -> ResponseCorpus
        self._corpora: Dict[str, ResponseCorpus] = {}

        # Cached hypotheses: endpoint_group -> CodeHypothesis
        self._hypotheses: Dict[str, CodeHypothesis] = {}

        # Predicted vulnerabilities awaiting exploitation
        self._predicted_vulns: List[PredictedVulnerability] = []

        # Tracking
        self._total_ingested: int = 0

        logger.info(
            "AdversarialReasoner initialized: run_id=%s agent_id=%s",
            run_id, agent_id,
        )

    # -----------------------------------------------------------------------
    # Response ingestion
    # -----------------------------------------------------------------------

    def ingest_response(
        self,
        endpoint: str,
        method: str,
        status: int,
        headers: Dict[str, str],
        body_snippet: str,
        response_time: float = 0.0,
        error_traces: Optional[List[str]] = None,
    ) -> None:
        """
        Accumulate a response observation into the ResponseCorpus.

        Extracts stack frames, error classes, internal paths, library versions,
        ORM patterns, and template markers from the response.
        """
        group_prefix = self._compute_group_prefix(endpoint)
        corpus = self._get_or_create_corpus(group_prefix)

        # Build signal from response
        signal = ResponseSignal(
            timestamp=time.time(),
            endpoint=endpoint,
            method=method.upper(),
            status=status,
            response_time_ms=response_time,
            body_snippet=body_snippet[:500] if body_snippet else "",
        )

        # Extract content type
        content_type = (headers or {}).get("content-type", "")
        signal.content_type = content_type
        if "json" in content_type:
            signal.response_structure = "json"
        elif "html" in content_type:
            signal.response_structure = "html"
        elif "xml" in content_type:
            signal.response_structure = "xml"
        else:
            signal.response_structure = "text"

        # Header-based signals
        for hdr_name, hdr_val in (headers or {}).items():
            lower_name = hdr_name.lower()
            if lower_name in (
                "x-powered-by", "server", "x-aspnet-version",
                "x-runtime", "x-request-id", "x-frame-options",
            ):
                signal.header_signals[lower_name] = hdr_val

        # Combine body + error traces for pattern extraction
        combined_text = (body_snippet or "") + "\n" + "\n".join(error_traces or [])

        # Extract stack frames
        for pattern in _STACK_FRAME_PATTERNS:
            matches = pattern.findall(combined_text)
            for m in matches:
                frame = " -> ".join(m) if isinstance(m, tuple) else str(m)
                signal.stack_frames.append(frame)
                corpus.all_stack_frames.append(frame)

        # Extract error classes
        for pattern in _ERROR_CLASS_PATTERNS:
            matches = pattern.findall(combined_text)
            for m in matches:
                error_cls = m[0] if isinstance(m, tuple) else str(m)
                signal.error_classes.append(error_cls)
                corpus.all_error_classes.add(error_cls)

        # Extract internal paths
        for pattern in _INTERNAL_PATH_PATTERNS:
            matches = pattern.findall(combined_text)
            for m in matches:
                path = m if isinstance(m, str) else m[0]
                signal.internal_paths.append(path)
                corpus.all_internal_paths.add(path)

        # Extract library versions
        for pattern in _LIBRARY_VERSION_PATTERNS:
            for source in [combined_text] + [f"{k}: {v}" for k, v in (headers or {}).items()]:
                matches = pattern.findall(source)
                for m in matches:
                    if isinstance(m, tuple) and len(m) >= 2:
                        lib, ver = m[0], m[1]
                        signal.library_versions[lib] = ver
                        corpus.all_library_versions[lib] = ver

        # Extract ORM patterns
        for pattern in _ORM_PATTERNS:
            matches = pattern.findall(combined_text)
            for m in matches:
                orm = m if isinstance(m, str) else str(m)
                signal.orm_patterns.append(orm)
                corpus.all_orm_patterns.add(orm)

        # Extract template markers
        for pattern in _TEMPLATE_PATTERNS:
            matches = pattern.findall(combined_text)
            for m in matches:
                signal.template_markers.append(m)
                corpus.all_template_markers.add(m)

        # Extract error messages
        if status >= 400 and body_snippet:
            # Look for common error message patterns
            error_match = re.search(
                r'(?:"(?:error|message|detail)":\s*"([^"]+)")|'
                r'(?:<(?:h[1-3]|title|p)>([^<]+(?:error|exception|fail)[^<]*)</)',
                body_snippet, re.IGNORECASE,
            )
            if error_match:
                signal.error_message = (error_match.group(1) or error_match.group(2) or "").strip()

        # Detect reflected parameters
        if body_snippet:
            parsed = urlparse(endpoint)
            if parsed.query:
                for param_pair in parsed.query.split("&"):
                    if "=" in param_pair:
                        param_name, param_val = param_pair.split("=", 1)
                        if param_val and param_val in body_snippet:
                            signal.reflected_params.append(param_name)

        # Detect validation error patterns
        if status in (400, 422) and body_snippet:
            val_patterns = re.findall(
                r'(?:"(?:field|param|key)":\s*"(\w+)".*?(?:required|invalid|must be))',
                body_snippet, re.IGNORECASE,
            )
            signal.validation_errors = val_patterns

        # Add to corpus (FIFO eviction)
        if len(corpus.responses) >= _MAX_RESPONSES_PER_GROUP:
            corpus.responses.pop(0)
        corpus.responses.append(signal)

        # Update aggregated stats
        corpus.status_distribution[status] += 1
        corpus.total_observations += 1
        corpus.observations_since_hypothesis += 1

        # Update timing stats
        if response_time > 0:
            n = corpus.total_observations
            corpus.avg_response_time_ms = (
                (corpus.avg_response_time_ms * (n - 1) + response_time) / n
            )
            corpus.max_response_time_ms = max(corpus.max_response_time_ms, response_time)

        self._total_ingested += 1

    # -----------------------------------------------------------------------
    # Ready groups — which endpoint groups have enough data for analysis
    # -----------------------------------------------------------------------

    def get_ready_groups(self) -> List[Tuple[str, ResponseCorpus]]:
        """
        Return endpoint groups that have accumulated enough observations
        for code hypothesis generation.

        A group is ready when:
          - total_observations >= _MIN_RESPONSES_FOR_HYPOTHESIS
          - observations_since_hypothesis >= _HYPOTHESIS_REFRESH_THRESHOLD
            (or no hypothesis exists yet)
        """
        ready = []
        for prefix, corpus in self._corpora.items():
            if corpus.total_observations < _MIN_RESPONSES_FOR_HYPOTHESIS:
                continue
            if (
                prefix not in self._hypotheses
                or corpus.observations_since_hypothesis >= _HYPOTHESIS_REFRESH_THRESHOLD
            ):
                ready.append((prefix, corpus))
        return ready

    # -----------------------------------------------------------------------
    # Code hypothesis generation
    # -----------------------------------------------------------------------

    async def build_code_hypothesis(
        self,
        corpus: ResponseCorpus,
    ) -> Optional[CodeHypothesis]:
        """
        Call CIPHER to reconstruct the most likely backend code for this endpoint group.

        Prompt includes all extracted signals: stack frames, error classes,
        internal paths, library versions, ORM patterns, template markers,
        status distributions, and response structures.
        """
        prompt = self._build_hypothesis_prompt(corpus)

        try:
            async with httpx.AsyncClient(timeout=_CIPHER_TIMEOUT) as client:
                resp = await client.post(
                    f"{_CIPHER_URL}/v1/chat/completions",
                    json={
                        "model": _CIPHER_MODEL,
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "You are an expert backend developer and security researcher. "
                                    "Given black-box observations of an API endpoint (HTTP responses, "
                                    "error traces, timing, headers), reconstruct the most likely "
                                    "backend code that produces these behaviors. Include error handling, "
                                    "input validation, database queries, and authentication checks. "
                                    "Respond with a JSON object containing: 'language', 'framework', "
                                    "'code' (the reconstructed source), 'input_validation' (dict of "
                                    "param->validation_type), 'db_queries' (list), 'auth_checks' (list), "
                                    "'confidence' (0.0-1.0)."
                                ),
                            },
                            {"role": "user", "content": prompt},
                        ],
                        "max_tokens": 2048,
                        "temperature": 0.3,
                    },
                )
                if resp.status_code != 200:
                    logger.debug(
                        "CIPHER code hypothesis request failed: status=%d", resp.status_code
                    )
                    return None

                data = resp.json()
                text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                hypothesis = self._parse_hypothesis(text, corpus)

                if hypothesis:
                    # Cache and reset counter
                    self._hypotheses[corpus.group_prefix] = hypothesis
                    corpus.last_hypothesis_at = time.time()
                    corpus.observations_since_hypothesis = 0

                    logger.info(
                        "AdversarialReasoner: code hypothesis built for %s — "
                        "lang=%s framework=%s confidence=%.2f code_len=%d",
                        corpus.group_prefix, hypothesis.language,
                        hypothesis.framework, hypothesis.confidence,
                        len(hypothesis.code),
                    )

                return hypothesis

        except Exception as exc:
            logger.debug("CIPHER code hypothesis generation failed: %s", exc)
            return None

    def _build_hypothesis_prompt(self, corpus: ResponseCorpus) -> str:
        """Build the CIPHER prompt for code reconstruction."""
        parts = [f"Endpoint group: {corpus.group_prefix}"]
        parts.append(f"Total observations: {corpus.total_observations}")

        # Status distribution
        parts.append(f"Status codes: {dict(corpus.status_distribution)}")

        # Timing
        parts.append(
            f"Response times: avg={corpus.avg_response_time_ms:.0f}ms, "
            f"max={corpus.max_response_time_ms:.0f}ms"
        )

        # Stack frames (most informative)
        if corpus.all_stack_frames:
            frames = corpus.all_stack_frames[-10:]  # Most recent
            parts.append(f"Stack frames:\n" + "\n".join(f"  {f}" for f in frames))

        # Error classes
        if corpus.all_error_classes:
            parts.append(f"Error types: {', '.join(list(corpus.all_error_classes)[:10])}")

        # Internal paths
        if corpus.all_internal_paths:
            parts.append(f"Internal paths: {', '.join(list(corpus.all_internal_paths)[:10])}")

        # Library versions
        if corpus.all_library_versions:
            vers = [f"{k} {v}" for k, v in corpus.all_library_versions.items()]
            parts.append(f"Libraries: {', '.join(vers)}")

        # ORM patterns
        if corpus.all_orm_patterns:
            parts.append(f"ORM/DB patterns: {', '.join(list(corpus.all_orm_patterns)[:8])}")

        # Template markers
        if corpus.all_template_markers:
            parts.append(f"Template markers: {', '.join(list(corpus.all_template_markers)[:5])}")

        # Sample responses (diverse selection)
        sample_responses = self._select_diverse_samples(corpus.responses, count=8)
        parts.append("Sample responses:")
        for r in sample_responses:
            parts.append(
                f"  [{r.method}] {r.endpoint} -> {r.status} "
                f"({r.response_time_ms:.0f}ms, {r.response_structure})"
            )
            if r.error_message:
                parts.append(f"    Error: {r.error_message}")
            if r.reflected_params:
                parts.append(f"    Reflected params: {r.reflected_params}")
            if r.validation_errors:
                parts.append(f"    Validation errors: {r.validation_errors}")
            if r.body_snippet:
                parts.append(f"    Body: {r.body_snippet[:200]}")

        prompt = "\n".join(parts)
        return prompt[:3000]  # Cap prompt size

    def _parse_hypothesis(
        self, text: str, corpus: ResponseCorpus,
    ) -> Optional[CodeHypothesis]:
        """Parse CIPHER response into a CodeHypothesis."""
        # Try to extract JSON from the response
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        if not json_match:
            # Fallback: treat entire text as code if it contains function/class definitions
            if re.search(r'(?:def |function |class |public )', text):
                return CodeHypothesis(
                    hypothesis_id=hashlib.sha256(text.encode()).hexdigest()[:12],
                    endpoint_group=corpus.group_prefix,
                    generated_at=time.time(),
                    code=text,
                    confidence=0.3,
                    evidence_count=corpus.total_observations,
                )
            return None

        try:
            data = json.loads(json_match.group())
            return CodeHypothesis(
                hypothesis_id=hashlib.sha256(
                    data.get("code", "").encode()
                ).hexdigest()[:12],
                endpoint_group=corpus.group_prefix,
                generated_at=time.time(),
                code=data.get("code", ""),
                language=data.get("language", ""),
                framework=data.get("framework", ""),
                input_validation=data.get("input_validation", {}),
                db_queries=data.get("db_queries", []),
                auth_checks=data.get("auth_checks", []),
                error_handlers=data.get("error_handlers", []),
                confidence=float(data.get("confidence", 0.5)),
                evidence_count=corpus.total_observations,
                key_evidence=[
                    f"{len(corpus.all_stack_frames)} stack frames",
                    f"{len(corpus.all_error_classes)} error classes",
                    f"{len(corpus.all_library_versions)} library versions",
                ],
            )
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            logger.debug("Hypothesis JSON parse failed: %s", exc)
            return None

    # -----------------------------------------------------------------------
    # SAST analysis of reconstructed code
    # -----------------------------------------------------------------------

    async def analyze_hypothesis(
        self,
        hypothesis: CodeHypothesis,
    ) -> List[PredictedVulnerability]:
        """
        Call CIPHER as a SAST auditor to review the reconstructed code.

        Prompt: "Review this reconstructed code for vulnerabilities. For each,
        provide the exact payload."
        """
        if not hypothesis.code:
            return []

        prompt = self._build_sast_prompt(hypothesis)

        try:
            async with httpx.AsyncClient(timeout=_CIPHER_TIMEOUT) as client:
                resp = await client.post(
                    f"{_CIPHER_URL}/v1/chat/completions",
                    json={
                        "model": _CIPHER_MODEL,
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "You are a senior application security auditor performing "
                                    "static analysis. Review the provided code and identify ALL "
                                    "security vulnerabilities. For EACH vulnerability, provide: "
                                    "vuln_type, severity (critical/high/medium/low), the vulnerable "
                                    "code line, the specific parameter to target, an exact exploit "
                                    "payload, and a brief explanation. Respond with a JSON array."
                                ),
                            },
                            {"role": "user", "content": prompt},
                        ],
                        "max_tokens": 2048,
                        "temperature": 0.2,
                    },
                )
                if resp.status_code != 200:
                    return []

                data = resp.json()
                text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                vulns = self._parse_sast_results(text, hypothesis)

                if vulns:
                    self._predicted_vulns.extend(vulns)
                    logger.info(
                        "AdversarialReasoner: SAST found %d predicted vulns in %s — "
                        "types: %s",
                        len(vulns), hypothesis.endpoint_group,
                        [v.vuln_type for v in vulns],
                    )

                return vulns

        except Exception as exc:
            logger.debug("CIPHER SAST analysis failed: %s", exc)
            return []

    def _build_sast_prompt(self, hypothesis: CodeHypothesis) -> str:
        """Build the SAST auditor prompt."""
        parts = [
            f"# Code Audit — Endpoint: {hypothesis.endpoint_group}",
            f"Language: {hypothesis.language or 'unknown'}",
            f"Framework: {hypothesis.framework or 'unknown'}",
            f"Confidence in reconstruction: {hypothesis.confidence:.0%}",
            "",
            "## Reconstructed Backend Code",
            "```",
            hypothesis.code[:3000],
            "```",
            "",
        ]

        if hypothesis.input_validation:
            parts.append(f"Known input validation: {json.dumps(hypothesis.input_validation)}")
        if hypothesis.db_queries:
            parts.append(f"DB query patterns: {hypothesis.db_queries}")
        if hypothesis.auth_checks:
            parts.append(f"Auth checks: {hypothesis.auth_checks}")

        parts.append(
            "\nReview this code for security vulnerabilities. For each finding, "
            "provide the exact exploit payload that would work against the REAL "
            f"endpoint at {hypothesis.endpoint_group}."
        )

        return "\n".join(parts)

    def _parse_sast_results(
        self, text: str, hypothesis: CodeHypothesis,
    ) -> List[PredictedVulnerability]:
        """Parse CIPHER SAST response into PredictedVulnerability objects."""
        json_match = re.search(r'\[.*\]', text, re.DOTALL)
        if not json_match:
            return []

        try:
            items = json.loads(json_match.group())
            vulns = []
            for item in items:
                vuln_type = item.get("vuln_type", item.get("type", "unknown"))
                payload = item.get("payload", item.get("exploit_payload", ""))
                if not vuln_type or not payload:
                    continue

                vulns.append(PredictedVulnerability(
                    vuln_id=hashlib.sha256(
                        f"{hypothesis.endpoint_group}:{vuln_type}:{payload}".encode()
                    ).hexdigest()[:12],
                    vuln_type=vuln_type.lower(),
                    severity=item.get("severity", "medium").lower(),
                    confidence=hypothesis.confidence * 0.8,  # Discount by hypothesis confidence
                    code_line=item.get("code_line", item.get("vulnerable_line", "")),
                    code_context=item.get("context", ""),
                    vulnerable_param=item.get("parameter", item.get("param", "")),
                    payload=payload,
                    explanation=item.get("explanation", item.get("description", "")),
                    target_endpoint=hypothesis.endpoint_group,
                    target_method=item.get("method", "GET").upper(),
                    target_params=item.get("params", {}),
                    hypothesis_id=hypothesis.hypothesis_id,
                ))
            return vulns
        except (json.JSONDecodeError, TypeError):
            return []

    # -----------------------------------------------------------------------
    # Attack plan generation
    # -----------------------------------------------------------------------

    def generate_targeted_attacks(
        self,
        predicted_vulns: List[PredictedVulnerability],
    ) -> List[Dict[str, Any]]:
        """
        Convert predicted vulnerabilities into concrete action plan dicts
        that the AGI loop can execute.

        Each action plan maps to an ActionPlan-compatible dict with
        action_type, tool, target, params, and reasoning.
        """
        attacks = []

        # Vulnerability type -> tool mapping
        vuln_to_tool = {
            "sqli": "inject.sqlmap",
            "sql_injection": "inject.sqlmap",
            "xss": "xss.dalfox",
            "cross_site_scripting": "xss.dalfox",
            "ssrf": "browser.navigate",
            "path_traversal": "inject.commix",
            "lfi": "inject.commix",
            "rfi": "inject.commix",
            "command_injection": "inject.commix",
            "cmdi": "inject.commix",
            "idor": "browser.navigate",
            "broken_access_control": "browser.navigate",
            "ssti": "browser.fuzz_params",
            "template_injection": "browser.fuzz_params",
            "deserialization": "scan.nuclei",
            "xxe": "scan.nuclei",
            "prototype_pollution": "exploit.proto_pollution",
            "nosql_injection": "inject.nosqlmap",
            "mass_assignment": "fuzz.mass_assign",
            "jwt": "auth.jwt_attack",
            "csrf": "browser.navigate",
            "open_redirect": "browser.navigate",
        }

        # Severity priority ordering
        sev_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}

        # Sort by severity then confidence
        sorted_vulns = sorted(
            predicted_vulns,
            key=lambda v: (sev_order.get(v.severity, 4), -v.confidence),
        )

        for vuln in sorted_vulns:
            tool = vuln_to_tool.get(vuln.vuln_type, "scan.nuclei")

            # Determine action type from tool prefix
            tool_prefix = tool.split(".")[0]
            action_type_map = {
                "inject": "exploitation",
                "xss": "exploitation",
                "scan": "scanning",
                "browser": "browser",
                "exploit": "exploitation",
                "fuzz": "exploitation",
                "auth": "exploitation",
            }
            action_type = action_type_map.get(tool_prefix, "scanning")

            attack = {
                "action_type": action_type,
                "tool": tool,
                "target": vuln.target_endpoint,
                "params": {
                    "payload": vuln.payload,
                    "parameter": vuln.vulnerable_param,
                    "method": vuln.target_method,
                    **vuln.target_params,
                },
                "reasoning": (
                    f"[AdversarialReasoner] Code reconstruction predicts {vuln.vuln_type} "
                    f"({vuln.severity}) on {vuln.target_endpoint} via param "
                    f"'{vuln.vulnerable_param}'. {vuln.explanation}"
                ),
                "confidence": vuln.confidence,
                "source": "adversarial_reasoner",
                "vuln_id": vuln.vuln_id,
            }
            attacks.append(attack)

        # Publish predictions to collab board
        if self._collab_board and attacks:
            try:
                from apps.unified_agent.collab_board import MsgType
                for attack in attacks[:3]:
                    self._collab_board.publish(MsgType.CHAIN_OPPORTUNITY, {
                        "source": "adversarial_reasoner",
                        "vuln_type": attack["params"].get("payload", "")[:30],
                        "target": attack["target"],
                        "confidence": attack["confidence"],
                    })
            except Exception:
                pass

        logger.info(
            "AdversarialReasoner: generated %d targeted attacks from %d predicted vulns",
            len(attacks), len(predicted_vulns),
        )

        return attacks

    # -----------------------------------------------------------------------
    # Query interface for agi_loop
    # -----------------------------------------------------------------------

    def has_pending_predictions(self) -> bool:
        """Check if there are untested predicted vulnerabilities."""
        return len(self._predicted_vulns) > 0

    def pop_best_attack(self) -> Optional[Dict[str, Any]]:
        """Pop the highest-priority predicted vulnerability as an attack plan."""
        if not self._predicted_vulns:
            return None

        # Sort and pop best
        self._predicted_vulns.sort(
            key=lambda v: (
                {"critical": 0, "high": 1, "medium": 2, "low": 3}.get(v.severity, 4),
                -v.confidence,
            ),
        )
        vuln = self._predicted_vulns.pop(0)
        attacks = self.generate_targeted_attacks([vuln])
        return attacks[0] if attacks else None

    def format_for_prompt(self, max_chars: int = 1500) -> str:
        """Format adversarial reasoning state for injection into agent LLM prompt."""
        lines = ["=== ADVERSARIAL REASONING ==="]

        # Active hypotheses
        if self._hypotheses:
            lines.append(f"Code hypotheses: {len(self._hypotheses)} endpoint groups")
            for prefix, hyp in list(self._hypotheses.items())[:3]:
                lines.append(
                    f"  {prefix}: {hyp.language}/{hyp.framework} "
                    f"(confidence={hyp.confidence:.0%}, evidence={hyp.evidence_count})"
                )

        # Pending predictions
        if self._predicted_vulns:
            lines.append(f"Predicted vulnerabilities: {len(self._predicted_vulns)}")
            for v in self._predicted_vulns[:3]:
                lines.append(
                    f"  [{v.severity.upper()}] {v.vuln_type} on {v.target_endpoint} "
                    f"via '{v.vulnerable_param}' (conf={v.confidence:.0%})"
                )

        # Corpus stats
        total_obs = sum(c.total_observations for c in self._corpora.values())
        lines.append(f"Total observations: {total_obs} across {len(self._corpora)} groups")

        # Signal summary
        all_libs = {}
        all_errors = set()
        for c in self._corpora.values():
            all_libs.update(c.all_library_versions)
            all_errors |= c.all_error_classes
        if all_libs:
            libs_str = ", ".join(f"{k} {v}" for k, v in list(all_libs.items())[:5])
            lines.append(f"Detected libraries: {libs_str}")
        if all_errors:
            lines.append(f"Error classes: {', '.join(list(all_errors)[:5])}")

        result = "\n".join(lines)
        return result[:max_chars]

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _compute_group_prefix(self, endpoint: str) -> str:
        """
        Group endpoints by shared prefix for corpus accumulation.

        /api/v1/users/123 -> /api/v1/users
        /api/v1/users/123/profile -> /api/v1/users
        /search?q=test -> /search
        """
        parsed = urlparse(endpoint)
        path = parsed.path or "/"

        # Strip query params
        # Split path into segments and keep first 3 non-empty segments
        segments = [s for s in path.split("/") if s]
        if len(segments) > 3:
            segments = segments[:3]

        # Remove likely dynamic segments (numeric IDs, UUIDs)
        cleaned = []
        for seg in segments:
            if re.match(r'^\d+$', seg):
                cleaned.append("{id}")
            elif re.match(r'^[0-9a-f]{8,}$', seg, re.IGNORECASE):
                cleaned.append("{uuid}")
            else:
                cleaned.append(seg)

        prefix = "/" + "/".join(cleaned) if cleaned else "/"

        # Include host if present
        host = parsed.hostname or ""
        if host:
            return f"{host}{prefix}"
        return prefix

    def _get_or_create_corpus(self, group_prefix: str) -> ResponseCorpus:
        if group_prefix not in self._corpora:
            self._corpora[group_prefix] = ResponseCorpus(group_prefix=group_prefix)
        return self._corpora[group_prefix]

    def _select_diverse_samples(
        self,
        responses: List[ResponseSignal],
        count: int = 8,
    ) -> List[ResponseSignal]:
        """Select a diverse set of response samples for the prompt."""
        if len(responses) <= count:
            return list(responses)

        # Ensure we get diverse status codes and methods
        by_status: Dict[int, List[ResponseSignal]] = defaultdict(list)
        for r in responses:
            by_status[r.status].append(r)

        selected: List[ResponseSignal] = []
        seen_keys: Set[str] = set()

        # One from each status code first
        for status in sorted(by_status.keys()):
            if len(selected) >= count:
                break
            candidate = by_status[status][-1]  # Most recent
            key = f"{candidate.method}:{candidate.status}"
            if key not in seen_keys:
                selected.append(candidate)
                seen_keys.add(key)

        # Fill remaining with most informative (those with error messages or stack frames)
        informative = [
            r for r in responses
            if r.error_message or r.stack_frames or r.validation_errors
        ]
        for r in informative:
            if len(selected) >= count:
                break
            key = f"{r.method}:{r.status}:{r.endpoint}"
            if key not in seen_keys:
                selected.append(r)
                seen_keys.add(key)

        # Fill any remaining slots with recent responses
        for r in reversed(responses):
            if len(selected) >= count:
                break
            key = f"{r.method}:{r.status}:{r.endpoint}"
            if key not in seen_keys:
                selected.append(r)
                seen_keys.add(key)

        return selected
