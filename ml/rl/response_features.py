"""
VEXT Brain - Response Feature Extraction

Shared feature extraction for HTTP response analysis, used by:
  - Layer 11: Contrastive encoder (vuln fingerprinting)
  - Layer 16: Anomaly detector (normalizing flow)
  - Layer 12: Bayesian fuzzer (outcome scoring)

Extracts a fixed-dimension feature vector from execution_telemetry rows
(http_status, response_body_preview, execution_time_sec, failure_class,
failure_signals JSONB).

Output: np.ndarray of shape (RESPONSE_FEATURE_DIM,)
"""

import re
import hashlib
import numpy as np
from typing import Dict, Any, Optional, List


# ── Feature Dimensions ────────────────────────────────────────────────────────

DIM_STATUS = 6           # status bucket one-hot (1xx, 2xx, 3xx, 4xx, 5xx, unknown)
DIM_BODY_STATS = 4       # body length (log), is_empty, is_short, is_large
DIM_BODY_PATTERNS = 16   # error pattern flags extracted from response_body_preview
DIM_TIMING = 3           # execution_time (log), fast flag, slow flag
DIM_FAILURE = 10         # failure_class one-hot (9 classes + none)
DIM_CONTENT_SIGNALS = 8  # content type signals extracted from body/failure_signals
DIM_STRUCTURE = 5        # structural patterns (JSON, HTML, XML, plain, binary-like)

RESPONSE_FEATURE_DIM = (
    DIM_STATUS + DIM_BODY_STATS + DIM_BODY_PATTERNS +
    DIM_TIMING + DIM_FAILURE + DIM_CONTENT_SIGNALS + DIM_STRUCTURE
)
# = 6 + 4 + 16 + 3 + 10 + 8 + 5 = 52

# ── Failure Classes (aligned with state_encoder.py) ───────────────────────────

_FAILURE_CLASSES = [
    "WAF_BLOCK", "RATE_LIMIT", "SANITIZATION", "AUTH_BARRIER",
    "HARDENING", "INCORRECT_ASSUMPTION", "TOOL_ERROR", "TIMEOUT", "UNKNOWN",
]
_FAILURE_TO_IDX = {f: i for i, f in enumerate(_FAILURE_CLASSES)}

# ── Body Pattern Detectors ────────────────────────────────────────────────────

_ERROR_PATTERNS = [
    # SQL-related (4)
    (re.compile(r'sql\s*(syntax|error|exception)', re.I), "sql_error"),
    (re.compile(r'(mysql|mariadb|postgresql|sqlite|oracle|mssql)', re.I), "db_vendor"),
    (re.compile(r'(union\s+select|order\s+by\s+\d|group\s+by)', re.I), "sqli_reflection"),
    (re.compile(r'(table|column|row|query|statement)', re.I), "db_terminology"),
    # Stack traces (2)
    (re.compile(r'(traceback|stack\s*trace|exception\s+in|at\s+\w+\.\w+\()', re.I), "stack_trace"),
    (re.compile(r'(line\s+\d+|file\s+"[^"]+"|\.py"|\.java"|\.php")', re.I), "file_reference"),
    # Template / injection (2)
    (re.compile(r'(template|jinja|twig|freemarker|velocity)\s*(error|exception)', re.I), "template_error"),
    (re.compile(r'(\$\{|<%= |#\{|{{)', re.I), "template_syntax"),
    # Auth / access (2)
    (re.compile(r'(unauthorized|forbidden|access\s+denied|not\s+allowed)', re.I), "auth_denied"),
    (re.compile(r'(login|sign\s*in|authenticate|credential)', re.I), "auth_related"),
    # Debug / info leak (2)
    (re.compile(r'(x-debug|x-powered-by|server:\s*\w|x-aspnet)', re.I), "debug_header"),
    (re.compile(r'(phpinfo|server\s+info|debug\s+mode|development)', re.I), "debug_mode"),
    # WAF / security (2)
    (re.compile(r'(blocked|firewall|security|captcha|challenge)', re.I), "waf_signal"),
    (re.compile(r'(rate\s*limit|too\s+many|throttl|429|retry.after)', re.I), "rate_limit_signal"),
    # Redirect / routing (2)
    (re.compile(r'(redirect|location:\s*http|moved\s+permanently)', re.I), "redirect_signal"),
    (re.compile(r'(not\s+found|404|no\s+such|does\s+not\s+exist)', re.I), "not_found"),
]

# ── Content Type Detection ────────────────────────────────────────────────────

_CONTENT_PATTERNS = [
    (re.compile(r'^\s*[\[{]', re.M), "json_like"),
    (re.compile(r'<html|<body|<div|<head|<!doctype', re.I), "html_like"),
    (re.compile(r'<\?xml|<soap|xmlns', re.I), "xml_like"),
    (re.compile(r'^[a-zA-Z0-9_\-]+=[^&]+(&[a-zA-Z0-9_\-]+=[^&]+)*$', re.M), "form_encoded"),
    (re.compile(r'content-type.*application/json', re.I), "ct_json"),
    (re.compile(r'content-type.*text/html', re.I), "ct_html"),
    (re.compile(r'content-type.*text/plain', re.I), "ct_plain"),
    (re.compile(r'set-cookie|csrf|token', re.I), "has_auth_tokens"),
]


def extract_response_features(
    http_status: Optional[int] = None,
    response_body_preview: Optional[str] = None,
    execution_time_sec: Optional[float] = None,
    failure_class: Optional[str] = None,
    failure_signals: Optional[Dict[str, Any]] = None,
    success: bool = False,
) -> np.ndarray:
    """
    Extract fixed-dimension feature vector from an execution_telemetry row.

    All parameters are optional — missing data is zero-filled.

    Args:
        http_status: HTTP status code (e.g., 200, 403, 500)
        response_body_preview: Truncated response body text
        execution_time_sec: Total execution time in seconds
        failure_class: Classified failure type (WAF_BLOCK, RATE_LIMIT, etc.)
        failure_signals: JSONB with structured failure context
        success: Whether the action succeeded

    Returns:
        np.ndarray of shape (RESPONSE_FEATURE_DIM,) = (52,)
    """
    parts = []
    body = response_body_preview or ""
    signals = failure_signals or {}

    # ── Status Code (6-dim one-hot bucket) ──────────────────────────────
    status_vec = np.zeros(DIM_STATUS, dtype=np.float32)
    if http_status is not None:
        bucket = http_status // 100
        if 1 <= bucket <= 5:
            status_vec[bucket - 1] = 1.0
        else:
            status_vec[5] = 1.0  # unknown
    else:
        status_vec[5] = 1.0  # unknown
    parts.append(status_vec)

    # ── Body Statistics (4-dim) ─────────────────────────────────────────
    body_len = len(body)
    body_stats = np.array([
        np.log1p(body_len) / 12.0,           # log-scaled length, normalized
        1.0 if body_len == 0 else 0.0,        # is_empty
        1.0 if 0 < body_len < 50 else 0.0,    # is_short (suspiciously short)
        1.0 if body_len > 5000 else 0.0,       # is_large (potential data leak)
    ], dtype=np.float32)
    parts.append(body_stats)

    # ── Body Pattern Flags (16-dim) ─────────────────────────────────────
    pattern_vec = np.zeros(DIM_BODY_PATTERNS, dtype=np.float32)
    text_to_scan = body
    # Also scan failure_signals for additional context
    if signals:
        text_to_scan += " " + str(signals)
    for i, (pattern, _name) in enumerate(_ERROR_PATTERNS):
        if pattern.search(text_to_scan):
            pattern_vec[i] = 1.0
    parts.append(pattern_vec)

    # ── Timing Features (3-dim) ─────────────────────────────────────────
    exec_time = execution_time_sec or 0.0
    timing_vec = np.array([
        np.log1p(exec_time) / 6.0,            # log-scaled, normalized (~0-1 for 0-400s)
        1.0 if exec_time < 0.5 else 0.0,       # fast response
        1.0 if exec_time > 5.0 else 0.0,        # slow response (potential blind injection)
    ], dtype=np.float32)
    parts.append(timing_vec)

    # ── Failure Class (10-dim one-hot: 9 classes + none) ────────────────
    fail_vec = np.zeros(DIM_FAILURE, dtype=np.float32)
    if failure_class:
        fc_upper = failure_class.upper()
        if fc_upper in _FAILURE_TO_IDX:
            fail_vec[_FAILURE_TO_IDX[fc_upper]] = 1.0
        else:
            fail_vec[8] = 1.0  # UNKNOWN
    else:
        fail_vec[9] = 1.0  # no failure (success or no classification)
    parts.append(fail_vec)

    # ── Content Signals (8-dim) ─────────────────────────────────────────
    content_vec = np.zeros(DIM_CONTENT_SIGNALS, dtype=np.float32)
    for i, (pattern, _name) in enumerate(_CONTENT_PATTERNS):
        if pattern.search(text_to_scan):
            content_vec[i] = 1.0
    parts.append(content_vec)

    # ── Structure Signals (5-dim) ───────────────────────────────────────
    structure_vec = np.zeros(DIM_STRUCTURE, dtype=np.float32)
    if body:
        stripped = body.strip()
        # JSON structure
        if stripped and stripped[0] in ('{', '['):
            structure_vec[0] = 1.0
        # HTML structure
        if '<' in stripped and '>' in stripped:
            structure_vec[1] = 1.0
        # XML structure (not HTML)
        if '<?xml' in stripped.lower() or 'xmlns' in stripped.lower():
            structure_vec[2] = 1.0
        # Plain text (no markup)
        if stripped and '<' not in stripped and '{' not in stripped:
            structure_vec[3] = 1.0
        # Binary-like (high non-printable ratio)
        if body:
            non_printable = sum(1 for c in body[:200] if ord(c) < 32 and c not in '\n\r\t')
            if non_printable / max(len(body[:200]), 1) > 0.1:
                structure_vec[4] = 1.0
    parts.append(structure_vec)

    result = np.concatenate(parts)
    assert result.shape == (RESPONSE_FEATURE_DIM,), f"Expected ({RESPONSE_FEATURE_DIM},), got {result.shape}"
    return result


def extract_response_features_batch(rows: List[Dict[str, Any]]) -> np.ndarray:
    """
    Extract features for a batch of execution_telemetry rows.

    Args:
        rows: List of dicts with keys matching execution_telemetry columns

    Returns:
        np.ndarray of shape (len(rows), RESPONSE_FEATURE_DIM)
    """
    features = np.zeros((len(rows), RESPONSE_FEATURE_DIM), dtype=np.float32)
    for i, row in enumerate(rows):
        features[i] = extract_response_features(
            http_status=row.get("http_status"),
            response_body_preview=row.get("response_body_preview"),
            execution_time_sec=row.get("execution_time_sec"),
            failure_class=row.get("failure_class"),
            failure_signals=row.get("failure_signals"),
            success=row.get("success", False),
        )
    return features


def compute_outcome_score(
    success: bool,
    http_status: Optional[int] = None,
    has_finding: bool = False,
    finding_validated: bool = False,
) -> float:
    """
    Compute scalar outcome score for Bayesian optimization.

    Returns:
        float in [0, 1] where 1.0 = confirmed vulnerability
    """
    if finding_validated:
        return 1.0
    if has_finding:
        return 0.8
    if success and http_status and 200 <= http_status < 300:
        return 0.3  # successful execution, interesting response
    if success:
        return 0.2
    if http_status and http_status in (500, 502, 503):
        return 0.4  # server error — potentially interesting
    return 0.0
