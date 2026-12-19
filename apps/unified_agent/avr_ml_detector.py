"""
VEXT Brain - AVR ML Detector (Anomalous Vulnerability Response)

Combined anomaly detection using IsolationForest + shallow autoencoder
to score HTTP responses for potential vulnerability indicators.

Extracts a 52-dimensional feature vector from response attributes and
runs both models in parallel. Final score = 0.6*iforest + 0.4*autoencoder.

When ML models are unavailable, falls back to hand-tuned statistical
thresholds that still provide reasonable anomaly scoring.

Feature flags:
  AVR_ML_DETECTION_ENABLED  — enable/disable (default: false)
"""

import logging
import math
import os
import pickle
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ── Lazy ML imports ──────────────────────────────────────────────────────────

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    _HAS_NUMPY = False

try:
    from sklearn.ensemble import IsolationForest as _IsolationForest
    _HAS_SKLEARN = True
except ImportError:
    _IsolationForest = None
    _HAS_SKLEARN = False

# ── Constants ────────────────────────────────────────────────────────────────

FEATURE_DIM = 52
IFOREST_WEIGHT = 0.6
AUTOENCODER_WEIGHT = 0.4

# Status code groups for one-hot encoding (5 dims)
_STATUS_GROUPS = [
    (200, 299),  # 2xx success
    (300, 399),  # 3xx redirect
    (400, 499),  # 4xx client error
    (500, 599),  # 5xx server error
    (0, 199),    # other / unknown
]

# Statistical fallback thresholds
_STAT_THRESHOLDS = {
    "timing_slow_ms": 2000,
    "timing_very_slow_ms": 5000,
    "body_very_large": 500_000,
    "body_very_small": 50,
}


class AVRMLDetector:
    """
    Anomaly detection for HTTP responses using ensemble of IsolationForest
    and a numpy-based shallow autoencoder.

    Usage:
        detector = AVRMLDetector(model_dir="/models/avr")
        score = detector.score_response(
            status_code=500, headers={"Server": "nginx"},
            body_length=1234, timing_ms=350.0,
            error_count=1, stack_trace_count=0,
        )
        # score in [0, 1] — higher = more anomalous
    """

    def __init__(self, model_dir: Optional[str] = None):
        """
        Initialize the detector, loading models from disk if available.

        Args:
            model_dir: Directory containing iforest.pkl and autoencoder.npz.
                       If None, reads AVR_MODEL_DIR env var.
        """
        self._enabled = os.getenv(
            "AVR_ML_DETECTION_ENABLED", "false"
        ).lower() in ("true", "1")
        self._model_dir = model_dir or os.getenv("AVR_MODEL_DIR", "")

        self._iforest = None
        self._autoencoder_weights: Optional[Dict[str, Any]] = None
        self._models_loaded = False

        if self._enabled and self._model_dir:
            self._load_models()

    def _load_models(self) -> None:
        """Attempt to load IsolationForest and autoencoder from disk."""
        # IsolationForest
        iforest_path = os.path.join(self._model_dir, "iforest.pkl")
        if os.path.exists(iforest_path) and _HAS_SKLEARN:
            try:
                with open(iforest_path, "rb") as f:
                    self._iforest = pickle.load(f)
                logger.info("AVRMLDetector: loaded IsolationForest from %s", iforest_path)
            except Exception as exc:
                logger.warning("AVRMLDetector: failed to load IsolationForest: %s", exc)

        # Autoencoder (numpy weights)
        ae_path = os.path.join(self._model_dir, "autoencoder.npz")
        if os.path.exists(ae_path) and _HAS_NUMPY:
            try:
                data = np.load(ae_path, allow_pickle=True)
                self._autoencoder_weights = {
                    "W1": data["W1"], "b1": data["b1"],
                    "W2": data["W2"], "b2": data["b2"],
                    "W3": data["W3"], "b3": data["b3"],
                    "W4": data["W4"], "b4": data["b4"],
                }
                logger.info("AVRMLDetector: loaded autoencoder from %s", ae_path)
            except Exception as exc:
                logger.warning("AVRMLDetector: failed to load autoencoder: %s", exc)

        self._models_loaded = (self._iforest is not None) or (self._autoencoder_weights is not None)

    # ── Public API ───────────────────────────────────────────────────────────

    def score_response(
        self,
        status_code: int,
        headers: Dict[str, str],
        body_length: int,
        timing_ms: float,
        error_count: int = 0,
        stack_trace_count: int = 0,
    ) -> float:
        """
        Score a response for anomalousness. Returns 0-1 (higher = more anomalous).

        Args:
            status_code: HTTP status code.
            headers: Response headers as key-value dict.
            body_length: Length of response body in bytes.
            timing_ms: Response time in milliseconds.
            error_count: Number of error strings detected in body.
            stack_trace_count: Number of stack trace patterns in body.

        Returns:
            Anomaly score in [0.0, 1.0].
        """
        if not self._enabled:
            return 0.5  # Neutral when disabled

        if not self._models_loaded or not _HAS_NUMPY:
            return self._statistical_fallback(
                status_code, headers, body_length, timing_ms,
                error_count, stack_trace_count,
            )

        features = self._extract_features(
            status_code, headers, body_length, timing_ms,
            error_count, stack_trace_count,
        )

        iforest_score = 0.5
        ae_score = 0.5

        # IsolationForest score
        if self._iforest is not None:
            try:
                raw = self._iforest.decision_function(features.reshape(1, -1))[0]
                # decision_function: negative = more anomalous
                # Map to [0, 1]: score = sigmoid(-raw)
                iforest_score = 1.0 / (1.0 + math.exp(raw))
            except Exception as exc:
                logger.debug("AVRMLDetector: IsolationForest scoring failed: %s", exc)

        # Autoencoder reconstruction error
        if self._autoencoder_weights is not None:
            try:
                ae_score = self._autoencoder_score(features)
            except Exception as exc:
                logger.debug("AVRMLDetector: autoencoder scoring failed: %s", exc)

        combined = IFOREST_WEIGHT * iforest_score + AUTOENCODER_WEIGHT * ae_score
        return float(min(1.0, max(0.0, combined)))

    # ── Feature extraction ───────────────────────────────────────────────────

    def _extract_features(
        self,
        status_code: int,
        headers: Dict[str, str],
        body_length: int,
        timing_ms: float,
        error_count: int,
        stack_trace_count: int,
    ) -> "np.ndarray":
        """
        Extract 52-dimensional feature vector from response attributes.

        Feature layout (52 dims):
            [0:5]   status_code one-hot (2xx, 3xx, 4xx, 5xx, other)
            [5]     body_length_log
            [6]     timing_ms_log
            [7]     header_count
            [8]     has_server
            [9]     has_powered_by (X-Powered-By)
            [10]    has_csp (Content-Security-Policy)
            [11]    has_cors (Access-Control-Allow-Origin)
            [12]    has_hsts (Strict-Transport-Security)
            [13]    error_count
            [14]    stack_trace_count
            [15]    is_json (Content-Type)
            [16]    is_html
            [17]    is_xml
            [18]    content_length_mismatch
            [19]    timing_outlier (> 2s)
            [20]    has_set_cookie
            [21]    has_x_frame_options
            [22]    has_x_content_type_options
            [23]    has_referrer_policy
            [24]    has_permissions_policy
            [25]    has_cache_control
            [26]    body_empty (length == 0)
            [27]    body_tiny (< 100)
            [28]    body_large (> 100K)
            [29]    body_very_large (> 500K)
            [30]    status_is_redirect (301, 302, 307, 308)
            [31]    status_is_auth_error (401, 403)
            [32]    status_is_not_found (404)
            [33]    status_is_rate_limit (429)
            [34]    timing_bucket_fast (< 100ms)
            [35]    timing_bucket_normal (100-500ms)
            [36]    timing_bucket_slow (500-2000ms)
            [37]    timing_bucket_very_slow (> 2000ms)
            [38:52] reserved / padding (zeros)
        """
        f = np.zeros(FEATURE_DIM, dtype=np.float32)
        headers_lower = {k.lower(): v for k, v in headers.items()}
        content_type = headers_lower.get("content-type", "").lower()

        # [0:5] status one-hot
        for i, (lo, hi) in enumerate(_STATUS_GROUPS):
            if lo <= status_code <= hi:
                f[i] = 1.0
                break

        f[5] = math.log1p(body_length)
        f[6] = math.log1p(timing_ms)
        f[7] = min(len(headers) / 30.0, 1.0)  # normalized header count
        f[8] = float("server" in headers_lower)
        f[9] = float("x-powered-by" in headers_lower)
        f[10] = float("content-security-policy" in headers_lower)
        f[11] = float("access-control-allow-origin" in headers_lower)
        f[12] = float("strict-transport-security" in headers_lower)
        f[13] = min(error_count / 10.0, 1.0)
        f[14] = min(stack_trace_count / 5.0, 1.0)
        f[15] = float("json" in content_type)
        f[16] = float("html" in content_type)
        f[17] = float("xml" in content_type)

        # Content-Length mismatch
        cl_header = headers_lower.get("content-length", "")
        if cl_header.isdigit():
            f[18] = float(abs(int(cl_header) - body_length) > 100)

        f[19] = float(timing_ms > 2000)
        f[20] = float("set-cookie" in headers_lower)
        f[21] = float("x-frame-options" in headers_lower)
        f[22] = float("x-content-type-options" in headers_lower)
        f[23] = float("referrer-policy" in headers_lower)
        f[24] = float("permissions-policy" in headers_lower)
        f[25] = float("cache-control" in headers_lower)
        f[26] = float(body_length == 0)
        f[27] = float(body_length < 100)
        f[28] = float(body_length > 100_000)
        f[29] = float(body_length > 500_000)
        f[30] = float(status_code in (301, 302, 307, 308))
        f[31] = float(status_code in (401, 403))
        f[32] = float(status_code == 404)
        f[33] = float(status_code == 429)
        f[34] = float(timing_ms < 100)
        f[35] = float(100 <= timing_ms < 500)
        f[36] = float(500 <= timing_ms < 2000)
        f[37] = float(timing_ms >= 2000)
        # [38:52] reserved

        return f

    # ── Autoencoder inference ────────────────────────────────────────────────

    def _autoencoder_score(self, features: "np.ndarray") -> float:
        """
        Run autoencoder forward pass and compute reconstruction error.

        Architecture: 52 -> 32 -> 16 -> 32 -> 52 (ReLU activations).
        Score = normalized MSE between input and reconstruction.
        """
        w = self._autoencoder_weights
        x = features.astype(np.float32)

        # Encoder: 52 -> 32 -> 16
        h1 = np.maximum(0, x @ w["W1"] + w["b1"])  # ReLU
        h2 = np.maximum(0, h1 @ w["W2"] + w["b2"])

        # Decoder: 16 -> 32 -> 52
        h3 = np.maximum(0, h2 @ w["W3"] + w["b3"])
        recon = h3 @ w["W4"] + w["b4"]  # linear output

        mse = float(np.mean((x - recon) ** 2))
        # Normalize MSE to [0, 1] using sigmoid
        score = 1.0 / (1.0 + math.exp(-mse + 1.0))
        return score

    # ── Statistical fallback ─────────────────────────────────────────────────

    def _statistical_fallback(
        self,
        status_code: int,
        headers: Dict[str, str],
        body_length: int,
        timing_ms: float,
        error_count: int,
        stack_trace_count: int,
    ) -> float:
        """
        Rule-based anomaly scoring when ML models are unavailable.

        Returns a score in [0.0, 1.0] based on simple heuristics.
        """
        signals: List[float] = []

        # Stack traces are very strong signals
        if stack_trace_count > 0:
            signals.append(0.9)

        # Error strings
        if error_count > 0:
            signals.append(min(0.6 + error_count * 0.05, 0.85))

        # Server errors
        if 500 <= status_code <= 599:
            signals.append(0.5)

        # Slow responses (potential time-based injection)
        if timing_ms > _STAT_THRESHOLDS["timing_very_slow_ms"]:
            signals.append(0.8)
        elif timing_ms > _STAT_THRESHOLDS["timing_slow_ms"]:
            signals.append(0.7)

        # Unusually large or small body
        if body_length > _STAT_THRESHOLDS["body_very_large"]:
            signals.append(0.4)
        elif body_length < _STAT_THRESHOLDS["body_very_small"] and status_code == 200:
            signals.append(0.3)

        # Missing security headers on 200
        if status_code == 200:
            headers_lower = {k.lower() for k in headers}
            missing_security = 0
            for h in ("content-security-policy", "x-frame-options",
                       "strict-transport-security", "x-content-type-options"):
                if h not in headers_lower:
                    missing_security += 1
            if missing_security >= 3:
                signals.append(0.25)

        if not signals:
            return 0.1  # Normal response

        # Return max signal (conservative approach)
        return max(signals)
