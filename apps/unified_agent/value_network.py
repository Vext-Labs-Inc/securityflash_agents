"""
VEXT Brain - Value Network for AlphaGo-Style Planning

Evaluates the Q-value of (state, action) pairs using a trained neural network.
Used by the MCTS planner to guide tree search with learned value estimates.

The network takes a 205-dim state vector (from state_encoder) concatenated
with a 65-dim action vector (15 action types + 50 tools), and outputs a
scalar Q-value in [0, 1].

Feature flags:
  VEXT_VALUE_NETWORK_ENABLED  — enable/disable (default: false)
  VEXT_VALUE_NETWORK_PATH     — path to ONNX model file
"""

import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ── Dimensions (must match state_encoder.py) ────────────────────────────────

STATE_DIM = 205
NUM_ACTION_TYPES = 15
NUM_TOOLS = 50
ACTION_DIM = NUM_ACTION_TYPES + NUM_TOOLS  # 65
INPUT_DIM = STATE_DIM + ACTION_DIM  # 270

# ── Action type vocabulary ──────────────────────────────────────────────────

ACTION_TYPES = [
    "cli_tool", "browser", "shell", "wait", "analyze", "research",
    "navigate", "fill_form", "click_element", "upload_file",
    "check_source", "screenshot", "javascript_eval", "intercept_request",
    "flag_search",
]
ACTION_TYPE_TO_IDX = {a: i for i, a in enumerate(ACTION_TYPES)}

# ── Tool vocabulary (top 50, aligned with state_encoder CLI_TOOLS) ──────────

TOOLS = [
    "dns.subdomain_enum", "dns.dns_resolve", "web.port_scan",
    "web.crawl", "web.dir_bruteforce", "web.param_discovery",
    "web.tech_fingerprint", "web.http_probe", "web.link_finder",
    "web.api_discover", "web.dast_scan", "web.secret_scan",
    "vuln.sqli", "vuln.xss", "vuln.crlf", "vuln.command_injection",
    "vuln.ssrf", "vuln.lfi", "vuln.ssti",
    "ssl.audit", "ssl.test",
    "cms.wordpress_scan",
    "code.sast", "code.dependency_scan",
    "recon.google_dork", "recon.whois", "recon.asn_lookup",
    "recon.wayback", "recon.js_analysis",
    "auth.brute_force", "auth.default_creds",
    "network.service_enum", "network.smb_enum", "network.snmp_enum",
    "navigate", "fill_form", "click_element", "upload_file",
    "check_source", "screenshot", "javascript_eval", "intercept_request",
    "file_read", "env_inspect", "process_list", "network_probe",
    "flag_search", "wait", "analyze", "research",
]
TOOL_TO_IDX = {t: i for i, t in enumerate(TOOLS)}

# ── Phase vocabulary ────────────────────────────────────────────────────────

PHASES = [
    "PASSIVE_RECON", "ACTIVE_RECON", "ENUMERATION", "VULNERABILITY_SCANNING",
    "WEB_APPLICATION_TESTING", "AUTHENTICATION_TESTING", "AUTHORIZATION_TESTING",
    "SESSION_MANAGEMENT", "INPUT_VALIDATION", "BUSINESS_LOGIC",
    "API_TESTING", "CRYPTOGRAPHY", "VALIDATION_GATE",
    "POST_EXPLOITATION", "REPORTING",
]
PHASE_TO_IDX = {p: i for i, p in enumerate(PHASES)}

# ── Tech stack vocabulary (top 20 for state encoding) ───────────────────────

TECH_STACKS = [
    "php", "python", "java", "nodejs", "ruby", "dotnet", "go", "rust",
    "react", "angular", "vue", "jquery", "wordpress", "drupal",
    "nginx", "apache", "mysql", "postgresql", "mongodb", "redis",
]
TECH_TO_IDX = {t: i for i, t in enumerate(TECH_STACKS)}

# ── Failure classes ─────────────────────────────────────────────────────────

FAILURE_CLASSES = [
    "WAF_BLOCK", "RATE_LIMIT", "SANITIZATION", "AUTH_BARRIER",
    "HARDENING", "INCORRECT_ASSUMPTION", "TOOL_ERROR", "TIMEOUT", "UNKNOWN",
]
FAILURE_TO_IDX = {f: i for i, f in enumerate(FAILURE_CLASSES)}

# ── Default Q-value when model is unavailable ───────────────────────────────

DEFAULT_Q_VALUE = 0.5


class ValueNetwork:
    """
    Evaluates (state, action) pairs and returns Q-values in [0, 1].

    Supports ONNX Runtime inference (preferred) with torch fallback.
    When no model is available, returns a uniform default of 0.5
    for all actions, allowing the system to degrade gracefully.

    Usage:
        vn = ValueNetwork()
        q = vn.evaluate_action(state_features, "cli_tool", "vuln.sqli")
        ranked = vn.rank_actions(state_features, candidates)
    """

    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the value network.

        Args:
            model_path: Path to ONNX (or .pt) model file. If None, reads
                        from VEXT_VALUE_NETWORK_PATH env var.
        """
        self._enabled = os.getenv("VEXT_VALUE_NETWORK_ENABLED", "false").lower() == "true"
        self._model_path = model_path or os.getenv("VEXT_VALUE_NETWORK_PATH", "")
        self._onnx_session = None
        self._torch_model = None
        self._model_loaded = False

        if self._enabled and self._model_path:
            self._load_model()

    def _load_model(self) -> None:
        """Attempt to load the model, trying ONNX first, then torch."""
        if not os.path.exists(self._model_path):
            logger.warning(
                "Value network model not found at %s — using default Q-values",
                self._model_path,
            )
            return

        # Try ONNX Runtime first (faster, no torch dependency)
        if self._model_path.endswith(".onnx"):
            try:
                import onnxruntime as ort

                self._onnx_session = ort.InferenceSession(
                    self._model_path,
                    providers=["CPUExecutionProvider"],
                )
                self._model_loaded = True
                logger.info("Value network loaded via ONNX Runtime: %s", self._model_path)
                return
            except ImportError:
                logger.warning("onnxruntime not installed — trying torch fallback")
            except Exception as exc:
                logger.warning("ONNX load failed (%s) — trying torch fallback", exc)

        # Torch fallback
        try:
            import torch

            checkpoint = torch.load(self._model_path, map_location="cpu", weights_only=True)
            # Reconstruct the Q-network (2-layer MLP: 270 → 256 → 128 → 1)
            model = torch.nn.Sequential(
                torch.nn.Linear(INPUT_DIM, 256),
                torch.nn.ReLU(),
                torch.nn.Linear(256, 128),
                torch.nn.ReLU(),
                torch.nn.Linear(128, 1),
                torch.nn.Sigmoid(),
            )
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"])
            else:
                model.load_state_dict(checkpoint)
            model.eval()
            self._torch_model = model
            self._model_loaded = True
            logger.info("Value network loaded via torch: %s", self._model_path)
        except ImportError:
            logger.warning("Neither onnxruntime nor torch available — using default Q-values")
        except Exception as exc:
            logger.warning("Torch load failed: %s — using default Q-values", exc)

    def evaluate_action(
        self,
        state_features: Dict,
        action_type: str,
        tool_id: Optional[str] = None,
    ) -> float:
        """
        Evaluate a single (state, action) pair.

        Args:
            state_features: Dict with keys matching _encode_state expectations
                (phase, finding_count, validated_count, endpoint_count,
                 iteration, time_elapsed, tech_stack, action_history,
                 discovery_counts, failure_class_counts).
            action_type: Action type string (e.g. "cli_tool", "browser").
            tool_id: Optional tool identifier (e.g. "vuln.sqli").

        Returns:
            Q-value in [0.0, 1.0]. Returns DEFAULT_Q_VALUE on any error.
        """
        if not self._model_loaded:
            return DEFAULT_Q_VALUE

        try:
            state_vec = self._encode_state(state_features)
            action_vec = self._encode_action(action_type, tool_id)
            input_vec = np.concatenate([state_vec, action_vec]).astype(np.float32)
            return self._run_inference(input_vec)
        except Exception as exc:
            logger.debug("Value network inference error: %s", exc)
            return DEFAULT_Q_VALUE

    def rank_actions(
        self,
        state_features: Dict,
        candidates: List[Dict],
    ) -> List[Tuple[Dict, float]]:
        """
        Rank candidate actions by Q-value.

        Args:
            state_features: State feature dict.
            candidates: List of action dicts, each with at least
                        "action_type" and optionally "tool_id"/"command_id".

        Returns:
            List of (action_dict, q_value) tuples sorted by Q-value descending.
        """
        if not candidates:
            return []

        scored = []
        for candidate in candidates:
            action_type = candidate.get("action_type", "cli_tool")
            tool_id = candidate.get("tool_id") or candidate.get("command_id", "")
            q_value = self.evaluate_action(state_features, action_type, tool_id)
            scored.append((candidate, q_value))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def _encode_state(self, state_features: Dict) -> np.ndarray:
        """
        Convert state feature dict to a 205-dim numpy vector.

        Features layout:
          [0:15]    — phase one-hot (15 phases)
          [15]      — finding_count (normalized)
          [16]      — validated_count (normalized)
          [17]      — endpoint_count (normalized)
          [18]      — iteration (normalized)
          [19]      — time_elapsed (normalized, log-scaled)
          [20:40]   — tech_stack multi-hot (20 techs)
          [40:190]  — action_history: last 10 actions, each one-hot over 15 action types (150 dims)
          [190:199] — discovery_counts (9 types: subdomains, endpoints, params, etc.)
          [199:208] — failure_class_counts (9 failure classes, normalized)

        Total: 15 + 5 + 20 + 150 + 9 + 9 = 208, padded/truncated to 205.
        """
        vec = np.zeros(STATE_DIM, dtype=np.float32)
        offset = 0

        # Phase one-hot (15 dims)
        phase = state_features.get("phase", "PASSIVE_RECON")
        if isinstance(phase, str):
            phase_upper = phase.upper()
            if phase_upper in PHASE_TO_IDX:
                vec[offset + PHASE_TO_IDX[phase_upper]] = 1.0
        offset += len(PHASES)  # 15

        # Scalar features (5 dims)
        vec[offset] = min(state_features.get("finding_count", 0) / 50.0, 1.0)
        vec[offset + 1] = min(state_features.get("validated_count", 0) / 20.0, 1.0)
        vec[offset + 2] = min(state_features.get("endpoint_count", 0) / 200.0, 1.0)
        vec[offset + 3] = min(state_features.get("iteration", 0) / 100.0, 1.0)
        time_elapsed = state_features.get("time_elapsed", 0)
        vec[offset + 4] = min(np.log1p(time_elapsed) / 10.0, 1.0)
        offset += 5

        # Tech stack multi-hot (20 dims)
        tech_stack = state_features.get("tech_stack", [])
        if isinstance(tech_stack, list):
            for tech in tech_stack:
                tech_lower = str(tech).lower()
                if tech_lower in TECH_TO_IDX:
                    vec[offset + TECH_TO_IDX[tech_lower]] = 1.0
        offset += len(TECH_STACKS)  # 20

        # Action history — last 10 actions, each one-hot over action types (150 dims)
        action_history = state_features.get("action_history", [])
        if isinstance(action_history, list):
            for i, action in enumerate(action_history[-10:]):
                act_type = action if isinstance(action, str) else str(action.get("action_type", ""))
                if act_type in ACTION_TYPE_TO_IDX:
                    idx = offset + i * NUM_ACTION_TYPES + ACTION_TYPE_TO_IDX[act_type]
                    if idx < STATE_DIM:
                        vec[idx] = 1.0
        offset += 10 * NUM_ACTION_TYPES  # 150

        # Discovery counts (up to 9 dims)
        discovery_counts = state_features.get("discovery_counts", {})
        if isinstance(discovery_counts, dict):
            disc_keys = [
                "subdomains", "endpoints", "parameters", "forms",
                "js_files", "api_endpoints", "secrets", "emails", "technologies",
            ]
            for i, key in enumerate(disc_keys):
                slot = offset + i
                if slot < STATE_DIM:
                    vec[slot] = min(discovery_counts.get(key, 0) / 100.0, 1.0)
        offset += 9

        # Failure class counts (9 dims, normalized)
        failure_counts = state_features.get("failure_class_counts", {})
        if isinstance(failure_counts, dict):
            total_failures = sum(failure_counts.values()) or 1
            for fc, count in failure_counts.items():
                fc_upper = str(fc).upper()
                if fc_upper in FAILURE_TO_IDX:
                    slot = offset + FAILURE_TO_IDX[fc_upper]
                    if slot < STATE_DIM:
                        vec[slot] = count / total_failures
        # offset += 9  # remaining dims are zero-padded

        return vec

    def _encode_action(self, action_type: str, tool_id: Optional[str]) -> np.ndarray:
        """
        One-hot encode action type (15 dims) + tool_id (50 dims) = 65 dims.

        Args:
            action_type: Action type string.
            tool_id: Tool identifier string (may be None).

        Returns:
            np.ndarray of shape (ACTION_DIM,)
        """
        vec = np.zeros(ACTION_DIM, dtype=np.float32)

        # Action type one-hot
        if action_type in ACTION_TYPE_TO_IDX:
            vec[ACTION_TYPE_TO_IDX[action_type]] = 1.0

        # Tool one-hot
        if tool_id and tool_id in TOOL_TO_IDX:
            vec[NUM_ACTION_TYPES + TOOL_TO_IDX[tool_id]] = 1.0

        return vec

    def _run_inference(self, input_vec: np.ndarray) -> float:
        """
        Run model inference on the concatenated input vector.

        Args:
            input_vec: np.ndarray of shape (INPUT_DIM,)

        Returns:
            Q-value float in [0, 1].
        """
        # ONNX path
        if self._onnx_session is not None:
            input_batch = input_vec.reshape(1, -1)
            input_name = self._onnx_session.get_inputs()[0].name
            outputs = self._onnx_session.run(None, {input_name: input_batch})
            raw_value = float(outputs[0].flatten()[0])
            return max(0.0, min(1.0, raw_value))

        # Torch path
        if self._torch_model is not None:
            import torch

            with torch.no_grad():
                tensor = torch.from_numpy(input_vec).unsqueeze(0)
                output = self._torch_model(tensor)
                return float(output.item())

        return DEFAULT_Q_VALUE

    @property
    def is_loaded(self) -> bool:
        """Whether a model is loaded and ready for inference."""
        return self._model_loaded

    @property
    def is_enabled(self) -> bool:
        """Whether the value network feature is enabled."""
        return self._enabled
