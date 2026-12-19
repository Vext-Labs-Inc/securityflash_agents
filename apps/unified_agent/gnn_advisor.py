"""
VEXT Brain - GNN Advisor (GraphSAGE Endpoint Ranking)

Uses a GraphSAGE GNN model (ONNX) to rank endpoints by predicted
vulnerability likelihood based on the technique graph structure.

When the GNN model is unavailable, falls back to technique_graph
success-rate lookups: least-explored endpoints rank highest.

Feature flags:
  GNN_ADVISOR_ENABLED  — enable/disable (default: false)
"""

import logging
import math
import os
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
    import onnxruntime as ort
    _HAS_ORT = True
except ImportError:
    ort = None  # type: ignore[assignment]
    _HAS_ORT = False

# ── Constants ────────────────────────────────────────────────────────────────

NODE_FEATURE_DIM = 26

# Action type vocabulary for one-hot encoding (15 dims)
ACTION_TYPES = [
    "cli_tool", "browser", "shell", "wait", "analyze", "research",
    "navigate", "fill_form", "click_element", "upload_file",
    "check_source", "screenshot", "javascript_eval", "intercept_request",
    "flag_search",
]
ACTION_TYPE_TO_IDX = {a: i for i, a in enumerate(ACTION_TYPES)}

# Failure class vocabulary (9 dims)
FAILURE_CLASSES = [
    "WAF_BLOCK", "RATE_LIMIT", "SANITIZATION", "AUTH_BARRIER",
    "HARDENING", "INCORRECT_ASSUMPTION", "TOOL_ERROR", "TIMEOUT", "UNKNOWN",
]
FAILURE_CLASS_TO_IDX = {f: i for i, f in enumerate(FAILURE_CLASSES)}


class GNNAdvisor:
    """
    GraphSAGE-based advisor for endpoint ranking and technique suggestion.

    When a trained ONNX model is available, it runs GNN inference on the
    technique graph to produce endpoint scores. Otherwise, it uses a
    heuristic: endpoints with fewer attempts (least-explored) score higher,
    biased by historical success rates.

    Usage:
        advisor = GNNAdvisor(model_path="/models/gnn/graphsage.onnx")
        ranked = advisor.rank_endpoints(technique_graph)
        next_tech = advisor.suggest_next_technique("https://target/api", technique_graph)
    """

    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the GNN advisor.

        Args:
            model_path: Path to ONNX GNN model file. If None, reads
                        GNN_MODEL_PATH env var.
        """
        self._enabled = os.getenv(
            "GNN_ADVISOR_ENABLED", "false"
        ).lower() in ("true", "1")
        self._model_path = model_path or os.getenv("GNN_MODEL_PATH", "")
        self._session = None
        self._model_loaded = False

        if self._enabled and self._model_path:
            self._load_model()

    def _load_model(self) -> None:
        """Attempt to load ONNX GNN model."""
        if not os.path.exists(self._model_path):
            logger.warning(
                "GNNAdvisor: model not found at %s — using fallback",
                self._model_path,
            )
            return

        if not _HAS_ORT:
            logger.warning("GNNAdvisor: onnxruntime not installed — using fallback")
            return

        try:
            self._session = ort.InferenceSession(
                self._model_path,
                providers=["CPUExecutionProvider"],
            )
            self._model_loaded = True
            logger.info("GNNAdvisor: loaded ONNX model from %s", self._model_path)
        except Exception as exc:
            logger.warning("GNNAdvisor: failed to load model: %s", exc)

    # ── Public API ───────────────────────────────────────────────────────────

    def rank_endpoints(
        self,
        technique_graph: Any,
    ) -> List[Tuple[str, float]]:
        """
        Rank endpoints by predicted vulnerability likelihood.

        Args:
            technique_graph: TechniqueGraph instance with get_all_nodes()
                             and get_endpoint_stats() methods.

        Returns:
            List of (endpoint, score) tuples sorted descending.
        """
        if not self._enabled:
            return []

        nodes = self._get_nodes(technique_graph)
        if not nodes:
            return []

        # Collect unique endpoints
        endpoints = list({n.get("target_endpoint", "") for n in nodes if n.get("target_endpoint")})
        if not endpoints:
            return []

        if self._model_loaded and _HAS_NUMPY:
            return self._rank_with_gnn(nodes, endpoints, technique_graph)

        return self._rank_fallback(nodes, endpoints, technique_graph)

    def suggest_next_technique(
        self,
        endpoint: str,
        technique_graph: Any,
    ) -> Optional[str]:
        """
        Suggest which technique to try next on a given endpoint.

        Uses GNN subgraph prediction if available, otherwise returns
        the technique with the highest success rate on similar endpoints.

        Args:
            endpoint: Target endpoint URL.
            technique_graph: TechniqueGraph instance.

        Returns:
            Suggested command_id or None if no suggestion.
        """
        if not self._enabled:
            return None

        nodes = self._get_nodes(technique_graph)
        if not nodes:
            return None

        # Gather techniques already tried on this endpoint
        tried = set()
        for n in nodes:
            if n.get("target_endpoint") == endpoint and n.get("command_id"):
                tried.add(n["command_id"])

        # Find successful techniques on other endpoints
        success_counts: Dict[str, int] = {}
        total_counts: Dict[str, int] = {}
        for n in nodes:
            cmd = n.get("command_id")
            if not cmd or cmd in tried:
                continue
            total_counts[cmd] = total_counts.get(cmd, 0) + 1
            if n.get("success"):
                success_counts[cmd] = success_counts.get(cmd, 0) + 1

        if not total_counts:
            return None

        # Sort by success rate (descending), break ties by total count
        candidates = []
        for cmd, total in total_counts.items():
            rate = success_counts.get(cmd, 0) / total
            candidates.append((cmd, rate, total))

        candidates.sort(key=lambda x: (x[1], x[2]), reverse=True)
        return candidates[0][0] if candidates else None

    # ── GNN inference ────────────────────────────────────────────────────────

    def _rank_with_gnn(
        self,
        nodes: List[Dict],
        endpoints: List[str],
        technique_graph: Any,
    ) -> List[Tuple[str, float]]:
        """Run GNN forward pass and extract endpoint scores."""
        try:
            adj_matrix, feature_matrix = self._graph_to_tensors(nodes)

            # Run ONNX inference
            input_names = [inp.name for inp in self._session.get_inputs()]
            feeds = {}
            if len(input_names) >= 2:
                feeds[input_names[0]] = feature_matrix.astype(np.float32)
                feeds[input_names[1]] = adj_matrix.astype(np.float32)
            else:
                # Single input: concatenated features
                feeds[input_names[0]] = feature_matrix.astype(np.float32)

            outputs = self._session.run(None, feeds)
            node_scores = outputs[0].flatten()

            # Map scores back to endpoints
            endpoint_scores: Dict[str, List[float]] = {ep: [] for ep in endpoints}
            for i, node in enumerate(nodes):
                ep = node.get("target_endpoint", "")
                if ep in endpoint_scores and i < len(node_scores):
                    endpoint_scores[ep].append(float(node_scores[i]))

            result = []
            for ep in endpoints:
                scores = endpoint_scores[ep]
                avg_score = sum(scores) / len(scores) if scores else 0.5
                # Normalize to [0, 1]
                normalized = 1.0 / (1.0 + math.exp(-avg_score))
                result.append((ep, normalized))

            result.sort(key=lambda x: x[1], reverse=True)
            return result

        except Exception as exc:
            logger.warning("GNNAdvisor: GNN inference failed, using fallback: %s", exc)
            return self._rank_fallback(nodes, endpoints, technique_graph)

    def _graph_to_tensors(
        self,
        nodes: List[Dict],
    ) -> Tuple["np.ndarray", "np.ndarray"]:
        """
        Convert technique graph nodes to adjacency matrix + feature matrix.

        Feature vector per node (26 dims):
            [0:15]  action_type one-hot
            [15]    success (0 or 1)
            [16]    adaptation_round (normalized)
            [17:26] failure_class one-hot

        Args:
            nodes: List of node dicts from technique graph.

        Returns:
            (adjacency_matrix, feature_matrix) as numpy arrays.
        """
        n = len(nodes)
        if n == 0:
            return np.zeros((1, 1), dtype=np.float32), np.zeros((1, NODE_FEATURE_DIM), dtype=np.float32)

        feature_matrix = np.zeros((n, NODE_FEATURE_DIM), dtype=np.float32)
        adj_matrix = np.eye(n, dtype=np.float32)  # Self-loops

        # Build node index for parent lookups
        node_id_to_idx: Dict[str, int] = {}
        for i, node in enumerate(nodes):
            tid = node.get("technique_id", str(i))
            node_id_to_idx[tid] = i

            # Action type one-hot [0:15]
            action = node.get("action_type", "")
            if action in ACTION_TYPE_TO_IDX:
                feature_matrix[i, ACTION_TYPE_TO_IDX[action]] = 1.0

            # Success [15]
            feature_matrix[i, 15] = 1.0 if node.get("success") else 0.0

            # Adaptation round [16] (normalized by 10)
            round_num = node.get("adaptation_round", 0)
            feature_matrix[i, 16] = min(float(round_num) / 10.0, 1.0)

            # Failure class one-hot [17:26]
            fc = node.get("failure_class", "")
            if fc and fc in FAILURE_CLASS_TO_IDX:
                feature_matrix[i, 17 + FAILURE_CLASS_TO_IDX[fc]] = 1.0

        # Build adjacency edges from parent_id
        for i, node in enumerate(nodes):
            parent = node.get("parent_id")
            if parent and parent in node_id_to_idx:
                j = node_id_to_idx[parent]
                adj_matrix[j, i] = 1.0
                adj_matrix[i, j] = 1.0  # Undirected for message passing

        # Normalize adjacency (D^-0.5 * A * D^-0.5)
        degree = adj_matrix.sum(axis=1, keepdims=True)
        degree = np.maximum(degree, 1.0)  # Avoid division by zero
        inv_sqrt_deg = 1.0 / np.sqrt(degree)
        adj_matrix = adj_matrix * inv_sqrt_deg * inv_sqrt_deg.T

        return adj_matrix, feature_matrix

    # ── Fallback ranking ─────────────────────────────────────────────────────

    def _rank_fallback(
        self,
        nodes: List[Dict],
        endpoints: List[str],
        technique_graph: Any,
    ) -> List[Tuple[str, float]]:
        """
        Heuristic ranking: least-explored endpoints score highest.

        Score = (1 - success_rate) * exploration_bonus.
        Exploration bonus is higher for endpoints with fewer attempts.
        """
        ep_stats: Dict[str, Dict[str, int]] = {}
        for n in nodes:
            ep = n.get("target_endpoint", "")
            if not ep:
                continue
            if ep not in ep_stats:
                ep_stats[ep] = {"total": 0, "success": 0}
            ep_stats[ep]["total"] += 1
            if n.get("success"):
                ep_stats[ep]["success"] += 1

        max_attempts = max((s["total"] for s in ep_stats.values()), default=1)

        result = []
        for ep in endpoints:
            stats = ep_stats.get(ep, {"total": 0, "success": 0})
            total = max(stats["total"], 1)
            success_rate = stats["success"] / total
            # Exploration bonus: higher for less-explored endpoints
            exploration = 1.0 - (total / max(max_attempts, 1))
            score = 0.6 * (1.0 - success_rate) + 0.4 * exploration
            result.append((ep, score))

        result.sort(key=lambda x: x[1], reverse=True)
        return result

    # ── Helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _get_nodes(technique_graph: Any) -> List[Dict]:
        """Extract node dicts from technique graph, handling multiple APIs."""
        try:
            if hasattr(technique_graph, "get_all_nodes"):
                raw = technique_graph.get_all_nodes()
                if raw and hasattr(raw[0], "to_dict"):
                    return [n.to_dict() for n in raw]
                return [n if isinstance(n, dict) else {} for n in raw]
            if isinstance(technique_graph, list):
                return technique_graph
        except Exception as exc:
            logger.debug("GNNAdvisor: failed to extract nodes: %s", exc)
        return []
