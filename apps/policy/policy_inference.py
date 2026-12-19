"""
VEXT Brain - Policy Inference Engine

Loads the trained GNN + Strategist + Operator models and provides
fast (<5ms) inference for action selection during live pentesting runs.

Supports both ONNX (preferred for production) and PyTorch backends.
Falls back gracefully if models aren't available.

Usage:
    engine = PolicyEngine.from_checkpoint("models/vext-brain-v1")
    action = engine.predict(state, technique_graph)
    # action.tool_name = "vuln.sqli", action.confidence = 0.87
"""

import os
import time
import logging
from dataclasses import dataclass
from typing import Optional, Dict, Tuple, Any

import numpy as np
from apps.policy.runtime_config import POLICY_ENGINE_ENABLED, BRAIN_MODEL_PATH

logger = logging.getLogger(__name__)

# Feature flag
POLICY_MODEL_PATH = BRAIN_MODEL_PATH
POLICY_MODEL_S3_PATH = os.getenv("VEXT_POLICY_MODEL_S3_PATH", "s3://vext-models/brain-v2/latest")
POLICY_BACKEND = os.getenv("VEXT_POLICY_BACKEND", "onnx")  # "onnx" or "pytorch"


@dataclass
class PolicyAction:
    """Output from the policy network."""
    action_type: str          # cli_tool, browser, shell, wait, analyze, research
    action_type_idx: int
    tool_name: str            # e.g., "vuln.sqli", "navigate"
    tool_idx: int
    target_endpoint: str      # e.g., "/api/users?id=1"
    confidence: float         # max softmax probability
    methodology_name: str = ""
    approach: str = ""        # aggressive, cautious, pivot, deepen
    source: str = "policy"    # "policy" or "llm"


class PolicyEngine:
    """
    Inference engine for the VEXT Brain hierarchical policy.

    Wraps GNN + Strategist + Operator into a single predict() call.
    Handles model loading, state encoding, and action decoding.
    """

    def __init__(self):
        self._gnn = None
        self._strategist = None
        self._operator = None
        self._onnx_session = None
        self._backend = POLICY_BACKEND
        self._loaded = False
        self._device = "cpu"  # Always CPU for inference in agent pods
        self.failure_reason: Optional[str] = None

        # Strategist state (persists across calls within a run)
        self._strategist_step_count = 0
        self._strategist_update_interval = 10
        self._current_methodology_idx = 0
        self._current_approach_idx = 1  # cautious default
        self._current_endpoint_scores = None

        # Performance tracking
        self._inference_count = 0
        self._total_inference_ms = 0.0

    @classmethod
    def from_checkpoint(cls, model_path: str = None, backend: str = None) -> "PolicyEngine":
        """
        Load models from a checkpoint directory.

        Tries in order:
          1. ONNX operator model (fastest, <1ms)
          2. PyTorch full model (GNN + Strategist + Operator)
          3. BC checkpoint fallback (bc_best.pt — simpler but functional)

        Args:
            model_path: Directory containing model files.
            backend: "onnx" or "pytorch".

        Returns:
            Initialized PolicyEngine.
        """
        engine = cls()
        path = model_path or POLICY_MODEL_PATH
        engine._backend = backend or POLICY_BACKEND
        engine._bc_fallback_path = None

        if not os.path.isdir(path):
            # Try downloading from S3
            path = engine._download_from_s3(path)
            if not path:
                engine.failure_reason = "checkpoint_not_found"
                logger.error(
                    "BRAIN DISABLED: No model checkpoint available. "
                    "All %d agent decisions will use LLM ($$$ + throttle risk).",
                    engine._inference_count,
                )
                return engine

        # Try 1: Full ONNX/PyTorch model
        try:
            if engine._backend == "onnx":
                engine._load_onnx(path)
            else:
                engine._load_pytorch(path)
            engine._loaded = True
            logger.info("Brain policy engine loaded from %s (backend=%s)", path, engine._backend)
            return engine
        except Exception as e:
            engine.failure_reason = f"full_model_load_failed:{e}"
            logger.info("Full model load failed (%s) — trying BC fallback", e)

        # Try 2: BC checkpoint fallback
        bc_path = getattr(engine, "_bc_fallback_path", None)
        if not bc_path:
            # Check common locations
            for candidate in [
                os.path.join(path, "bc_best.pt"),
                os.path.join(path, "bc", "bc_best.pt"),
            ]:
                if os.path.exists(candidate):
                    bc_path = candidate
                    break

        if bc_path and os.path.exists(bc_path):
            try:
                engine._load_bc_checkpoint(bc_path)
                engine._loaded = True
                logger.info(
                    "Brain BC FALLBACK loaded from %s — "
                    "simpler policy but will prevent ~70%% of LLM calls",
                    bc_path,
                )
                return engine
            except Exception as e:
                engine.failure_reason = f"bc_fallback_load_failed:{e}"
                logger.warning("BC fallback load also failed: %s", e)

        engine.failure_reason = engine.failure_reason or "all_model_load_attempts_failed"
        logger.error(
            "BRAIN DISABLED: All model load attempts failed. "
            "Agent will use LLM for every decision (expensive + throttle risk)."
        )
        return engine

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def avg_inference_ms(self) -> float:
        if self._inference_count == 0:
            return 0.0
        return self._total_inference_ms / self._inference_count

    def predict(
        self,
        state: np.ndarray,
        technique_graph: Optional[Any] = None,
        endpoint_embeddings: Optional[Dict[str, np.ndarray]] = None,
        desired_return: float = 10.0,
    ) -> Optional[PolicyAction]:
        """
        Predict the next action given current state.

        Args:
            state: Encoded state vector from LiveStateEncoder.
            technique_graph: TechniqueGraphData for GNN (optional).
            endpoint_embeddings: Precomputed endpoint embeddings (optional).
            desired_return: Return-to-go conditioning value.

        Returns:
            PolicyAction or None if engine not loaded.
        """
        if not self._loaded:
            return None

        t0 = time.monotonic()

        try:
            if self._backend == "onnx":
                action = self._predict_onnx(state, desired_return)
            else:
                action = self._predict_pytorch(
                    state, technique_graph, endpoint_embeddings, desired_return,
                )

            dt_ms = (time.monotonic() - t0) * 1000
            self._inference_count += 1
            self._total_inference_ms += dt_ms

            if self._inference_count % 100 == 0:
                logger.debug(
                    "Policy inference #%d: %.1fms avg (last: %.1fms)",
                    self._inference_count, self.avg_inference_ms, dt_ms,
                )

            return action

        except Exception as e:
            logger.warning("Policy inference failed: %s", e)
            return None

    def update_strategist(
        self,
        state: np.ndarray,
        graph_embedding: Optional[np.ndarray] = None,
        desired_return: float = 10.0,
    ):
        """
        Update the Strategist's directive (called every ~10 operator steps).

        This changes the methodology, endpoint focus, and approach
        that the Operator uses for the next batch of decisions.
        """
        if not self._loaded or self._strategist is None:
            return

        self._strategist_step_count = 0

        try:
            import torch

            state_t = torch.from_numpy(state).float().unsqueeze(0).unsqueeze(0)
            action_dim = 55 + 4 + 2  # methodology + approach + phase
            dummy_actions = torch.zeros(1, 1, action_dim)
            rtgs = torch.tensor([[[desired_return]]])
            timesteps = torch.zeros(1, 1, dtype=torch.long)

            with torch.no_grad():
                meth_logits, ep_scores, app_logits, _ = self._strategist(
                    state_t, dummy_actions, rtgs, timesteps,
                )

            self._current_methodology_idx = meth_logits[0, 0].argmax().item()
            self._current_approach_idx = app_logits[0, 0].argmax().item()
            self._current_endpoint_scores = ep_scores[0, 0].numpy()

            logger.debug(
                "Strategist updated: methodology=%d, approach=%d",
                self._current_methodology_idx, self._current_approach_idx,
            )
        except Exception as e:
            logger.warning("Strategist update failed: %s", e)

    def reset_run(self):
        """Reset per-run state (call at start of each run)."""
        self._strategist_step_count = 0
        self._current_methodology_idx = 0
        self._current_approach_idx = 1
        self._current_endpoint_scores = None
        self._inference_count = 0
        self._total_inference_ms = 0.0

    # ── S3 Model Download ────────────────────────────────────────────────

    def _download_from_s3(self, local_path: str) -> Optional[str]:
        """Download model files from S3 if not present locally."""
        s3_path = POLICY_MODEL_S3_PATH
        if not s3_path:
            return None

        try:
            import boto3
            from botocore.exceptions import ClientError, NoCredentialsError
        except ImportError:
            logger.warning("boto3 not available — cannot download Brain model from S3")
            return None

        try:
            os.makedirs(local_path, exist_ok=True)

            # Parse S3 path
            s3_parts = s3_path.replace("s3://", "").split("/", 1)
            bucket = s3_parts[0]
            prefix = s3_parts[1].rstrip("/") if len(s3_parts) > 1 else ""

            s3 = boto3.client("s3", region_name="us-east-1")

            # Try full Brain model files first (ONNX + GNN + Strategist)
            full_model_files = ["operator.onnx", "operator.pt", "strategist.pt", "gnn.pt", "config.json"]
            downloaded = 0
            found_files = []
            for fname in full_model_files:
                s3_key = f"{prefix}/{fname}" if prefix else fname
                local_file = os.path.join(local_path, fname)

                if os.path.exists(local_file):
                    downloaded += 1
                    found_files.append(fname)
                    continue

                try:
                    s3.download_file(bucket, s3_key, local_file)
                    downloaded += 1
                    found_files.append(fname)
                    logger.info("Downloaded %s from s3://%s/%s", fname, bucket, s3_key)
                except ClientError:
                    pass  # File not found — try BC fallback below

            if downloaded > 0 and ("operator.onnx" in found_files or "operator.pt" in found_files):
                logger.info("Brain model loaded: %d files from S3 (%s)", downloaded, ", ".join(found_files))
                return local_path

            # Fallback: try BC checkpoint (from training CronJob)
            # BC trainer outputs bc/bc_best.pt — this IS the operator policy
            bc_fallback_keys = [
                f"{prefix}/bc/bc_best.pt",
                f"{prefix}/bc_best.pt",
            ]
            for bc_key in bc_fallback_keys:
                local_bc = os.path.join(local_path, "bc_best.pt")
                try:
                    s3.download_file(bucket, bc_key, local_bc)
                    logger.info(
                        "BRAIN BC FALLBACK: Downloaded bc_best.pt from s3://%s/%s "
                        "(full ONNX model not found, using BC checkpoint)",
                        bucket, bc_key,
                    )
                    self._bc_fallback_path = local_bc
                    return local_path
                except ClientError:
                    continue

            # Nothing found at all
            logger.error(
                "BRAIN DISABLED: No model files found in S3. "
                "Looked for %s and bc/bc_best.pt at s3://%s/%s/. "
                "All agent decisions will use LLM (expensive + throttle risk).",
                full_model_files, bucket, prefix,
            )
            return None

        except NoCredentialsError:
            logger.error(
                "BRAIN DISABLED: No AWS credentials — "
                "agent pod service account needs IRSA role with S3 access to %s. "
                "All decisions will use LLM.",
                s3_path,
            )
            return None
        except Exception as e:
            logger.error("BRAIN DISABLED: S3 model download failed: %s", e)
            return None

    # ── BC Checkpoint Fallback ─────────────────────────────────────────────

    def _load_bc_checkpoint(self, bc_path: str):
        """
        Load a Behavioral Cloning checkpoint as the Operator policy.

        BC models are trained by the CronJob (incremental_brain_train.py)
        and output bc_best.pt. This is a simpler model than the full
        GNN+Strategist+Operator hierarchy, but it can still make useful
        action predictions and prevent the majority of LLM calls.

        The BC model has the same architecture as OperatorPolicy (Decision
        Transformer), just trained with BC loss instead of CQL.
        """
        import torch
        from ml.rl.operator_policy import OperatorPolicy

        # Load BC checkpoint — it has the same architecture as OperatorPolicy
        state_dict = torch.load(bc_path, map_location="cpu")

        self._operator = OperatorPolicy()
        try:
            self._operator.load_state_dict(state_dict, strict=False)
        except RuntimeError:
            # BC checkpoint may have slightly different keys — try mapping
            # Common case: BC saves as flat dict, Operator expects nested
            mapped = {}
            for k, v in state_dict.items():
                # Strip "model." prefix if present
                clean_key = k.replace("model.", "") if k.startswith("model.") else k
                mapped[clean_key] = v
            self._operator.load_state_dict(mapped, strict=False)

        self._operator.eval()
        self._backend = "pytorch"  # BC checkpoint is PyTorch
        logger.info("BC checkpoint loaded as Operator policy from %s", bc_path)

    # ── ONNX Backend ─────────────────────────────────────────────────────

    def _load_onnx(self, path: str):
        """Load ONNX model for Operator inference."""
        try:
            import onnxruntime as ort
        except ImportError:
            logger.warning("onnxruntime not installed — falling back to PyTorch")
            self._load_pytorch(path)
            return

        onnx_path = os.path.join(path, "operator.onnx")
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

        sess_options = ort.SessionOptions()
        sess_options.inter_op_num_threads = 1
        sess_options.intra_op_num_threads = 2
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._onnx_session = ort.InferenceSession(
            onnx_path,
            sess_options,
            providers=["CPUExecutionProvider"],
        )

        # Also load PyTorch models for GNN + Strategist (not ONNX'd)
        try:
            self._load_pytorch_gnn_strategist(path)
        except ImportError:
            logger.info("PyTorch not available — running Operator-only (no GNN/Strategist)")

        logger.info("Loaded ONNX Operator from %s", onnx_path)

    def _predict_onnx(self, state: np.ndarray, desired_return: float) -> PolicyAction:
        """Run ONNX inference for the Operator."""
        # Pad state to match ONNX model's expected input dim (396).
        # The model expects [strategic_directive(191) + step_state(205)].
        # Without GNN/Strategist, pad strategic context with zeros.
        expected_dim = self._onnx_session.get_inputs()[0].shape[2]
        if state.shape[0] < expected_dim:
            pad = np.zeros(expected_dim - state.shape[0], dtype=np.float32)
            state = np.concatenate([pad, state])

        # Reshape for sequence model: (1, 1, state_dim)
        states = state.reshape(1, 1, -1).astype(np.float32)
        action_dim = 6 + 50  # NUM_ACTION_TYPES + NUM_ACTIONS
        actions = np.zeros((1, 1, action_dim), dtype=np.float32)
        rtgs = np.array([[[desired_return]]], dtype=np.float32)
        timesteps = np.array([[0]], dtype=np.int64)

        outputs = self._onnx_session.run(
            None,
            {
                "states": states,
                "actions": actions,
                "rtgs": rtgs,
                "timesteps": timesteps,
            },
        )

        at_logits = outputs[0][0, 0]  # (6,)
        tool_logits = outputs[1][0, 0]  # (50,)

        return self._decode_action(at_logits, tool_logits)

    # ── PyTorch Backend ──────────────────────────────────────────────────

    def _load_pytorch(self, path: str):
        """Load all three PyTorch models."""
        import torch
        from ml.rl.technique_graph_gnn import TechniqueGraphGNN
        from ml.rl.strategist_policy import StrategistPolicy
        from ml.rl.operator_policy import OperatorPolicy

        gnn_path = os.path.join(path, "gnn.pt")
        strat_path = os.path.join(path, "strategist.pt")
        op_path = os.path.join(path, "operator.pt")

        if os.path.exists(gnn_path):
            self._gnn = TechniqueGraphGNN()
            self._gnn.load_state_dict(torch.load(gnn_path, map_location="cpu"))
            self._gnn.eval()

        if os.path.exists(strat_path):
            self._strategist = StrategistPolicy()
            self._strategist.load_state_dict(torch.load(strat_path, map_location="cpu"))
            self._strategist.eval()

        if os.path.exists(op_path):
            self._operator = OperatorPolicy()
            self._operator.load_state_dict(torch.load(op_path, map_location="cpu"))
            self._operator.eval()

        logger.info("Loaded PyTorch models from %s", path)

    def _load_pytorch_gnn_strategist(self, path: str):
        """Load GNN + Strategist as PyTorch (used alongside ONNX Operator)."""
        import torch
        from ml.rl.technique_graph_gnn import TechniqueGraphGNN
        from ml.rl.strategist_policy import StrategistPolicy

        gnn_path = os.path.join(path, "gnn.pt")
        strat_path = os.path.join(path, "strategist.pt")

        if os.path.exists(gnn_path):
            self._gnn = TechniqueGraphGNN()
            self._gnn.load_state_dict(torch.load(gnn_path, map_location="cpu"))
            self._gnn.eval()

        if os.path.exists(strat_path):
            self._strategist = StrategistPolicy()
            self._strategist.load_state_dict(torch.load(strat_path, map_location="cpu"))
            self._strategist.eval()

    def _predict_pytorch(
        self,
        state: np.ndarray,
        technique_graph: Optional[Any],
        endpoint_embeddings: Optional[Dict[str, np.ndarray]],
        desired_return: float,
    ) -> PolicyAction:
        """Run PyTorch inference for the Operator."""
        import torch

        # Check if Strategist needs update
        self._strategist_step_count += 1
        if self._strategist_step_count >= self._strategist_update_interval:
            self.update_strategist(state, desired_return=desired_return)

        state_t = torch.from_numpy(state).float()

        if self._operator is not None:
            # Use full Operator DT predict
            ep_embs = None
            if endpoint_embeddings:
                ep_embs = {k: torch.from_numpy(v).float() for k, v in endpoint_embeddings.items()}

            at_idx, tool_idx, target = self._operator.predict(
                state_t, desired_return,
                endpoint_embeddings=ep_embs,
            )

            at_logits_np = np.zeros(6)
            at_logits_np[at_idx] = 1.0
            tool_logits_np = np.zeros(50)
            tool_logits_np[tool_idx] = 1.0

            action = self._decode_action(at_logits_np, tool_logits_np)
            action.target_endpoint = target
            return action
        else:
            raise RuntimeError("No Operator model loaded")

    # ── Action Decoding ──────────────────────────────────────────────────

    # Action-type → valid tool index masks (mirrored from operator_policy.py
    # to avoid importing torch at decode time)
    _ACTION_TYPE_MASKS = {
        0: set(range(0, 34)),      # cli_tool → first 34 tools
        1: set(range(34, 42)),     # browser → 8 browser subtypes
        2: set(range(42, 47)),     # shell → 5 shell categories
        3: {47},                    # wait
        4: {48},                    # analyze
        5: {49},                    # research
    }
    _APPROACH_VOCAB = ["aggressive", "cautious", "pivot", "deepen"]

    def _decode_action(
        self,
        at_logits: np.ndarray,
        tool_logits: np.ndarray,
    ) -> PolicyAction:
        """Decode logits into a PolicyAction."""
        from ml.rl.state_encoder import ACTION_VOCAB, ACTION_TYPE_VOCAB

        action_type_idx = int(np.argmax(at_logits))

        # Apply action-type masking
        valid_tools = self._ACTION_TYPE_MASKS.get(action_type_idx, set())
        masked = np.full_like(tool_logits, -1e9)
        for idx in valid_tools:
            if idx < len(tool_logits):
                masked[idx] = tool_logits[idx]

        tool_idx = int(np.argmax(masked))

        # Compute confidence from softmax
        at_probs = _softmax(at_logits)
        tool_probs = _softmax(masked)
        confidence = float(at_probs[action_type_idx] * tool_probs[tool_idx])

        action_type = ACTION_TYPE_VOCAB[min(action_type_idx, len(ACTION_TYPE_VOCAB) - 1)]
        tool_name = ACTION_VOCAB[min(tool_idx, len(ACTION_VOCAB) - 1)]

        approach = self._APPROACH_VOCAB[min(self._current_approach_idx, len(self._APPROACH_VOCAB) - 1)]

        return PolicyAction(
            action_type=action_type,
            action_type_idx=action_type_idx,
            tool_name=tool_name,
            tool_idx=tool_idx,
            target_endpoint="",
            confidence=confidence,
            approach=approach,
            source="policy",
        )


def _softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    e = np.exp(x - np.max(x))
    return e / e.sum()
