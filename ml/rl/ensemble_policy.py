"""
VEXT Brain — Ensemble Policy

Combines multiple trained models (BC, CQL, LSTM) via voting/averaging
for more robust action selection with uncertainty estimation.

Feature flag: ENSEMBLE_ENABLED (default: false)

Usage:
    ensemble = EnsemblePolicy()
    ensemble.load_models(registry)
    action, confidence = ensemble.predict(state)
    prediction, uncertainty = ensemble.predict_with_uncertainty(state)
"""

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class EnsemblePrediction:
    """Result of an ensemble prediction."""
    action_type_idx: int
    tool_idx: int
    confidence: float  # Agreement ratio [0, 1]
    per_model_action_types: List[int]
    per_model_tools: List[int]
    uncertainty: float = 0.0  # 1 - confidence


class EnsemblePolicy:
    """
    Multi-model ensemble for VEXT Brain action selection.

    Loads BC, CQL, and optionally LSTM/DT models from the model registry
    and combines their predictions via voting or averaging.

    When confidence is low (models disagree), signals to fall back to LLM.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.6,
        aggregation: str = "voting",  # "voting" or "averaging"
    ):
        """
        Args:
            confidence_threshold: Minimum agreement to trust ensemble.
            aggregation: How to combine predictions.
        """
        self._models: List[Any] = []
        self._model_names: List[str] = []
        self._confidence_threshold = confidence_threshold
        self._aggregation = aggregation
        self._enabled = os.getenv("ENSEMBLE_ENABLED", "false").lower() == "true"

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def num_models(self) -> int:
        return len(self._models)

    def load_models(self, registry, model_types: Optional[List[str]] = None) -> int:
        """
        Load models from the model registry.

        Args:
            registry: ModelRegistry instance.
            model_types: Types to load. Defaults to ["bc", "cql"].

        Returns:
            Number of models loaded.
        """
        types = model_types or ["bc", "cql"]

        for mt in types:
            path = registry.get_model_path(mt, version="latest", stage="any")
            if not path:
                logger.debug("No model found for type: %s", mt)
                continue

            model = self._load_single_model(path, mt)
            if model is not None:
                self._models.append(model)
                self._model_names.append(mt)
                logger.info("Loaded ensemble member: %s from %s", mt, path)

        logger.info("Ensemble loaded: %d models (%s)", len(self._models), self._model_names)
        return len(self._models)

    def load_onnx_models(self, model_paths: Dict[str, str]) -> int:
        """
        Load ONNX models directly by path.

        Args:
            model_paths: {"bc": "/path/bc.onnx", "cql": "/path/cql.onnx"}

        Returns:
            Number of models loaded.
        """
        for name, path in model_paths.items():
            model = self._load_onnx(path)
            if model is not None:
                self._models.append(model)
                self._model_names.append(name)

        return len(self._models)

    def predict(self, state: np.ndarray) -> Tuple[int, int, float]:
        """
        Predict action using ensemble.

        Args:
            state: (state_dim,) numpy array.

        Returns:
            (action_type_idx, tool_idx, confidence)
        """
        if not self._models:
            raise RuntimeError("No models loaded in ensemble")

        pred = self.predict_with_uncertainty(state)
        return pred.action_type_idx, pred.tool_idx, pred.confidence

    def predict_with_uncertainty(self, state: np.ndarray) -> EnsemblePrediction:
        """
        Predict with full uncertainty information.

        Args:
            state: (state_dim,) numpy array.

        Returns:
            EnsemblePrediction with per-model details.
        """
        if not self._models:
            raise RuntimeError("No models loaded in ensemble")

        at_predictions = []
        tool_predictions = []
        at_logits_all = []
        tool_logits_all = []

        for model in self._models:
            at_logits, tool_logits = self._forward(model, state)
            at_predictions.append(int(np.argmax(at_logits)))
            tool_predictions.append(int(np.argmax(tool_logits)))
            at_logits_all.append(at_logits)
            tool_logits_all.append(tool_logits)

        if self._aggregation == "averaging":
            return self._average_predict(
                at_logits_all, tool_logits_all, at_predictions, tool_predictions,
            )
        else:
            return self._vote_predict(
                at_predictions, tool_predictions, at_logits_all, tool_logits_all,
            )

    def should_fallback_to_llm(self, prediction: EnsemblePrediction) -> bool:
        """Check if ensemble confidence is too low and LLM should decide."""
        return prediction.confidence < self._confidence_threshold

    def _vote_predict(
        self,
        at_preds: List[int],
        tool_preds: List[int],
        at_logits: List[np.ndarray],
        tool_logits: List[np.ndarray],
    ) -> EnsemblePrediction:
        """Majority voting prediction."""
        # Action type: majority vote
        at_counts = np.bincount(at_preds, minlength=max(at_preds) + 1)
        at_winner = int(np.argmax(at_counts))
        at_agreement = at_counts[at_winner] / len(at_preds)

        # Tool: majority vote
        tool_counts = np.bincount(tool_preds, minlength=max(tool_preds) + 1)
        tool_winner = int(np.argmax(tool_counts))
        tool_agreement = tool_counts[tool_winner] / len(tool_preds)

        confidence = (at_agreement + tool_agreement) / 2.0

        return EnsemblePrediction(
            action_type_idx=at_winner,
            tool_idx=tool_winner,
            confidence=confidence,
            per_model_action_types=at_preds,
            per_model_tools=tool_preds,
            uncertainty=1.0 - confidence,
        )

    def _average_predict(
        self,
        at_logits: List[np.ndarray],
        tool_logits: List[np.ndarray],
        at_preds: List[int],
        tool_preds: List[int],
    ) -> EnsemblePrediction:
        """Average logits across models."""
        avg_at = np.mean(at_logits, axis=0)
        avg_tool = np.mean(tool_logits, axis=0)

        at_winner = int(np.argmax(avg_at))
        tool_winner = int(np.argmax(avg_tool))

        # Confidence from agreement
        at_agreement = sum(1 for p in at_preds if p == at_winner) / len(at_preds)
        tool_agreement = sum(1 for p in tool_preds if p == tool_winner) / len(tool_preds)
        confidence = (at_agreement + tool_agreement) / 2.0

        return EnsemblePrediction(
            action_type_idx=at_winner,
            tool_idx=tool_winner,
            confidence=confidence,
            per_model_action_types=at_preds,
            per_model_tools=tool_preds,
            uncertainty=1.0 - confidence,
        )

    def _forward(self, model: Any, state: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run forward pass on a single model (PyTorch or ONNX)."""
        if hasattr(model, "run"):
            # ONNX Runtime InferenceSession
            input_name = model.get_inputs()[0].name
            outputs = model.run(None, {input_name: state.reshape(1, -1).astype(np.float32)})
            return outputs[0][0], outputs[1][0]  # at_logits, tool_logits
        else:
            # PyTorch model
            import torch
            model.eval()
            with torch.no_grad():
                s = torch.from_numpy(state).float().unsqueeze(0)
                device = next(model.parameters()).device
                s = s.to(device)
                outputs = model(s)
                if isinstance(outputs, tuple):
                    return outputs[0][0].cpu().numpy(), outputs[1][0].cpu().numpy()
                return outputs[0].cpu().numpy(), np.zeros(50)

    def _load_single_model(self, path: str, model_type: str) -> Optional[Any]:
        """Load a model from file (ONNX preferred, PyTorch fallback)."""
        if path.endswith(".onnx"):
            return self._load_onnx(path)

        # Try loading PyTorch checkpoint
        try:
            import torch
            checkpoint = torch.load(path, map_location="cpu")
            if "model_state_dict" in checkpoint:
                from ml.rl.bc_trainer import BCPolicy
                model = BCPolicy()
                model.load_state_dict(checkpoint["model_state_dict"])
                model.eval()
                return model
            elif "q_net_state_dict" in checkpoint:
                from ml.rl.cql_offline import QNetwork
                model = QNetwork()
                model.load_state_dict(checkpoint["q_net_state_dict"])
                model.eval()
                return model
        except Exception as e:
            logger.warning("Failed to load PyTorch model %s: %s", path, e)

        return None

    def _load_onnx(self, path: str) -> Optional[Any]:
        """Load an ONNX model."""
        if not os.path.exists(path):
            return None
        try:
            import onnxruntime as ort
            session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            return session
        except Exception as e:
            logger.warning("Failed to load ONNX model %s: %s", path, e)
            return None
