"""
VEXT Brain - MC Dropout Inference (#92)

Monte Carlo Dropout for uncertainty estimation at inference time.
Runs T forward passes with different dropout masks, computes mean
prediction and epistemic uncertainty (variance across passes).

Integrates with: policy_inference.py — wraps ONNX/PyTorch models
to produce predictions with calibrated uncertainty estimates.

Usage:
    mc = MCDropoutWrapper(model, num_passes=10, dropout_p=0.1)
    result = mc.predict_with_uncertainty(state_vector)
    # result.mean_logits: averaged action logits
    # result.epistemic_uncertainty: variance across passes
    # result.confidence: calibrated confidence score
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_NUM_PASSES = 10
DEFAULT_DROPOUT_P = 0.1


@dataclass
class MCDropoutResult:
    """Result of MC Dropout inference."""
    mean_logits: np.ndarray          # (num_actions,) averaged logits
    std_logits: np.ndarray           # (num_actions,) std across passes
    epistemic_uncertainty: float     # mean variance across actions
    aleatoric_uncertainty: float     # mean entropy of individual predictions
    total_uncertainty: float         # epistemic + aleatoric
    confidence: float                # 1 - normalized uncertainty
    all_passes: np.ndarray           # (T, num_actions) raw pass outputs
    top_action_agreement: float      # fraction of passes agreeing on top action


class MCDropoutWrapper:
    """
    Wraps a forward function with MC Dropout for uncertainty estimation.

    For ONNX models: applies numpy-level dropout to intermediate
    activations (requires model to expose hidden states).

    For PyTorch models: keeps dropout enabled during inference via
    model.train() on dropout layers only.
    """

    def __init__(
        self,
        forward_fn: Callable[[np.ndarray], np.ndarray],
        num_passes: int = DEFAULT_NUM_PASSES,
        dropout_p: float = DEFAULT_DROPOUT_P,
        apply_dropout_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ):
        """
        Args:
            forward_fn: Function that takes state (D,) and returns logits (A,).
            num_passes: Number of MC forward passes.
            dropout_p: Dropout probability for perturbation.
            apply_dropout_fn: Optional custom dropout function.
                If None, applies input-level dropout (noisier but works
                without model internals access).
        """
        self.forward_fn = forward_fn
        self.num_passes = num_passes
        self.dropout_p = dropout_p
        self.apply_dropout_fn = apply_dropout_fn or self._default_dropout

    def _default_dropout(self, x: np.ndarray) -> np.ndarray:
        """Apply dropout mask to input features."""
        mask = np.random.binomial(1, 1.0 - self.dropout_p, size=x.shape)
        return x * mask / (1.0 - self.dropout_p)

    def predict_with_uncertainty(self, state: np.ndarray) -> MCDropoutResult:
        """
        Run T forward passes with dropout, compute uncertainty.

        Args:
            state: Input state vector (D,).

        Returns:
            MCDropoutResult with mean prediction and uncertainty estimates.
        """
        all_logits = np.zeros((self.num_passes, ), dtype=object)
        logit_list = []

        for t in range(self.num_passes):
            perturbed = self.apply_dropout_fn(state.copy())
            logits = self.forward_fn(perturbed)
            logit_list.append(logits)

        all_passes = np.stack(logit_list)  # (T, num_actions)

        # Mean and std across passes
        mean_logits = all_passes.mean(axis=0)
        std_logits = all_passes.std(axis=0)

        # Epistemic uncertainty: variance of predictions across passes
        epistemic = float(np.mean(std_logits ** 2))

        # Aleatoric uncertainty: mean entropy of softmax of each pass
        entropies = []
        for logits in logit_list:
            probs = _softmax(logits)
            entropy = -np.sum(probs * np.log(probs + 1e-10))
            entropies.append(entropy)
        aleatoric = float(np.mean(entropies))

        total = epistemic + aleatoric

        # Confidence: based on agreement + low uncertainty
        top_actions = [int(np.argmax(l)) for l in logit_list]
        most_common = max(set(top_actions), key=top_actions.count)
        agreement = top_actions.count(most_common) / len(top_actions)

        # Normalized confidence: high agreement + low epistemic = confident
        max_entropy = np.log(len(mean_logits))
        normalized_uncertainty = min(total / (max_entropy + 1e-8), 1.0)
        confidence = agreement * (1.0 - normalized_uncertainty)

        return MCDropoutResult(
            mean_logits=mean_logits,
            std_logits=std_logits,
            epistemic_uncertainty=epistemic,
            aleatoric_uncertainty=aleatoric,
            total_uncertainty=total,
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            all_passes=all_passes,
            top_action_agreement=agreement,
        )

    def should_fallback_to_llm(
        self,
        result: MCDropoutResult,
        uncertainty_threshold: float = 0.8,
        agreement_threshold: float = 0.5,
    ) -> bool:
        """
        Determine if uncertainty is too high for policy-only decision.

        Returns True if the LLM should be consulted instead.
        """
        if result.top_action_agreement < agreement_threshold:
            return True
        max_entropy = np.log(len(result.mean_logits))
        if result.total_uncertainty > uncertainty_threshold * max_entropy:
            return True
        return False


def _softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()
