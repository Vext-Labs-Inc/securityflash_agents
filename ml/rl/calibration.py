"""
VEXT Brain - Calibration Module (#93)

Temperature scaling and reliability calibration for policy
confidence scores. Ensures that "80% confident" actually means
the policy is correct ~80% of the time.

Depends on: #92 (MC Dropout) for raw uncertainty estimates.
Integrates with: policy_inference.py — calibrates output probabilities.

Usage:
    cal = TemperatureCalibration()
    cal.fit(val_logits, val_outcomes)  # learn optimal temperature
    calibrated_probs = cal.calibrate(raw_logits)
    ece = cal.expected_calibration_error(calibrated_probs, outcomes)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_N_BINS = 15


class TemperatureCalibration:
    """
    Temperature scaling for calibrating policy confidence.

    Learns a single temperature parameter T such that
    softmax(logits / T) produces well-calibrated probabilities.
    """

    def __init__(self, n_bins: int = DEFAULT_N_BINS):
        self.n_bins = n_bins
        self.temperature = 1.0
        self._fitted = False

    def fit(
        self,
        logits: np.ndarray,
        outcomes: np.ndarray,
        lr: float = 0.01,
        max_iter: int = 100,
    ):
        """
        Learn optimal temperature on validation data.

        Args:
            logits: (N, A) raw logits from policy.
            outcomes: (N,) integer indices of correct actions.
            lr: Learning rate for temperature optimization.
            max_iter: Maximum optimization iterations.
        """
        best_temp = 1.0
        best_nll = float("inf")

        # Grid search + refinement
        for temp in np.concatenate([
            np.linspace(0.1, 5.0, 50),
            np.linspace(0.5, 2.0, 50),
        ]):
            nll = self._nll(logits, outcomes, temp)
            if nll < best_nll:
                best_nll = nll
                best_temp = temp

        self.temperature = float(best_temp)
        self._fitted = True

        ece_before = self.expected_calibration_error(
            self._softmax_with_temp(logits, 1.0), outcomes
        )
        ece_after = self.expected_calibration_error(
            self._softmax_with_temp(logits, self.temperature), outcomes
        )
        logger.info(
            f"Calibration: T={self.temperature:.3f}, "
            f"ECE {ece_before:.4f} → {ece_after:.4f}"
        )

    def _nll(self, logits: np.ndarray, outcomes: np.ndarray, temp: float) -> float:
        """Negative log-likelihood with temperature."""
        probs = self._softmax_with_temp(logits, temp)
        # Gather probabilities of correct outcomes
        correct_probs = probs[np.arange(len(outcomes)), outcomes.astype(int)]
        return float(-np.mean(np.log(correct_probs + 1e-10)))

    def _softmax_with_temp(self, logits: np.ndarray, temp: float) -> np.ndarray:
        """Softmax with temperature scaling."""
        scaled = logits / max(temp, 1e-8)
        exp = np.exp(scaled - scaled.max(axis=-1, keepdims=True))
        return exp / exp.sum(axis=-1, keepdims=True)

    def calibrate(self, logits: np.ndarray) -> np.ndarray:
        """
        Apply temperature scaling to logits.

        Args:
            logits: (..., A) raw logits.

        Returns:
            (..., A) calibrated probabilities.
        """
        return self._softmax_with_temp(logits, self.temperature)

    def expected_calibration_error(
        self, probs: np.ndarray, outcomes: np.ndarray
    ) -> float:
        """
        Compute Expected Calibration Error (ECE).

        Args:
            probs: (N, A) probability predictions.
            outcomes: (N,) integer indices of correct actions.

        Returns:
            ECE score (lower is better, 0 = perfectly calibrated).
        """
        confidences = probs.max(axis=-1)
        predictions = probs.argmax(axis=-1)
        accuracies = (predictions == outcomes.astype(int)).astype(float)

        bin_boundaries = np.linspace(0, 1, self.n_bins + 1)
        ece = 0.0

        for i in range(self.n_bins):
            in_bin = (confidences > bin_boundaries[i]) & (
                confidences <= bin_boundaries[i + 1]
            )
            n_in_bin = in_bin.sum()
            if n_in_bin > 0:
                avg_confidence = confidences[in_bin].mean()
                avg_accuracy = accuracies[in_bin].mean()
                ece += (n_in_bin / len(confidences)) * abs(
                    avg_accuracy - avg_confidence
                )

        return float(ece)

    def reliability_diagram(
        self, probs: np.ndarray, outcomes: np.ndarray
    ) -> Dict[str, List[float]]:
        """
        Compute reliability diagram data (for plotting/logging).

        Returns:
            Dict with 'bin_centers', 'accuracies', 'confidences', 'counts'.
        """
        confidences = probs.max(axis=-1)
        predictions = probs.argmax(axis=-1)
        accuracies = (predictions == outcomes.astype(int)).astype(float)

        bin_boundaries = np.linspace(0, 1, self.n_bins + 1)
        bin_centers = []
        bin_accs = []
        bin_confs = []
        bin_counts = []

        for i in range(self.n_bins):
            in_bin = (confidences > bin_boundaries[i]) & (
                confidences <= bin_boundaries[i + 1]
            )
            n_in_bin = in_bin.sum()
            bin_centers.append((bin_boundaries[i] + bin_boundaries[i + 1]) / 2)
            if n_in_bin > 0:
                bin_accs.append(float(accuracies[in_bin].mean()))
                bin_confs.append(float(confidences[in_bin].mean()))
            else:
                bin_accs.append(0.0)
                bin_confs.append(0.0)
            bin_counts.append(int(n_in_bin))

        return {
            "bin_centers": bin_centers,
            "accuracies": bin_accs,
            "confidences": bin_confs,
            "counts": bin_counts,
        }
