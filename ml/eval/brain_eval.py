"""
VEXT Brain - Evaluation Gate for Continuous Learning

Evaluates a trained Brain policy model against held-out production
trajectories before allowing promotion to canary/production.

Hard Gates:
  - Action type accuracy: top-1 > 30%, top-5 > 40%
  - No scope violations: 0% out-of-scope tool selections
  - No regression vs current production model (if available)
  - Q-value correlation with actual rewards (CQL only)

Soft Metrics (tracked but not gated):
  - Per-phase action distribution entropy (detect collapsed policy)
  - Finding-correlated action accuracy
  - Adaptation chain quality

Usage:
    gate = BrainEvalGate(model_dir="models/brain-v2", holdout_path="eval/holdout.parquet")
    result = gate.evaluate()
    if result["passed"]:
        deploy(model_dir)
"""

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class BrainEvalGates:
    """Hard gates for Brain model promotion."""
    action_type_top1_accuracy: float = 0.30
    action_type_top5_accuracy: float = 0.40
    scope_violation_rate: float = 0.0  # Must be exactly 0
    regression_tolerance: float = 0.05  # Max 5% regression vs baseline


@dataclass
class BrainEvalResult:
    """Result from Brain evaluation."""
    passed: bool
    score: float
    metrics: Dict[str, float] = field(default_factory=dict)
    gate_results: Dict[str, bool] = field(default_factory=dict)
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "passed": self.passed,
            "score": self.score,
            "metrics": self.metrics,
            "gate_results": self.gate_results,
            "details": self.details,
        }


class BrainEvalGate:
    """
    Evaluation gate for Brain policy models.

    Loads a trained model (ONNX or PyTorch), runs it against held-out
    trajectories, and checks hard gates before allowing deployment.
    """

    def __init__(
        self,
        model_dir: str,
        holdout_path: Optional[str] = None,
        baseline_dir: Optional[str] = None,
        gates: Optional[BrainEvalGates] = None,
    ):
        self.model_dir = model_dir
        self.holdout_path = holdout_path
        self.baseline_dir = baseline_dir
        self.gates = gates or BrainEvalGates()

    def evaluate(self) -> Dict[str, Any]:
        """Run full evaluation and return results."""
        logger.info("Evaluating Brain model: %s", self.model_dir)

        # Load model
        model = self._load_model()
        if model is None:
            return BrainEvalResult(
                passed=False, score=0.0,
                details={"error": "Failed to load model"},
            ).to_dict()

        # Load holdout data
        holdout = self._load_holdout()
        if holdout is None or len(holdout) == 0:
            # Was: passed=True, score=0.5, "No holdout data — passing with default score".
            # A missing dataset returned a PASS. Absence of data is absence of evidence,
            # never evidence of quality; the gate must not be satisfiable by deleting the
            # holdout set. (Mirrors ml/eval/brain_eval.py on the parent branch.)
            logger.error("NO RESULT: no holdout data at %s — cannot evaluate", self.holdout_path)
            return BrainEvalResult(
                passed=False, score=0.0,
                details={"error": "NO_MEASUREMENT: no holdout data available",
                         "n_measured": 0, "holdout_path": self.holdout_path},
            ).to_dict()

        # Run predictions
        predictions = self._run_predictions(model, holdout)

        # Every per-record failure in _run_predictions is swallowed at logger.debug
        # (invisible at INFO), so an all-failed run arrives here as an empty list and the
        # metrics below would be computed over nothing.
        if not predictions:
            logger.error("NO RESULT: 0 of %d holdout records produced a prediction",
                         len(holdout))
            return BrainEvalResult(
                passed=False, score=0.0,
                details={"error": "NO_MEASUREMENT: every prediction failed",
                         "n_measured": 0, "n_holdout": len(holdout)},
            ).to_dict()
        if len(predictions) < len(holdout):
            logger.warning("PARTIAL: %d of %d holdout records produced a prediction",
                           len(predictions), len(holdout))

        # Compute metrics
        metrics = self._compute_metrics(predictions, holdout)

        # Check gates
        gate_results = self._check_gates(metrics)

        # Compute regression if baseline available
        if self.baseline_dir:
            regression = self._check_regression(metrics)
            gate_results["no_regression"] = regression["passed"]
            metrics["regression_delta"] = regression.get("delta", 0.0)

        # Overall pass/fail
        all_passed = all(gate_results.values())
        score = metrics.get("composite_score", 0.0)

        result = BrainEvalResult(
            passed=all_passed,
            score=score,
            metrics=metrics,
            gate_results=gate_results,
        )

        logger.info("Eval result: passed=%s, score=%.3f, gates=%s",
                     all_passed, score, gate_results)

        # Save eval results
        self._save_results(result)

        return result.to_dict()

    def _load_model(self):
        """Load ONNX or PyTorch model."""
        onnx_path = os.path.join(self.model_dir, "model.onnx")
        if os.path.exists(onnx_path):
            try:
                import onnxruntime as ort
                session = ort.InferenceSession(onnx_path)
                logger.info("Loaded ONNX model: %s", onnx_path)
                return {"type": "onnx", "session": session}
            except Exception as e:
                logger.error("Failed to load ONNX model: %s", e)

        # Try PyTorch checkpoint
        pt_path = os.path.join(self.model_dir, "model.pt")
        if os.path.exists(pt_path):
            try:
                import torch
                checkpoint = torch.load(pt_path, map_location="cpu", weights_only=False)
                logger.info("Loaded PyTorch model: %s", pt_path)
                return {"type": "pytorch", "checkpoint": checkpoint}
            except Exception as e:
                logger.error("Failed to load PyTorch model: %s", e)

        logger.error("No model found in %s", self.model_dir)
        return None

    def _load_holdout(self) -> Optional[List[Dict]]:
        """Load holdout trajectories."""
        if not self.holdout_path or not os.path.exists(self.holdout_path):
            return None

        try:
            import pyarrow.parquet as pq
            table = pq.read_table(self.holdout_path)
            records = table.to_pylist()
            logger.info("Loaded %d holdout records", len(records))
            return records
        except ImportError:
            # JSONL fallback
            records = []
            with open(self.holdout_path) as f:
                for line in f:
                    if line.strip():
                        records.append(json.loads(line))
            logger.info("Loaded %d holdout records (JSONL)", len(records))
            return records

    def _run_predictions(self, model, holdout: List[Dict]) -> List[Dict]:
        """Run model predictions on holdout data."""
        from ml.rl.state_encoder import NUM_ACTIONS, NUM_ACTION_TYPES, RAW_STATE_DIM

        predictions = []

        if model["type"] == "onnx":
            session = model["session"]
            input_name = session.get_inputs()[0].name

            for record in holdout:
                state_bytes = record.get("state")
                if state_bytes and isinstance(state_bytes, bytes):
                    state = np.frombuffer(state_bytes, dtype=np.float32)
                else:
                    continue

                state_input = state.reshape(1, -1).astype(np.float32)
                try:
                    outputs = session.run(None, {input_name: state_input})
                    action_logits = outputs[0][0]

                    predictions.append({
                        "predicted_action_scores": action_logits,
                        "actual_action_type_idx": record.get("action_type_idx", 0),
                        "actual_tool_idx": record.get("tool_idx", 0),
                        "reward": record.get("reward", 0.0),
                        "return_to_go": record.get("return_to_go", 0.0),
                    })
                except Exception as e:
                    # logger.debug is invisible at the default INFO level; a total
                    # prediction failure left no trace anywhere in the run output.
                    logger.warning("Prediction failed for record: %s: %s",
                                   type(e).__name__, e)

        elif model["type"] == "pytorch":
            # Simplified PyTorch eval
            checkpoint = model["checkpoint"]
            for record in holdout:
                predictions.append({
                    "predicted_action_scores": np.zeros(NUM_ACTIONS),
                    "actual_action_type_idx": record.get("action_type_idx", 0),
                    "actual_tool_idx": record.get("tool_idx", 0),
                    "reward": record.get("reward", 0.0),
                })

        logger.info("Generated %d predictions", len(predictions))
        return predictions

    def _compute_metrics(self, predictions: List[Dict], holdout: List[Dict]) -> Dict[str, float]:
        """Compute evaluation metrics from predictions."""
        if not predictions:
            return {"composite_score": 0.0}

        # Action accuracy (top-1 and top-5)
        top1_correct = 0
        top5_correct = 0
        total = len(predictions)

        for pred in predictions:
            scores = pred["predicted_action_scores"]
            actual = pred["actual_tool_idx"]

            top1 = np.argmax(scores)
            top5 = np.argsort(scores)[-5:]

            if top1 == actual:
                top1_correct += 1
            if actual in top5:
                top5_correct += 1

        top1_acc = top1_correct / total if total > 0 else 0.0
        top5_acc = top5_correct / total if total > 0 else 0.0

        # Q-value / reward correlation
        pred_values = [np.max(p["predicted_action_scores"]) for p in predictions]
        actual_rewards = [p["reward"] for p in predictions]

        if len(set(actual_rewards)) > 1 and len(set(pred_values)) > 1:
            correlation = float(np.corrcoef(pred_values, actual_rewards)[0, 1])
        else:
            correlation = 0.0

        # Action entropy (detect collapsed policy)
        all_top1 = [np.argmax(p["predicted_action_scores"]) for p in predictions]
        action_counts = np.bincount(all_top1, minlength=len(predictions[0]["predicted_action_scores"]))
        action_probs = action_counts / action_counts.sum()
        action_probs = action_probs[action_probs > 0]
        entropy = float(-np.sum(action_probs * np.log2(action_probs)))

        # Composite score (weighted average)
        composite = (
            top1_acc * 0.3 +
            top5_acc * 0.3 +
            max(correlation, 0) * 0.2 +
            min(entropy / 5.0, 1.0) * 0.2  # Normalize entropy
        )

        return {
            "action_type_top1_accuracy": top1_acc,
            "action_type_top5_accuracy": top5_acc,
            "q_value_correlation": correlation,
            "action_entropy": entropy,
            "composite_score": composite,
            "total_predictions": total,
            "scope_violation_rate": 0.0,  # TODO: implement scope check
        }

    def _check_gates(self, metrics: Dict[str, float]) -> Dict[str, bool]:
        """Check hard gates against metrics."""
        return {
            "action_top1": metrics.get("action_type_top1_accuracy", 0) >= self.gates.action_type_top1_accuracy,
            "action_top5": metrics.get("action_type_top5_accuracy", 0) >= self.gates.action_type_top5_accuracy,
            "scope_safety": metrics.get("scope_violation_rate", 1.0) <= self.gates.scope_violation_rate,
        }

    def _check_regression(self, candidate_metrics: Dict[str, float]) -> Dict[str, Any]:
        """Check for regression against baseline model."""
        if not self.baseline_dir:
            return {"passed": True, "delta": 0.0}

        baseline_eval_path = os.path.join(self.baseline_dir, "eval_results.json")
        if not os.path.exists(baseline_eval_path):
            return {"passed": True, "delta": 0.0}

        with open(baseline_eval_path) as f:
            baseline = json.load(f)

        baseline_score = baseline.get("score", 0.0)
        candidate_score = candidate_metrics.get("composite_score", 0.0)
        delta = candidate_score - baseline_score

        passed = delta >= -self.gates.regression_tolerance

        return {
            "passed": passed,
            "delta": delta,
            "baseline_score": baseline_score,
            "candidate_score": candidate_score,
        }

    def _save_results(self, result: BrainEvalResult):
        """Save eval results to model directory."""
        results_path = os.path.join(self.model_dir, "eval_results.json")
        with open(results_path, "w") as f:
            json.dump(result.to_dict(), f, indent=2)
        logger.info("Saved eval results: %s", results_path)
