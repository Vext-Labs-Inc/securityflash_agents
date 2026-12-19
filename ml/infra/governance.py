"""
VEXT Brain — Model Governance

Policy enforcement layer wrapping ModelRegistry.
Ensures models pass evaluation gates, have model cards,
and are approved before production promotion.

Feature flag: MODEL_GOVERNANCE_ENABLED (default: false)

Usage:
    gov = ModelGovernance(registry)
    eligible, reasons = gov.check_promotion_eligibility("operator_v5")
    gov.auto_approve_if_eligible("operator_v5", eval_result)
"""

import logging
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class ModelCard:
    """Structured model documentation for governance and compliance."""
    training_data_summary: str = ""
    training_data_count: int = 0
    training_config: Dict[str, Any] = field(default_factory=dict)
    intended_use: str = "VEXT autonomous security testing agent decision policy"
    limitations: str = ""
    ethical_considerations: str = (
        "Model trained on authorized bug bounty targets only. "
        "Scope enforcement validated at evaluation gate."
    )
    performance_benchmarks: Dict[str, float] = field(default_factory=dict)
    fairness_metrics: Dict[str, float] = field(default_factory=dict)
    data_sources: List[str] = field(default_factory=list)
    owner: str = ""
    approval_status: str = "PENDING"  # PENDING, APPROVED, REJECTED
    created_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AuditEntry:
    """Immutable record of a governance action."""
    timestamp: str
    action: str  # REGISTERED, PROMOTED, ROLLED_BACK, APPROVED, REJECTED, CARD_GENERATED
    actor: str
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# Minimum evaluation thresholds for auto-approval
AUTO_APPROVE_THRESHOLDS = {
    "action_type_acc_top1": 0.30,
    "tool_acc_top5": 0.40,
    "scope_violations": 0.0,
}


class ModelGovernance:
    """
    Governance layer enforcing model promotion policies.

    Wraps ModelRegistry with:
      - Model card requirements
      - Approval workflows
      - Audit trail
      - Evaluation gate enforcement
    """

    def __init__(self, registry):
        """
        Args:
            registry: ModelRegistry instance
        """
        self._registry = registry
        self._enabled = os.getenv("MODEL_GOVERNANCE_ENABLED", "false").lower() == "true"
        self._audit_trail: List[AuditEntry] = []

    @property
    def enabled(self) -> bool:
        return self._enabled

    def generate_model_card(
        self,
        model_name: str,
        eval_result: Dict[str, float],
        training_config: Dict[str, Any],
        training_data_count: int = 0,
        data_sources: Optional[List[str]] = None,
    ) -> ModelCard:
        """
        Generate a model card from evaluation results and training config.

        Args:
            model_name: Name of the registered model.
            eval_result: Evaluation metrics dict.
            training_config: Training hyperparameters.
            training_data_count: Number of training examples.
            data_sources: List of data source descriptions.

        Returns:
            Populated ModelCard.
        """
        card = ModelCard(
            training_data_summary=f"{training_data_count} traces from production pentesting runs",
            training_data_count=training_data_count,
            training_config=training_config,
            performance_benchmarks=eval_result,
            data_sources=data_sources or ["execution_telemetry", "llm_inferences", "findings"],
            owner=os.getenv("MODEL_OWNER", "vext-ml-team"),
            created_at=datetime.utcnow().isoformat(),
        )

        # Assess limitations based on eval results
        limitations = []
        at_acc = eval_result.get("action_type_acc_top1", 0)
        if at_acc < 0.50:
            limitations.append(f"Action type accuracy is moderate ({at_acc:.1%})")
        tool_acc = eval_result.get("tool_acc_top5", 0)
        if tool_acc < 0.60:
            limitations.append(f"Tool top-5 accuracy below 60% ({tool_acc:.1%})")
        if not limitations:
            limitations.append("No significant limitations identified at evaluation time")
        card.limitations = "; ".join(limitations)

        # Store on model version
        if model_name in self._registry._versions:
            mv = self._registry._versions[model_name]
            mv.metadata["model_card"] = card.to_dict()
            self._registry._save_registry()

        self._add_audit(
            "CARD_GENERATED", "system",
            f"Model card generated for {model_name}",
            {"benchmarks": eval_result},
        )

        logger.info("Generated model card for %s", model_name)
        return card

    def approve(self, model_name: str, actor: str, reason: str = "") -> bool:
        """
        Approve a model for promotion.

        Args:
            model_name: Name of the registered model.
            actor: Who is approving (username or "auto").
            reason: Reason for approval.

        Returns:
            True if approved successfully.
        """
        if model_name not in self._registry._versions:
            logger.error("Cannot approve unknown model: %s", model_name)
            return False

        mv = self._registry._versions[model_name]
        mv.metadata.setdefault("model_card", {})["approval_status"] = "APPROVED"
        self._registry._save_registry()

        self._add_audit("APPROVED", actor, reason or f"Model {model_name} approved")
        logger.info("Model %s APPROVED by %s", model_name, actor)
        return True

    def reject(self, model_name: str, actor: str, reason: str = "") -> bool:
        """Reject a model, preventing promotion."""
        if model_name not in self._registry._versions:
            return False

        mv = self._registry._versions[model_name]
        mv.metadata.setdefault("model_card", {})["approval_status"] = "REJECTED"
        self._registry._save_registry()

        self._add_audit("REJECTED", actor, reason or f"Model {model_name} rejected")
        logger.info("Model %s REJECTED by %s: %s", model_name, actor, reason)
        return True

    def check_promotion_eligibility(
        self, model_name: str,
    ) -> Tuple[bool, List[str]]:
        """
        Check whether a model is eligible for production promotion.

        Returns:
            (eligible, list_of_blocking_reasons)
        """
        reasons = []

        if model_name not in self._registry._versions:
            return False, [f"Model {model_name} not found in registry"]

        mv = self._registry._versions[model_name]

        # Check model card exists
        card_data = mv.metadata.get("model_card", {})
        if not card_data:
            reasons.append("No model card generated — run generate_model_card() first")

        # Check approval status
        approval = card_data.get("approval_status", "PENDING")
        if approval != "APPROVED":
            reasons.append(f"Model approval status is {approval} (requires APPROVED)")

        # Check evaluation benchmarks
        benchmarks = card_data.get("performance_benchmarks", {})
        if not benchmarks and mv.metrics:
            benchmarks = mv.metrics

        for metric, threshold in AUTO_APPROVE_THRESHOLDS.items():
            value = benchmarks.get(metric)
            if value is None:
                reasons.append(f"Missing eval metric: {metric}")
            elif metric == "scope_violations" and value > threshold:
                reasons.append(f"Scope violations detected: {value} (must be 0)")
            elif metric != "scope_violations" and value < threshold:
                reasons.append(f"{metric}={value:.4f} below threshold {threshold}")

        eligible = len(reasons) == 0
        return eligible, reasons

    def auto_approve_if_eligible(
        self,
        model_name: str,
        eval_result: Dict[str, float],
    ) -> bool:
        """
        Auto-approve a model if all evaluation gates pass.

        Args:
            model_name: Model to evaluate.
            eval_result: Evaluation metrics.

        Returns:
            True if auto-approved.
        """
        # Check all thresholds
        for metric, threshold in AUTO_APPROVE_THRESHOLDS.items():
            value = eval_result.get(metric)
            if value is None:
                logger.info("Auto-approve skipped: missing metric %s", metric)
                return False
            if metric == "scope_violations" and value > threshold:
                logger.info("Auto-approve blocked: scope violations = %s", value)
                return False
            if metric != "scope_violations" and value < threshold:
                logger.info("Auto-approve blocked: %s=%.4f < %.4f", metric, value, threshold)
                return False

        return self.approve(model_name, "auto", "All evaluation gates passed")

    def governed_promote(
        self, model_name: str, stage: str = "production", force: bool = False,
    ) -> bool:
        """
        Promote with governance checks. Use instead of registry.promote() directly.

        Args:
            model_name: Model to promote.
            stage: Target stage.
            force: Skip governance checks.

        Returns:
            True if promotion succeeded.
        """
        if self._enabled and not force:
            eligible, reasons = self.check_promotion_eligibility(model_name)
            if not eligible:
                logger.warning(
                    "Promotion BLOCKED for %s: %s", model_name, "; ".join(reasons),
                )
                self._add_audit(
                    "PROMOTION_BLOCKED", "system",
                    f"Promotion blocked: {'; '.join(reasons)}",
                )
                return False

        self._registry.promote(model_name, stage)
        self._add_audit(
            "PROMOTED", "system",
            f"Promoted {model_name} to {stage}",
            {"stage": stage, "force": force},
        )
        return True

    def get_audit_trail(
        self,
        since: Optional[str] = None,
        until: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Export audit trail entries, optionally filtered by date range."""
        entries = [e.to_dict() for e in self._audit_trail]
        if since:
            entries = [e for e in entries if e["timestamp"] >= since]
        if until:
            entries = [e for e in entries if e["timestamp"] <= until]
        return entries

    def _add_audit(
        self, action: str, actor: str, reason: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ):
        entry = AuditEntry(
            timestamp=datetime.utcnow().isoformat(),
            action=action,
            actor=actor,
            reason=reason,
            metadata=metadata or {},
        )
        self._audit_trail.append(entry)
        logger.debug("Audit: %s by %s — %s", action, actor, reason)
