"""
VEXT Brain - Decision Combiner (Ensemble ML Signal Fusion)

Combines scores from multiple ML signal sources (ToolBandit, AVR detector,
GNN advisor, value network, predictive engine) into a unified ranked action
list using adaptive weighted averaging.

Weights are updated online via multiplicative updates and persisted
to client_memory for cross-run adaptation.

Feature flags:
  DECISION_COMBINER_ENABLED  — enable/disable (default: false)
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ── Signal source names ──────────────────────────────────────────────────────

SIGNAL_SOURCES = [
    "tool_bandit",
    "avr_detector",
    "gnn_advisor",
    "value_network",
    "predictive_engine",
]

DEFAULT_WEIGHT = 1.0 / len(SIGNAL_SOURCES)  # 0.2 each

# EMA smoothing factor for weight updates
EMA_ALPHA = 0.3

# Multiplicative update factors
CORRECT_BOOST = 1.1
INCORRECT_DECAY = 0.9

# Minimum weight floor (prevents any signal from being fully silenced)
MIN_WEIGHT = 0.05


class DecisionCombiner:
    """
    Ensemble combiner that fuses scores from multiple ML signal sources
    using adaptive weighted averaging.

    Each signal source provides per-action scores. The combiner normalizes
    them to [0, 1], applies learned weights, and returns a ranked action list
    with consensus reasoning text suitable for LLM prompt injection.

    Usage:
        combiner = DecisionCombiner(redis_client=r, customer_id="cust-123")
        signals = {
            "tool_bandit": {"sqlmap": 0.8, "nuclei": 0.6},
            "avr_detector": {"sqlmap": 0.7, "nuclei": 0.3},
            "value_network": {"sqlmap": 0.9, "nuclei": 0.5},
        }
        ranked = combiner.combine(signals)
        text = combiner.get_consensus_text(top_k=3)
    """

    def __init__(
        self,
        redis_client: Optional[Any] = None,
        customer_id: Optional[str] = None,
    ):
        """
        Initialize with equal weights for all signal sources.

        Args:
            redis_client: Optional Redis client for caching.
            customer_id: Customer ID for weight persistence.
        """
        self._enabled = os.getenv(
            "DECISION_COMBINER_ENABLED", "false"
        ).lower() in ("true", "1")
        self._redis = redis_client
        self._customer_id = customer_id

        # Initialize equal weights
        self._weights: Dict[str, float] = {s: DEFAULT_WEIGHT for s in SIGNAL_SOURCES}

        # Cache last combine result for get_consensus_text
        self._last_result: List[Tuple[str, float, str]] = []
        self._last_agreement: Dict[str, int] = {}

        if self._enabled:
            logger.info(
                "DecisionCombiner enabled with %d signal sources",
                len(SIGNAL_SOURCES),
            )

    # ── Core API ─────────────────────────────────────────────────────────────

    def combine(
        self,
        signals: Dict[str, Dict[str, float]],
    ) -> List[Tuple[str, float, str]]:
        """
        Combine scores from multiple signal sources into ranked actions.

        Args:
            signals: Dict mapping signal_name -> {action: score}.
                     Not all sources need to be present.

        Returns:
            Sorted list of (action, combined_score, reasoning) tuples.
        """
        if not self._enabled:
            return []

        if not signals:
            return []

        # Collect all unique actions across sources
        all_actions = set()
        for source_scores in signals.values():
            all_actions.update(source_scores.keys())

        if not all_actions:
            return []

        # Normalize each source's scores to [0, 1]
        normalized = self._normalize_signals(signals)

        # Compute weighted average for each action
        action_scores: Dict[str, float] = {}
        action_agreements: Dict[str, int] = {}
        action_sources: Dict[str, List[str]] = {}

        for action in all_actions:
            weighted_sum = 0.0
            total_weight = 0.0
            agreeing_sources = 0
            contributing_sources: List[str] = []

            for source_name, source_scores in normalized.items():
                if action not in source_scores:
                    continue

                weight = self._weights.get(source_name, DEFAULT_WEIGHT)
                score = source_scores[action]
                weighted_sum += weight * score
                total_weight += weight
                contributing_sources.append(source_name)

                # Count sources that score this action above 0.5
                if score > 0.5:
                    agreeing_sources += 1

            if total_weight > 0:
                action_scores[action] = weighted_sum / total_weight
            else:
                action_scores[action] = 0.0

            action_agreements[action] = agreeing_sources
            action_sources[action] = contributing_sources

        # Build result with reasoning
        result: List[Tuple[str, float, str]] = []
        total_sources = len(signals)

        for action in all_actions:
            score = action_scores[action]
            agree = action_agreements[action]
            sources = action_sources[action]

            reasoning = (
                f"score={score:.2f}, "
                f"{agree}/{total_sources} models agree, "
                f"sources=[{', '.join(sources)}]"
            )
            result.append((action, score, reasoning))

        result.sort(key=lambda x: x[1], reverse=True)

        # Cache for consensus text
        self._last_result = result
        self._last_agreement = action_agreements

        return result

    def update_weights(self, signal_name: str, was_correct: bool) -> None:
        """
        Update a signal source's weight based on prediction accuracy.

        Correct predictions boost the weight by CORRECT_BOOST (1.1x).
        Incorrect predictions decay by INCORRECT_DECAY (0.9x).
        Weights are then renormalized and EMA-smoothed.

        Args:
            signal_name: Name of the signal source.
            was_correct: Whether the signal's prediction was accurate.
        """
        if signal_name not in self._weights:
            logger.debug(
                "DecisionCombiner: unknown signal %s, skipping",
                signal_name,
            )
            return

        old_weight = self._weights[signal_name]

        if was_correct:
            new_raw = old_weight * CORRECT_BOOST
        else:
            new_raw = old_weight * INCORRECT_DECAY

        # EMA smoothing
        smoothed = EMA_ALPHA * new_raw + (1.0 - EMA_ALPHA) * old_weight
        self._weights[signal_name] = max(smoothed, MIN_WEIGHT)

        # Renormalize all weights to sum to 1.0
        self._renormalize_weights()

        logger.debug(
            "DecisionCombiner: updated %s weight %.4f -> %.4f (correct=%s)",
            signal_name, old_weight, self._weights[signal_name], was_correct,
        )

    def get_consensus_text(self, top_k: int = 3) -> str:
        """
        Format top actions as human-readable text for LLM prompt injection.

        Returns text like:
            ML consensus:
            1. sqlmap (score=0.82, 3/5 models agree)
            2. nuclei (score=0.71, 2/5 models agree)
            3. dalfox (score=0.65, 4/5 models agree)

        Args:
            top_k: Number of top actions to include.

        Returns:
            Formatted consensus string, or empty string if no results.
        """
        if not self._last_result:
            return ""

        lines = ["ML consensus:"]
        total = max(len(self._last_agreement), 1)

        for i, (action, score, _reasoning) in enumerate(self._last_result[:top_k]):
            agree = self._last_agreement.get(action, 0)
            lines.append(
                f"  {i + 1}. {action} (score={score:.2f}, {agree}/{total} models agree)"
            )

        return "\n".join(lines)

    # ── Persistence ──────────────────────────────────────────────────────────

    def load_weights(self, db: Any, customer_id: Optional[str] = None) -> None:
        """
        Load adaptive weights from client_memory ENSEMBLE_WEIGHTS.

        Args:
            db: Database session.
            customer_id: Override customer ID.
        """
        cid = customer_id or self._customer_id
        if not cid:
            return

        try:
            from sqlalchemy import text as sa_text
            row = db.execute(
                sa_text(
                    "SELECT value FROM client_memory "
                    "WHERE customer_id = :cid AND key = 'ENSEMBLE_WEIGHTS' "
                    "LIMIT 1"
                ),
                {"cid": cid},
            ).fetchone()

            if row and row[0]:
                data = json.loads(row[0]) if isinstance(row[0], str) else row[0]
                loaded = 0
                for source, weight in data.items():
                    if source in self._weights:
                        self._weights[source] = max(float(weight), MIN_WEIGHT)
                        loaded += 1
                self._renormalize_weights()
                logger.info("DecisionCombiner: loaded %d weights from client_memory", loaded)
        except Exception as exc:
            logger.warning("DecisionCombiner: load_weights failed: %s", exc)

    def persist(self, db: Any, customer_id: Optional[str] = None) -> None:
        """
        Save current weights to client_memory ENSEMBLE_WEIGHTS.

        Args:
            db: Database session.
            customer_id: Override customer ID.
        """
        cid = customer_id or self._customer_id
        if not cid:
            return

        try:
            from sqlalchemy import text as sa_text
            value_json = json.dumps(self._weights)

            db.execute(
                sa_text(
                    "INSERT INTO client_memory (customer_id, key, value) "
                    "VALUES (:cid, 'ENSEMBLE_WEIGHTS', :val) "
                    "ON CONFLICT (customer_id, key) DO UPDATE "
                    "SET value = :val"
                ),
                {"cid": cid, "val": value_json},
            )
            db.commit()
            logger.info("DecisionCombiner: persisted weights to client_memory")
        except Exception as exc:
            logger.warning("DecisionCombiner: persist failed: %s", exc)
            try:
                db.rollback()
            except Exception:
                pass

    # ── Internals ────────────────────────────────────────────────────────────

    @staticmethod
    def _normalize_signals(
        signals: Dict[str, Dict[str, float]],
    ) -> Dict[str, Dict[str, float]]:
        """
        Normalize each source's scores to [0, 1] using min-max scaling.

        If all scores are identical, maps them to 0.5.
        """
        normalized: Dict[str, Dict[str, float]] = {}

        for source, scores in signals.items():
            if not scores:
                normalized[source] = {}
                continue

            values = list(scores.values())
            lo = min(values)
            hi = max(values)
            spread = hi - lo

            if spread < 1e-9:
                # All scores identical
                normalized[source] = {k: 0.5 for k in scores}
            else:
                normalized[source] = {
                    k: (v - lo) / spread for k, v in scores.items()
                }

        return normalized

    def _renormalize_weights(self) -> None:
        """Renormalize weights to sum to 1.0."""
        total = sum(self._weights.values())
        if total > 0:
            for k in self._weights:
                self._weights[k] /= total

    def get_weights(self) -> Dict[str, float]:
        """Return current signal weights (for diagnostics)."""
        return dict(self._weights)
