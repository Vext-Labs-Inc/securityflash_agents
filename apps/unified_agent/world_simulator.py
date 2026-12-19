"""
VEXT Brain - World Simulator for AlphaGo-Style Planning

Predicts the outcome of actions before they are executed, enabling
the MCTS planner to simulate future states without real execution.

Two modes:
  - Statistical (default): Lookup empirical success rates from cached
    execution history, grouped by action_type + command_id + tech_stack.
  - Neural (optional): MLP inference for more nuanced predictions.

Feature flags:
  VEXT_WORLD_SIMULATOR_MODE  — "statistical" (default) or "neural"
"""

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ── Default stats when no data is available ─────────────────────────────────

DEFAULT_SUCCESS_RATE = 0.4
DEFAULT_FAILURE_CLASS = "UNKNOWN"
DEFAULT_TIME_SEC = 15.0
DEFAULT_CONFIDENCE = 0.1

# Redis key for persisting world model statistics
REDIS_STATS_KEY = "world_model:stats"
CLIENT_MEMORY_KEY = "WORLD_MODEL_STATS"


@dataclass
class SimulationResult:
    """Predicted outcome of executing an action in a given state."""

    p_success: float  # Probability of success [0, 1]
    p_finding: float  # Probability of producing a finding [0, 1]
    expected_failure_class: str  # Most likely failure class if action fails
    expected_time_sec: float  # Expected wall-clock execution time
    confidence: float  # Confidence in this prediction [0, 1]


@dataclass
class ActionStats:
    """Aggregated statistics for an action key."""

    success_count: int = 0
    total_count: int = 0
    finding_count: int = 0
    failure_class_counts: Dict[str, int] = field(default_factory=dict)
    total_time_sec: float = 0.0

    @property
    def success_rate(self) -> float:
        if self.total_count == 0:
            return DEFAULT_SUCCESS_RATE
        return self.success_count / self.total_count

    @property
    def finding_rate(self) -> float:
        if self.total_count == 0:
            return 0.0
        return self.finding_count / self.total_count

    @property
    def avg_time_sec(self) -> float:
        if self.total_count == 0:
            return DEFAULT_TIME_SEC
        return self.total_time_sec / self.total_count

    @property
    def top_failure_class(self) -> str:
        if not self.failure_class_counts:
            return DEFAULT_FAILURE_CLASS
        return max(self.failure_class_counts, key=self.failure_class_counts.get)

    @property
    def confidence(self) -> float:
        """Confidence increases with sample count, capped at 1.0."""
        return min(self.total_count / 50.0, 1.0)

    def to_dict(self) -> Dict:
        return {
            "success_count": self.success_count,
            "total_count": self.total_count,
            "finding_count": self.finding_count,
            "failure_class_counts": self.failure_class_counts,
            "total_time_sec": self.total_time_sec,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "ActionStats":
        return cls(
            success_count=data.get("success_count", 0),
            total_count=data.get("total_count", 0),
            finding_count=data.get("finding_count", 0),
            failure_class_counts=data.get("failure_class_counts", {}),
            total_time_sec=data.get("total_time_sec", 0.0),
        )


def _tech_stack_hash(tech_stack: List[str]) -> str:
    """Deterministic hash of sorted tech stack for cache keying."""
    normalized = sorted(t.lower().strip() for t in tech_stack if t)
    return hashlib.md5("|".join(normalized).encode()).hexdigest()[:8]


class WorldSimulator:
    """
    Predicts action outcomes using cached execution statistics.

    The simulator maintains a dictionary of ActionStats keyed by
    action_type:command_id:tech_stack_hash. It can be populated from
    the execution_telemetry DB table, updated incrementally at runtime,
    and persisted to Redis or client_memory.

    Usage:
        sim = WorldSimulator(redis_client=redis)
        result = sim.predict_outcome(state, action)
        # result.p_success, result.p_finding, etc.
    """

    def __init__(
        self,
        db_session: Any = None,
        redis_client: Any = None,
    ):
        """
        Initialize the world simulator.

        Args:
            db_session: Optional SQLAlchemy session for loading initial stats.
            redis_client: Optional Redis client for stat persistence.
        """
        self._mode = os.getenv("VEXT_WORLD_SIMULATOR_MODE", "statistical")
        self._redis = redis_client
        self._stats: Dict[str, ActionStats] = {}
        self._neural_model = None
        self._initialized = False

        # Load cached stats
        self._load_stats(db_session)

    def _load_stats(self, db_session: Any = None) -> None:
        """Load statistics from Redis, client_memory, or DB."""
        # Try Redis first (fastest)
        if self._redis is not None:
            try:
                cached = self._redis.get(REDIS_STATS_KEY)
                if cached:
                    raw = json.loads(cached)
                    self._stats = {
                        k: ActionStats.from_dict(v) for k, v in raw.items()
                    }
                    self._initialized = True
                    logger.info(
                        "World simulator loaded %d stat entries from Redis",
                        len(self._stats),
                    )
                    return
            except Exception as exc:
                logger.warning("Failed to load world model from Redis: %s", exc)

        # Try building from DB
        if db_session is not None:
            try:
                self._stats = self._build_stats_from_db(db_session)
                self._initialized = True
                logger.info(
                    "World simulator built %d stat entries from DB",
                    len(self._stats),
                )
                # Persist to Redis for next time
                self.save_stats()
                return
            except Exception as exc:
                logger.warning("Failed to build world model from DB: %s", exc)

        # Load neural model if configured
        if self._mode == "neural":
            self._load_neural_model()

        if not self._initialized:
            logger.info(
                "World simulator initialized with empty stats — "
                "will use default predictions until data accumulates"
            )
            self._initialized = True

    def _load_neural_model(self) -> None:
        """Attempt to load the neural world model."""
        model_path = os.getenv("VEXT_WORLD_MODEL_PATH", "")
        if not model_path or not os.path.exists(model_path):
            logger.info("Neural world model not found — falling back to statistical")
            self._mode = "statistical"
            return

        try:
            import torch

            checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
            # Simple MLP: state_dim + action_dim → 3 outputs (p_success, p_finding, time)
            model = torch.nn.Sequential(
                torch.nn.Linear(270, 128),
                torch.nn.ReLU(),
                torch.nn.Linear(128, 64),
                torch.nn.ReLU(),
                torch.nn.Linear(64, 3),
            )
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"])
            else:
                model.load_state_dict(checkpoint)
            model.eval()
            self._neural_model = model
            logger.info("Neural world model loaded from %s", model_path)
        except Exception as exc:
            logger.warning("Failed to load neural world model: %s — using statistical", exc)
            self._mode = "statistical"

    def predict_outcome(self, state: Dict, action: Dict) -> SimulationResult:
        """
        Predict the outcome of executing an action in the given state.

        Args:
            state: State feature dict (phase, tech_stack, etc.).
            action: Action dict with "action_type", "command_id"/"tool_id".

        Returns:
            SimulationResult with predicted success probability, finding
            probability, expected failure class, time, and confidence.
        """
        action_type = action.get("action_type", "cli_tool")
        command_id = action.get("command_id") or action.get("tool_id", "")
        tech_stack = state.get("tech_stack", [])

        # Neural mode
        if self._mode == "neural" and self._neural_model is not None:
            return self._predict_neural(state, action)

        # Statistical mode (default)
        return self._predict_statistical(action_type, command_id, tech_stack)

    def _predict_statistical(
        self,
        action_type: str,
        command_id: str,
        tech_stack: List[str],
    ) -> SimulationResult:
        """
        Statistical prediction via cached execution history.

        Lookup priority:
          1. action_type:command_id:tech_stack_hash (most specific)
          2. action_type:command_id (command-level)
          3. action_type (type-level)
          4. Defaults
        """
        ts_hash = _tech_stack_hash(tech_stack) if tech_stack else ""

        # Try most specific key first
        keys_to_try = []
        if command_id and ts_hash:
            keys_to_try.append(f"{action_type}:{command_id}:{ts_hash}")
        if command_id:
            keys_to_try.append(f"{action_type}:{command_id}")
        keys_to_try.append(action_type)

        for key in keys_to_try:
            if key in self._stats:
                stats = self._stats[key]
                return SimulationResult(
                    p_success=stats.success_rate,
                    p_finding=stats.finding_rate,
                    expected_failure_class=stats.top_failure_class,
                    expected_time_sec=stats.avg_time_sec,
                    confidence=stats.confidence,
                )

        # No data — return defaults with low confidence
        return SimulationResult(
            p_success=DEFAULT_SUCCESS_RATE,
            p_finding=0.05,
            expected_failure_class=DEFAULT_FAILURE_CLASS,
            expected_time_sec=DEFAULT_TIME_SEC,
            confidence=DEFAULT_CONFIDENCE,
        )

    def _predict_neural(self, state: Dict, action: Dict) -> SimulationResult:
        """Neural model prediction (requires torch)."""
        try:
            import torch
            from .value_network import ValueNetwork

            # Reuse value network encoding for consistency
            vn = ValueNetwork.__new__(ValueNetwork)
            state_vec = vn._encode_state(state)
            action_type = action.get("action_type", "cli_tool")
            tool_id = action.get("command_id") or action.get("tool_id", "")
            action_vec = vn._encode_action(action_type, tool_id)
            input_vec = np.concatenate([state_vec, action_vec]).astype(np.float32)

            with torch.no_grad():
                tensor = torch.from_numpy(input_vec).unsqueeze(0)
                outputs = self._neural_model(tensor).squeeze(0)
                p_success = float(torch.sigmoid(outputs[0]).item())
                p_finding = float(torch.sigmoid(outputs[1]).item())
                expected_time = float(torch.exp(outputs[2]).item())

            return SimulationResult(
                p_success=p_success,
                p_finding=p_finding,
                expected_failure_class=DEFAULT_FAILURE_CLASS,
                expected_time_sec=max(1.0, min(expected_time, 300.0)),
                confidence=0.7,
            )
        except Exception as exc:
            logger.debug("Neural prediction failed: %s — falling back to statistical", exc)
            action_type = action.get("action_type", "cli_tool")
            command_id = action.get("command_id") or action.get("tool_id", "")
            tech_stack = state.get("tech_stack", [])
            return self._predict_statistical(action_type, command_id, tech_stack)

    def update_stats(
        self,
        action_type: str,
        command_id: str,
        tech_stack: List[str],
        success: bool,
        failure_class: str = "",
        time_sec: float = 0.0,
        produced_finding: bool = False,
    ) -> None:
        """
        Incrementally update the statistical model with a new observation.

        Args:
            action_type: Type of action executed.
            command_id: Tool/command identifier.
            tech_stack: Target's technology stack.
            success: Whether the action succeeded.
            failure_class: Failure classification (if failed).
            time_sec: Execution wall-clock time in seconds.
            produced_finding: Whether the action produced a finding.
        """
        # Update at all granularity levels
        ts_hash = _tech_stack_hash(tech_stack) if tech_stack else ""

        keys = [action_type]
        if command_id:
            keys.append(f"{action_type}:{command_id}")
        if command_id and ts_hash:
            keys.append(f"{action_type}:{command_id}:{ts_hash}")

        for key in keys:
            if key not in self._stats:
                self._stats[key] = ActionStats()

            stats = self._stats[key]
            stats.total_count += 1
            if success:
                stats.success_count += 1
            if produced_finding:
                stats.finding_count += 1
            if failure_class and not success:
                stats.failure_class_counts[failure_class] = (
                    stats.failure_class_counts.get(failure_class, 0) + 1
                )
            stats.total_time_sec += time_sec

    def _build_stats_from_db(self, db: Any) -> Dict[str, ActionStats]:
        """
        Build initial statistical model from execution_telemetry DB table.

        Queries the last N executions grouped by action_type + command_id,
        computing success rate, failure class distribution, and avg time.

        Args:
            db: SQLAlchemy session.

        Returns:
            Dict mapping stat keys to ActionStats.
        """
        stats: Dict[str, ActionStats] = {}

        try:
            from sqlalchemy import text as sa_text

            query = sa_text("""
                SELECT
                    action_type,
                    command_id,
                    success,
                    failure_class,
                    execution_time_sec,
                    CASE WHEN finding_id IS NOT NULL THEN true ELSE false END AS has_finding
                FROM execution_telemetry
                WHERE created_at > NOW() - INTERVAL '30 days'
                ORDER BY created_at DESC
                LIMIT 100000
            """)

            result = db.execute(query)
            rows = result.fetchall()

            for row in rows:
                action_type = row[0] or "cli_tool"
                command_id = row[1] or ""
                success = bool(row[2])
                failure_class = row[3] or ""
                exec_time = float(row[4] or 0)
                has_finding = bool(row[5])

                # Update type-level stats
                type_key = action_type
                if type_key not in stats:
                    stats[type_key] = ActionStats()
                s = stats[type_key]
                s.total_count += 1
                s.success_count += int(success)
                s.finding_count += int(has_finding)
                s.total_time_sec += exec_time
                if failure_class and not success:
                    s.failure_class_counts[failure_class] = (
                        s.failure_class_counts.get(failure_class, 0) + 1
                    )

                # Update command-level stats
                if command_id:
                    cmd_key = f"{action_type}:{command_id}"
                    if cmd_key not in stats:
                        stats[cmd_key] = ActionStats()
                    s = stats[cmd_key]
                    s.total_count += 1
                    s.success_count += int(success)
                    s.finding_count += int(has_finding)
                    s.total_time_sec += exec_time
                    if failure_class and not success:
                        s.failure_class_counts[failure_class] = (
                            s.failure_class_counts.get(failure_class, 0) + 1
                        )

            logger.info("Built world model stats from %d telemetry rows", len(rows))

        except Exception as exc:
            logger.warning("Failed to query execution_telemetry: %s", exc)

        return stats

    def save_stats(self) -> None:
        """Persist current statistics to Redis."""
        if self._redis is None:
            return

        try:
            serializable = {k: v.to_dict() for k, v in self._stats.items()}
            self._redis.set(
                REDIS_STATS_KEY,
                json.dumps(serializable),
                ex=86400,  # 24h TTL
            )
            logger.debug("Saved %d world model stat entries to Redis", len(self._stats))
        except Exception as exc:
            logger.warning("Failed to save world model stats to Redis: %s", exc)

    @property
    def stats_count(self) -> int:
        """Number of unique action keys in the statistical model."""
        return len(self._stats)

    @property
    def is_initialized(self) -> bool:
        """Whether the simulator has been initialized."""
        return self._initialized
