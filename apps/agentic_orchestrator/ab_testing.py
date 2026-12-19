"""A/B testing framework for VEXT capability experiments.

Provides deterministic hash-based variant assignment, Redis-backed storage,
and statistical analysis (two-sample t-test) for comparing experiment variants
across runs.

Usage:
    router = ExperimentRouter()
    router.load_from_redis()  # or pass experiments directly
    overrides = router.get_config_overrides(run_id)
    # ... after run completes ...
    router.record_result(run_id, experiment_id, {"finding_count": 12, "cost_per_finding": 0.83})
    analysis = router.analyze(experiment_id)
"""

import hashlib
import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    redis = None

logger = logging.getLogger(__name__)

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
SIGNIFICANCE_THRESHOLD = 0.05


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ExperimentVariant:
    """A single variant (arm) within an experiment."""
    variant_id: str
    name: str
    config_overrides: Dict[str, str] = field(default_factory=dict)
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "variant_id": self.variant_id,
            "name": self.name,
            "config_overrides": self.config_overrides,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentVariant":
        return cls(
            variant_id=data["variant_id"],
            name=data["name"],
            config_overrides=data.get("config_overrides", {}),
            description=data.get("description", ""),
        )


@dataclass
class ExperimentConfig:
    """Full configuration for a single A/B experiment."""
    experiment_id: str
    name: str
    variants: List[ExperimentVariant]
    primary_metric: str = "finding_count"
    split_ratio: List[float] = field(default_factory=lambda: [0.5, 0.5])
    min_sample_size: int = 30
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    status: str = "ACTIVE"  # ACTIVE, COMPLETED, PAUSED

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "name": self.name,
            "variants": [v.to_dict() for v in self.variants],
            "primary_metric": self.primary_metric,
            "split_ratio": self.split_ratio,
            "min_sample_size": self.min_sample_size,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentConfig":
        return cls(
            experiment_id=data["experiment_id"],
            name=data["name"],
            variants=[ExperimentVariant.from_dict(v) for v in data.get("variants", [])],
            primary_metric=data.get("primary_metric", "finding_count"),
            split_ratio=data.get("split_ratio", [0.5, 0.5]),
            min_sample_size=data.get("min_sample_size", 30),
            start_date=data.get("start_date"),
            end_date=data.get("end_date"),
            status=data.get("status", "ACTIVE"),
        )


@dataclass
class VariantStats:
    """Aggregated statistics for a single variant."""
    variant_id: str
    n_runs: int
    mean: float
    std: float
    median: float


@dataclass
class ExperimentAnalysis:
    """Result of statistical analysis comparing experiment variants."""
    experiment_id: str
    variants: Dict[str, VariantStats]
    winner: Optional[str]  # variant_id of winner, None if insufficient data
    p_value: float
    confidence_interval: Tuple[float, float]
    sufficient_data: bool


# ---------------------------------------------------------------------------
# Pre-defined experiment templates
# ---------------------------------------------------------------------------

EXPERIMENT_TEMPLATES: Dict[str, ExperimentConfig] = {
    "policy_vs_llm": ExperimentConfig(
        experiment_id="policy_vs_llm",
        name="Policy+MCTS vs LLM-Only Decision Making",
        variants=[
            ExperimentVariant(
                variant_id="policy_mcts",
                name="Policy + MCTS",
                config_overrides={"DECISION_ENGINE": "policy_mcts", "MCTS_SIMULATIONS": "100"},
                description="Use trained policy network with MCTS tree search for action selection",
            ),
            ExperimentVariant(
                variant_id="llm_only",
                name="LLM Only",
                config_overrides={"DECISION_ENGINE": "llm_only"},
                description="Pure LLM-based action selection (baseline)",
            ),
        ],
        primary_metric="finding_count",
        split_ratio=[0.5, 0.5],
        min_sample_size=30,
    ),
    "rap_lambda": ExperimentConfig(
        experiment_id="rap_lambda",
        name="RAP Blend Lambda Comparison",
        variants=[
            ExperimentVariant(
                variant_id="lambda_03",
                name="Lambda 0.3",
                config_overrides={"RAP_LAMBDA": "0.3"},
                description="Conservative RAP blending — 30% policy, 70% LLM",
            ),
            ExperimentVariant(
                variant_id="lambda_07",
                name="Lambda 0.7",
                config_overrides={"RAP_LAMBDA": "0.7"},
                description="Aggressive RAP blending — 70% policy, 30% LLM",
            ),
        ],
        primary_metric="cost_per_finding",
        split_ratio=[0.5, 0.5],
        min_sample_size=30,
    ),
    "curiosity_type": ExperimentConfig(
        experiment_id="curiosity_type",
        name="Curiosity Module Type Comparison",
        variants=[
            ExperimentVariant(
                variant_id="icm",
                name="ICM (Inverse Curiosity Model)",
                config_overrides={"CURIOSITY_TYPE": "icm"},
                description="Prediction-error based curiosity via inverse dynamics",
            ),
            ExperimentVariant(
                variant_id="rnd",
                name="RND (Random Network Distillation)",
                config_overrides={"CURIOSITY_TYPE": "rnd"},
                description="Fixed random target network distillation curiosity",
            ),
            ExperimentVariant(
                variant_id="blend",
                name="ICM + RND Blend",
                config_overrides={"CURIOSITY_TYPE": "blend", "CURIOSITY_BLEND_ALPHA": "0.5"},
                description="50/50 blend of ICM and RND curiosity signals",
            ),
        ],
        primary_metric="time_to_first_finding",
        split_ratio=[0.34, 0.33, 0.33],
        min_sample_size=30,
    ),
}


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------

def _ttest_ind(sample_a: List[float], sample_b: List[float]) -> Tuple[float, float]:
    """Two-sample independent t-test.

    Tries scipy first; falls back to a manual Welch's t-test implementation.
    Returns (t_statistic, p_value).
    """
    try:
        from scipy.stats import ttest_ind
        result = ttest_ind(sample_a, sample_b, equal_var=False)
        return float(result.statistic), float(result.pvalue)
    except ImportError:
        pass

    # Manual Welch's t-test
    n_a, n_b = len(sample_a), len(sample_b)
    if n_a < 2 or n_b < 2:
        return 0.0, 1.0

    mean_a = sum(sample_a) / n_a
    mean_b = sum(sample_b) / n_b
    var_a = sum((x - mean_a) ** 2 for x in sample_a) / (n_a - 1)
    var_b = sum((x - mean_b) ** 2 for x in sample_b) / (n_b - 1)

    se = math.sqrt(var_a / n_a + var_b / n_b) if (var_a / n_a + var_b / n_b) > 0 else 1e-12
    t_stat = (mean_a - mean_b) / se

    # Welch-Satterthwaite degrees of freedom
    num = (var_a / n_a + var_b / n_b) ** 2
    denom = (var_a / n_a) ** 2 / (n_a - 1) + (var_b / n_b) ** 2 / (n_b - 1)
    df = num / denom if denom > 0 else 1.0

    # Approximate p-value using the normal distribution for large df,
    # otherwise use a rough beta-function approximation.
    p_value = _approx_t_pvalue(abs(t_stat), df)
    return t_stat, p_value


def _approx_t_pvalue(t: float, df: float) -> float:
    """Approximate two-tailed p-value for a t-distribution.

    Uses the normal CDF approximation when df >= 30, otherwise a cruder
    bound.  Good enough for experiment gating decisions.
    """
    if df >= 30:
        # Normal approximation
        z = t
        # Abramowitz & Stegun 7.1.26 approximation of erfc
        p = 0.5 * math.erfc(z / math.sqrt(2.0))
        return 2.0 * p  # two-tailed

    # For small df, use a conservative heuristic: inflate p-value
    z = t * (1 - 1 / (4 * df))
    p = 0.5 * math.erfc(z / math.sqrt(2.0))
    return min(2.0 * p * (1 + 2.0 / df), 1.0)


def _compute_stats(values: List[float]) -> Tuple[float, float, float]:
    """Return (mean, std, median) for a list of values."""
    if not values:
        return 0.0, 0.0, 0.0
    n = len(values)
    mean = sum(values) / n
    variance = sum((x - mean) ** 2 for x in values) / max(n - 1, 1)
    std = math.sqrt(variance)
    sorted_vals = sorted(values)
    if n % 2 == 1:
        median = sorted_vals[n // 2]
    else:
        median = (sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / 2.0
    return mean, std, median


# ---------------------------------------------------------------------------
# ExperimentRouter
# ---------------------------------------------------------------------------

class ExperimentRouter:
    """Routes runs to experiment variants and manages experiment lifecycle."""

    def __init__(self, experiments: Optional[List[ExperimentConfig]] = None):
        self._experiments: Dict[str, ExperimentConfig] = {}
        if experiments:
            for exp in experiments:
                self._experiments[exp.experiment_id] = exp

        # Assignment cache: {(run_id, experiment_id): variant_id}
        self._assignments: Dict[Tuple[str, str], str] = {}

        # In-memory results store: {experiment_id: {variant_id: [metric_dicts]}}
        self._results: Dict[str, Dict[str, List[Dict[str, float]]]] = {}

        self._redis: Any = None
        self._connect_redis()

    def _connect_redis(self) -> None:
        """Attempt to connect to Redis for persistent storage."""
        if not REDIS_AVAILABLE:
            logger.warning("ab_testing: redis package not available, using in-memory only")
            return
        try:
            self._redis = redis.Redis.from_url(REDIS_URL, decode_responses=True)
            self._redis.ping()
            logger.info("ab_testing: connected to Redis at %s", REDIS_URL)
        except Exception as exc:
            logger.warning("ab_testing: Redis connection failed (%s), using in-memory only", exc)
            self._redis = None

    # ----- experiment management -----

    def register_experiment(self, config: ExperimentConfig) -> None:
        """Register (or update) an experiment configuration."""
        self._experiments[config.experiment_id] = config
        self._persist_config(config)
        logger.info("ab_testing: registered experiment %s (%s)", config.experiment_id, config.name)

    def get_active_experiments(self) -> List[ExperimentConfig]:
        """Return all experiments with status ACTIVE."""
        return [e for e in self._experiments.values() if e.status == "ACTIVE"]

    def get_experiment(self, experiment_id: str) -> Optional[ExperimentConfig]:
        """Return a single experiment by ID, or None."""
        return self._experiments.get(experiment_id)

    # ----- variant assignment -----

    def assign_variant(self, run_id: str, experiment_id: str) -> ExperimentVariant:
        """Deterministically assign a run to a variant using consistent hashing.

        The same (run_id, experiment_id) pair always maps to the same variant,
        regardless of when or how many times this method is called.
        """
        cache_key = (run_id, experiment_id)
        if cache_key in self._assignments:
            variant_id = self._assignments[cache_key]
            exp = self._experiments[experiment_id]
            for v in exp.variants:
                if v.variant_id == variant_id:
                    return v

        exp = self._experiments.get(experiment_id)
        if exp is None:
            raise ValueError(f"Unknown experiment: {experiment_id}")
        if not exp.variants:
            raise ValueError(f"Experiment {experiment_id} has no variants")

        # Deterministic hash → bucket
        hash_input = f"{run_id}:{experiment_id}".encode()
        hash_val = int(hashlib.sha256(hash_input).hexdigest(), 16)
        bucket = (hash_val % 10000) / 10000.0  # [0, 1)

        cumulative = 0.0
        chosen = exp.variants[-1]  # fallback
        for i, variant in enumerate(exp.variants):
            ratio = exp.split_ratio[i] if i < len(exp.split_ratio) else 0.0
            cumulative += ratio
            if bucket < cumulative:
                chosen = variant
                break

        self._assignments[cache_key] = chosen.variant_id
        logger.debug(
            "ab_testing: run %s assigned to variant %s for experiment %s",
            run_id, chosen.variant_id, experiment_id,
        )
        return chosen

    def get_config_overrides(self, run_id: str) -> Dict[str, str]:
        """Get combined env-var overrides for a run across all active experiments.

        Later experiments override earlier ones if they set the same key.
        """
        overrides: Dict[str, str] = {}
        for exp in self.get_active_experiments():
            try:
                variant = self.assign_variant(run_id, exp.experiment_id)
                overrides.update(variant.config_overrides)
            except Exception as exc:
                logger.error(
                    "ab_testing: failed to assign variant for run %s, experiment %s: %s",
                    run_id, exp.experiment_id, exc,
                )
        return overrides

    # ----- result recording -----

    def record_result(
        self, run_id: str, experiment_id: str, metrics: Dict[str, float]
    ) -> None:
        """Record metrics for a completed run."""
        exp = self._experiments.get(experiment_id)
        if exp is None:
            logger.error("ab_testing: cannot record result — unknown experiment %s", experiment_id)
            return

        cache_key = (run_id, experiment_id)
        variant_id = self._assignments.get(cache_key)
        if variant_id is None:
            # Re-derive assignment
            variant = self.assign_variant(run_id, experiment_id)
            variant_id = variant.variant_id

        # In-memory
        if experiment_id not in self._results:
            self._results[experiment_id] = {}
        if variant_id not in self._results[experiment_id]:
            self._results[experiment_id][variant_id] = []
        self._results[experiment_id][variant_id].append(metrics)

        # Redis
        self._persist_result(experiment_id, variant_id, metrics)

        logger.info(
            "ab_testing: recorded result for run %s → experiment %s / variant %s: %s",
            run_id, experiment_id, variant_id, metrics,
        )

    # ----- analysis -----

    def analyze(self, experiment_id: str) -> ExperimentAnalysis:
        """Run statistical analysis on an experiment's collected results.

        For two variants, runs a Welch's t-test on the primary metric.
        For 3+ variants, compares each against the first (control) and picks
        the best performing variant if any comparison is significant.
        """
        exp = self._experiments.get(experiment_id)
        if exp is None:
            raise ValueError(f"Unknown experiment: {experiment_id}")

        metric_key = exp.primary_metric
        results = self._load_results(experiment_id)

        # Build per-variant sample arrays
        variant_samples: Dict[str, List[float]] = {}
        variant_stats: Dict[str, VariantStats] = {}
        for variant in exp.variants:
            vid = variant.variant_id
            raw = results.get(vid, [])
            samples = [m[metric_key] for m in raw if metric_key in m]
            variant_samples[vid] = samples
            mean, std, median = _compute_stats(samples)
            variant_stats[vid] = VariantStats(
                variant_id=vid, n_runs=len(samples), mean=mean, std=std, median=median,
            )

        # Check sufficient data
        sufficient = all(
            variant_stats[v.variant_id].n_runs >= exp.min_sample_size
            for v in exp.variants
        )

        # Statistical test
        p_value = 1.0
        ci = (0.0, 0.0)
        winner: Optional[str] = None

        variant_ids = [v.variant_id for v in exp.variants]
        if len(variant_ids) >= 2 and sufficient:
            control_id = variant_ids[0]
            control_samples = variant_samples[control_id]
            best_id: Optional[str] = None
            best_p = 1.0
            best_diff = 0.0

            for vid in variant_ids[1:]:
                treatment_samples = variant_samples[vid]
                if len(control_samples) < 2 or len(treatment_samples) < 2:
                    continue
                t_stat, pval = _ttest_ind(treatment_samples, control_samples)
                diff = variant_stats[vid].mean - variant_stats[control_id].mean

                if pval < best_p:
                    best_p = pval
                    best_id = vid
                    best_diff = diff

            p_value = best_p

            # 95% confidence interval on the difference of means
            if best_id and len(control_samples) >= 2 and len(variant_samples[best_id]) >= 2:
                se_diff = math.sqrt(
                    variant_stats[best_id].std ** 2 / max(variant_stats[best_id].n_runs, 1)
                    + variant_stats[control_id].std ** 2 / max(variant_stats[control_id].n_runs, 1)
                )
                ci = (best_diff - 1.96 * se_diff, best_diff + 1.96 * se_diff)

            # Declare winner only if statistically significant
            if p_value < SIGNIFICANCE_THRESHOLD and best_id is not None:
                # Higher metric = better by default; check if treatment beats control
                if best_diff > 0:
                    winner = best_id
                else:
                    winner = control_id

        return ExperimentAnalysis(
            experiment_id=experiment_id,
            variants=variant_stats,
            winner=winner,
            p_value=p_value,
            confidence_interval=ci,
            sufficient_data=sufficient,
        )

    # ----- Redis persistence -----

    def _persist_config(self, config: ExperimentConfig) -> None:
        if self._redis is None:
            return
        try:
            key = f"experiment:{config.experiment_id}:config"
            self._redis.set(key, json.dumps(config.to_dict()))
        except Exception as exc:
            logger.warning("ab_testing: failed to persist config to Redis: %s", exc)

    def _persist_result(
        self, experiment_id: str, variant_id: str, metrics: Dict[str, float]
    ) -> None:
        if self._redis is None:
            return
        try:
            key = f"experiment:{experiment_id}:results:{variant_id}"
            self._redis.rpush(key, json.dumps(metrics))
        except Exception as exc:
            logger.warning("ab_testing: failed to persist result to Redis: %s", exc)

    def _load_results(self, experiment_id: str) -> Dict[str, List[Dict[str, float]]]:
        """Load results from Redis, falling back to in-memory cache."""
        exp = self._experiments.get(experiment_id)
        if exp is None:
            return {}

        if self._redis is not None:
            try:
                loaded: Dict[str, List[Dict[str, float]]] = {}
                for variant in exp.variants:
                    key = f"experiment:{experiment_id}:results:{variant.variant_id}"
                    raw_list = self._redis.lrange(key, 0, -1)
                    loaded[variant.variant_id] = [json.loads(item) for item in raw_list]
                return loaded
            except Exception as exc:
                logger.warning("ab_testing: failed to load results from Redis: %s", exc)

        return self._results.get(experiment_id, {})

    def load_from_redis(self) -> int:
        """Load all experiment configs from Redis into memory.

        Returns the number of experiments loaded.
        """
        if self._redis is None:
            logger.warning("ab_testing: load_from_redis called but Redis not available")
            return 0

        loaded = 0
        try:
            keys = self._redis.keys("experiment:*:config")
            for key in keys:
                raw = self._redis.get(key)
                if raw:
                    data = json.loads(raw)
                    config = ExperimentConfig.from_dict(data)
                    self._experiments[config.experiment_id] = config
                    loaded += 1
            logger.info("ab_testing: loaded %d experiments from Redis", loaded)
        except Exception as exc:
            logger.error("ab_testing: failed to load experiments from Redis: %s", exc)
        return loaded

    def load_templates(self, template_ids: Optional[List[str]] = None) -> None:
        """Load pre-defined experiment templates.

        Args:
            template_ids: Specific templates to load, or None for all.
        """
        ids = template_ids or list(EXPERIMENT_TEMPLATES.keys())
        for tid in ids:
            tmpl = EXPERIMENT_TEMPLATES.get(tid)
            if tmpl:
                self.register_experiment(tmpl)
            else:
                logger.warning("ab_testing: unknown template %s", tid)
