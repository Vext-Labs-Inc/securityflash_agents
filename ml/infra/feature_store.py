"""
VEXT Brain - Feature Store (#97)

Centralized feature computation and caching for ML models.
Ensures consistent feature engineering across training and inference.

Integrates with: state_encoder.py — unified feature pipeline.

Usage:
    store = FeatureStore()
    store.register("response_length", lambda ctx: len(ctx["body"]))
    features = store.compute(context)
    store.cache_features(run_id, step, features)
"""

import json
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class FeatureDefinition:
    """Definition of a single feature."""

    def __init__(
        self,
        name: str,
        compute_fn: Callable[[Dict[str, Any]], float],
        description: str = "",
        group: str = "default",
        version: int = 1,
    ):
        self.name = name
        self.compute_fn = compute_fn
        self.description = description
        self.group = group
        self.version = version


class FeatureStore:
    """
    Centralized feature store for VEXT Brain.

    Features are registered as named computation functions.
    The store handles:
    - Consistent feature ordering
    - Caching (in-memory + optional disk)
    - Feature versioning
    - Statistics tracking
    """

    def __init__(
        self,
        cache_dir: Optional[str] = None,
        cache_ttl: int = 3600,
    ):
        self.cache_dir = cache_dir
        self.cache_ttl = cache_ttl

        self._features: Dict[str, FeatureDefinition] = {}
        self._feature_order: List[str] = []
        self._cache: Dict[str, Tuple[np.ndarray, float]] = {}  # key → (features, timestamp)

        # Statistics
        self._compute_count = 0
        self._cache_hits = 0
        self._cache_misses = 0

        # Running statistics for normalization
        self._running_mean: Optional[np.ndarray] = None
        self._running_var: Optional[np.ndarray] = None
        self._n_samples = 0

    def register(
        self,
        name: str,
        compute_fn: Callable[[Dict[str, Any]], float],
        description: str = "",
        group: str = "default",
        version: int = 1,
    ):
        """Register a feature computation function."""
        self._features[name] = FeatureDefinition(
            name=name,
            compute_fn=compute_fn,
            description=description,
            group=group,
            version=version,
        )
        if name not in self._feature_order:
            self._feature_order.append(name)

    def register_batch(self, definitions: Dict[str, Callable]):
        """Register multiple features at once."""
        for name, fn in definitions.items():
            self.register(name, fn)

    def compute(
        self,
        context: Dict[str, Any],
        features: Optional[List[str]] = None,
        use_cache: bool = True,
        cache_key: Optional[str] = None,
    ) -> np.ndarray:
        """
        Compute feature vector from context.

        Args:
            context: Raw data dict (e.g., response body, headers, state).
            features: Specific features to compute (None = all).
            use_cache: Whether to check cache.
            cache_key: Custom cache key.

        Returns:
            Feature vector with consistent ordering.
        """
        # Check cache
        if use_cache and cache_key and cache_key in self._cache:
            cached, ts = self._cache[cache_key]
            if time.time() - ts < self.cache_ttl:
                self._cache_hits += 1
                return cached
            else:
                del self._cache[cache_key]

        self._cache_misses += 1
        self._compute_count += 1

        feature_names = features or self._feature_order
        result = np.zeros(len(feature_names), dtype=np.float32)

        for i, name in enumerate(feature_names):
            if name in self._features:
                try:
                    result[i] = float(self._features[name].compute_fn(context))
                except Exception:
                    result[i] = 0.0

        # Update running stats
        self._update_stats(result)

        # Cache
        if use_cache and cache_key:
            self._cache[cache_key] = (result, time.time())

        return result

    def compute_normalized(
        self, context: Dict[str, Any], **kwargs
    ) -> np.ndarray:
        """Compute features with z-score normalization."""
        raw = self.compute(context, **kwargs)
        if self._running_mean is not None and self._n_samples > 10:
            std = np.sqrt(self._running_var + 1e-8)
            return (raw - self._running_mean) / std
        return raw

    def _update_stats(self, features: np.ndarray):
        """Update running mean/variance (Welford's algorithm)."""
        self._n_samples += 1
        if self._running_mean is None:
            self._running_mean = features.copy()
            self._running_var = np.zeros_like(features)
        else:
            if len(self._running_mean) != len(features):
                # Feature count changed, reset
                self._running_mean = features.copy()
                self._running_var = np.zeros_like(features)
                self._n_samples = 1
                return
            delta = features - self._running_mean
            self._running_mean += delta / self._n_samples
            delta2 = features - self._running_mean
            self._running_var += (delta * delta2 - self._running_var) / self._n_samples

    def cache_features(
        self, run_id: str, step: int, features: np.ndarray
    ):
        """Cache features for a specific run/step."""
        key = f"{run_id}:{step}"
        self._cache[key] = (features, time.time())

        # Optionally persist to disk
        if self.cache_dir:
            run_dir = os.path.join(self.cache_dir, run_id)
            os.makedirs(run_dir, exist_ok=True)
            np.save(os.path.join(run_dir, f"step_{step}.npy"), features)

    def load_cached_features(
        self, run_id: str, step: int
    ) -> Optional[np.ndarray]:
        """Load cached features from disk."""
        key = f"{run_id}:{step}"
        if key in self._cache:
            return self._cache[key][0]

        if self.cache_dir:
            path = os.path.join(self.cache_dir, run_id, f"step_{step}.npy")
            if os.path.exists(path):
                features = np.load(path)
                self._cache[key] = (features, time.time())
                return features

        return None

    def get_feature_names(self) -> List[str]:
        """Get ordered list of feature names."""
        return list(self._feature_order)

    def get_feature_dim(self) -> int:
        """Get total feature dimension."""
        return len(self._feature_order)

    def get_feature_groups(self) -> Dict[str, List[str]]:
        """Get features grouped by their group."""
        groups: Dict[str, List[str]] = {}
        for name, defn in self._features.items():
            if defn.group not in groups:
                groups[defn.group] = []
            groups[defn.group].append(name)
        return groups

    def evict_cache(self, max_age: Optional[int] = None):
        """Evict expired cache entries."""
        cutoff = time.time() - (max_age or self.cache_ttl)
        to_delete = [k for k, (_, ts) in self._cache.items() if ts < cutoff]
        for k in to_delete:
            del self._cache[k]

    def get_stats(self) -> Dict[str, float]:
        return {
            "n_features": len(self._features),
            "n_groups": len(self.get_feature_groups()),
            "cache_size": len(self._cache),
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "hit_rate": self._cache_hits / max(self._cache_hits + self._cache_misses, 1),
            "compute_count": self._compute_count,
            "n_samples": self._n_samples,
        }

    def save_stats(self, path: str):
        """Save feature store statistics and running stats."""
        data = {
            "feature_names": self._feature_order,
            "stats": self.get_stats(),
        }
        if self._running_mean is not None:
            data["running_mean"] = self._running_mean.tolist()
            data["running_var"] = self._running_var.tolist()
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def load_stats(self, path: str):
        """Load running statistics for normalization."""
        if not os.path.exists(path):
            return
        with open(path, "r") as f:
            data = json.load(f)
        if "running_mean" in data:
            self._running_mean = np.array(data["running_mean"], dtype=np.float32)
            self._running_var = np.array(data["running_var"], dtype=np.float32)
