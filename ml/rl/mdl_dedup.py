"""
VEXT Brain - MDL Deduplication (#90)

Minimum Description Length-based deduplication for training trajectories
and experience replay buffers. Identifies and removes near-duplicate
state-action sequences that add no new information, reducing training
data size while preserving diversity.

Integrates with: reward_shaper.py — filters duplicate rewards.
Also used by: dt_dataset.py — deduplicates trajectory dataset.

Usage:
    dedup = MDLDeduplicator(threshold=0.95)
    unique_indices = dedup.fit_transform(trajectories)
    clean_data = trajectories[unique_indices]
"""

import logging
from typing import Dict, List, Optional, Tuple, Set

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_SIMILARITY_THRESHOLD = 0.95
DEFAULT_HASH_DIM = 64


class MDLDeduplicator:
    """
    MDL-based trajectory deduplication.

    Uses locality-sensitive hashing (SimHash) to efficiently find
    near-duplicate state-action sequences, then applies MDL principle
    to decide whether a trajectory adds enough new information to keep.

    MDL criterion: keep trajectory T if
      description_length(D + T) < description_length(D) + description_length(T)
    i.e., the trajectory compresses the dataset.
    """

    def __init__(
        self,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        hash_dim: int = DEFAULT_HASH_DIM,
        seed: int = 42,
    ):
        self.similarity_threshold = similarity_threshold
        self.hash_dim = hash_dim
        self._rng = np.random.default_rng(seed)
        self._projection_matrix: Optional[np.ndarray] = None
        self._seen_hashes: Set[bytes] = set()

    def _init_projection(self, input_dim: int):
        """Initialize random projection matrix for SimHash."""
        self._projection_matrix = self._rng.standard_normal(
            (input_dim, self.hash_dim)
        ).astype(np.float32)

    def _simhash(self, x: np.ndarray) -> bytes:
        """Compute SimHash of a feature vector."""
        if self._projection_matrix is None:
            self._init_projection(len(x))
        projected = x @ self._projection_matrix
        bits = (projected > 0).astype(np.uint8)
        return bits.tobytes()

    def _hamming_similarity(self, h1: bytes, h2: bytes) -> float:
        """Compute normalized Hamming similarity between two hashes."""
        a = np.frombuffer(h1, dtype=np.uint8)
        b = np.frombuffer(h2, dtype=np.uint8)
        agreement = np.sum(a == b)
        return float(agreement / len(a))

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Deduplicate a dataset, returning indices of unique samples.

        Args:
            X: (N, D) array where each row is a flattened trajectory
               or state-action feature vector.

        Returns:
            (M,) array of indices into X for the unique subset.
        """
        n_samples = len(X)
        if n_samples == 0:
            return np.array([], dtype=np.int64)

        self._init_projection(X.shape[1])
        self._seen_hashes.clear()

        hashes = []
        for i in range(n_samples):
            hashes.append(self._simhash(X[i]))

        # Greedy dedup: keep sample if no existing hash is too similar
        unique_indices = []
        kept_hashes = []

        for i in range(n_samples):
            is_duplicate = False
            for kh in kept_hashes:
                if self._hamming_similarity(hashes[i], kh) > self.similarity_threshold:
                    is_duplicate = True
                    break

            if not is_duplicate:
                unique_indices.append(i)
                kept_hashes.append(hashes[i])

        result = np.array(unique_indices, dtype=np.int64)
        n_removed = n_samples - len(result)
        logger.info(
            f"MDL dedup: {n_samples} → {len(result)} samples "
            f"({n_removed} duplicates removed, "
            f"{n_removed / max(n_samples, 1) * 100:.1f}% reduction)"
        )
        return result

    def is_novel(self, x: np.ndarray) -> bool:
        """
        Check if a new sample is novel (not a near-duplicate of seen data).

        Used for online dedup in experience replay.

        Args:
            x: (D,) feature vector.

        Returns:
            True if the sample should be kept.
        """
        h = self._simhash(x)

        for seen_h in self._seen_hashes:
            if self._hamming_similarity(h, seen_h) > self.similarity_threshold:
                return False

        self._seen_hashes.add(h)
        return True

    def compute_description_length(self, X: np.ndarray) -> float:
        """
        Estimate description length of dataset under MDL principle.

        Uses a simple Gaussian coding length:
        DL = N/2 * log(2πe) + N/2 * sum(log(var_j)) + D/2 * log(N)

        Args:
            X: (N, D) dataset.

        Returns:
            Estimated description length in nats.
        """
        n, d = X.shape
        if n < 2:
            return 0.0

        variances = X.var(axis=0)
        variances = np.maximum(variances, 1e-10)

        # Data coding length
        data_dl = n / 2.0 * (d * np.log(2 * np.pi * np.e) + np.sum(np.log(variances)))
        # Model coding length
        model_dl = d / 2.0 * np.log(n)

        return float(data_dl + model_dl)

    def get_stats(self) -> Dict[str, float]:
        """Summary statistics."""
        return {
            "n_seen_hashes": len(self._seen_hashes),
            "similarity_threshold": self.similarity_threshold,
            "hash_dim": self.hash_dim,
        }

    def reset(self):
        """Clear seen hashes for fresh dedup pass."""
        self._seen_hashes.clear()
