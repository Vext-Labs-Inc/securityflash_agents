"""
VEXT Brain - Hash Embeddings (#32)

Memory-efficient embeddings using multiple hash functions
instead of a full lookup table. Handles high-cardinality
categorical features (URLs, headers, tool names).

Integrates with: state_encoder.py — categorical encoding.

Usage:
    he = HashEmbeddings(n_buckets=1024, embed_dim=32, n_hashes=3)
    emb = he.embed("https://target.com/api/v1/users")
    batch = he.embed_batch(["sqlmap", "nuclei", "ffuf"])
"""

import logging
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class HashEmbeddings:
    """
    Hash trick embeddings for high-cardinality features.

    Uses multiple hash functions and averaging to reduce
    collision effects while keeping memory constant.
    """

    def __init__(
        self,
        n_buckets: int = 1024,
        embed_dim: int = 32,
        n_hashes: int = 3,
    ):
        self.n_buckets = n_buckets
        self.embed_dim = embed_dim
        self.n_hashes = n_hashes

        # Separate embedding table per hash function
        s = np.sqrt(2.0 / embed_dim)
        self._tables = [
            np.random.randn(n_buckets, embed_dim).astype(np.float32) * s
            for _ in range(n_hashes)
        ]

        # Hash seeds
        self._seeds = [np.random.randint(0, 2**31) for _ in range(n_hashes)]

        # Importance weights (learned)
        self._importance = np.ones(n_hashes, dtype=np.float32) / n_hashes

        # Output projection
        self.W_out = np.random.randn(embed_dim, embed_dim).astype(np.float32) * s
        self.b_out = np.zeros(embed_dim, dtype=np.float32)

        self._n_lookups = 0

    def _hash(self, key: str, seed: int) -> int:
        """Deterministic hash function."""
        h = seed
        for ch in key:
            h = ((h * 31) + ord(ch)) & 0x7FFFFFFF
        return h % self.n_buckets

    def embed(self, key: str) -> np.ndarray:
        """Get embedding for a single key."""
        self._n_lookups += 1

        # Multi-hash lookup and weighted average
        emb = np.zeros(self.embed_dim, dtype=np.float32)
        for i in range(self.n_hashes):
            bucket = self._hash(key, self._seeds[i])
            emb += self._importance[i] * self._tables[i][bucket]

        # Project
        return np.tanh(self.W_out @ emb + self.b_out)

    def embed_batch(self, keys: List[str]) -> np.ndarray:
        """Get embeddings for a batch of keys."""
        return np.array([self.embed(k) for k in keys])

    def embed_numeric(self, value: int) -> np.ndarray:
        """Embed an integer value."""
        return self.embed(str(value))

    def embed_composite(self, parts: List[str]) -> np.ndarray:
        """Embed a composite key (e.g., URL parts)."""
        embeddings = [self.embed(p) for p in parts]
        return np.mean(embeddings, axis=0)

    def update_importance(self, hash_idx: int, delta: float):
        """Update importance weight for a hash function."""
        if 0 <= hash_idx < self.n_hashes:
            self._importance[hash_idx] += delta
            # Renormalize
            self._importance = np.maximum(self._importance, 0.01)
            self._importance /= self._importance.sum()

    def update_embedding(self, key: str, target: np.ndarray, lr: float = 0.01):
        """Update embeddings to move toward a target vector."""
        current = self.embed(key)
        error = target - current

        for i in range(self.n_hashes):
            bucket = self._hash(key, self._seeds[i])
            self._tables[i][bucket] += lr * self._importance[i] * error

    def get_collision_rate(self, keys: List[str]) -> float:
        """Estimate collision rate for a set of keys."""
        if not keys:
            return 0.0
        bucket_sets = []
        for i in range(self.n_hashes):
            buckets = set(self._hash(k, self._seeds[i]) for k in keys)
            bucket_sets.append(len(buckets))
        avg_unique = np.mean(bucket_sets)
        return 1.0 - avg_unique / len(keys)

    def get_stats(self) -> Dict[str, float]:
        return {
            "n_lookups": self._n_lookups,
            "n_buckets": self.n_buckets,
            "n_hashes": self.n_hashes,
            "table_norms": float(np.mean([np.linalg.norm(t) for t in self._tables])),
        }

    def save(self, path: str):
        data = {"W_out": self.W_out, "b_out": self.b_out,
                "importance": self._importance,
                "seeds": np.array(self._seeds)}
        for i, t in enumerate(self._tables):
            data[f"table_{i}"] = t
        np.savez(path, **data)

    def load(self, path: str):
        d = np.load(path)
        self.W_out, self.b_out = d["W_out"], d["b_out"]
        self._importance = d["importance"]
        self._seeds = d["seeds"].tolist()
        for i in range(self.n_hashes):
            self._tables[i] = d[f"table_{i}"]
