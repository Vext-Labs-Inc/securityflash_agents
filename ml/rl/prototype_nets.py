"""
VEXT Brain - Prototype Networks (#29)

Few-shot classification using learned prototypes.
Each vulnerability class is represented by a prototype
embedding. New observations classified by distance to prototypes.

Depends on: #26 (contrastive_encoder.py) for embeddings.
Integrates with: contrastive_encoder.py — prototype-based classification.

Usage:
    pn = PrototypeNetwork(embed_dim=64)
    pn.register_class("sqli", embeddings_sqli)
    label, confidence = pn.classify(new_embedding)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class PrototypeNetwork:
    """
    Prototype-based classification for vulnerability types.

    Each class prototype = mean embedding of support examples.
    Classification = nearest prototype in embedding space.
    """

    def __init__(
        self,
        embed_dim: int = 64,
        distance: str = "euclidean",
        temperature: float = 1.0,
    ):
        self.embed_dim = embed_dim
        self.distance = distance
        self.temperature = temperature

        self._prototypes: Dict[str, np.ndarray] = {}
        self._support_counts: Dict[str, int] = {}
        self._support_var: Dict[str, float] = {}

    def register_class(self, name: str, embeddings: np.ndarray):
        """Register a class with support embeddings."""
        self._prototypes[name] = embeddings.mean(axis=0).astype(np.float32)
        self._support_counts[name] = len(embeddings)
        if len(embeddings) > 1:
            self._support_var[name] = float(np.mean(np.var(embeddings, axis=0)))
        else:
            self._support_var[name] = 1.0

    def update_prototype(self, name: str, new_embedding: np.ndarray, momentum: float = 0.9):
        """Online update of prototype with new example."""
        if name in self._prototypes:
            self._prototypes[name] = momentum * self._prototypes[name] + (1 - momentum) * new_embedding
            self._support_counts[name] += 1
        else:
            self.register_class(name, new_embedding.reshape(1, -1))

    def _compute_distance(self, a: np.ndarray, b: np.ndarray) -> float:
        if self.distance == "cosine":
            sim = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)
            return 1.0 - sim
        else:  # euclidean
            return float(np.sqrt(np.sum((a - b) ** 2)))

    def classify(self, embedding: np.ndarray) -> Tuple[str, float]:
        """Classify by nearest prototype. Returns (class_name, confidence)."""
        if not self._prototypes:
            return "unknown", 0.0

        distances = {}
        for name, proto in self._prototypes.items():
            distances[name] = self._compute_distance(embedding, proto)

        # Softmax over negative distances for confidence
        names = list(distances.keys())
        dists = np.array([distances[n] for n in names])
        logits = -dists / self.temperature
        logits -= logits.max()
        probs = np.exp(logits) / (np.exp(logits).sum() + 1e-8)

        best_idx = int(np.argmax(probs))
        return names[best_idx], float(probs[best_idx])

    def classify_with_rankings(
        self, embedding: np.ndarray, top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """Classify with ranked alternatives."""
        if not self._prototypes:
            return [("unknown", 0.0)]

        distances = {}
        for name, proto in self._prototypes.items():
            distances[name] = self._compute_distance(embedding, proto)

        names = list(distances.keys())
        dists = np.array([distances[n] for n in names])
        logits = -dists / self.temperature
        logits -= logits.max()
        probs = np.exp(logits) / (np.exp(logits).sum() + 1e-8)

        ranked = sorted(zip(names, probs), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def get_prototype(self, name: str) -> Optional[np.ndarray]:
        return self._prototypes.get(name)

    def inter_class_distances(self) -> Dict[str, float]:
        """Compute pairwise distances between prototypes."""
        result = {}
        names = list(self._prototypes.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                d = self._compute_distance(self._prototypes[names[i]], self._prototypes[names[j]])
                result[f"{names[i]}_vs_{names[j]}"] = d
        return result

    def get_stats(self) -> Dict[str, float]:
        stats = {"n_classes": len(self._prototypes)}
        for name, count in self._support_counts.items():
            stats[f"support_{name}"] = count
        return stats

    def save(self, path: str):
        data = {}
        for name, proto in self._prototypes.items():
            data[f"proto_{name}"] = proto
            data[f"count_{name}"] = np.array([self._support_counts.get(name, 0)])
        np.savez(path, **data)

    def load(self, path: str):
        d = np.load(path)
        for key in d:
            if key.startswith("proto_"):
                name = key[6:]
                self._prototypes[name] = d[key]
                count_key = f"count_{name}"
                self._support_counts[name] = int(d[count_key][0]) if count_key in d else 1
