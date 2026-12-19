"""
VEXT Brain - Few-Shot Classification (#48)

Few-shot learning for classifying HTTP responses, error messages,
and findings into categories with minimal labeled examples.
Uses nearest-centroid classification in embedding space.

Integrates with: hybrid_decider.py — classifies novel responses
when full training data isn't available for a category.

Usage:
    clf = FewShotClassifier()
    clf.add_examples("sqli", [embedding1, embedding2, embedding3])
    clf.add_examples("xss", [embedding4, embedding5])
    label, confidence = clf.classify(new_embedding)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_MIN_EXAMPLES = 2
DEFAULT_DISTANCE_METRIC = "cosine"


class FewShotClassifier:
    """
    Nearest-centroid few-shot classifier for security responses.

    Each class is represented by the centroid (mean) of its example
    embeddings. Classification assigns the class whose centroid is
    closest to the query embedding.

    Supports dynamic class addition — new vulnerability types can
    be added with just 2-3 examples.
    """

    def __init__(
        self,
        distance_metric: str = DEFAULT_DISTANCE_METRIC,
        min_examples: int = DEFAULT_MIN_EXAMPLES,
    ):
        self.distance_metric = distance_metric
        self.min_examples = min_examples

        self._class_examples: Dict[str, List[np.ndarray]] = {}
        self._centroids: Dict[str, np.ndarray] = {}
        self._class_variances: Dict[str, float] = {}

    def add_examples(self, class_name: str, embeddings: List[np.ndarray]):
        """
        Add example embeddings for a class.

        Args:
            class_name: Category label (e.g., "sqli", "xss").
            embeddings: List of embedding vectors for this class.
        """
        if class_name not in self._class_examples:
            self._class_examples[class_name] = []

        self._class_examples[class_name].extend(embeddings)
        self._update_centroid(class_name)

    def _update_centroid(self, class_name: str):
        """Recompute centroid for a class."""
        examples = self._class_examples[class_name]
        if len(examples) < 1:
            return

        stacked = np.stack(examples)
        centroid = stacked.mean(axis=0)

        # L2 normalize for cosine distance
        norm = np.linalg.norm(centroid)
        if norm > 0:
            centroid = centroid / norm

        self._centroids[class_name] = centroid

        # Compute intra-class variance (for confidence calibration)
        if len(examples) >= 2:
            dists = [self._distance(e, centroid) for e in examples]
            self._class_variances[class_name] = float(np.mean(dists))
        else:
            self._class_variances[class_name] = 0.5

    def classify(self, embedding: np.ndarray) -> Tuple[str, float]:
        """
        Classify an embedding using nearest centroid.

        Args:
            embedding: (D,) query embedding vector.

        Returns:
            (class_name, confidence) tuple.
            Returns ("unknown", 0.0) if no classes have enough examples.
        """
        valid_classes = {
            k: v for k, v in self._centroids.items()
            if len(self._class_examples.get(k, [])) >= self.min_examples
        }

        if not valid_classes:
            return "unknown", 0.0

        distances = {}
        for class_name, centroid in valid_classes.items():
            distances[class_name] = self._distance(embedding, centroid)

        # Find closest class
        best_class = min(distances, key=distances.get)
        best_dist = distances[best_class]

        # Confidence: based on distance relative to class variance
        variance = self._class_variances.get(best_class, 0.5)
        if variance > 0:
            confidence = np.exp(-best_dist / (2 * variance))
        else:
            confidence = 1.0 if best_dist < 0.1 else 0.5

        return best_class, float(np.clip(confidence, 0.0, 1.0))

    def classify_with_rankings(
        self, embedding: np.ndarray, top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Classify with ranked alternatives.

        Returns:
            List of (class_name, confidence) sorted by confidence desc.
        """
        valid_classes = {
            k: v for k, v in self._centroids.items()
            if len(self._class_examples.get(k, [])) >= self.min_examples
        }

        if not valid_classes:
            return [("unknown", 0.0)]

        scores = []
        for class_name, centroid in valid_classes.items():
            dist = self._distance(embedding, centroid)
            variance = self._class_variances.get(class_name, 0.5)
            conf = float(np.exp(-dist / (2 * max(variance, 1e-8))))
            scores.append((class_name, conf))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def _distance(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute distance between two vectors."""
        if self.distance_metric == "cosine":
            norm_a = np.linalg.norm(a)
            norm_b = np.linalg.norm(b)
            if norm_a < 1e-10 or norm_b < 1e-10:
                return 1.0
            return float(1.0 - np.dot(a, b) / (norm_a * norm_b))
        elif self.distance_metric == "euclidean":
            return float(np.linalg.norm(a - b))
        else:
            return float(np.linalg.norm(a - b))

    def get_stats(self) -> Dict[str, any]:
        """Summary statistics."""
        return {
            "n_classes": len(self._class_examples),
            "classes": {
                k: len(v) for k, v in self._class_examples.items()
            },
            "ready_classes": sum(
                1 for v in self._class_examples.values()
                if len(v) >= self.min_examples
            ),
        }

    def remove_class(self, class_name: str):
        """Remove a class and its examples."""
        self._class_examples.pop(class_name, None)
        self._centroids.pop(class_name, None)
        self._class_variances.pop(class_name, None)

    def save(self, path: str):
        """Save classifier state."""
        data = {}
        for class_name, examples in self._class_examples.items():
            data[f"examples_{class_name}"] = np.stack(examples)
        np.savez_compressed(path, **data)

    def load(self, path: str):
        """Load classifier state."""
        data = np.load(path)
        self._class_examples.clear()
        for key in data.files:
            if key.startswith("examples_"):
                class_name = key[len("examples_"):]
                self._class_examples[class_name] = list(data[key])
                self._update_centroid(class_name)
