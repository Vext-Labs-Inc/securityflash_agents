"""
VEXT Brain - Visual Grounding (#70)

Maps textual security concepts to visual regions in
screenshots. Enables "click on the login button" style
grounding for browser automation.

Integrates with: hybrid_decider.py — visual grounding.

Usage:
    vg = VisualGrounding(text_dim=32, visual_dim=48)
    regions = vg.ground("login form", screenshot_features)
    score = vg.relevance("admin panel", region_features)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class VisualGrounding:
    """
    Cross-modal grounding between text and visual regions.

    Projects text queries and visual region features into
    a shared embedding space for matching.
    """

    def __init__(
        self,
        text_dim: int = 32,
        visual_dim: int = 48,
        shared_dim: int = 32,
        n_regions: int = 16,
    ):
        self.text_dim = text_dim
        self.visual_dim = visual_dim
        self.shared_dim = shared_dim
        self.n_regions = n_regions

        s_t = np.sqrt(2.0 / text_dim)
        s_v = np.sqrt(2.0 / visual_dim)

        # Text encoder
        self.W_text = np.random.randn(shared_dim, text_dim).astype(np.float32) * s_t
        self.b_text = np.zeros(shared_dim, dtype=np.float32)

        # Visual encoder
        self.W_visual = np.random.randn(shared_dim, visual_dim).astype(np.float32) * s_v
        self.b_visual = np.zeros(shared_dim, dtype=np.float32)

        # Region proposal: spatial features → region scores
        self.W_region = np.random.randn(n_regions, visual_dim).astype(np.float32) * s_v
        self.b_region = np.zeros(n_regions, dtype=np.float32)

        # Text vocabulary (simple char n-gram hashing)
        self._text_proj = np.random.randn(text_dim, 256).astype(np.float32) * np.sqrt(2.0 / 256)

        self._n_groundings = 0

    def _encode_text(self, text: str) -> np.ndarray:
        """Encode text query to embedding."""
        # Character frequency vector
        freq = np.zeros(256, dtype=np.float32)
        for ch in text.lower():
            idx = ord(ch) % 256
            freq[idx] += 1
        if freq.sum() > 0:
            freq /= freq.sum()

        raw = self._text_proj @ freq
        return np.tanh(self.W_text @ raw + self.b_text)

    def _encode_visual(self, visual_features: np.ndarray) -> np.ndarray:
        """Encode visual features to shared space."""
        if len(visual_features) < self.visual_dim:
            visual_features = np.pad(visual_features, (0, self.visual_dim - len(visual_features)))
        elif len(visual_features) > self.visual_dim:
            visual_features = visual_features[:self.visual_dim]
        return np.tanh(self.W_visual @ visual_features + self.b_visual)

    def ground(
        self,
        text_query: str,
        visual_features: np.ndarray,
        n_results: int = 3,
    ) -> List[Tuple[int, float]]:
        """
        Ground text query in visual space.

        Args:
            text_query: Text description of target element.
            visual_features: (visual_dim,) or (n_regions, visual_dim) features.

        Returns:
            List of (region_idx, score) tuples.
        """
        self._n_groundings += 1

        text_emb = self._encode_text(text_query)

        # Handle single or multi-region features
        if visual_features.ndim == 1:
            # Generate region proposals from single feature
            region_scores = self.W_region @ visual_features[:self.visual_dim] + self.b_region
            region_features = np.outer(
                1.0 / (1.0 + np.exp(-region_scores)),
                visual_features[:self.visual_dim]
            )
        else:
            region_features = visual_features[:self.n_regions]

        # Score each region against text query
        results = []
        for i in range(min(len(region_features), self.n_regions)):
            vis_emb = self._encode_visual(region_features[i])
            # Cosine similarity in shared space
            score = float(np.dot(text_emb, vis_emb) / (np.linalg.norm(text_emb) * np.linalg.norm(vis_emb) + 1e-8))
            results.append((i, score))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:n_results]

    def relevance(self, text: str, region_features: np.ndarray) -> float:
        """Compute relevance score between text and a single region."""
        text_emb = self._encode_text(text)
        vis_emb = self._encode_visual(region_features)
        return float(np.dot(text_emb, vis_emb) / (np.linalg.norm(text_emb) * np.linalg.norm(vis_emb) + 1e-8))

    def batch_ground(
        self,
        queries: List[str],
        visual_features: np.ndarray,
    ) -> Dict[str, List[Tuple[int, float]]]:
        """Ground multiple queries against same visual features."""
        return {q: self.ground(q, visual_features) for q in queries}

    def get_stats(self) -> Dict[str, float]:
        return {
            "n_groundings": self._n_groundings,
            "text_weight_norm": float(np.linalg.norm(self.W_text)),
        }

    def save(self, path: str):
        np.savez(path, W_text=self.W_text, b_text=self.b_text,
                 W_visual=self.W_visual, b_visual=self.b_visual,
                 W_region=self.W_region, b_region=self.b_region,
                 text_proj=self._text_proj)

    def load(self, path: str):
        d = np.load(path)
        self.W_text, self.b_text = d["W_text"], d["b_text"]
        self.W_visual, self.b_visual = d["W_visual"], d["b_visual"]
        self.W_region, self.b_region = d["W_region"], d["b_region"]
        self._text_proj = d["text_proj"]
