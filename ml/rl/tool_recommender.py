"""
VEXT Brain — Tool Recommendation Engine

Content-based and collaborative filtering for tool recommendation.
Learns from 297K+ production traces which tools work best for
which target configurations.

Usage:
    recommender = ToolRecommender()
    recommender.fit(trajectories)
    recs = recommender.recommend(state, top_k=5)
"""

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ToolRecommendation:
    """A single tool recommendation."""
    tool_idx: int
    tool_name: str
    score: float
    reason: str
    confidence: float


class ToolRecommender:
    """
    Hybrid recommendation engine for security tool selection.

    Combines:
      1. Content-based: feature similarity to successful past traces
      2. Collaborative: (context, tool) co-occurrence patterns
    """

    def __init__(self, seed: int = 42):
        self._rng = np.random.RandomState(seed)
        self._item_similarity: Optional[np.ndarray] = None  # (n_tools, n_tools)
        self._context_profiles: Optional[np.ndarray] = None  # (n_contexts, n_tools)
        self._tool_success_rates: Dict[int, float] = {}
        self._tool_names: Dict[int, str] = {}
        self._n_tools: int = 0
        self._fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def fit(
        self,
        trajectories: List[Dict[str, Any]],
        tool_names: Optional[Dict[int, str]] = None,
    ) -> None:
        """
        Fit the recommender from production trajectories.

        Args:
            trajectories: List of dicts with tool_idx, state, reward, etc.
            tool_names: Optional mapping of tool index to name.
        """
        if not trajectories:
            logger.warning("No trajectories for recommender fitting")
            return

        self._tool_names = tool_names or {}

        # Extract tool indices and build co-occurrence
        tool_indices = [t.get("tool_idx", 0) for t in trajectories]
        self._n_tools = max(tool_indices) + 1 if tool_indices else 50

        # 1. Build tool co-occurrence matrix (collaborative filtering)
        self._build_cooccurrence(trajectories)

        # 2. Compute per-tool success rates (content-based signal)
        self._compute_success_rates(trajectories)

        # 3. Build context profiles for content-based filtering
        self._build_context_profiles(trajectories)

        self._fitted = True
        logger.info(
            "Recommender fitted: %d tools, %d trajectories",
            self._n_tools, len(trajectories),
        )

    def recommend(
        self,
        state: Optional[np.ndarray] = None,
        context: Optional[Dict[str, Any]] = None,
        recent_tools: Optional[List[int]] = None,
        top_k: int = 5,
    ) -> List[ToolRecommendation]:
        """
        Recommend tools for the current state/context.

        Args:
            state: Current state vector (for content-based).
            context: Dict with phase, tech_stack, etc.
            recent_tools: Recently used tools (for collaborative).
            top_k: Number of recommendations.

        Returns:
            Sorted list of ToolRecommendation.
        """
        if not self._fitted:
            return []

        scores = np.zeros(self._n_tools)

        # Content-based: global success rate
        for tool_idx, rate in self._tool_success_rates.items():
            if tool_idx < self._n_tools:
                scores[tool_idx] += rate * 0.3

        # Collaborative: tools similar to recently used successful tools
        if recent_tools and self._item_similarity is not None:
            for tool_idx in recent_tools:
                if tool_idx < self._n_tools:
                    scores += self._item_similarity[tool_idx] * 0.5

        # Context-based: match current context to past profiles
        if context and self._context_profiles is not None:
            context_vec = self._encode_context(context)
            if context_vec is not None and len(self._context_profiles) > 0:
                similarities = self._context_profiles @ context_vec
                similarities = similarities / (np.linalg.norm(context_vec) + 1e-10)
                scores += similarities[:self._n_tools] * 0.2 if len(similarities) >= self._n_tools else 0

        # Exclude recently used tools (explore new ones)
        if recent_tools:
            for t in recent_tools:
                if t < self._n_tools:
                    scores[t] *= 0.3  # Penalize but don't exclude

        # Top-K
        top_indices = np.argsort(scores)[::-1][:top_k]

        recommendations = []
        for idx in top_indices:
            if scores[idx] <= 0:
                continue
            recommendations.append(ToolRecommendation(
                tool_idx=int(idx),
                tool_name=self._tool_names.get(int(idx), f"tool_{idx}"),
                score=float(scores[idx]),
                reason=self._explain(int(idx), recent_tools),
                confidence=min(float(scores[idx]), 1.0),
            ))

        return recommendations

    def _build_cooccurrence(self, trajectories: List[Dict]) -> None:
        """Build tool-tool co-occurrence matrix from same-run usage."""
        cooccurrence = np.zeros((self._n_tools, self._n_tools))

        # Group by run_id
        runs: Dict[str, List[int]] = {}
        for t in trajectories:
            rid = t.get("run_id", "")
            tool = t.get("tool_idx", 0)
            if rid and tool < self._n_tools:
                runs.setdefault(rid, []).append(tool)

        for rid, tools in runs.items():
            unique_tools = list(set(tools))
            for i, t1 in enumerate(unique_tools):
                for t2 in unique_tools[i + 1:]:
                    cooccurrence[t1, t2] += 1
                    cooccurrence[t2, t1] += 1

        # Normalize to cosine similarity
        norms = np.sqrt(np.diag(cooccurrence)) + 1e-10
        self._item_similarity = cooccurrence / np.outer(norms, norms)

    def _compute_success_rates(self, trajectories: List[Dict]) -> None:
        """Compute per-tool success rates."""
        tool_success = {}
        tool_total = {}
        for t in trajectories:
            idx = t.get("tool_idx", 0)
            tool_total[idx] = tool_total.get(idx, 0) + 1
            if t.get("reward", 0) > 0 or t.get("success", False):
                tool_success[idx] = tool_success.get(idx, 0) + 1

        for idx in tool_total:
            self._tool_success_rates[idx] = tool_success.get(idx, 0) / tool_total[idx]

    def _build_context_profiles(self, trajectories: List[Dict]) -> None:
        """Build context → tool usage profiles."""
        # Simple approach: per-tool feature means
        if not any(t.get("state") is not None for t in trajectories):
            self._context_profiles = None
            return

        # Build tool-level aggregated profiles
        profiles = np.zeros((self._n_tools, self._n_tools))  # Simplified
        for t in trajectories:
            idx = t.get("tool_idx", 0)
            if idx < self._n_tools and t.get("reward", 0) > 0:
                profiles[idx, idx] += 1

        self._context_profiles = profiles

    def _encode_context(self, context: Dict) -> Optional[np.ndarray]:
        """Encode context dict to a vector for similarity matching."""
        vec = np.zeros(self._n_tools)
        # Simple encoding: if phase/specialty hint at certain tool categories
        phase = context.get("phase", "").lower()
        if "recon" in phase:
            for i in range(min(5, self._n_tools)):
                vec[i] = 1.0
        elif "scan" in phase:
            for i in range(5, min(15, self._n_tools)):
                vec[i] = 1.0
        return vec if np.any(vec) else None

    def _explain(self, tool_idx: int, recent_tools: Optional[List[int]]) -> str:
        """Generate explanation for recommendation."""
        rate = self._tool_success_rates.get(tool_idx, 0)
        if recent_tools and self._item_similarity is not None:
            max_sim = max(
                (self._item_similarity[tool_idx, t] for t in recent_tools if t < self._n_tools),
                default=0,
            )
            if max_sim > 0.5:
                return f"Often used with recent tools (sim={max_sim:.2f}, success={rate:.1%})"
        return f"Historical success rate: {rate:.1%}"

    def save(self, path: str) -> None:
        """Save recommender state."""
        np.savez_compressed(
            path,
            item_similarity=self._item_similarity if self._item_similarity is not None else np.array([]),
            success_rates=np.array(list(self._tool_success_rates.items())),
            n_tools=np.array([self._n_tools]),
        )
        logger.info("Recommender saved to %s", path)

    def load(self, path: str) -> bool:
        """Load recommender state."""
        if not os.path.exists(path):
            return False
        try:
            data = np.load(path, allow_pickle=True)
            sim = data["item_similarity"]
            if sim.size > 0:
                self._item_similarity = sim
            self._n_tools = int(data["n_tools"][0])
            rates = data["success_rates"]
            if rates.size > 0:
                self._tool_success_rates = {int(r[0]): float(r[1]) for r in rates}
            self._fitted = True
            return True
        except Exception as e:
            logger.warning("Failed to load recommender: %s", e)
            return False
