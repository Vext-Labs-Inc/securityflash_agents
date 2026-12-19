"""
VEXT Brain - Episodic Memory (#62)

Long-term memory of past pentesting episodes for
experience recall and transfer learning.

Depends on: #61 (retrieval_policy.py) for retrieval.
Integrates with: retrieval_policy.py — experience retrieval.

Usage:
    em = EpisodicMemory(state_dim=205, capacity=10000)
    em.store_episode(states, actions, rewards)
    similar = em.recall(query_state, k=5)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class Episode:
    """A stored pentesting episode."""
    __slots__ = ["states", "actions", "rewards", "total_reward",
                 "embedding", "metadata", "episode_id"]

    def __init__(self, episode_id: int, states: np.ndarray, actions: np.ndarray,
                 rewards: np.ndarray, metadata: Optional[Dict] = None):
        self.episode_id = episode_id
        self.states = states
        self.actions = actions
        self.rewards = rewards
        self.total_reward = float(rewards.sum())
        self.embedding = states.mean(axis=0).astype(np.float32)
        self.metadata = metadata or {}


class EpisodicMemory:
    """
    Episodic memory with embedding-based retrieval.

    Stores complete episodes and supports retrieval by
    state similarity, outcome quality, and metadata.
    """

    def __init__(
        self,
        state_dim: int = 205,
        capacity: int = 10000,
        embed_dim: int = 64,
    ):
        self.state_dim = state_dim
        self.capacity = capacity
        self.embed_dim = embed_dim

        # Projection for fast retrieval
        self._proj = np.random.randn(embed_dim, state_dim).astype(np.float32) * np.sqrt(2.0 / state_dim)

        self._episodes: List[Episode] = []
        self._episode_counter = 0
        self._embeddings: Optional[np.ndarray] = None  # (N, embed_dim) matrix

    def _project(self, state: np.ndarray) -> np.ndarray:
        """Project state to embedding space."""
        e = self._proj @ state
        norm = np.linalg.norm(e) + 1e-8
        return e / norm

    def store_episode(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        metadata: Optional[Dict] = None,
    ):
        """Store a complete episode."""
        self._episode_counter += 1
        episode = Episode(
            episode_id=self._episode_counter,
            states=states,
            actions=actions,
            rewards=rewards,
            metadata=metadata,
        )

        self._episodes.append(episode)

        # Evict lowest-reward episodes if over capacity
        if len(self._episodes) > self.capacity:
            self._episodes.sort(key=lambda e: e.total_reward, reverse=True)
            self._episodes = self._episodes[:self.capacity]

        self._rebuild_index()

    def _rebuild_index(self):
        """Rebuild embedding index for fast retrieval."""
        if not self._episodes:
            self._embeddings = None
            return

        self._embeddings = np.array([
            self._project(ep.embedding) for ep in self._episodes
        ], dtype=np.float32)

    def recall(
        self, query_state: np.ndarray, k: int = 5,
        min_reward: Optional[float] = None,
    ) -> List[Episode]:
        """
        Retrieve similar episodes by state similarity.

        Args:
            query_state: Current state to find similar episodes for.
            k: Number of episodes to retrieve.
            min_reward: Only return episodes with total reward >= this.

        Returns:
            List of similar episodes, sorted by relevance.
        """
        if self._embeddings is None or len(self._episodes) == 0:
            return []

        query_emb = self._project(query_state)
        # Cosine similarity
        sims = self._embeddings @ query_emb  # (N,)

        # Filter by reward
        if min_reward is not None:
            mask = np.array([ep.total_reward >= min_reward for ep in self._episodes])
            sims = np.where(mask, sims, -float("inf"))

        top_k = np.argsort(sims)[-k:][::-1]
        return [self._episodes[i] for i in top_k if sims[i] > -float("inf")]

    def recall_by_outcome(self, k: int = 5, best: bool = True) -> List[Episode]:
        """Retrieve episodes by outcome (best or worst)."""
        sorted_eps = sorted(self._episodes, key=lambda e: e.total_reward, reverse=best)
        return sorted_eps[:k]

    def recall_actions(
        self, query_state: np.ndarray, k: int = 3
    ) -> List[Tuple[int, float]]:
        """Retrieve action suggestions from similar episodes."""
        similar = self.recall(query_state, k=k)
        action_scores: Dict[int, float] = {}

        for ep in similar:
            # Find most similar state in episode
            sims = ep.states @ query_state
            best_idx = int(np.argmax(sims))
            action = int(ep.actions[best_idx])
            # Weight by episode reward
            action_scores[action] = action_scores.get(action, 0) + ep.total_reward

        ranked = sorted(action_scores.items(), key=lambda x: x[1], reverse=True)
        return ranked

    def get_diversity(self) -> float:
        """Measure diversity of stored episodes."""
        if self._embeddings is None or len(self._embeddings) < 2:
            return 0.0
        # Average pairwise distance
        n = min(len(self._embeddings), 100)
        idx = np.random.choice(len(self._embeddings), n, replace=False)
        sample = self._embeddings[idx]
        dists = []
        for i in range(n):
            for j in range(i + 1, n):
                dists.append(float(np.linalg.norm(sample[i] - sample[j])))
        return float(np.mean(dists)) if dists else 0.0

    def get_stats(self) -> Dict[str, float]:
        rewards = [ep.total_reward for ep in self._episodes] if self._episodes else [0]
        return {
            "n_episodes": len(self._episodes),
            "capacity_used": len(self._episodes) / self.capacity,
            "mean_reward": float(np.mean(rewards)),
            "max_reward": float(np.max(rewards)),
            "diversity": self.get_diversity(),
        }

    def save(self, path: str):
        np.savez(path, proj=self._proj, counter=np.array([self._episode_counter]))

    def load(self, path: str):
        d = np.load(path)
        self._proj = d["proj"]
        self._episode_counter = int(d["counter"][0])
