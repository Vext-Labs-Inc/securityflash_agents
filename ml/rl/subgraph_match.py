"""
VEXT Brain - Subgraph Matching (#22)

Finds recurring attack pattern subgraphs in the technique
graph. Used to identify known attack sequences.

Integrates with: technique_graph_gnn.py — pattern detection.

Usage:
    sm = SubgraphMatcher(node_dim=64)
    sm.add_pattern("sqli_chain", pattern_adj, pattern_features)
    matches = sm.find_matches(graph_adj, graph_features)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class SubgraphPattern:
    """A named subgraph pattern to search for."""
    def __init__(self, name: str, adj: np.ndarray, features: np.ndarray):
        self.name = name
        self.adj = adj
        self.features = features
        self.n_nodes = adj.shape[0]
        self.signature = self._compute_signature()

    def _compute_signature(self) -> np.ndarray:
        """Compute graph-level signature for fast filtering."""
        degree = self.adj.sum(axis=1)
        feat_mean = self.features.mean(axis=0) if len(self.features) > 0 else np.zeros(1)
        return np.concatenate([
            [self.n_nodes, self.adj.sum(), degree.mean(), degree.std()],
            feat_mean[:8] if len(feat_mean) >= 8 else np.pad(feat_mean, (0, max(0, 8 - len(feat_mean)))),
        ])


class SubgraphMatcher:
    """
    Subgraph matching via WL subtree kernel + brute-force.

    Uses Weisfeiler-Leman hashing for fast candidate filtering,
    then verifies matches with feature similarity.
    """

    def __init__(
        self,
        node_dim: int = 64,
        similarity_threshold: float = 0.7,
        wl_iterations: int = 3,
    ):
        self.node_dim = node_dim
        self.similarity_threshold = similarity_threshold
        self.wl_iterations = wl_iterations

        self._patterns: Dict[str, SubgraphPattern] = {}
        self._n_searches = 0

    def add_pattern(
        self, name: str, adj: np.ndarray, features: np.ndarray
    ):
        """Register a subgraph pattern."""
        self._patterns[name] = SubgraphPattern(name, adj, features)

    def _wl_hash(self, adj: np.ndarray, features: np.ndarray, iterations: int = 3) -> np.ndarray:
        """Weisfeiler-Leman hash for each node."""
        n = adj.shape[0]
        # Initial labels: quantized feature norms
        labels = np.array([
            int(np.linalg.norm(features[i]) * 10) % 100
            for i in range(n)
        ], dtype=np.int64)

        for _ in range(iterations):
            new_labels = np.zeros(n, dtype=np.int64)
            for i in range(n):
                neighbor_labels = sorted(labels[j] for j in range(n) if adj[i, j] > 0)
                # Hash: combine own label with sorted neighbor labels
                combined = [labels[i]] + neighbor_labels
                new_labels[i] = hash(tuple(combined)) % 10000
            labels = new_labels

        return labels

    def find_matches(
        self, graph_adj: np.ndarray, graph_features: np.ndarray,
    ) -> List[Dict]:
        """
        Find all pattern matches in the graph.

        Returns:
            List of {pattern_name, nodes, score} dicts.
        """
        self._n_searches += 1
        n = graph_adj.shape[0]
        matches = []

        graph_wl = self._wl_hash(graph_adj, graph_features)

        for name, pattern in self._patterns.items():
            if pattern.n_nodes > n:
                continue

            pattern_wl = self._wl_hash(pattern.adj, pattern.features)

            # Find candidate starting nodes
            for start in range(n):
                # Try to match pattern starting from this node
                mapping = self._match_from(
                    graph_adj, graph_features, graph_wl,
                    pattern, pattern_wl, start
                )
                if mapping is not None:
                    score = self._match_score(
                        graph_features, pattern.features, mapping
                    )
                    if score >= self.similarity_threshold:
                        matches.append({
                            "pattern_name": name,
                            "nodes": mapping,
                            "score": float(score),
                        })

        return matches

    def _match_from(
        self,
        g_adj: np.ndarray, g_feat: np.ndarray, g_wl: np.ndarray,
        pattern: SubgraphPattern, p_wl: np.ndarray,
        start: int,
    ) -> Optional[List[int]]:
        """Try to match pattern starting from a graph node."""
        n_g = g_adj.shape[0]
        n_p = pattern.n_nodes

        # Greedy matching by feature similarity
        mapping = [start]
        used = {start}

        for pi in range(1, n_p):
            # Find best unmatched graph node that:
            # 1. Is connected to already-matched nodes (respecting adjacency)
            # 2. Has similar features
            best_node = -1
            best_sim = -1

            for gi in range(n_g):
                if gi in used:
                    continue

                # Check connectivity
                connected = False
                for prev_pi, prev_gi in enumerate(mapping):
                    if pattern.adj[prev_pi, pi] > 0 and g_adj[prev_gi, gi] > 0:
                        connected = True
                        break
                    if pattern.adj[pi, prev_pi] > 0 and g_adj[gi, prev_gi] > 0:
                        connected = True
                        break

                if not connected and pi > 0:
                    continue

                # Feature similarity
                p_f = pattern.features[pi] if pi < len(pattern.features) else np.zeros(self.node_dim)
                g_f = g_feat[gi] if gi < len(g_feat) else np.zeros(self.node_dim)
                sim = float(np.dot(p_f, g_f) / (np.linalg.norm(p_f) * np.linalg.norm(g_f) + 1e-8))

                if sim > best_sim:
                    best_sim = sim
                    best_node = gi

            if best_node < 0:
                return None

            mapping.append(best_node)
            used.add(best_node)

        return mapping

    def _match_score(
        self, g_feat: np.ndarray, p_feat: np.ndarray, mapping: List[int]
    ) -> float:
        """Compute match quality score."""
        total_sim = 0.0
        for pi, gi in enumerate(mapping):
            if pi < len(p_feat) and gi < len(g_feat):
                pf = p_feat[pi]
                gf = g_feat[gi]
                sim = np.dot(pf, gf) / (np.linalg.norm(pf) * np.linalg.norm(gf) + 1e-8)
                total_sim += sim
        return total_sim / max(len(mapping), 1)

    def get_stats(self) -> Dict[str, float]:
        return {
            "n_patterns": len(self._patterns),
            "n_searches": self._n_searches,
        }
