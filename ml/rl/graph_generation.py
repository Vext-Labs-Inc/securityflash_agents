"""
VEXT Brain - Graph Generation (#23)

Generates synthetic attack path graphs for data augmentation
and scenario planning. Uses node-level autoregressive generation.

Integrates with: technique_graph_gnn.py — synthetic graphs.

Usage:
    gg = GraphGenerator(node_dim=64, max_nodes=50)
    adj, features = gg.generate(seed_nodes=3)
    gg.fit(real_graphs)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

NODE_TYPES = ["technique", "target", "vulnerability", "tool", "phase"]


class GraphGenerator:
    """
    Autoregressive graph generator for attack path synthesis.

    Generates nodes sequentially, predicting edges to existing
    nodes at each step. Trained on real attack graphs.
    """

    def __init__(
        self,
        node_dim: int = 64,
        max_nodes: int = 50,
        edge_threshold: float = 0.5,
        n_node_types: int = 5,
    ):
        self.node_dim = node_dim
        self.max_nodes = max_nodes
        self.edge_threshold = edge_threshold
        self.n_node_types = n_node_types

        s = np.sqrt(2.0 / node_dim)
        # Node feature generator
        self.W_node = np.random.randn(node_dim, node_dim).astype(np.float32) * s
        self.b_node = np.zeros(node_dim, dtype=np.float32)

        # Edge predictor (bilinear)
        self.W_edge = np.random.randn(node_dim, node_dim).astype(np.float32) * s

        # Stop predictor
        self.W_stop = np.random.randn(1, node_dim).astype(np.float32) * s
        self.b_stop = np.zeros(1, dtype=np.float32)

        # Node type predictor
        self.W_type = np.random.randn(n_node_types, node_dim).astype(np.float32) * s

        # Context aggregator
        self.W_ctx = np.random.randn(node_dim, node_dim).astype(np.float32) * s

        self._n_generated = 0

    def generate(
        self,
        seed_nodes: int = 3,
        context: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate a synthetic graph.

        Args:
            seed_nodes: Number of initial seed nodes.
            context: Optional conditioning context.

        Returns:
            (adjacency_matrix, node_features) tuple.
        """
        features = []
        adj = np.zeros((self.max_nodes, self.max_nodes), dtype=np.float32)

        # Seed nodes
        for i in range(seed_nodes):
            z = np.random.randn(self.node_dim).astype(np.float32)
            if context is not None:
                ctx = context[:self.node_dim] if len(context) >= self.node_dim else np.pad(context, (0, self.node_dim - len(context)))
                z = z + 0.3 * ctx
            feat = np.tanh(self.W_node @ z + self.b_node)
            features.append(feat)

        # Connect seed nodes
        for i in range(seed_nodes):
            for j in range(i + 1, seed_nodes):
                score = float(features[i] @ self.W_edge @ features[j])
                prob = 1.0 / (1.0 + np.exp(-score))
                if prob > 0.3:
                    adj[i, j] = adj[j, i] = 1.0

        # Autoregressive generation
        n = seed_nodes
        while n < self.max_nodes:
            # Aggregate context from existing nodes
            ctx = np.mean(features, axis=0) if features else np.zeros(self.node_dim, dtype=np.float32)
            ctx_proj = np.tanh(self.W_ctx @ ctx)

            # Check stop condition
            stop_logit = float(self.W_stop @ ctx_proj + self.b_stop)
            stop_prob = 1.0 / (1.0 + np.exp(-stop_logit))
            if np.random.random() < stop_prob and n > seed_nodes + 1:
                break

            # Generate new node
            z = np.random.randn(self.node_dim).astype(np.float32) * 0.5
            new_feat = np.tanh(self.W_node @ (z + ctx_proj) + self.b_node)
            features.append(new_feat)

            # Predict edges to existing nodes
            for j in range(n):
                score = float(new_feat @ self.W_edge @ features[j])
                prob = 1.0 / (1.0 + np.exp(-score))
                if prob > self.edge_threshold:
                    adj[n, j] = adj[j, n] = 1.0

            n += 1

        # Pad features to max_nodes
        feat_matrix = np.zeros((self.max_nodes, self.node_dim), dtype=np.float32)
        for i, f in enumerate(features):
            feat_matrix[i] = f

        self._n_generated += 1
        return adj[:n, :n], feat_matrix[:n]

    def predict_node_types(self, features: np.ndarray) -> np.ndarray:
        """Predict node types for generated features."""
        logits = features @ self.W_type.T
        exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return exp / exp.sum(axis=-1, keepdims=True)

    def fit(
        self,
        graphs: List[Tuple[np.ndarray, np.ndarray]],
        epochs: int = 50,
        lr: float = 0.001,
    ):
        """Train on real graphs via maximum likelihood."""
        for epoch in range(epochs):
            total_loss = 0.0
            for adj, features in graphs:
                n = len(features)
                for i in range(1, n):
                    # Predict edges from node i to 0..i-1
                    for j in range(i):
                        score = float(features[i] @ self.W_edge @ features[j])
                        pred = 1.0 / (1.0 + np.exp(-score))
                        target = adj[i, j]
                        # Binary cross-entropy gradient
                        grad = (pred - target)
                        self.W_edge -= lr * grad * np.outer(features[i], features[j])
                        total_loss += -target * np.log(pred + 1e-8) - (1 - target) * np.log(1 - pred + 1e-8)

            if epoch % 10 == 0:
                logger.debug(f"Graph gen epoch {epoch}: loss={total_loss:.4f}")

    def get_stats(self) -> Dict[str, float]:
        return {
            "n_generated": self._n_generated,
            "edge_weight_norm": float(np.linalg.norm(self.W_edge)),
        }

    def save(self, path: str):
        np.savez(path, W_node=self.W_node, b_node=self.b_node,
                 W_edge=self.W_edge, W_stop=self.W_stop, b_stop=self.b_stop,
                 W_type=self.W_type, W_ctx=self.W_ctx)

    def load(self, path: str):
        d = np.load(path)
        self.W_node, self.b_node = d["W_node"], d["b_node"]
        self.W_edge = d["W_edge"]
        self.W_stop, self.b_stop = d["W_stop"], d["b_stop"]
        self.W_type, self.W_ctx = d["W_type"], d["W_ctx"]
