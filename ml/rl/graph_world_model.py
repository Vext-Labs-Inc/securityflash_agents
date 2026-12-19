"""
VEXT Brain - Graph World Model (#24)

World model operating on graph-structured state representations.
Predicts next-state graph given current graph + action.

Depends on: #9 (world_model.py) for base dynamics.
Integrates with: world_model.py — graph-structured predictions.

Usage:
    gwm = GraphWorldModel(node_dim=64, action_dim=50)
    next_feat, next_adj = gwm.predict(node_features, adj, action)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class GraphWorldModel:
    """
    Graph-structured world model for attack path dynamics.

    Predicts how the attack graph evolves after taking an action:
    node features change, edges can be added/removed, new nodes appear.
    """

    def __init__(
        self,
        node_dim: int = 64,
        action_dim: int = 50,
        max_nodes: int = 50,
    ):
        self.node_dim = node_dim
        self.action_dim = action_dim
        self.max_nodes = max_nodes

        s_n = np.sqrt(2.0 / node_dim)
        s_a = np.sqrt(2.0 / (node_dim + action_dim))

        # Node update network
        self.W_update = np.random.randn(node_dim, node_dim + action_dim).astype(np.float32) * s_a
        self.b_update = np.zeros(node_dim, dtype=np.float32)

        # Message passing for graph context
        self.W_msg = np.random.randn(node_dim, node_dim).astype(np.float32) * s_n
        self.W_agg = np.random.randn(node_dim, 2 * node_dim).astype(np.float32) * np.sqrt(2.0 / (2 * node_dim))

        # Edge evolution predictor
        self.W_edge_ev = np.random.randn(node_dim, node_dim).astype(np.float32) * s_n

        # New node predictor
        self.W_new_node = np.random.randn(node_dim, node_dim + action_dim).astype(np.float32) * s_a
        self.b_new_node = np.zeros(node_dim, dtype=np.float32)
        self.W_spawn = np.random.randn(1, node_dim + action_dim).astype(np.float32) * s_a

        # Reward predictor
        self.W_reward = np.random.randn(1, node_dim).astype(np.float32) * s_n
        self.b_reward = np.zeros(1, dtype=np.float32)

        self._n_predictions = 0

    def predict(
        self,
        node_features: np.ndarray,
        adj: np.ndarray,
        action: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Predict next graph state.

        Returns:
            (next_features, next_adj, predicted_reward)
        """
        n = len(node_features)
        action_broadcast = np.tile(action[:self.action_dim], (n, 1)) if len(action) >= self.action_dim else np.tile(np.pad(action, (0, self.action_dim - len(action))), (n, 1))

        # Message passing
        messages = np.zeros_like(node_features)
        for i in range(n):
            neighbors = np.where(adj[i, :n] > 0)[0]
            if len(neighbors) > 0:
                msg = np.mean(node_features[neighbors], axis=0)
                messages[i] = np.tanh(self.W_msg @ msg)

        # Node updates
        next_features = np.zeros_like(node_features)
        for i in range(n):
            combined = np.concatenate([node_features[i], messages[i]])
            aggregated = np.tanh(self.W_agg @ combined)
            with_action = np.concatenate([aggregated, action_broadcast[i]])
            next_features[i] = np.tanh(self.W_update @ with_action + self.b_update)

        # Edge evolution
        next_adj = adj.copy()
        for i in range(n):
            for j in range(i + 1, n):
                score = float(next_features[i] @ self.W_edge_ev @ next_features[j])
                prob = 1.0 / (1.0 + np.exp(-np.clip(score, -20, 20)))
                next_adj[i, j] = next_adj[j, i] = float(prob > 0.5)

        # Check for new node spawn
        graph_ctx = np.mean(next_features[:n], axis=0)
        act_vec = action[:self.action_dim] if len(action) >= self.action_dim else np.pad(action, (0, self.action_dim - len(action)))
        spawn_input = np.concatenate([graph_ctx, act_vec])
        spawn_logit = float(self.W_spawn @ spawn_input)
        spawn_prob = 1.0 / (1.0 + np.exp(-np.clip(spawn_logit, -20, 20)))

        if spawn_prob > 0.5 and n < self.max_nodes:
            new_feat = np.tanh(self.W_new_node @ spawn_input + self.b_new_node)
            next_features = np.vstack([next_features, new_feat.reshape(1, -1)])
            # Extend adjacency
            new_adj = np.zeros((n + 1, n + 1), dtype=np.float32)
            new_adj[:n, :n] = next_adj[:n, :n]
            for j in range(n):
                score = float(new_feat @ self.W_edge_ev @ next_features[j])
                prob = 1.0 / (1.0 + np.exp(-np.clip(score, -20, 20)))
                new_adj[n, j] = new_adj[j, n] = float(prob > 0.5)
            next_adj = new_adj

        # Predicted reward
        reward = float(self.W_reward @ graph_ctx + self.b_reward)

        self._n_predictions += 1
        return next_features, next_adj, reward

    def dream(
        self,
        node_features: np.ndarray,
        adj: np.ndarray,
        action_sequence: np.ndarray,
    ) -> List[Tuple[np.ndarray, np.ndarray, float]]:
        """Roll out multiple steps in imagination."""
        trajectory = []
        feat, a = node_features.copy(), adj.copy()
        for action in action_sequence:
            feat, a, r = self.predict(feat, a, action)
            trajectory.append((feat.copy(), a.copy(), r))
        return trajectory

    def fit(
        self,
        transitions: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]],
        epochs: int = 50,
        lr: float = 0.001,
    ):
        """Train on (features, adj, action, next_features, next_adj, reward) tuples."""
        for epoch in range(epochs):
            total_loss = 0.0
            for feat, adj, action, next_feat, next_adj, reward in transitions:
                pred_feat, pred_adj, pred_r = self.predict(feat, adj, action)
                n = min(len(pred_feat), len(next_feat))
                feat_loss = float(np.mean((pred_feat[:n] - next_feat[:n]) ** 2))
                reward_loss = (pred_r - reward) ** 2

                # Gradient on reward predictor
                graph_ctx = np.mean(pred_feat[:n], axis=0)
                grad_r = 2.0 * (pred_r - reward)
                self.W_reward -= lr * grad_r * graph_ctx.reshape(1, -1)
                self.b_reward -= lr * grad_r

                total_loss += feat_loss + reward_loss

            if epoch % 10 == 0:
                logger.debug(f"GraphWorldModel epoch {epoch}: loss={total_loss:.4f}")

    def get_stats(self) -> Dict[str, float]:
        return {
            "n_predictions": self._n_predictions,
            "update_weight_norm": float(np.linalg.norm(self.W_update)),
        }

    def save(self, path: str):
        np.savez(path, W_update=self.W_update, b_update=self.b_update,
                 W_msg=self.W_msg, W_agg=self.W_agg, W_edge_ev=self.W_edge_ev,
                 W_new_node=self.W_new_node, b_new_node=self.b_new_node,
                 W_spawn=self.W_spawn, W_reward=self.W_reward, b_reward=self.b_reward)

    def load(self, path: str):
        d = np.load(path)
        self.W_update, self.b_update = d["W_update"], d["b_update"]
        self.W_msg, self.W_agg = d["W_msg"], d["W_agg"]
        self.W_edge_ev = d["W_edge_ev"]
        self.W_new_node, self.b_new_node = d["W_new_node"], d["b_new_node"]
        self.W_spawn = d["W_spawn"]
        self.W_reward, self.b_reward = d["W_reward"], d["b_reward"]
