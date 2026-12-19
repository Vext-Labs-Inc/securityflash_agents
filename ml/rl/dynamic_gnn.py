"""
VEXT Brain - Dynamic GNN (#16)

Evolving graph neural network that handles temporal changes
in the attack graph. As the pentest progresses, nodes/edges
are added (new targets discovered, new paths found).

Integrates with: technique_graph_gnn.py — dynamic graph backend.

Usage:
    dgnn = DynamicGNN(node_dim=64)
    dgnn.add_node(node_id=5, features=feat_vec)
    dgnn.add_edge(src=3, dst=5)
    embeddings = dgnn.forward()
"""

import logging
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class DynamicGNN:
    """
    Dynamic graph neural network with incremental updates.

    Maintains an evolving graph and recomputes embeddings
    efficiently when nodes/edges change. Uses temporal
    encoding to distinguish when nodes were added.
    """

    def __init__(
        self,
        node_dim: int = 64,
        hidden_dim: int = 128,
        output_dim: int = 64,
        time_dim: int = 16,
        lr: float = 1e-3,
        max_nodes: int = 500,
    ):
        self.node_dim = node_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.time_dim = time_dim
        self.lr = lr
        self.max_nodes = max_nodes

        # Node storage
        self._node_features: Dict[int, np.ndarray] = {}
        self._adjacency: Dict[int, Set[int]] = {}
        self._node_times: Dict[int, int] = {}
        self._current_time = 0

        # GNN parameters
        total_in = node_dim + time_dim
        s = np.sqrt(2.0 / total_in)
        self.W_msg = np.random.randn(hidden_dim, total_in).astype(np.float32) * s
        self.b_msg = np.zeros(hidden_dim, dtype=np.float32)
        self.W_self = np.random.randn(hidden_dim, total_in).astype(np.float32) * s
        self.b_self = np.zeros(hidden_dim, dtype=np.float32)

        # Temporal attention
        self.W_time_attn = np.random.randn(1, hidden_dim).astype(np.float32) * 0.1

        # Output layer
        sh = np.sqrt(2.0 / hidden_dim)
        self.W_out = np.random.randn(output_dim, hidden_dim).astype(np.float32) * sh
        self.b_out = np.zeros(output_dim, dtype=np.float32)

        # Time encoding (sinusoidal)
        self._time_freqs = np.random.randn(time_dim // 2).astype(np.float32) * 0.1

        self._cached_embeddings: Optional[Dict[int, np.ndarray]] = None
        self._dirty = True
        self._n_updates = 0

    def _encode_time(self, t: int) -> np.ndarray:
        """Sinusoidal time encoding."""
        phases = t * self._time_freqs
        return np.concatenate([np.sin(phases), np.cos(phases)]).astype(np.float32)

    def add_node(self, node_id: int, features: np.ndarray):
        """Add a node to the dynamic graph."""
        self._node_features[node_id] = features.astype(np.float32)
        if node_id not in self._adjacency:
            self._adjacency[node_id] = set()
        self._node_times[node_id] = self._current_time
        self._dirty = True

    def add_edge(self, src: int, dst: int):
        """Add a directed edge."""
        if src not in self._adjacency:
            self._adjacency[src] = set()
        if dst not in self._adjacency:
            self._adjacency[dst] = set()
        self._adjacency[src].add(dst)
        self._dirty = True

    def remove_node(self, node_id: int):
        """Remove a node and its edges."""
        self._node_features.pop(node_id, None)
        self._node_times.pop(node_id, None)
        self._adjacency.pop(node_id, None)
        for neighbors in self._adjacency.values():
            neighbors.discard(node_id)
        self._dirty = True

    def step_time(self):
        """Advance the temporal clock."""
        self._current_time += 1

    def forward(self) -> Dict[int, np.ndarray]:
        """
        Compute embeddings for all nodes in the dynamic graph.

        Returns:
            {node_id: (output_dim,)} embeddings.
        """
        if not self._dirty and self._cached_embeddings is not None:
            return self._cached_embeddings

        nodes = sorted(self._node_features.keys())
        if not nodes:
            self._cached_embeddings = {}
            self._dirty = False
            return {}

        # Build augmented features (node_feat + time_encoding)
        augmented = {}
        for nid in nodes:
            feat = self._node_features[nid]
            # Pad or truncate to node_dim
            if len(feat) < self.node_dim:
                feat = np.pad(feat, (0, self.node_dim - len(feat)))
            else:
                feat = feat[:self.node_dim]
            t_enc = self._encode_time(self._node_times.get(nid, 0))
            augmented[nid] = np.concatenate([feat, t_enc])

        # Message passing with temporal attention
        embeddings = {}
        for nid in nodes:
            # Self transform
            h_self = np.maximum(0, self.W_self @ augmented[nid] + self.b_self)

            # Neighbor aggregation
            neighbors = self._adjacency.get(nid, set())
            if neighbors:
                msgs = []
                time_weights = []
                for nb in neighbors:
                    if nb in augmented:
                        msg = np.maximum(0, self.W_msg @ augmented[nb] + self.b_msg)
                        msgs.append(msg)
                        # Temporal attention: recent neighbors get more weight
                        dt = self._current_time - self._node_times.get(nb, 0)
                        tw = float(self.W_time_attn @ msg) - 0.01 * dt
                        time_weights.append(tw)

                if msgs:
                    # Softmax attention
                    tw_arr = np.array(time_weights, dtype=np.float32)
                    tw_arr = tw_arr - tw_arr.max()
                    attn = np.exp(tw_arr)
                    attn /= attn.sum() + 1e-8

                    h_neigh = sum(a * m for a, m in zip(attn, msgs))
                    h = h_self + h_neigh
                else:
                    h = h_self
            else:
                h = h_self

            # Output projection
            out = self.W_out @ h + self.b_out
            embeddings[nid] = out

        self._cached_embeddings = embeddings
        self._dirty = False
        return embeddings

    def get_embedding(self, node_id: int) -> Optional[np.ndarray]:
        """Get embedding for a specific node."""
        embeddings = self.forward()
        return embeddings.get(node_id)

    def get_graph_embedding(self) -> np.ndarray:
        """Mean-pool all node embeddings to get graph-level embedding."""
        embeddings = self.forward()
        if not embeddings:
            return np.zeros(self.output_dim, dtype=np.float32)
        return np.mean(list(embeddings.values()), axis=0)

    def get_recently_added(self, lookback: int = 5) -> List[int]:
        """Get node IDs added in the last `lookback` time steps."""
        threshold = self._current_time - lookback
        return [
            nid for nid, t in self._node_times.items()
            if t >= threshold
        ]

    def get_stats(self) -> Dict[str, float]:
        return {
            "n_nodes": len(self._node_features),
            "n_edges": sum(len(nb) for nb in self._adjacency.values()),
            "current_time": self._current_time,
            "n_updates": self._n_updates,
            "W_msg_norm": float(np.linalg.norm(self.W_msg)),
        }

    def save(self, path: str):
        data = {
            "W_msg": self.W_msg, "b_msg": self.b_msg,
            "W_self": self.W_self, "b_self": self.b_self,
            "W_time_attn": self.W_time_attn,
            "W_out": self.W_out, "b_out": self.b_out,
            "time_freqs": self._time_freqs,
        }
        np.savez(path, **data)

    def load(self, path: str):
        d = np.load(path)
        self.W_msg, self.b_msg = d["W_msg"], d["b_msg"]
        self.W_self, self.b_self = d["W_self"], d["b_self"]
        self.W_time_attn = d["W_time_attn"]
        self.W_out, self.b_out = d["W_out"], d["b_out"]
        self._time_freqs = d["time_freqs"]
        self._dirty = True
