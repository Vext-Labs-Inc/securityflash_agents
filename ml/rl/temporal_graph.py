"""
VEXT Brain - Temporal GNN (#18)

Temporal graph neural network that captures time-evolving
patterns in the attack graph. Uses time-aware message passing
with temporal encoding of edge timestamps.

Integrates with: technique_graph_gnn.py — temporal graph backend.

Usage:
    tgnn = TemporalGNN(node_dim=64, time_dim=16)
    tgnn.add_event(src=3, dst=5, timestamp=100, features=feat)
    embeddings = tgnn.get_node_embeddings(current_time=200)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class TemporalEvent:
    """A timestamped edge event in the temporal graph."""
    __slots__ = ["src", "dst", "timestamp", "features"]

    def __init__(self, src: int, dst: int, timestamp: float, features: Optional[np.ndarray] = None):
        self.src = src
        self.dst = dst
        self.timestamp = timestamp
        self.features = features


class TemporalGNN:
    """
    Temporal Graph Neural Network with time-aware attention.

    Maintains a stream of timestamped events and computes
    node embeddings that capture temporal patterns.
    """

    def __init__(
        self,
        node_dim: int = 64,
        hidden_dim: int = 128,
        output_dim: int = 64,
        time_dim: int = 16,
        max_events: int = 5000,
        lr: float = 1e-3,
    ):
        self.node_dim = node_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.time_dim = time_dim
        self.max_events = max_events
        self.lr = lr

        # Event stream
        self._events: List[TemporalEvent] = []
        self._node_features: Dict[int, np.ndarray] = {}

        # Time encoding
        self._time_freqs = np.random.randn(time_dim // 2).astype(np.float32) * 0.01

        # Temporal attention: (node + time + edge_feat) → attention score
        msg_in = node_dim + time_dim
        s = np.sqrt(2.0 / msg_in)
        self.W_msg = np.random.randn(hidden_dim, msg_in).astype(np.float32) * s
        self.b_msg = np.zeros(hidden_dim, dtype=np.float32)

        self.W_attn = np.random.randn(1, hidden_dim).astype(np.float32) * 0.1
        self.b_attn = np.zeros(1, dtype=np.float32)

        # Node update GRU-like: (old_emb, aggregated_msg) → new_emb
        sh = np.sqrt(2.0 / hidden_dim)
        self.W_update = np.random.randn(output_dim, hidden_dim + output_dim).astype(np.float32) * np.sqrt(2.0 / (hidden_dim + output_dim))
        self.b_update = np.zeros(output_dim, dtype=np.float32)

        # Gate
        self.W_gate = np.random.randn(output_dim, hidden_dim + output_dim).astype(np.float32) * 0.1
        self.b_gate = np.zeros(output_dim, dtype=np.float32)

        # Node embeddings cache
        self._embeddings: Dict[int, np.ndarray] = {}
        self._n_updates = 0

    def _encode_time(self, dt: float) -> np.ndarray:
        """Encode time delta with sinusoidal features."""
        phases = dt * self._time_freqs
        return np.concatenate([np.sin(phases), np.cos(phases)]).astype(np.float32)

    def set_node_features(self, node_id: int, features: np.ndarray):
        """Set features for a node."""
        self._node_features[node_id] = features.astype(np.float32)[:self.node_dim]
        if node_id not in self._embeddings:
            self._embeddings[node_id] = np.zeros(self.output_dim, dtype=np.float32)

    def add_event(
        self, src: int, dst: int, timestamp: float,
        features: Optional[np.ndarray] = None
    ):
        """Add a temporal event (edge with timestamp)."""
        event = TemporalEvent(src, dst, timestamp, features)
        self._events.append(event)

        # Prune old events
        if len(self._events) > self.max_events:
            self._events = self._events[-self.max_events:]

        # Initialize nodes
        for nid in [src, dst]:
            if nid not in self._embeddings:
                self._embeddings[nid] = np.zeros(self.output_dim, dtype=np.float32)
            if nid not in self._node_features:
                self._node_features[nid] = np.zeros(self.node_dim, dtype=np.float32)

    def get_node_embeddings(
        self, current_time: float, lookback: int = 100
    ) -> Dict[int, np.ndarray]:
        """
        Compute temporal node embeddings at current_time.

        Uses recent events within lookback window.
        """
        # Get recent events
        recent = [e for e in self._events[-lookback:] if e.timestamp <= current_time]

        if not recent:
            return dict(self._embeddings)

        # Aggregate temporal messages per node
        node_messages: Dict[int, List[Tuple[np.ndarray, float]]] = {}

        for event in recent:
            dt = current_time - event.timestamp
            time_enc = self._encode_time(dt)

            # Source node sends message to destination
            src_feat = self._node_features.get(event.src, np.zeros(self.node_dim))
            if len(src_feat) < self.node_dim:
                src_feat = np.pad(src_feat, (0, self.node_dim - len(src_feat)))

            msg_input = np.concatenate([src_feat[:self.node_dim], time_enc])
            msg = np.maximum(0, self.W_msg @ msg_input + self.b_msg)

            # Attention score (time-decay)
            attn = float(self.W_attn @ msg + self.b_attn) - 0.01 * dt

            if event.dst not in node_messages:
                node_messages[event.dst] = []
            node_messages[event.dst].append((msg, attn))

        # Update embeddings
        for nid, messages in node_messages.items():
            if not messages:
                continue

            # Softmax attention
            attns = np.array([a for _, a in messages], dtype=np.float32)
            attns = attns - attns.max()
            weights = np.exp(attns)
            weights /= weights.sum() + 1e-8

            # Weighted message aggregation
            agg = sum(w * m for (m, _), w in zip(messages, weights))

            # GRU-style update
            old_emb = self._embeddings.get(nid, np.zeros(self.output_dim))
            combined = np.concatenate([agg, old_emb])

            # Gate
            gate = 1.0 / (1.0 + np.exp(-(self.W_gate @ combined + self.b_gate)))

            # Candidate
            candidate = np.tanh(self.W_update @ combined + self.b_update)

            # Update
            self._embeddings[nid] = gate * candidate + (1 - gate) * old_emb

        return dict(self._embeddings)

    def get_embedding(self, node_id: int) -> np.ndarray:
        """Get embedding for a specific node."""
        return self._embeddings.get(node_id, np.zeros(self.output_dim, dtype=np.float32))

    def get_temporal_pattern(self, node_id: int, window: int = 50) -> np.ndarray:
        """Get temporal activity pattern for a node."""
        events = [e for e in self._events[-window:] if e.dst == node_id or e.src == node_id]
        if not events:
            return np.zeros(4, dtype=np.float32)

        timestamps = [e.timestamp for e in events]
        if len(timestamps) < 2:
            return np.array([len(events), 0, 0, 0], dtype=np.float32)

        intervals = np.diff(timestamps)
        return np.array([
            len(events),
            float(np.mean(intervals)),
            float(np.std(intervals)),
            float(timestamps[-1] - timestamps[0]),
        ], dtype=np.float32)

    def get_stats(self) -> Dict[str, float]:
        return {
            "n_events": len(self._events),
            "n_nodes": len(self._embeddings),
            "n_updates": self._n_updates,
        }

    def save(self, path: str):
        data = {
            "time_freqs": self._time_freqs,
            "W_msg": self.W_msg, "b_msg": self.b_msg,
            "W_attn": self.W_attn, "b_attn": self.b_attn,
            "W_update": self.W_update, "b_update": self.b_update,
            "W_gate": self.W_gate, "b_gate": self.b_gate,
        }
        np.savez(path, **data)

    def load(self, path: str):
        d = np.load(path)
        self._time_freqs = d["time_freqs"]
        self.W_msg, self.b_msg = d["W_msg"], d["b_msg"]
        self.W_attn, self.b_attn = d["W_attn"], d["b_attn"]
        self.W_update, self.b_update = d["W_update"], d["b_update"]
        self.W_gate, self.b_gate = d["W_gate"], d["b_gate"]
