"""
VEXT Brain - Knowledge Graph Embeddings (#19)

TransE/DistMult embeddings for the VEXT knowledge graph
(techniques, tools, vulnerabilities, targets, relationships).

Integrates with: technique_graph_gnn.py — enriches node features.

Usage:
    kge = KGEmbeddings(n_entities=200, n_relations=10, dim=64)
    kge.fit(triples)  # (head, relation, tail)
    emb = kge.get_entity_embedding(entity_id=42)
    score = kge.score_triple(h=3, r=1, t=7)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class KGEmbeddings:
    """
    Knowledge graph embedding with TransE + DistMult scoring.

    TransE: score(h, r, t) = -||h + r - t||
    DistMult: score(h, r, t) = <h, r, t> (element-wise product + sum)

    Combined scoring for robustness.
    """

    def __init__(
        self,
        n_entities: int = 200,
        n_relations: int = 10,
        dim: int = 64,
        lr: float = 0.01,
        margin: float = 1.0,
        scoring: str = "combined",
    ):
        self.n_entities = n_entities
        self.n_relations = n_relations
        self.dim = dim
        self.lr = lr
        self.margin = margin
        self.scoring = scoring  # "transe", "distmult", "combined"

        # Entity and relation embeddings
        self.entity_emb = np.random.randn(n_entities, dim).astype(np.float32) * 0.1
        self.relation_emb = np.random.randn(n_relations, dim).astype(np.float32) * 0.1

        # Normalize entity embeddings
        norms = np.linalg.norm(self.entity_emb, axis=1, keepdims=True)
        self.entity_emb /= np.maximum(norms, 1e-8)

        self._n_updates = 0
        self._fitted = False

    def score_triple(self, h: int, r: int, t: int) -> float:
        """Score a (head, relation, tail) triple. Higher = more plausible."""
        if h >= self.n_entities or t >= self.n_entities or r >= self.n_relations:
            return -float("inf")

        he = self.entity_emb[h]
        re = self.relation_emb[r]
        te = self.entity_emb[t]

        if self.scoring == "transe":
            return -float(np.linalg.norm(he + re - te))
        elif self.scoring == "distmult":
            return float(np.sum(he * re * te))
        else:  # combined
            transe = -float(np.linalg.norm(he + re - te))
            distmult = float(np.sum(he * re * te))
            return 0.5 * transe + 0.5 * distmult

    def score_batch(
        self, heads: np.ndarray, relations: np.ndarray, tails: np.ndarray
    ) -> np.ndarray:
        """Score a batch of triples."""
        scores = np.zeros(len(heads), dtype=np.float32)
        for i in range(len(heads)):
            scores[i] = self.score_triple(int(heads[i]), int(relations[i]), int(tails[i]))
        return scores

    def fit(
        self,
        triples: List[Tuple[int, int, int]],
        n_epochs: int = 100,
        negative_ratio: int = 5,
    ) -> Dict[str, float]:
        """
        Train KG embeddings using margin-based ranking loss.

        Args:
            triples: List of (head, relation, tail) tuples.
            n_epochs: Training epochs.
            negative_ratio: Negative samples per positive.
        """
        if not triples:
            return {"loss": 0.0}

        best_loss = float("inf")
        all_entities = list(range(self.n_entities))

        for epoch in range(n_epochs):
            np.random.shuffle(triples)
            total_loss = 0.0

            for h, r, t in triples:
                if h >= self.n_entities or t >= self.n_entities or r >= self.n_relations:
                    continue

                pos_score = self.score_triple(h, r, t)

                for _ in range(negative_ratio):
                    # Corrupt head or tail
                    if np.random.random() < 0.5:
                        neg_h = np.random.randint(0, self.n_entities)
                        neg_score = self.score_triple(neg_h, r, t)
                        neg_entity_idx = neg_h
                        is_head = True
                    else:
                        neg_t = np.random.randint(0, self.n_entities)
                        neg_score = self.score_triple(h, r, neg_t)
                        neg_entity_idx = neg_t
                        is_head = False

                    # Margin ranking loss: max(0, margin - pos + neg)
                    loss = max(0, self.margin + neg_score - pos_score)
                    total_loss += loss

                    if loss > 0:
                        # Gradient updates
                        he = self.entity_emb[h]
                        re = self.relation_emb[r]
                        te = self.entity_emb[t]

                        if self.scoring in ("transe", "combined"):
                            # TransE gradient: d/d_h ||h+r-t|| = (h+r-t)/||h+r-t||
                            diff = he + re - te
                            norm = np.linalg.norm(diff) + 1e-8
                            grad = diff / norm

                            # Push positive closer
                            self.entity_emb[h] -= self.lr * grad
                            self.entity_emb[t] += self.lr * grad
                            self.relation_emb[r] -= self.lr * grad

                            # Push negative apart
                            if is_head:
                                neg_diff = self.entity_emb[neg_entity_idx] + re - te
                                neg_grad = neg_diff / (np.linalg.norm(neg_diff) + 1e-8)
                                self.entity_emb[neg_entity_idx] += self.lr * neg_grad
                            else:
                                neg_diff = he + re - self.entity_emb[neg_entity_idx]
                                neg_grad = neg_diff / (np.linalg.norm(neg_diff) + 1e-8)
                                self.entity_emb[neg_entity_idx] -= self.lr * neg_grad

                        if self.scoring in ("distmult", "combined"):
                            # DistMult gradient
                            scale = self.lr * 0.5 if self.scoring == "combined" else self.lr
                            self.entity_emb[h] += scale * re * te
                            self.relation_emb[r] += scale * he * te
                            self.entity_emb[t] += scale * he * re

            # Normalize embeddings
            norms = np.linalg.norm(self.entity_emb, axis=1, keepdims=True)
            self.entity_emb /= np.maximum(norms, 1e-8)

            avg_loss = total_loss / max(len(triples) * negative_ratio, 1)
            if avg_loss < best_loss:
                best_loss = avg_loss

            self._n_updates += 1

        self._fitted = True
        logger.info(f"KGE fit: {len(triples)} triples, loss={best_loss:.4f}")
        return {"loss": best_loss, "n_triples": len(triples)}

    def get_entity_embedding(self, entity_id: int) -> np.ndarray:
        """Get embedding for an entity."""
        if entity_id >= self.n_entities:
            return np.zeros(self.dim, dtype=np.float32)
        return self.entity_emb[entity_id].copy()

    def get_relation_embedding(self, relation_id: int) -> np.ndarray:
        """Get embedding for a relation."""
        if relation_id >= self.n_relations:
            return np.zeros(self.dim, dtype=np.float32)
        return self.relation_emb[relation_id].copy()

    def find_similar_entities(
        self, entity_id: int, k: int = 5
    ) -> List[Tuple[int, float]]:
        """Find K nearest entities by embedding distance."""
        if entity_id >= self.n_entities:
            return []

        query = self.entity_emb[entity_id]
        sims = self.entity_emb @ query
        sims[entity_id] = -float("inf")  # exclude self

        top_k = np.argsort(sims)[-k:][::-1]
        return [(int(idx), float(sims[idx])) for idx in top_k]

    def predict_tail(
        self, head: int, relation: int, k: int = 5
    ) -> List[Tuple[int, float]]:
        """Predict top-K tail entities for (head, relation, ?)."""
        scores = np.array([
            self.score_triple(head, relation, t)
            for t in range(self.n_entities)
        ])
        top_k = np.argsort(scores)[-k:][::-1]
        return [(int(idx), float(scores[idx])) for idx in top_k]

    def get_stats(self) -> Dict[str, float]:
        return {
            "n_updates": self._n_updates,
            "fitted": float(self._fitted),
            "entity_norm_mean": float(np.mean(np.linalg.norm(self.entity_emb, axis=1))),
            "relation_norm_mean": float(np.mean(np.linalg.norm(self.relation_emb, axis=1))),
        }

    def save(self, path: str):
        np.savez(path, entity_emb=self.entity_emb, relation_emb=self.relation_emb)

    def load(self, path: str):
        d = np.load(path)
        self.entity_emb = d["entity_emb"]
        self.relation_emb = d["relation_emb"]
        self._fitted = True
