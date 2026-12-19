"""
VEXT Brain - Graph Dataset

Loads technique graphs from the database into batched format for
training the TechniqueGraphGNN.

Training objectives:
  1. Node classification: predict success/failure before execution
  2. Link prediction: predict which adaptations will succeed
  3. Contrastive: similar endpoint contexts should have similar embeddings

Data source: technique_nodes + technique_edges tables in production DB.
Each completed run produces one graph with ~50-200 nodes.
"""

import logging
import random
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from ml.rl.technique_graph_gnn import (
    TechniqueGraphData,
    GraphNode,
    GraphEdge,
    build_graph_tensors,
    encode_node_features,
    get_endpoint_assignments,
    NODE_FEATURE_DIM,
    EDGE_FEATURE_DIM,
    GNN_OUTPUT_DIM,
)

logger = logging.getLogger(__name__)


# ── Graph-Level Dataset ──────────────────────────────────────────────────────

@dataclass
class GraphSample:
    """A single graph sample ready for GNN training."""
    node_features: torch.Tensor        # (num_nodes, NODE_FEATURE_DIM)
    edge_index: torch.Tensor           # (2, num_edges)
    edge_features: torch.Tensor        # (num_edges, EDGE_FEATURE_DIM)
    success_labels: torch.Tensor       # (num_nodes,) binary
    validation_labels: torch.Tensor    # (num_nodes,) — 1=validated, 0=FP, -1=unknown
    endpoint_assignments: Dict[str, List[int]]
    run_id: str = ""
    num_nodes: int = 0
    num_edges: int = 0


class GraphDataset(Dataset):
    """
    Dataset of technique graphs for GNN training.

    Each item is one run's complete technique graph with node-level labels
    for success prediction and validation outcome prediction.

    Usage:
        graphs = load_graphs_from_db(db_adapter)
        dataset = GraphDataset(graphs)
        loader = DataLoader(dataset, batch_size=1, collate_fn=graph_collate)
    """

    def __init__(self, graphs: List[TechniqueGraphData], min_nodes: int = 3):
        self.samples: List[GraphSample] = []

        for graph in graphs:
            if len(graph.nodes) < min_nodes:
                continue

            node_feats, edge_index, edge_feats, node_id_to_idx = build_graph_tensors(graph)
            endpoint_assignments = get_endpoint_assignments(graph, node_id_to_idx)

            # Build labels
            success_labels = torch.tensor(
                [1.0 if n.success else 0.0 for n in graph.nodes],
                dtype=torch.float32,
            )

            # Validation labels: 1=validated, 0=false_positive, -1=unknown
            val_labels = []
            for n in graph.nodes:
                if n.validation_outcome == "VALIDATED":
                    val_labels.append(1.0)
                elif n.validation_outcome == "FALSE_POSITIVE":
                    val_labels.append(0.0)
                else:
                    val_labels.append(-1.0)
            validation_labels = torch.tensor(val_labels, dtype=torch.float32)

            sample = GraphSample(
                node_features=node_feats,
                edge_index=edge_index,
                edge_features=edge_feats,
                success_labels=success_labels,
                validation_labels=validation_labels,
                endpoint_assignments=endpoint_assignments,
                run_id=graph.run_id or "",
                num_nodes=len(graph.nodes),
                num_edges=len(graph.edges),
            )
            self.samples.append(sample)

        logger.info(
            "GraphDataset: %d graphs (%d total nodes, %d total edges)",
            len(self.samples),
            sum(s.num_nodes for s in self.samples),
            sum(s.num_edges for s in self.samples),
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> GraphSample:
        return self.samples[idx]


def graph_collate(batch: List[GraphSample]) -> GraphSample:
    """
    Collate function for batching graphs.

    Since graphs have variable sizes, we merge them into one large graph
    with offset node indices (standard graph batching approach).
    """
    if len(batch) == 1:
        return batch[0]

    all_node_feats = []
    all_edge_src = []
    all_edge_dst = []
    all_edge_feats = []
    all_success = []
    all_validation = []
    merged_endpoints: Dict[str, List[int]] = {}

    node_offset = 0

    for sample in batch:
        all_node_feats.append(sample.node_features)
        all_success.append(sample.success_labels)
        all_validation.append(sample.validation_labels)

        if sample.edge_index.size(1) > 0:
            all_edge_src.append(sample.edge_index[0] + node_offset)
            all_edge_dst.append(sample.edge_index[1] + node_offset)
            all_edge_feats.append(sample.edge_features)

        # Offset endpoint assignments
        for ep, indices in sample.endpoint_assignments.items():
            key = f"{sample.run_id}:{ep}"
            merged_endpoints[key] = [i + node_offset for i in indices]

        node_offset += sample.num_nodes

    merged = GraphSample(
        node_features=torch.cat(all_node_feats, dim=0),
        edge_index=(
            torch.stack([
                torch.cat(all_edge_src),
                torch.cat(all_edge_dst),
            ])
            if all_edge_src
            else torch.zeros(2, 0, dtype=torch.long)
        ),
        edge_features=(
            torch.cat(all_edge_feats, dim=0)
            if all_edge_feats
            else torch.zeros(0, EDGE_FEATURE_DIM)
        ),
        success_labels=torch.cat(all_success),
        validation_labels=torch.cat(all_validation),
        endpoint_assignments=merged_endpoints,
        run_id="batch",
        num_nodes=node_offset,
        num_edges=sum(s.num_edges for s in batch),
    )

    return merged


# ── Link Prediction Sampling ─────────────────────────────────────────────────

def sample_link_prediction_pairs(
    graph: TechniqueGraphData,
    node_id_to_idx: Dict[str, int],
    neg_ratio: float = 1.0,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sample positive and negative edges for link prediction training.

    Positive edges: actual adaptation edges where the child succeeded.
    Negative edges: random node pairs that don't have edges (or where child failed).

    Args:
        graph: The technique graph.
        node_id_to_idx: Node ID to tensor index mapping.
        neg_ratio: Ratio of negative to positive samples.
        seed: Random seed.

    Returns:
        (src_indices, dst_indices, labels)
        - src_indices: (num_pairs,)
        - dst_indices: (num_pairs,)
        - labels: (num_pairs,) — 1.0 for positive, 0.0 for negative
    """
    rng = random.Random(seed)

    positive_src = []
    positive_dst = []

    edge_set = set()

    for edge in graph.edges:
        if edge.from_id in node_id_to_idx and edge.to_id in node_id_to_idx:
            src = node_id_to_idx[edge.from_id]
            dst = node_id_to_idx[edge.to_id]

            # Check if the destination node succeeded (positive adaptation)
            dst_node = None
            for n in graph.nodes:
                if n.node_id == edge.to_id:
                    dst_node = n
                    break

            if dst_node and dst_node.success:
                positive_src.append(src)
                positive_dst.append(dst)

            edge_set.add((src, dst))

    num_positive = len(positive_src)
    num_negative = int(num_positive * neg_ratio)
    num_nodes = len(graph.nodes)

    # Sample negative edges
    negative_src = []
    negative_dst = []
    attempts = 0

    while len(negative_src) < num_negative and attempts < num_negative * 10:
        s = rng.randint(0, num_nodes - 1)
        d = rng.randint(0, num_nodes - 1)
        if s != d and (s, d) not in edge_set:
            negative_src.append(s)
            negative_dst.append(d)
        attempts += 1

    # Combine
    all_src = positive_src + negative_src
    all_dst = positive_dst + negative_dst
    labels = [1.0] * num_positive + [0.0] * len(negative_src)

    return (
        torch.tensor(all_src, dtype=torch.long),
        torch.tensor(all_dst, dtype=torch.long),
        torch.tensor(labels, dtype=torch.float32),
    )


# ── Database Loading ─────────────────────────────────────────────────────────

def load_graphs_from_db(
    db_adapter,
    min_nodes: int = 3,
    max_graphs: Optional[int] = None,
    min_date=None,
    max_date=None,
) -> List[TechniqueGraphData]:
    """
    Load technique graphs from the database.

    Queries technique_nodes and technique_edges grouped by run_id.

    Args:
        db_adapter: DatabaseAdapter instance.
        min_nodes: Minimum nodes per graph to include.
        max_graphs: Maximum number of graphs to load.
        min_date: Minimum creation date filter.
        max_date: Maximum creation date filter.

    Returns:
        List of TechniqueGraphData objects.
    """
    from ml.rl.technique_graph_gnn import build_graph_from_db_rows

    graphs = []

    with db_adapter.get_session() as session:
        from sqlalchemy import text

        # Get run_ids with technique graphs
        run_query = """
        SELECT run_id, COUNT(*) as node_count
        FROM technique_nodes
        WHERE 1=1
        """
        params: Dict[str, Any] = {}

        if min_date:
            run_query += " AND created_at >= :min_date"
            params["min_date"] = min_date
        if max_date:
            run_query += " AND created_at <= :max_date"
            params["max_date"] = max_date

        run_query += " GROUP BY run_id HAVING COUNT(*) >= :min_nodes"
        run_query += " ORDER BY run_id"
        params["min_nodes"] = min_nodes

        if max_graphs:
            run_query += " LIMIT :max_graphs"
            params["max_graphs"] = max_graphs

        run_ids = [
            str(row.run_id)
            for row in session.execute(text(run_query), params)
        ]
        logger.info("Found %d runs with technique graphs", len(run_ids))

        for run_id in run_ids:
            try:
                # Fetch nodes
                nodes_query = """
                SELECT technique_id, action_type, command_id, target_endpoint,
                       success, failure_class, adaptation_round, http_status,
                       execution_time_sec, validation_outcome, run_id
                FROM technique_nodes
                WHERE run_id = :run_id
                ORDER BY created_at ASC
                """
                nodes_rows = [
                    dict(r._mapping)
                    for r in session.execute(text(nodes_query), {"run_id": run_id})
                ]

                # Fetch edges
                edges_query = """
                SELECT from_technique, to_technique, reason, confidence_delta
                FROM technique_edges
                WHERE run_id = :run_id
                """
                edges_rows = [
                    dict(r._mapping)
                    for r in session.execute(text(edges_query), {"run_id": run_id})
                ]

                if len(nodes_rows) >= min_nodes:
                    graph = build_graph_from_db_rows(nodes_rows, edges_rows)
                    graphs.append(graph)

            except Exception as e:
                logger.debug("Failed to load graph for run %s: %s", run_id, e)

    logger.info(
        "Loaded %d technique graphs (%d total nodes, %d total edges)",
        len(graphs),
        sum(len(g.nodes) for g in graphs),
        sum(len(g.edges) for g in graphs),
    )

    return graphs


# ── Train/Val/Test Split ─────────────────────────────────────────────────────

def split_graphs(
    graphs: List[TechniqueGraphData],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[TechniqueGraphData], List[TechniqueGraphData], List[TechniqueGraphData]]:
    """
    Split graphs into train/val/test sets by run_id.

    Args:
        graphs: All technique graphs.
        train_ratio: Fraction for training.
        val_ratio: Fraction for validation.
        seed: Random seed.

    Returns:
        (train_graphs, val_graphs, test_graphs)
    """
    rng = random.Random(seed)

    # Shuffle by run_id to prevent leakage
    graphs_copy = list(graphs)
    rng.shuffle(graphs_copy)

    n = len(graphs_copy)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    return graphs_copy[:train_end], graphs_copy[train_end:val_end], graphs_copy[val_end:]
