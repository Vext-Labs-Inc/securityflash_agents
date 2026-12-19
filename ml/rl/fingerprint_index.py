"""
VEXT Brain - Fingerprint Index (Layer 11)

FAISS-backed nearest-neighbor index for vulnerability fingerprinting.
Given a response embedding from the contrastive encoder, retrieves the
K most similar historical responses and their vulnerability classes.

This enables instant "have I seen this before?" lookup:
  - "This 403 response looks 92% similar to known Cloudflare WAF blocks"
  - "This error page clusters with confirmed SQLi responses from PHP apps"

Index construction (offline):
  1. Encode all historical responses through contrastive encoder → 64-dim
  2. Build FAISS IVF index (1024 clusters, nprobe=32)
  3. Store metadata (vuln_class, run_id, endpoint) alongside embeddings

Online inference:
  1. Encode new response → 64-dim embedding
  2. Query FAISS index → top-K neighbors + distances
  3. Majority vote on vuln_class → fingerprint prediction

Size: ~500K embeddings × 64-dim × 4 bytes = ~128MB index + ~50MB metadata

Usage:
    # Build
    builder = FingerprintIndexBuilder(encoder_path="contrastive_encoder.onnx")
    builder.add_samples(samples)
    builder.build("fingerprint_index.faiss")

    # Query
    index = FingerprintIndex("fingerprint_index.faiss")
    result = index.query(embedding, k=5)
    # result.predicted_class = "SQLI", result.confidence = 0.8
"""

import logging
import json
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from collections import Counter

import numpy as np

from ml.rl.contrastive_encoder import (
    ENCODER_EMBEDDING_DIM,
    VULN_CLASSES,
    ContrastiveScorer,
    ContrastiveSample,
)

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class FingerprintMatch:
    """A single nearest-neighbor match from the fingerprint index."""
    vuln_class: str
    distance: float         # L2 distance (lower = more similar)
    similarity: float       # cosine similarity (higher = more similar)
    run_id: str = ""
    target_endpoint: str = ""
    index_id: int = -1


@dataclass
class FingerprintResult:
    """Result of a fingerprint query with predicted vuln class."""
    predicted_class: str        # majority-voted vuln class
    confidence: float           # fraction of K neighbors agreeing
    matches: List[FingerprintMatch] = field(default_factory=list)
    class_distribution: Dict[str, float] = field(default_factory=dict)

    @property
    def is_known_vuln(self) -> bool:
        """Whether the response matches a known vulnerability pattern."""
        return self.predicted_class != "NONE" and self.confidence > 0.5


# ── Fingerprint Index (Query) ────────────────────────────────────────────────

class FingerprintIndex:
    """
    FAISS-backed nearest-neighbor index for vulnerability fingerprinting.

    Loads a pre-built FAISS index + metadata file and provides fast
    nearest-neighbor queries for response embeddings.

    Inference: ~0.5ms per query on CPU (IVF with nprobe=32).
    Memory: ~180MB (128MB index + 50MB metadata for 500K entries).
    """

    def __init__(self, index_path: str, metadata_path: Optional[str] = None):
        """
        Load FAISS index and metadata.

        Args:
            index_path: Path to .faiss index file
            metadata_path: Path to .json metadata file (default: index_path + ".meta")
        """
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss-cpu required: pip install faiss-cpu")

        self._index = faiss.read_index(index_path)

        # Load metadata
        meta_path = metadata_path or (index_path + ".meta")
        with open(meta_path, "r") as f:
            self._metadata = json.load(f)

        logger.info(
            f"Loaded fingerprint index: {self._index.ntotal} entries, "
            f"dim={self._index.d}, metadata entries={len(self._metadata)}"
        )

    @property
    def size(self) -> int:
        """Number of entries in the index."""
        return self._index.ntotal

    def query(
        self,
        embedding: np.ndarray,
        k: int = 5,
    ) -> FingerprintResult:
        """
        Query the fingerprint index for nearest neighbors.

        Args:
            embedding: 64-dim L2-normalized response embedding
            k: Number of neighbors to retrieve

        Returns:
            FingerprintResult with predicted vuln class and matches
        """
        if embedding.ndim == 1:
            embedding = embedding.reshape(1, -1)
        embedding = embedding.astype(np.float32)

        # FAISS search
        distances, indices = self._index.search(embedding, k)
        distances = distances[0]  # (k,)
        indices = indices[0]      # (k,)

        # Build matches
        matches = []
        for dist, idx in zip(distances, indices):
            if idx == -1:
                continue
            meta = self._metadata[idx] if idx < len(self._metadata) else {}
            # Convert L2 distance to cosine similarity
            # For L2-normalized vectors: cos_sim = 1 - dist^2 / 2
            similarity = max(0.0, 1.0 - dist / 2.0)
            matches.append(FingerprintMatch(
                vuln_class=meta.get("vuln_class", "NONE"),
                distance=float(dist),
                similarity=similarity,
                run_id=meta.get("run_id", ""),
                target_endpoint=meta.get("target_endpoint", ""),
                index_id=int(idx),
            ))

        # Majority vote with similarity weighting
        if not matches:
            return FingerprintResult(
                predicted_class="NONE",
                confidence=0.0,
                matches=[],
                class_distribution={"NONE": 1.0},
            )

        # Weighted vote: each neighbor votes with weight = similarity
        class_weights: Dict[str, float] = {}
        total_weight = 0.0
        for m in matches:
            class_weights[m.vuln_class] = class_weights.get(m.vuln_class, 0) + m.similarity
            total_weight += m.similarity

        # Normalize to probabilities
        class_distribution = {
            cls: w / max(total_weight, 1e-8)
            for cls, w in class_weights.items()
        }

        predicted_class = max(class_weights, key=class_weights.get)
        confidence = class_distribution.get(predicted_class, 0.0)

        return FingerprintResult(
            predicted_class=predicted_class,
            confidence=confidence,
            matches=matches,
            class_distribution=class_distribution,
        )

    def query_batch(
        self,
        embeddings: np.ndarray,
        k: int = 5,
    ) -> List[FingerprintResult]:
        """
        Query the index with a batch of embeddings.

        Args:
            embeddings: (N, 64) array of response embeddings
            k: Number of neighbors per query

        Returns:
            List of N FingerprintResult objects
        """
        embeddings = embeddings.astype(np.float32)
        distances, indices = self._index.search(embeddings, k)

        results = []
        for i in range(len(embeddings)):
            matches = []
            for dist, idx in zip(distances[i], indices[i]):
                if idx == -1:
                    continue
                meta = self._metadata[idx] if idx < len(self._metadata) else {}
                similarity = max(0.0, 1.0 - dist / 2.0)
                matches.append(FingerprintMatch(
                    vuln_class=meta.get("vuln_class", "NONE"),
                    distance=float(dist),
                    similarity=similarity,
                    run_id=meta.get("run_id", ""),
                    target_endpoint=meta.get("target_endpoint", ""),
                    index_id=int(idx),
                ))

            if matches:
                class_weights: Dict[str, float] = {}
                total_weight = 0.0
                for m in matches:
                    class_weights[m.vuln_class] = class_weights.get(m.vuln_class, 0) + m.similarity
                    total_weight += m.similarity
                class_distribution = {
                    cls: w / max(total_weight, 1e-8) for cls, w in class_weights.items()
                }
                predicted_class = max(class_weights, key=class_weights.get)
                confidence = class_distribution.get(predicted_class, 0.0)
            else:
                predicted_class = "NONE"
                confidence = 0.0
                class_distribution = {"NONE": 1.0}

            results.append(FingerprintResult(
                predicted_class=predicted_class,
                confidence=confidence,
                matches=matches,
                class_distribution=class_distribution,
            ))

        return results


# ── Index Builder (Offline) ──────────────────────────────────────────────────

class FingerprintIndexBuilder:
    """
    Builds FAISS IVF index from contrastive encoder embeddings.

    Offline process:
      1. Load contrastive encoder (ONNX)
      2. Encode all response samples → 64-dim embeddings
      3. Train IVF quantizer on embeddings
      4. Add all embeddings to index
      5. Save index + metadata to disk

    Usage:
        builder = FingerprintIndexBuilder("contrastive_encoder.onnx")
        builder.add_samples(samples)  # ContrastiveSample list
        builder.build("fingerprint_index.faiss", nlist=1024, nprobe=32)
    """

    def __init__(
        self,
        encoder_path: Optional[str] = None,
        scorer: Optional[ContrastiveScorer] = None,
    ):
        """
        Args:
            encoder_path: Path to contrastive encoder ONNX model
            scorer: Pre-loaded ContrastiveScorer (takes precedence)
        """
        if scorer is not None:
            self._scorer = scorer
        elif encoder_path is not None:
            self._scorer = ContrastiveScorer(encoder_path)
        else:
            raise ValueError("Either encoder_path or scorer must be provided")

        self._embeddings: List[np.ndarray] = []
        self._metadata: List[Dict[str, str]] = []

    def add_samples(
        self,
        samples: List[ContrastiveSample],
        batch_size: int = 1000,
    ):
        """
        Encode samples and add to the index buffer.

        Args:
            samples: ContrastiveSample objects with features + vuln_class
            batch_size: Encoding batch size
        """
        for i in range(0, len(samples), batch_size):
            batch = samples[i:i + batch_size]
            features = np.array([s.features for s in batch], dtype=np.float32)
            embeddings = self._scorer.encode_batch(features)

            for j, s in enumerate(batch):
                self._embeddings.append(embeddings[j])
                self._metadata.append({
                    "vuln_class": s.vuln_class,
                    "run_id": s.run_id or "",
                    "target_endpoint": s.target_endpoint or "",
                })

            if (i + batch_size) % 50000 < batch_size:
                logger.info(f"Encoded {min(i + batch_size, len(samples))}/{len(samples)} samples")

        logger.info(f"Total buffered: {len(self._embeddings)} embeddings")

    def add_embeddings(
        self,
        embeddings: np.ndarray,
        metadata: List[Dict[str, str]],
    ):
        """
        Add pre-computed embeddings directly (skip encoding).

        Args:
            embeddings: (N, 64) array
            metadata: List of N dicts with vuln_class, run_id, target_endpoint
        """
        for i in range(len(embeddings)):
            self._embeddings.append(embeddings[i])
            self._metadata.append(metadata[i])

    def build(
        self,
        output_path: str,
        nlist: int = 1024,
        nprobe: int = 32,
        use_ivf: bool = True,
    ):
        """
        Build and save the FAISS index.

        Args:
            output_path: Path for .faiss file (metadata saved as .faiss.meta)
            nlist: Number of IVF clusters (only if use_ivf=True)
            nprobe: Number of clusters to search at query time
            use_ivf: Whether to use IVF (faster for >100K entries)
        """
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss-cpu required: pip install faiss-cpu")

        if not self._embeddings:
            raise ValueError("No embeddings added — call add_samples() first")

        # Stack embeddings
        all_embeddings = np.array(self._embeddings, dtype=np.float32)
        n, d = all_embeddings.shape
        logger.info(f"Building FAISS index: {n} vectors, {d}-dim")

        if use_ivf and n > nlist * 40:
            # IVF index for large datasets
            quantizer = faiss.IndexFlatL2(d)
            index = faiss.IndexIVFFlat(quantizer, d, nlist)
            index.train(all_embeddings)
            index.add(all_embeddings)
            index.nprobe = nprobe
            logger.info(f"Built IVF index: nlist={nlist}, nprobe={nprobe}")
        else:
            # Flat index for small datasets (exact search)
            index = faiss.IndexFlatL2(d)
            index.add(all_embeddings)
            logger.info("Built flat index (exact search)")

        # Save index
        faiss.write_index(index, output_path)

        # Save metadata
        meta_path = output_path + ".meta"
        with open(meta_path, "w") as f:
            json.dump(self._metadata, f)

        index_size_mb = all_embeddings.nbytes / 1024 / 1024
        logger.info(
            f"Saved: {output_path} ({index_size_mb:.1f}MB embeddings), "
            f"{meta_path} ({len(self._metadata)} entries)"
        )

    def clear(self):
        """Clear the embedding buffer."""
        self._embeddings.clear()
        self._metadata.clear()


# ── CLI Entry Point ───────────────────────────────────────────────────────────

def main():
    """CLI for fingerprint index construction."""
    import argparse
    import os

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    parser = argparse.ArgumentParser(description="VEXT Brain Fingerprint Index")
    parser.add_argument("command", choices=["build", "query", "stats"])
    parser.add_argument("--model", required=True, help="Contrastive encoder ONNX path")
    parser.add_argument("--data", help="Input Parquet path (for build)")
    parser.add_argument("--output", help="Output .faiss path (for build)")
    parser.add_argument("--index", help="Input .faiss path (for query/stats)")
    parser.add_argument("--nlist", type=int, default=1024)
    parser.add_argument("--nprobe", type=int, default=32)
    args = parser.parse_args()

    if args.command == "build":
        from ml.rl.response_dataset import ResponseDatasetBuilder

        samples = ResponseDatasetBuilder.load_parquet(args.data)
        builder = FingerprintIndexBuilder(encoder_path=args.model)
        builder.add_samples(samples)
        builder.build(args.output, nlist=args.nlist, nprobe=args.nprobe)

    elif args.command == "stats":
        index = FingerprintIndex(args.index)
        print(f"Index size: {index.size} entries")

    elif args.command == "query":
        # Interactive query mode for debugging
        index = FingerprintIndex(args.index)
        scorer = ContrastiveScorer(args.model)
        from ml.rl.response_features import extract_response_features

        print("Enter HTTP status code (or 'quit'):")
        while True:
            line = input("> ").strip()
            if line.lower() == "quit":
                break
            try:
                status = int(line)
                features = extract_response_features(http_status=status)
                embedding = scorer.encode(features)
                result = index.query(embedding, k=5)
                print(f"  Predicted: {result.predicted_class} "
                      f"(confidence={result.confidence:.2f})")
                for m in result.matches:
                    print(f"    {m.vuln_class}: sim={m.similarity:.3f} "
                          f"ep={m.target_endpoint}")
            except ValueError:
                print("  Invalid input")


if __name__ == "__main__":
    main()
