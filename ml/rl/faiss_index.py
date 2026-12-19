"""
VEXT Brain - FAISS Index Builder (Layer 15 component)

General-purpose FAISS IVF index construction and search wrapper
for the RAP (Retrieval-Augmented Policy) system.

Builds the offline index from 297K+ runs:
  1. Extract successful subsequences from DB
  2. Encode contexts through sequence encoder → 128-dim
  3. Build FAISS IVF index (1024 clusters, nprobe=32)
  4. Save index + metadata to disk

Index specifications:
  - ~500K entries (successful subsequences from 297K runs)
  - 128-dim embeddings
  - IVF-Flat with 1024 centroids, nprobe=32
  - Size: ~250MB index + ~100MB metadata
  - Query latency: ~0.5ms on CPU

Usage:
    # Build
    builder = RAPIndexBuilder(
        encoder_path="models/vext-brain-v1/sequence_encoder.onnx",
        db_url=DATABASE_URL,
    )
    builder.extract_and_encode()
    builder.build_index("models/vext-brain-v1/rap_index.faiss")

    # Or from pre-computed data
    builder = RAPIndexBuilder(encoder_path="encoder.onnx")
    builder.add_embeddings(embeddings, metadata)
    builder.build_index("rap_index.faiss")
"""

import logging
import json
from typing import List, Dict, Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


class RAPIndexBuilder:
    """
    Builds the RAP FAISS index from subsequence data.

    Two workflows:
      A. End-to-end: extract from DB → encode → build index
      B. Pre-computed: accept embeddings + metadata → build index

    The resulting index is used by RetrievalAugmentedPolicy for
    online nearest-neighbor retrieval during agent execution.
    """

    def __init__(
        self,
        encoder_path: Optional[str] = None,
        db_url: Optional[str] = None,
    ):
        """
        Args:
            encoder_path: Path to sequence encoder ONNX model
            db_url: PostgreSQL connection string (for end-to-end workflow)
        """
        self._encoder_path = encoder_path
        self._db_url = db_url

        self._embeddings: List[np.ndarray] = []
        self._metadata: List[Dict[str, Any]] = []

    def extract_and_encode(self, limit: Optional[int] = None):
        """
        End-to-end: extract subsequences from DB, encode, buffer.

        Requires both encoder_path and db_url to be set.
        """
        from ml.rl.sequence_encoder import (
            extract_sequence_samples,
            SequenceEncoderONNX,
        )

        if not self._db_url:
            raise ValueError("db_url required for extraction")
        if not self._encoder_path:
            raise ValueError("encoder_path required for encoding")

        # Extract samples
        samples = extract_sequence_samples(self._db_url)
        if limit:
            samples = samples[:limit]

        # Encode
        encoder = SequenceEncoderONNX(self._encoder_path)
        contexts = np.array([s.context for s in samples], dtype=np.float32)

        batch_size = 1000
        for i in range(0, len(contexts), batch_size):
            batch = contexts[i:i + batch_size]
            embeddings = encoder.encode_batch(batch)

            for j, s in enumerate(samples[i:i + batch_size]):
                self._embeddings.append(embeddings[j])
                self._metadata.append({
                    "actions": s.actions,
                    "vuln_class": s.vuln_class,
                    "severity": getattr(s, "severity", ""),
                    "tech_stack": s.tech_stack,
                    "waf_vendor": s.waf_vendor,
                    "run_id": s.run_id,
                    "finding_id": s.finding_id,
                })

            if (i + batch_size) % 10000 < batch_size:
                logger.info(f"Encoded {min(i + batch_size, len(samples))}/{len(samples)}")

        logger.info(f"Buffered {len(self._embeddings)} embeddings")

    def add_embeddings(
        self,
        embeddings: np.ndarray,
        metadata: List[Dict[str, Any]],
    ):
        """
        Add pre-computed embeddings directly.

        Args:
            embeddings: (N, 128) array of sequence embeddings
            metadata: List of N metadata dicts with keys:
                      actions, vuln_class, severity, tech_stack,
                      waf_vendor, run_id, finding_id
        """
        for i in range(len(embeddings)):
            self._embeddings.append(embeddings[i])
            self._metadata.append(metadata[i])
        logger.info(f"Added {len(embeddings)} embeddings (total: {len(self._embeddings)})")

    def build_index(
        self,
        output_path: str,
        nlist: int = 1024,
        nprobe: int = 32,
    ):
        """
        Build and save the FAISS IVF index.

        Args:
            output_path: Path for .faiss file (metadata saved as .faiss.meta)
            nlist: Number of IVF clusters
            nprobe: Clusters to search at query time
        """
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss-cpu required: pip install faiss-cpu")

        if not self._embeddings:
            raise ValueError("No embeddings buffered")

        all_embeddings = np.array(self._embeddings, dtype=np.float32)
        n, d = all_embeddings.shape

        # L2 normalize for cosine similarity via L2 distance
        norms = np.linalg.norm(all_embeddings, axis=1, keepdims=True)
        all_embeddings = all_embeddings / np.maximum(norms, 1e-8)

        logger.info(f"Building FAISS IVF index: {n} vectors, {d}-dim, nlist={nlist}")

        if n > nlist * 40:
            # IVF for large datasets
            quantizer = faiss.IndexFlatL2(d)
            index = faiss.IndexIVFFlat(quantizer, d, nlist)
            index.train(all_embeddings)
            index.add(all_embeddings)
            index.nprobe = nprobe
        else:
            # Flat for small datasets
            index = faiss.IndexFlatL2(d)
            index.add(all_embeddings)
            logger.info(f"Using flat index (n={n} < threshold={nlist * 40})")

        # Save index
        faiss.write_index(index, output_path)

        # Save metadata
        meta_path = output_path + ".meta"
        with open(meta_path, "w") as f:
            json.dump(self._metadata, f)

        size_mb = all_embeddings.nbytes / 1024 / 1024
        logger.info(
            f"Saved RAP index: {output_path} ({size_mb:.1f}MB), "
            f"{meta_path} ({len(self._metadata)} entries)"
        )

    def clear(self):
        """Clear buffers."""
        self._embeddings.clear()
        self._metadata.clear()

    @property
    def n_buffered(self) -> int:
        return len(self._embeddings)


# ── CLI Entry Point ───────────────────────────────────────────────────────────

def main():
    """CLI for RAP index construction."""
    import argparse
    import os

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    parser = argparse.ArgumentParser(description="VEXT Brain RAP Index Builder")
    parser.add_argument("command", choices=["build", "stats"])
    parser.add_argument("--encoder", required=True, help="Sequence encoder ONNX path")
    parser.add_argument("--db-url", default=os.environ.get("DATABASE_URL"))
    parser.add_argument("--output", help="Output .faiss path")
    parser.add_argument("--nlist", type=int, default=1024)
    parser.add_argument("--nprobe", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    builder = RAPIndexBuilder(
        encoder_path=args.encoder,
        db_url=args.db_url,
    )

    if args.command == "build":
        builder.extract_and_encode(limit=args.limit)
        builder.build_index(args.output, nlist=args.nlist, nprobe=args.nprobe)

    elif args.command == "stats":
        try:
            import faiss
            index = faiss.read_index(args.output)
            print(f"Index entries: {index.ntotal}")
            print(f"Dimension: {index.d}")
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()
