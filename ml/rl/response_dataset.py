"""
VEXT Brain - Response Dataset Builder (Layer 11 training data)

Extracts HTTP response features from execution_telemetry and pairs them
with vulnerability class labels from findings for contrastive training.

Data pipeline:
  execution_telemetry (http_status, response_body_preview, timing, failure_class)
    + findings (category, validation_status)
    + technique_nodes (success, adaptation context)
    → ContrastiveSample objects grouped by vuln_class
    → Exported to Parquet on S3 for SageMaker training

Output:
  - Positive pairs: responses from same vuln_class across different targets
  - Negative pairs: responses from different vuln_classes
  - Hard negatives: same HTTP status code but different vuln_class

Usage:
    builder = ResponseDatasetBuilder(db_url=os.environ["DATABASE_URL"])
    samples = builder.extract_samples(limit=100000)
    train, val = builder.split(samples, val_ratio=0.1)
    builder.export_parquet(train, "s3://vext-ml-data/contrastive/train.parquet")
"""

import logging
import hashlib
from datetime import datetime
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Iterator, Tuple

import numpy as np

from ml.rl.response_features import (
    RESPONSE_FEATURE_DIM,
    extract_response_features,
    extract_response_features_batch,
)
from ml.rl.contrastive_encoder import (
    ContrastiveSample,
    VULN_CLASSES,
    VULN_CLASS_TO_IDX,
)

logger = logging.getLogger(__name__)


# ── Category Normalization ────────────────────────────────────────────────────

# Map finding.category strings (from DB) to contrastive vuln classes
_CATEGORY_TO_VULN_CLASS = {
    # SQL Injection variants
    "sqli": "SQLI", "sql_injection": "SQLI", "blind_sqli": "SQLI",
    "union_sqli": "SQLI", "error_based_sqli": "SQLI",
    "time_based_sqli": "SQLI", "second_order_sqli": "SQLI",
    # XSS variants
    "xss": "XSS", "reflected_xss": "XSS", "stored_xss": "XSS",
    "dom_xss": "XSS", "cross_site_scripting": "XSS",
    # Server-side injection
    "ssrf": "SSRF", "server_side_request_forgery": "SSRF",
    "ssti": "SSTI", "server_side_template_injection": "SSTI",
    "command_injection": "CMDI", "cmdi": "CMDI", "os_command_injection": "CMDI",
    "rce": "CMDI",  # RCE often via command injection
    # File inclusion
    "lfi": "LFI", "local_file_inclusion": "LFI", "path_traversal": "LFI",
    "directory_traversal": "LFI",
    "rfi": "RFI", "remote_file_inclusion": "RFI",
    # Access control
    "idor": "IDOR", "insecure_direct_object_reference": "IDOR",
    "broken_access_control": "IDOR", "bola": "IDOR",
    "auth_bypass": "AUTH_BYPASS", "authentication_bypass": "AUTH_BYPASS",
    "broken_authentication": "AUTH_BYPASS",
    # CSRF
    "csrf": "CSRF", "cross_site_request_forgery": "CSRF",
    # Redirect
    "open_redirect": "OPEN_REDIRECT",
    # XXE
    "xxe": "XXE", "xml_external_entity": "XXE",
    # Deserialization
    "deserialization": "DESERIALIZATION",
    "insecure_deserialization": "DESERIALIZATION",
    # File upload
    "file_upload": "FILE_UPLOAD", "unrestricted_upload": "FILE_UPLOAD",
    # Info disclosure
    "info_disclosure": "INFO_DISCLOSURE",
    "information_disclosure": "INFO_DISCLOSURE",
    "sensitive_data_exposure": "INFO_DISCLOSURE",
    "debug_info": "INFO_DISCLOSURE",
    # Rate limit
    "rate_limit_bypass": "RATE_LIMIT_BYPASS",
    # Privilege escalation
    "privilege_escalation": "PRIVILEGE_ESCALATION",
    "privesc": "PRIVILEGE_ESCALATION",
    # CRLF
    "crlf": "INFO_DISCLOSURE",  # map to info_disclosure
    "crlf_injection": "INFO_DISCLOSURE",
}


def normalize_vuln_class(category: Optional[str]) -> str:
    """
    Normalize a finding category string to a vuln class.

    Args:
        category: Raw category from findings table (e.g. "sql_injection")

    Returns:
        Normalized vuln class (e.g. "SQLI") or "NONE" if unmapped
    """
    if not category:
        return "NONE"
    key = category.lower().strip().replace(" ", "_").replace("-", "_")
    return _CATEGORY_TO_VULN_CLASS.get(key, "NONE")


# ── SQL Queries ───────────────────────────────────────────────────────────────

# Extract responses with finding labels for contrastive training
_LABELED_RESPONSES_SQL = """
SELECT
    et.id AS telemetry_id,
    et.run_id,
    et.http_status,
    et.response_body_preview,
    et.execution_time_sec,
    et.failure_class,
    et.failure_signals,
    et.success,
    et.target_endpoint,
    et.command_id,
    et.action_type,
    et.created_at,
    -- Finding label (if this action led to or is near a finding)
    f.category AS finding_category,
    f.validation_status,
    f.id AS finding_id,
    -- Technique node context
    tn.adaptation_round,
    tn.confidence
FROM execution_telemetry et
LEFT JOIN findings f ON (
    f.run_id = et.run_id
    AND f.target_url = et.target_endpoint
    AND f.created_at BETWEEN et.created_at AND et.created_at + INTERVAL '5 minutes'
)
LEFT JOIN technique_nodes tn ON tn.tool_execution_id = et.id
WHERE et.http_status IS NOT NULL
ORDER BY et.created_at
"""

_LABELED_RESPONSES_SQL_LIMITED = _LABELED_RESPONSES_SQL.rstrip() + "\nLIMIT %(limit)s"

# Count total responses for progress reporting
_COUNT_SQL = """
SELECT COUNT(*) FROM execution_telemetry WHERE http_status IS NOT NULL
"""


# ── Dataset Builder ───────────────────────────────────────────────────────────

class ResponseDatasetBuilder:
    """
    Builds contrastive training dataset from execution_telemetry + findings.

    Extracts response features, labels them with vuln class from nearby
    findings, and produces ContrastiveSample objects for training.

    Usage:
        builder = ResponseDatasetBuilder(db_url=DATABASE_URL)
        samples = builder.extract_samples(limit=100000)
        train, val = builder.split(samples, val_ratio=0.1)
    """

    def __init__(self, db_url: Optional[str] = None):
        """
        Args:
            db_url: PostgreSQL connection string. If None, uses DATABASE_URL env var.
        """
        self._db_url = db_url

    def _get_connection(self):
        """Get a database connection."""
        import os
        try:
            import psycopg2
        except ImportError:
            raise ImportError("psycopg2 required: pip install psycopg2-binary")

        url = self._db_url or os.environ.get("DATABASE_URL")
        if not url:
            raise ValueError("DATABASE_URL not set and db_url not provided")
        return psycopg2.connect(url)

    def count_total(self) -> int:
        """Count total response rows available in execution_telemetry."""
        conn = self._get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(_COUNT_SQL)
                return cur.fetchone()[0]
        finally:
            conn.close()

    def extract_samples(
        self,
        limit: Optional[int] = None,
        batch_size: int = 10000,
    ) -> List[ContrastiveSample]:
        """
        Extract ContrastiveSamples from database.

        Args:
            limit: Max rows to extract (None = all)
            batch_size: Rows per DB fetch batch

        Returns:
            List of ContrastiveSample with features + vuln_class
        """
        conn = self._get_connection()
        samples = []

        try:
            with conn.cursor() as cur:
                if limit:
                    cur.execute(_LABELED_RESPONSES_SQL_LIMITED, {"limit": limit})
                else:
                    cur.execute(_LABELED_RESPONSES_SQL)

                columns = [desc[0] for desc in cur.description]

                while True:
                    rows = cur.fetchmany(batch_size)
                    if not rows:
                        break

                    for row in rows:
                        row_dict = dict(zip(columns, row))
                        sample = self._row_to_sample(row_dict)
                        if sample is not None:
                            samples.append(sample)

                    logger.info(f"Extracted {len(samples)} samples so far...")

        finally:
            conn.close()

        # Log class distribution
        class_counts: Dict[str, int] = {}
        for s in samples:
            class_counts[s.vuln_class] = class_counts.get(s.vuln_class, 0) + 1
        logger.info(f"Extracted {len(samples)} total samples. "
                    f"Class distribution: {class_counts}")

        return samples

    def _row_to_sample(self, row: Dict[str, Any]) -> Optional[ContrastiveSample]:
        """Convert a DB row to a ContrastiveSample."""
        # Extract features
        features = extract_response_features(
            http_status=row.get("http_status"),
            response_body_preview=row.get("response_body_preview"),
            execution_time_sec=row.get("execution_time_sec"),
            failure_class=row.get("failure_class"),
            failure_signals=row.get("failure_signals"),
            success=row.get("success", False),
        )

        # Determine vuln class from finding (if present)
        finding_category = row.get("finding_category")
        validation_status = row.get("validation_status", "")

        # Only use validated findings as positive labels
        if finding_category and validation_status in ("VALIDATED", "validated"):
            vuln_class = normalize_vuln_class(finding_category)
        else:
            vuln_class = "NONE"

        return ContrastiveSample(
            features=features,
            vuln_class=vuln_class,
            run_id=str(row.get("run_id", "")),
            target_endpoint=row.get("target_endpoint"),
        )

    def extract_samples_from_rows(
        self,
        rows: List[Dict[str, Any]],
    ) -> List[ContrastiveSample]:
        """
        Convert pre-fetched DB rows to ContrastiveSamples.

        Useful when data is already loaded (e.g., from Parquet files).
        """
        samples = []
        for row in rows:
            sample = self._row_to_sample(row)
            if sample is not None:
                samples.append(sample)
        return samples

    @staticmethod
    def split(
        samples: List[ContrastiveSample],
        val_ratio: float = 0.1,
        seed: int = 42,
    ) -> Tuple[List[ContrastiveSample], List[ContrastiveSample]]:
        """
        Stratified split into train/val by vuln_class.

        Args:
            samples: All samples
            val_ratio: Fraction for validation
            seed: Random seed

        Returns:
            (train_samples, val_samples)
        """
        rng = np.random.default_rng(seed)

        # Group by class
        by_class: Dict[str, List[ContrastiveSample]] = {}
        for s in samples:
            by_class.setdefault(s.vuln_class, []).append(s)

        train, val = [], []
        for cls, cls_samples in by_class.items():
            indices = rng.permutation(len(cls_samples))
            n_val = max(1, int(len(cls_samples) * val_ratio))

            val_indices = set(indices[:n_val].tolist())
            for i, s in enumerate(cls_samples):
                if i in val_indices:
                    val.append(s)
                else:
                    train.append(s)

        # Shuffle
        rng.shuffle(train)
        rng.shuffle(val)

        logger.info(f"Split: {len(train)} train, {len(val)} val "
                    f"(ratio={val_ratio})")
        return train, val

    def export_parquet(
        self,
        samples: List[ContrastiveSample],
        output_path: str,
    ):
        """
        Export samples to Parquet file (local or S3).

        Args:
            samples: List of ContrastiveSample
            output_path: Local path or s3:// URI
        """
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            raise ImportError("pyarrow required: pip install pyarrow")

        # Build arrays
        features_list = [s.features.tolist() for s in samples]
        vuln_classes = [s.vuln_class for s in samples]
        run_ids = [s.run_id or "" for s in samples]
        endpoints = [s.target_endpoint or "" for s in samples]

        table = pa.table({
            "features": pa.array(features_list, type=pa.list_(pa.float32())),
            "vuln_class": pa.array(vuln_classes),
            "run_id": pa.array(run_ids),
            "target_endpoint": pa.array(endpoints),
        })

        if output_path.startswith("s3://"):
            try:
                import s3fs
                fs = s3fs.S3FileSystem()
                pq.write_table(table, output_path, filesystem=fs)
            except ImportError:
                raise ImportError("s3fs required for S3 output: pip install s3fs")
        else:
            pq.write_table(table, output_path)

        logger.info(f"Exported {len(samples)} samples to {output_path}")

    @staticmethod
    def load_parquet(input_path: str) -> List[ContrastiveSample]:
        """
        Load samples from Parquet file.

        Args:
            input_path: Local path or s3:// URI

        Returns:
            List of ContrastiveSample
        """
        try:
            import pyarrow.parquet as pq
        except ImportError:
            raise ImportError("pyarrow required: pip install pyarrow")

        if input_path.startswith("s3://"):
            try:
                import s3fs
                fs = s3fs.S3FileSystem()
                table = pq.read_table(input_path, filesystem=fs)
            except ImportError:
                raise ImportError("s3fs required for S3: pip install s3fs")
        else:
            table = pq.read_table(input_path)

        features_col = table.column("features").to_pylist()
        vuln_classes = table.column("vuln_class").to_pylist()
        run_ids = table.column("run_id").to_pylist()
        endpoints = table.column("target_endpoint").to_pylist()

        samples = []
        for feats, vc, rid, ep in zip(features_col, vuln_classes, run_ids, endpoints):
            samples.append(ContrastiveSample(
                features=np.array(feats, dtype=np.float32),
                vuln_class=vc,
                run_id=rid,
                target_endpoint=ep,
            ))

        logger.info(f"Loaded {len(samples)} samples from {input_path}")
        return samples


# ── Hard Negative Mining ──────────────────────────────────────────────────────

def mine_hard_negatives(
    samples: List[ContrastiveSample],
    max_negatives_per_class: int = 1000,
    seed: int = 42,
) -> List[Tuple[ContrastiveSample, ContrastiveSample]]:
    """
    Mine hard negative pairs: same HTTP status bucket but different vuln class.

    Hard negatives force the encoder to distinguish responses that look
    similar at the surface level but indicate different vulnerabilities.

    Args:
        samples: All training samples
        max_negatives_per_class: Cap per class pair

    Returns:
        List of (sample_a, sample_b) hard negative pairs
    """
    rng = np.random.default_rng(seed)

    # Group by status bucket (first element of features = status one-hot)
    by_status_and_class: Dict[int, Dict[str, List[ContrastiveSample]]] = {}
    for s in samples:
        # Status bucket = argmax of first 6 features
        status_bucket = int(np.argmax(s.features[:6]))
        by_status_and_class.setdefault(status_bucket, {}).setdefault(
            s.vuln_class, []
        ).append(s)

    hard_negatives = []

    for status_bucket, class_groups in by_status_and_class.items():
        classes = list(class_groups.keys())
        if len(classes) < 2:
            continue

        for i, cls_a in enumerate(classes):
            for cls_b in classes[i + 1:]:
                # Sample pairs from different vuln classes, same status bucket
                samples_a = class_groups[cls_a]
                samples_b = class_groups[cls_b]

                n_pairs = min(
                    max_negatives_per_class,
                    len(samples_a),
                    len(samples_b),
                )
                if n_pairs == 0:
                    continue

                idx_a = rng.choice(len(samples_a), size=n_pairs, replace=True)
                idx_b = rng.choice(len(samples_b), size=n_pairs, replace=True)

                for ia, ib in zip(idx_a, idx_b):
                    hard_negatives.append((samples_a[ia], samples_b[ib]))

    rng.shuffle(hard_negatives)
    logger.info(f"Mined {len(hard_negatives)} hard negative pairs "
                f"across {len(by_status_and_class)} status buckets")
    return hard_negatives


# ── CLI Entry Point ───────────────────────────────────────────────────────────

def main():
    """CLI for dataset extraction and export."""
    import argparse
    import os

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    parser = argparse.ArgumentParser(description="VEXT Brain Response Dataset Builder")
    parser.add_argument("--mode", choices=["extract", "pairs", "stats"],
                        default="extract")
    parser.add_argument("--db-url", default=os.environ.get("DATABASE_URL"))
    parser.add_argument("--output", required=True, help="Output Parquet path")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=10000)
    args = parser.parse_args()

    builder = ResponseDatasetBuilder(db_url=args.db_url)

    if args.mode == "stats":
        total = builder.count_total()
        print(f"Total response rows: {total:,}")
        return

    samples = builder.extract_samples(limit=args.limit, batch_size=args.batch_size)

    if args.mode == "extract":
        train, val = builder.split(samples, val_ratio=args.val_ratio)
        # Export train and val separately
        base = args.output.rsplit(".", 1)[0]
        ext = args.output.rsplit(".", 1)[1] if "." in args.output else "parquet"
        builder.export_parquet(train, f"{base}_train.{ext}")
        builder.export_parquet(val, f"{base}_val.{ext}")

    elif args.mode == "pairs":
        hard_negs = mine_hard_negatives(samples)
        print(f"Hard negatives: {len(hard_negs)}")
        builder.export_parquet(samples, args.output)


if __name__ == "__main__":
    main()
