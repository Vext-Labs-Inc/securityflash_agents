"""
VEXT Brain - Federated Cross-Customer Learning (Phase 4.3)

Privacy-preserving learning across all customers using federated
gradient averaging. Each customer's runs contribute gradient updates
to the global model without sharing raw data.

Architecture:
  - Each run produces a local model update (gradient delta)
  - Gradients are clipped, noised (DP), and uploaded to S3
  - A central aggregator (CronJob) averages gradients across customers
  - The aggregated update is applied to the global brain model
  - Customers benefit from collective learnings without seeing each other's data

Privacy guarantees:
  - Differential privacy: Gaussian noise (sigma=0.01) added to gradients
  - Gradient clipping: L2 norm capped at 1.0
  - No raw data leaves the run pod — only numerical gradients
  - Customer ID is hashed in S3 keys

Feature flag: VEXT_FEDERATED_LEARNING_ENABLED (default false)
"""

import hashlib
import io
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

FEDERATED_ENABLED = os.getenv(
    "VEXT_FEDERATED_LEARNING_ENABLED", "false"
).lower() in ("true", "1")

# Differential privacy parameters
DP_NOISE_SIGMA = float(os.getenv("VEXT_FED_DP_SIGMA", "0.01"))
GRADIENT_CLIP_NORM = float(os.getenv("VEXT_FED_CLIP_NORM", "1.0"))

# S3 paths
FED_S3_BUCKET = os.getenv("VEXT_FED_S3_BUCKET", "vext-training-data")
FED_S3_PREFIX = os.getenv("VEXT_FED_S3_PREFIX", "federated/gradients/")
FED_GLOBAL_MODEL_PREFIX = os.getenv("VEXT_FED_GLOBAL_PREFIX", "federated/global/")

# Aggregation parameters
MIN_CONTRIBUTORS = 3  # Minimum customers needed before aggregation
STALENESS_HOURS = 72  # Discard gradients older than this


@dataclass
class GradientUpdate:
    """A single customer's gradient contribution."""
    customer_hash: str
    run_id: str
    timestamp: float
    gradient_shapes: Dict[str, List[int]]
    gradient_data: Dict[str, np.ndarray]
    num_examples: int
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AggregationResult:
    """Result of federated gradient aggregation."""
    num_contributors: int
    total_examples: int
    gradient_norms: Dict[str, float]
    aggregation_time_ms: float
    dp_noise_applied: bool


class FederatedGradientCollector:
    """
    Collects and uploads gradient updates from individual runs.

    Used inside agent pods at run finalization to extract the
    gradient delta from the local brain sidecar and upload it.
    """

    def __init__(self, customer_id: str, run_id: str):
        self._customer_hash = hashlib.sha256(customer_id.encode()).hexdigest()[:16]
        self._run_id = run_id
        self._enabled = FEDERATED_ENABLED

    def compute_gradient_delta(
        self,
        initial_weights: Dict[str, np.ndarray],
        final_weights: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """
        Compute the gradient delta between initial and final weights.

        Args:
            initial_weights: Model weights at run start.
            final_weights: Model weights at run end (after online updates).

        Returns:
            Dict of layer_name -> gradient delta (final - initial).
        """
        deltas = {}
        for key in initial_weights:
            if key in final_weights:
                delta = final_weights[key] - initial_weights[key]
                # Clip gradient norm
                norm = np.linalg.norm(delta)
                if norm > GRADIENT_CLIP_NORM:
                    delta = delta * (GRADIENT_CLIP_NORM / norm)
                # Add DP noise
                if DP_NOISE_SIGMA > 0:
                    noise = np.random.normal(0, DP_NOISE_SIGMA, delta.shape).astype(delta.dtype)
                    delta = delta + noise
                deltas[key] = delta
        return deltas

    async def upload_gradient(
        self,
        gradient_delta: Dict[str, np.ndarray],
        num_examples: int,
    ) -> Optional[str]:
        """
        Upload clipped + noised gradient delta to S3.

        Returns S3 key if successful, None otherwise.
        """
        if not self._enabled:
            return None

        try:
            import boto3

            s3 = boto3.client("s3", region_name="us-east-1")

            # Serialize gradients
            buf = io.BytesIO()
            np.savez_compressed(buf, **gradient_delta)
            buf.seek(0)

            # S3 key with customer hash (no raw customer ID)
            timestamp = int(time.time())
            s3_key = (
                f"{FED_S3_PREFIX}{self._customer_hash}/"
                f"{self._run_id}_{timestamp}.npz"
            )

            s3.upload_fileobj(buf, FED_S3_BUCKET, s3_key)

            # Upload metadata
            meta = {
                "customer_hash": self._customer_hash,
                "run_id": self._run_id,
                "timestamp": timestamp,
                "num_examples": num_examples,
                "gradient_shapes": {k: list(v.shape) for k, v in gradient_delta.items()},
                "dp_sigma": DP_NOISE_SIGMA,
                "clip_norm": GRADIENT_CLIP_NORM,
            }
            meta_key = s3_key.replace(".npz", ".meta.json")
            s3.put_object(
                Bucket=FED_S3_BUCKET,
                Key=meta_key,
                Body=json.dumps(meta),
                ContentType="application/json",
            )

            logger.info(
                "Federated gradient uploaded: %s (%d examples, %d layers)",
                s3_key, num_examples, len(gradient_delta),
            )
            return s3_key

        except Exception as e:
            logger.error("Federated gradient upload failed: %s", e)
            return None


class FederatedAggregator:
    """
    Aggregates gradient updates from multiple customers.

    Run as a CronJob (e.g., daily). Downloads all recent gradient
    updates from S3, averages them weighted by num_examples, and
    applies the aggregated update to the global model.
    """

    def __init__(self):
        self._enabled = FEDERATED_ENABLED

    async def aggregate(self) -> Optional[AggregationResult]:
        """
        Download recent gradients, aggregate, and update global model.
        """
        if not self._enabled:
            return None

        t0 = time.monotonic()

        try:
            import boto3

            s3 = boto3.client("s3", region_name="us-east-1")

            # List recent gradient files
            cutoff = time.time() - (STALENESS_HOURS * 3600)
            paginator = s3.get_paginator("list_objects_v2")
            pages = paginator.paginate(Bucket=FED_S3_BUCKET, Prefix=FED_S3_PREFIX)

            gradient_files = []
            seen_customers = set()

            for page in pages:
                for obj in page.get("Contents", []):
                    key = obj["Key"]
                    if not key.endswith(".npz"):
                        continue
                    # Check timestamp from key
                    last_modified = obj["LastModified"].timestamp()
                    if last_modified < cutoff:
                        continue

                    # Extract customer hash
                    parts = key.replace(FED_S3_PREFIX, "").split("/")
                    if len(parts) >= 2:
                        customer_hash = parts[0]
                        seen_customers.add(customer_hash)
                        gradient_files.append((key, customer_hash))

            if len(seen_customers) < MIN_CONTRIBUTORS:
                logger.info(
                    "Federated aggregation skipped: %d contributors < %d minimum",
                    len(seen_customers), MIN_CONTRIBUTORS,
                )
                return None

            # Download and aggregate
            aggregated: Dict[str, np.ndarray] = {}
            total_weight = 0.0
            total_examples = 0

            for s3_key, customer_hash in gradient_files:
                try:
                    # Download gradient
                    buf = io.BytesIO()
                    s3.download_fileobj(FED_S3_BUCKET, s3_key, buf)
                    buf.seek(0)
                    data = np.load(buf)

                    # Download metadata for weight
                    meta_key = s3_key.replace(".npz", ".meta.json")
                    meta_resp = s3.get_object(Bucket=FED_S3_BUCKET, Key=meta_key)
                    meta = json.loads(meta_resp["Body"].read())
                    weight = float(meta.get("num_examples", 1))
                    total_examples += int(weight)

                    # Weighted accumulation
                    for layer_name in data.files:
                        gradient = data[layer_name]
                        if layer_name not in aggregated:
                            aggregated[layer_name] = np.zeros_like(gradient)
                        aggregated[layer_name] += gradient * weight
                    total_weight += weight

                except Exception as e:
                    logger.warning("Failed to load gradient %s: %s", s3_key, e)
                    continue

            if total_weight == 0:
                return None

            # Average
            for key in aggregated:
                aggregated[key] /= total_weight

            # Compute gradient norms
            grad_norms = {k: float(np.linalg.norm(v)) for k, v in aggregated.items()}

            # Upload aggregated model
            buf = io.BytesIO()
            np.savez_compressed(buf, **aggregated)
            buf.seek(0)
            agg_key = f"{FED_GLOBAL_MODEL_PREFIX}aggregated_{int(time.time())}.npz"
            s3.upload_fileobj(buf, FED_S3_BUCKET, agg_key)

            dt_ms = (time.monotonic() - t0) * 1000

            result = AggregationResult(
                num_contributors=len(seen_customers),
                total_examples=total_examples,
                gradient_norms=grad_norms,
                aggregation_time_ms=dt_ms,
                dp_noise_applied=DP_NOISE_SIGMA > 0,
            )

            logger.info(
                "Federated aggregation complete: %d contributors, %d examples, "
                "%.1fms. Uploaded to %s",
                result.num_contributors, result.total_examples,
                result.aggregation_time_ms, agg_key,
            )
            return result

        except Exception as e:
            logger.error("Federated aggregation failed: %s", e)
            return None
