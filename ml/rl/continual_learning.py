"""
VEXT Brain — Continual Learning (EWC + Replay Buffer)

Prevents catastrophic forgetting during incremental brain retraining.

Two complementary mechanisms:
  1. EWC (Elastic Weight Consolidation): Penalizes large changes to
     parameters that were important for previous tasks.
  2. Replay Buffer: Maintains a reservoir of past trajectories and
     mixes them with new data during training.

Reference: Kirkpatrick et al., "Overcoming catastrophic forgetting
in neural networks" (PNAS 2017)

Usage:
    ewc = EWCRegularizer()
    ewc.compute_fisher(model, data_loader)
    ewc_loss = ewc.penalty(model)  # Add to training loss

    buffer = ReplayBuffer(max_size=50000)
    buffer.add(new_trajectories)
    mixed = buffer.mix_with_new(new_data, replay_ratio=0.2)
"""

import gc
import io
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Lazy torch import for environments without GPU
_torch = None
_nn = None


def _ensure_torch():
    global _torch, _nn
    if _torch is None:
        import torch
        import torch.nn as nn
        _torch = torch
        _nn = nn


# ── EWC Regularizer ──────────────────────────────────────────────────────────


class EWCRegularizer:
    """
    Elastic Weight Consolidation regularizer.

    Computes the Fisher Information Matrix (diagonal approximation)
    from the current production model, then penalizes deviations
    from those parameters during new training.

    EWC loss = lambda * sum_i F_i * (theta_i - theta_old_i)^2
    """

    def __init__(self, lambda_ewc: float = 5000.0):
        """
        Args:
            lambda_ewc: Regularization strength. Higher = more conservative.
                        Default 5000 per Kirkpatrick et al. recommendation.
        """
        self.lambda_ewc = float(os.getenv("EWC_LAMBDA", str(lambda_ewc)))
        self._fisher: Dict[str, Any] = {}
        self._old_params: Dict[str, Any] = {}

    def compute_fisher(self, model, data_loader, num_samples: int = 2000) -> None:
        """
        Compute diagonal Fisher Information Matrix from the current model.

        Uses empirical Fisher: F_i = E[(d log p(a|s) / d theta_i)^2]

        Args:
            model: PyTorch model (BCPolicy or QNetwork).
            data_loader: DataLoader with (state, action_type, tool) batches.
            num_samples: Max samples for Fisher estimation.
        """
        _ensure_torch()
        model.eval()

        # Initialize Fisher accumulators
        fisher = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                fisher[name] = _torch.zeros_like(param.data)

        # Accumulate squared gradients
        count = 0
        for batch in data_loader:
            if count >= num_samples:
                break

            state = batch["state"].to(next(model.parameters()).device)
            action_type = batch["action_type"].to(state.device)

            model.zero_grad()

            # Forward pass
            outputs = model(state)
            if isinstance(outputs, tuple):
                at_logits = outputs[0]
            else:
                at_logits = outputs

            # Log-likelihood of dataset actions
            log_probs = _torch.nn.functional.log_softmax(at_logits, dim=1)
            selected_log_probs = log_probs.gather(1, action_type.unsqueeze(1)).squeeze(1)
            loss = -selected_log_probs.mean()
            loss.backward()

            for name, param in model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    fisher[name] += param.grad.data.pow(2) * state.size(0)

            count += state.size(0)

        # Normalize
        for name in fisher:
            fisher[name] /= max(count, 1)

        self._fisher = {k: v.cpu() for k, v in fisher.items()}
        self._old_params = {
            k: v.data.clone().cpu()
            for k, v in model.named_parameters()
            if k in fisher
        }

        logger.info(
            "Fisher computed: %d parameters, %d samples, mean Fisher=%.6f",
            len(fisher), count,
            np.mean([f.mean().item() for f in fisher.values()]),
        )

    def penalty(self, model) -> "torch.Tensor":
        """
        Compute EWC penalty loss.

        Args:
            model: Current model being trained.

        Returns:
            Scalar tensor: lambda * sum_i F_i * (theta_i - theta_old_i)^2
        """
        _ensure_torch()

        if not self._fisher:
            return _torch.tensor(0.0, device=next(model.parameters()).device)

        device = next(model.parameters()).device
        ewc_loss = _torch.tensor(0.0, device=device)

        for name, param in model.named_parameters():
            if name in self._fisher:
                fisher = self._fisher[name].to(device)
                old_param = self._old_params[name].to(device)
                ewc_loss += (fisher * (param - old_param).pow(2)).sum()

        return self.lambda_ewc * ewc_loss

    def save(self, path: str) -> None:
        """Save Fisher matrix and old params to disk."""
        _ensure_torch()
        _torch.save({
            "fisher": self._fisher,
            "old_params": self._old_params,
            "lambda_ewc": self.lambda_ewc,
        }, path)
        logger.info("EWC state saved to %s", path)

    def load(self, path: str) -> bool:
        """Load Fisher matrix and old params from disk."""
        _ensure_torch()
        if not os.path.exists(path):
            logger.debug("No EWC state at %s", path)
            return False

        data = _torch.load(path, map_location="cpu")
        self._fisher = data["fisher"]
        self._old_params = data["old_params"]
        self.lambda_ewc = data.get("lambda_ewc", self.lambda_ewc)
        logger.info("EWC state loaded: %d parameters", len(self._fisher))
        return True

    def save_to_s3(self, s3_bucket: str, s3_key: str = "models/ewc_state.pt") -> bool:
        """Save EWC state to S3."""
        _ensure_torch()
        try:
            import boto3
            buf = io.BytesIO()
            _torch.save({
                "fisher": self._fisher,
                "old_params": self._old_params,
                "lambda_ewc": self.lambda_ewc,
            }, buf)
            buf.seek(0)
            s3 = boto3.client("s3", region_name="us-east-1")
            s3.put_object(Bucket=s3_bucket, Key=s3_key, Body=buf.read())
            logger.info("EWC state uploaded to s3://%s/%s", s3_bucket, s3_key)
            return True
        except Exception as e:
            logger.warning("Failed to save EWC to S3: %s", e)
            return False

    def load_from_s3(self, s3_bucket: str, s3_key: str = "models/ewc_state.pt") -> bool:
        """Load EWC state from S3."""
        _ensure_torch()
        try:
            import boto3
            s3 = boto3.client("s3", region_name="us-east-1")
            resp = s3.get_object(Bucket=s3_bucket, Key=s3_key)
            buf = io.BytesIO(resp["Body"].read())
            data = _torch.load(buf, map_location="cpu")
            self._fisher = data["fisher"]
            self._old_params = data["old_params"]
            self.lambda_ewc = data.get("lambda_ewc", self.lambda_ewc)
            logger.info("EWC state loaded from S3: %d parameters", len(self._fisher))
            return True
        except Exception as e:
            logger.debug("No EWC state in S3: %s", e)
            return False


# ── Replay Buffer ────────────────────────────────────────────────────────────


@dataclass
class ReplayRecord:
    """A single state-action-reward record for replay."""
    state: np.ndarray
    action_type_idx: int
    tool_idx: int
    reward: float
    run_id: str = ""
    timestamp: str = ""


class ReplayBuffer:
    """
    Experience replay buffer with reservoir sampling.

    Maintains a fixed-size buffer of past trajectories.
    New data is added via reservoir sampling to maintain
    a representative sample without growing unbounded.

    Supports stratified sampling by outcome type for balanced replay.
    """

    def __init__(self, max_size: int = 50000, seed: int = 42):
        """
        Args:
            max_size: Maximum number of records in the buffer.
        """
        self.max_size = max_size
        self._buffer: List[Dict[str, Any]] = []
        self._total_seen = 0
        self._rng = np.random.RandomState(seed)

    def __len__(self) -> int:
        return len(self._buffer)

    def add(self, records: List[Dict[str, Any]]) -> int:
        """
        Add records using reservoir sampling.

        Args:
            records: List of dicts with state/action/reward data.

        Returns:
            Number of records actually added/replaced.
        """
        added = 0
        for record in records:
            self._total_seen += 1
            if len(self._buffer) < self.max_size:
                self._buffer.append(record)
                added += 1
            else:
                # Reservoir sampling: replace random element with probability max_size/total_seen
                j = self._rng.randint(0, self._total_seen)
                if j < self.max_size:
                    self._buffer[j] = record
                    added += 1

        logger.info(
            "Replay buffer: added %d, total_seen=%d, buffer_size=%d/%d",
            added, self._total_seen, len(self._buffer), self.max_size,
        )
        return added

    def sample(
        self,
        n: int,
        strategy: str = "uniform",
    ) -> List[Dict[str, Any]]:
        """
        Sample records from the buffer.

        Args:
            n: Number of records to sample.
            strategy: "uniform" or "stratified" (by reward sign).

        Returns:
            List of sampled records.
        """
        if not self._buffer:
            return []

        n = min(n, len(self._buffer))

        if strategy == "stratified":
            return self._stratified_sample(n)

        indices = self._rng.choice(len(self._buffer), size=n, replace=False)
        return [self._buffer[i] for i in indices]

    def _stratified_sample(self, n: int) -> List[Dict[str, Any]]:
        """Sample proportionally by reward sign (positive/negative/zero)."""
        positive = [r for r in self._buffer if r.get("reward", 0) > 0]
        negative = [r for r in self._buffer if r.get("reward", 0) < 0]
        neutral = [r for r in self._buffer if r.get("reward", 0) == 0]

        total = len(positive) + len(negative) + len(neutral)
        if total == 0:
            return []

        n_pos = max(1, int(n * len(positive) / total)) if positive else 0
        n_neg = max(1, int(n * len(negative) / total)) if negative else 0
        n_neu = n - n_pos - n_neg

        result = []
        for group, count in [(positive, n_pos), (negative, n_neg), (neutral, n_neu)]:
            if group and count > 0:
                count = min(count, len(group))
                indices = self._rng.choice(len(group), size=count, replace=False)
                result.extend(group[i] for i in indices)

        return result

    def mix_with_new(
        self,
        new_data: List[Dict[str, Any]],
        replay_ratio: float = 0.2,
    ) -> List[Dict[str, Any]]:
        """
        Mix replay buffer data with new data.

        Args:
            new_data: Fresh training data.
            replay_ratio: Fraction of final dataset from replay buffer.

        Returns:
            Combined dataset with replay data mixed in.
        """
        ratio = float(os.getenv("REPLAY_RATIO", str(replay_ratio)))

        if not self._buffer or ratio <= 0:
            return new_data

        n_replay = int(len(new_data) * ratio / (1 - ratio))
        n_replay = min(n_replay, len(self._buffer))

        replay_data = self.sample(n_replay, strategy="stratified")

        mixed = new_data + replay_data
        self._rng.shuffle(mixed)

        logger.info(
            "Mixed data: %d new + %d replay = %d total (replay_ratio=%.2f)",
            len(new_data), len(replay_data), len(mixed), ratio,
        )
        return mixed

    def save(self, path: str) -> None:
        """Save buffer to disk as compressed numpy archive."""
        if not self._buffer:
            return

        np.savez_compressed(
            path,
            buffer_data=np.array(
                [(r.get("state", []), r.get("action_type_idx", 0),
                  r.get("tool_idx", 0), r.get("reward", 0.0))
                 for r in self._buffer],
                dtype=object,
            ),
            total_seen=np.array([self._total_seen]),
            metadata=[{k: v for k, v in r.items() if k not in ("state",)}
                       for r in self._buffer[:100]],  # Sample metadata
        )
        logger.info("Replay buffer saved to %s (%d records)", path, len(self._buffer))

    def load(self, path: str) -> bool:
        """Load buffer from disk."""
        if not os.path.exists(path):
            return False

        try:
            data = np.load(path, allow_pickle=True)
            raw = data["buffer_data"]
            self._buffer = []
            for item in raw:
                if len(item) >= 4:
                    self._buffer.append({
                        "state": np.array(item[0], dtype=np.float32) if hasattr(item[0], '__len__') else np.zeros(1),
                        "action_type_idx": int(item[1]),
                        "tool_idx": int(item[2]),
                        "reward": float(item[3]),
                    })
            self._total_seen = int(data["total_seen"][0]) if "total_seen" in data else len(self._buffer)
            logger.info("Replay buffer loaded: %d records", len(self._buffer))
            return True
        except Exception as e:
            logger.warning("Failed to load replay buffer: %s", e)
            return False

    def save_to_s3(self, s3_bucket: str, s3_key: str = "models/replay_buffer.npz") -> bool:
        """Save buffer to S3."""
        local_path = "/tmp/replay_buffer.npz"
        try:
            self.save(local_path)
            import boto3
            s3 = boto3.client("s3", region_name="us-east-1")
            s3.upload_file(local_path, s3_bucket, s3_key)
            logger.info("Replay buffer uploaded to s3://%s/%s", s3_bucket, s3_key)
            return True
        except Exception as e:
            logger.warning("Failed to save replay buffer to S3: %s", e)
            return False
        finally:
            if os.path.exists(local_path):
                os.remove(local_path)

    def load_from_s3(self, s3_bucket: str, s3_key: str = "models/replay_buffer.npz") -> bool:
        """Load buffer from S3."""
        local_path = "/tmp/replay_buffer.npz"
        try:
            import boto3
            s3 = boto3.client("s3", region_name="us-east-1")
            s3.download_file(s3_bucket, s3_key, local_path)
            result = self.load(local_path)
            return result
        except Exception as e:
            logger.debug("No replay buffer in S3: %s", e)
            return False
        finally:
            if os.path.exists(local_path):
                os.remove(local_path)
