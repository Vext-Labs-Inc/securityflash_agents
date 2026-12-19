"""
VEXT Brain - Attack Sequence Encoder (Layer 15 component)

Contrastive encoder that maps attack sequence contexts into 128-dim
embeddings for the RAP (Retrieval-Augmented Policy) FAISS index.

Training:
  - Positive pairs: subsequences from same vuln_class + similar tech stack
  - Negative pairs: subsequences from different vuln_class or different tech
  - Loss: NT-Xent (same as Layer 11 contrastive encoder)

The encoder takes a 128-dim raw context vector (from encode_rap_context)
and projects it into a learned 128-dim embedding space where similar
attack contexts cluster together.

Usage:
    # Training
    trainer = SequenceEncoderTrainer(lr=3e-4)
    trainer.fit(train_data, epochs=30, batch_size=256)
    trainer.export_onnx("models/vext-brain-v1/sequence_encoder.onnx")

    # Inference
    encoder = SequenceEncoderONNX("models/vext-brain-v1/sequence_encoder.onnx")
    embedding = encoder.encode(context_vector)  # (128,) → (128,)
"""

import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple

import numpy as np

from ml.rl.retrieval_policy import RAP_CONTEXT_DIM, encode_rap_context

logger = logging.getLogger(__name__)

SEQUENCE_EMBEDDING_DIM = 128


# ── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class SequenceSample:
    """A labeled attack subsequence for contrastive training."""
    context: np.ndarray           # (128,) from encode_rap_context
    actions: List[str]            # action command_ids in order
    vuln_class: str               # what vulnerability was found
    tech_stack: List[str] = field(default_factory=list)
    waf_vendor: str = "none"
    run_id: str = ""
    finding_id: str = ""


# ── Sequence Encoder (NumPy inference) ────────────────────────────────────────

class SequenceEncoderNumpy:
    """
    MLP encoder: 128-dim context → 128-dim learned embedding.

    Architecture:
        Linear(128, 256) → BN → ReLU → Dropout(0.1)
        Linear(256, 128) → L2 normalize

    Used for ONNX-free inference when onnxruntime is not available.
    """

    def __init__(self, weights: Optional[Dict[str, np.ndarray]] = None):
        self.weights = weights

    def encode(self, context: np.ndarray) -> np.ndarray:
        """Encode a single context vector."""
        if self.weights is None:
            raise RuntimeError("Weights not loaded")

        single = context.ndim == 1
        if single:
            context = context.reshape(1, -1)

        # Layer 1: Linear(128, 256) + BN + ReLU
        h = context @ self.weights["w1"].T + self.weights["b1"]
        h = self._batch_norm(h, "bn1")
        h = np.maximum(h, 0)

        # Layer 2: Linear(256, 128)
        h = h @ self.weights["w2"].T + self.weights["b2"]

        # L2 normalize
        norm = np.linalg.norm(h, axis=-1, keepdims=True)
        h = h / np.maximum(norm, 1e-8)

        return h.squeeze(0) if single else h

    def _batch_norm(self, x: np.ndarray, prefix: str) -> np.ndarray:
        mean = self.weights[f"{prefix}_mean"]
        var = self.weights[f"{prefix}_var"]
        gamma = self.weights[f"{prefix}_weight"]
        beta = self.weights[f"{prefix}_bias"]
        return gamma * (x - mean) / np.sqrt(var + 1e-5) + beta

    def load_weights(self, path: str):
        data = np.load(path)
        self.weights = {key: data[key] for key in data.files}

    def save_weights(self, path: str):
        if self.weights is None:
            raise RuntimeError("No weights to save")
        np.savez_compressed(path, **self.weights)


# ── ONNX Inference ────────────────────────────────────────────────────────────

class SequenceEncoderONNX:
    """
    ONNX-based sequence encoder for production inference.

    Takes 128-dim raw context → 128-dim learned embedding.
    Inference: <0.1ms on CPU.
    """

    def __init__(self, model_path: str):
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError("onnxruntime required: pip install onnxruntime")

        self._session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"],
        )
        logger.info(f"Loaded sequence encoder from {model_path}")

    def encode(self, context: np.ndarray) -> np.ndarray:
        """
        Encode a context vector.

        Args:
            context: (128,) raw context from encode_rap_context

        Returns:
            (128,) L2-normalized embedding
        """
        if context.ndim == 1:
            context = context.reshape(1, -1)
        result = self._session.run(
            None,
            {"context": context.astype(np.float32)},
        )[0]
        return result.squeeze(0)

    def encode_batch(self, contexts: np.ndarray) -> np.ndarray:
        """
        Encode a batch of contexts.

        Args:
            contexts: (N, 128)

        Returns:
            (N, 128) L2-normalized embeddings
        """
        return self._session.run(
            None,
            {"context": contexts.astype(np.float32)},
        )[0]


# ── Trainer (PyTorch) ─────────────────────────────────────────────────────────

class SequenceEncoderTrainer:
    """
    Contrastive training loop for the sequence encoder.

    Pairs are constructed by grouping subsequences by vuln_class.
    Positive: same vuln_class, different target/run.
    Negative: different vuln_class (in-batch negatives via NT-Xent).

    Hyperparameters:
        lr: 3e-4 (AdamW)
        weight_decay: 1e-4
        temperature: 0.07
        epochs: 30
        batch_size: 256
    """

    def __init__(
        self,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        temperature: float = 0.07,
    ):
        self.lr = lr
        self.weight_decay = weight_decay
        self.temperature = temperature
        self._model = None
        self._optimizer = None

    def _build_model(self):
        import torch
        import torch.nn as nn

        class Encoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(RAP_CONTEXT_DIM, 256),
                    nn.BatchNorm1d(256),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(256, SEQUENCE_EMBEDDING_DIM),
                )

            def forward(self, x):
                h = self.net(x)
                return torch.nn.functional.normalize(h, dim=-1)

        self._model = Encoder()
        self._optimizer = torch.optim.AdamW(
            self._model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

    def fit(
        self,
        samples: List[SequenceSample],
        epochs: int = 30,
        batch_size: int = 256,
        seed: int = 42,
    ) -> Dict[str, List[float]]:
        """Train the sequence encoder with NT-Xent loss."""
        import torch
        import torch.nn.functional as F

        if self._model is None:
            self._build_model()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(device)

        rng = np.random.default_rng(seed)

        # Group by vuln class
        by_class: Dict[str, List[int]] = {}
        for i, s in enumerate(samples):
            by_class.setdefault(s.vuln_class, []).append(i)
        valid_classes = [c for c, idxs in by_class.items() if len(idxs) >= 2]

        steps_per_epoch = max(len(samples) // batch_size, 1)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self._optimizer, T_max=epochs * steps_per_epoch, eta_min=1e-5
        )

        history = {"train_loss": []}

        for epoch in range(epochs):
            self._model.train()
            epoch_losses = []

            for _ in range(steps_per_epoch):
                # Construct positive pairs
                anchors = np.zeros((batch_size, RAP_CONTEXT_DIM), dtype=np.float32)
                positives = np.zeros((batch_size, RAP_CONTEXT_DIM), dtype=np.float32)

                for b in range(batch_size):
                    cls = valid_classes[rng.integers(len(valid_classes))]
                    idxs = by_class[cls]
                    i, j = rng.choice(len(idxs), size=2, replace=False)
                    anchors[b] = samples[idxs[i]].context
                    positives[b] = samples[idxs[j]].context

                a_t = torch.from_numpy(anchors).to(device)
                p_t = torch.from_numpy(positives).to(device)

                z_i = self._model(a_t)
                z_j = self._model(p_t)

                # NT-Xent loss
                N = batch_size
                z = torch.cat([z_i, z_j], dim=0)
                sim = F.cosine_similarity(z.unsqueeze(0), z.unsqueeze(1), dim=-1)
                sim = sim / self.temperature
                mask = torch.eye(2 * N, device=device, dtype=torch.bool)
                sim.masked_fill_(mask, -1e9)
                labels = torch.cat([
                    torch.arange(N, 2 * N, device=device),
                    torch.arange(N, device=device),
                ])
                loss = F.cross_entropy(sim, labels)

                self._optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                self._optimizer.step()
                scheduler.step()

                epoch_losses.append(loss.item())

            avg_loss = np.mean(epoch_losses)
            history["train_loss"].append(avg_loss)
            logger.info(f"Epoch {epoch+1}/{epochs}: loss={avg_loss:.4f}")

        self._model.to("cpu")
        return history

    def export_onnx(self, path: str):
        """Export encoder to ONNX."""
        import torch

        if self._model is None:
            raise RuntimeError("Model not trained")

        self._model.eval()
        dummy = torch.randn(1, RAP_CONTEXT_DIM)
        torch.onnx.export(
            self._model,
            dummy,
            path,
            input_names=["context"],
            output_names=["embedding"],
            dynamic_axes={
                "context": {0: "batch"},
                "embedding": {0: "batch"},
            },
            opset_version=14,
        )
        logger.info(f"Exported sequence encoder to ONNX: {path}")

    def export_numpy(self, path: str):
        """Export weights as numpy for ONNX-free inference."""
        if self._model is None:
            raise RuntimeError("Model not trained")

        self._model.eval()
        state = self._model.state_dict()
        weights = {
            "w1": state["net.0.weight"].numpy(),
            "b1": state["net.0.bias"].numpy(),
            "bn1_weight": state["net.1.weight"].numpy(),
            "bn1_bias": state["net.1.bias"].numpy(),
            "bn1_mean": state["net.1.running_mean"].numpy(),
            "bn1_var": state["net.1.running_var"].numpy(),
            "w2": state["net.4.weight"].numpy(),
            "b2": state["net.4.bias"].numpy(),
        }
        np.savez_compressed(path, **weights)
        logger.info(f"Exported sequence encoder numpy weights: {path}")


# ── Dataset Builder ───────────────────────────────────────────────────────────

_SUBSEQUENCE_SQL = """
WITH finding_actions AS (
    SELECT
        f.id AS finding_id,
        f.run_id,
        f.category AS vuln_class,
        f.severity,
        f.target_url,
        f.created_at AS finding_time
    FROM findings f
    WHERE f.validation_status = 'VALIDATED'
      AND f.is_false_positive = FALSE
)
SELECT
    fa.finding_id,
    fa.run_id,
    fa.vuln_class,
    fa.severity,
    fa.target_url,
    r.tech_stack,
    r.waf_detected,
    r.waf_vendor,
    -- Get preceding actions
    (
        SELECT json_agg(sub.command_id ORDER BY sub.created_at DESC)
        FROM (
            SELECT et.command_id, et.created_at
            FROM execution_telemetry et
            WHERE et.run_id = fa.run_id
              AND et.created_at <= fa.finding_time
            ORDER BY et.created_at DESC
            LIMIT 15
        ) sub
    ) AS preceding_actions
FROM finding_actions fa
JOIN runs r ON r.id = fa.run_id
WHERE fa.vuln_class IS NOT NULL
"""


def extract_sequence_samples(db_url: str) -> List[SequenceSample]:
    """
    Extract labeled subsequences from DB for contrastive training.

    Each sample = context of a run + the 15 actions preceding a finding.

    Returns:
        List of SequenceSample objects
    """
    import psycopg2

    conn = psycopg2.connect(db_url)
    samples = []

    try:
        with conn.cursor() as cur:
            cur.execute(_SUBSEQUENCE_SQL)
            columns = [desc[0] for desc in cur.description]

            for row in cur:
                row_dict = dict(zip(columns, row))

                actions = row_dict.get("preceding_actions") or []
                if not actions:
                    continue

                # Build context vector
                tech_stack = row_dict.get("tech_stack") or []
                if isinstance(tech_stack, str):
                    tech_stack = [t.strip() for t in tech_stack.split(",")]

                context = encode_rap_context(
                    tech_stack=tech_stack,
                    waf_vendor=row_dict.get("waf_vendor", "none"),
                    waf_detected=bool(row_dict.get("waf_detected", False)),
                )

                from ml.rl.response_dataset import normalize_vuln_class
                vuln_class = normalize_vuln_class(row_dict.get("vuln_class"))

                samples.append(SequenceSample(
                    context=context,
                    actions=actions[:15],
                    vuln_class=vuln_class,
                    tech_stack=tech_stack,
                    waf_vendor=row_dict.get("waf_vendor", "none"),
                    run_id=str(row_dict.get("run_id", "")),
                    finding_id=str(row_dict.get("finding_id", "")),
                ))

    finally:
        conn.close()

    logger.info(f"Extracted {len(samples)} subsequence samples")
    return samples
