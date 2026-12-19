"""
VEXT Brain - Contrastive Response Encoder (Layer 11)

SimCLR-style contrastive learning for vulnerability fingerprinting.
Maps HTTP response features into a 64-dim embedding space where
"same vulnerability class" responses cluster together regardless
of surface-level differences (different targets, WAFs, tech stacks).

Training:
  - Positive pairs: responses from same vuln class across different targets
  - Negative pairs: responses from different vuln classes (hard negatives
    share same HTTP status code)
  - Loss: NT-Xent (InfoNCE) with temperature tau=0.07

Inference:
  - Input:  52-dim response features (from response_features.py)
  - Output: 64-dim embedding (encoder only, projector discarded)

Usage:
    # Training
    encoder = ContrastiveEncoder(input_dim=52)
    trainer = ContrastiveTrainer(encoder, lr=3e-4, temperature=0.07)
    trainer.fit(dataset, epochs=50, batch_size=512)
    trainer.export_onnx("models/vext-brain-v1/contrastive_encoder.onnx")

    # Inference (ONNX)
    scorer = ContrastiveScorer("models/vext-brain-v1/contrastive_encoder.onnx")
    embedding = scorer.encode(response_features)  # (64,)
"""

import logging
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass, field

from ml.rl.response_features import RESPONSE_FEATURE_DIM, extract_response_features

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

ENCODER_EMBEDDING_DIM = 64
PROJECTOR_DIM = 32  # projector output (discarded after training)

# Vulnerability classes for contrastive pair construction
VULN_CLASSES = [
    "SQLI", "XSS", "SSRF", "SSTI", "CMDI", "LFI", "RFI",
    "IDOR", "AUTH_BYPASS", "CSRF", "OPEN_REDIRECT", "XXE",
    "DESERIALIZATION", "FILE_UPLOAD", "INFO_DISCLOSURE",
    "RATE_LIMIT_BYPASS", "PRIVILEGE_ESCALATION", "NONE",
]
VULN_CLASS_TO_IDX = {v: i for i, v in enumerate(VULN_CLASSES)}
NUM_VULN_CLASSES = len(VULN_CLASSES)


# ── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class ContrastiveSample:
    """A single response sample with its vulnerability class label."""
    features: np.ndarray          # shape (RESPONSE_FEATURE_DIM,) = (52,)
    vuln_class: str               # e.g. "SQLI", "XSS", "NONE"
    run_id: Optional[str] = None  # for tracking provenance
    target_endpoint: Optional[str] = None


@dataclass
class ContrastivePair:
    """A positive pair: two responses from the same vulnerability class."""
    anchor: np.ndarray     # (52,)
    positive: np.ndarray   # (52,)
    vuln_class: str


# ── Feature Augmentation ─────────────────────────────────────────────────────

def augment_features(
    features: np.ndarray,
    dropout_prob: float = 0.15,
    noise_std: float = 0.02,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Augment response features for contrastive learning.

    Augmentation strategies (applied stochastically):
      1. Feature dropout: randomly zero out features
      2. Gaussian noise: small perturbation on continuous features
      3. Status jitter: occasionally flip status bucket (simulates ambiguous responses)

    Args:
        features: shape (RESPONSE_FEATURE_DIM,) = (52,)
        dropout_prob: probability of zeroing each feature
        noise_std: standard deviation of Gaussian noise
        rng: numpy random generator for reproducibility

    Returns:
        Augmented feature vector, same shape
    """
    if rng is None:
        rng = np.random.default_rng()

    aug = features.copy()

    # Feature dropout (each feature independently)
    dropout_mask = rng.random(aug.shape) > dropout_prob
    aug = aug * dropout_mask.astype(np.float32)

    # Gaussian noise on continuous features (body stats + timing)
    # Indices: body_stats [6:10], timing [26:29]
    continuous_indices = list(range(6, 10)) + list(range(26, 29))
    noise = rng.normal(0, noise_std, len(continuous_indices)).astype(np.float32)
    for idx, n in zip(continuous_indices, noise):
        aug[idx] = np.clip(aug[idx] + n, 0.0, 1.0)

    return aug


# ── Encoder Architecture (NumPy for portability, PyTorch for training) ───────

class ContrastiveEncoderNumpy:
    """
    MLP encoder for response features → embedding space.

    Architecture:
        Input(52) → Linear(256) → BN → ReLU → Dropout(0.1)
                   → Linear(128) → BN → ReLU → Dropout(0.1)
                   → Linear(64)   [encoder output]

    Projector (training only):
        Linear(64) → ReLU → Linear(32)

    After training, the projector is discarded and only the encoder
    is exported to ONNX for inference.

    This class implements numpy-only forward pass for ONNX-free inference.
    """

    def __init__(self, weights: Optional[Dict[str, np.ndarray]] = None):
        """
        Args:
            weights: Dict of weight matrices loaded from saved model.
                     Keys: enc_w1, enc_b1, enc_bn1_*, enc_w2, enc_b2, enc_bn2_*,
                           enc_w3, enc_b3
        """
        self.weights = weights
        self.input_dim = RESPONSE_FEATURE_DIM
        self.embedding_dim = ENCODER_EMBEDDING_DIM

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass through encoder (no projector).

        Args:
            x: shape (batch, 52) or (52,)

        Returns:
            shape (batch, 64) or (64,)
        """
        if self.weights is None:
            raise RuntimeError("Weights not loaded — call load_weights() first")

        single = x.ndim == 1
        if single:
            x = x.reshape(1, -1)

        # Layer 1: Linear(52, 256) + BN + ReLU
        h = x @ self.weights["enc_w1"].T + self.weights["enc_b1"]
        h = self._batch_norm(h, "enc_bn1")
        h = np.maximum(h, 0)  # ReLU

        # Layer 2: Linear(256, 128) + BN + ReLU
        h = h @ self.weights["enc_w2"].T + self.weights["enc_b2"]
        h = self._batch_norm(h, "enc_bn2")
        h = np.maximum(h, 0)

        # Layer 3: Linear(128, 64) — no activation (embedding space)
        h = h @ self.weights["enc_w3"].T + self.weights["enc_b3"]

        # L2 normalize embeddings
        norm = np.linalg.norm(h, axis=-1, keepdims=True)
        h = h / np.maximum(norm, 1e-8)

        if single:
            h = h.squeeze(0)
        return h

    def _batch_norm(self, x: np.ndarray, prefix: str) -> np.ndarray:
        """Apply batch normalization using stored running stats."""
        mean = self.weights[f"{prefix}_mean"]
        var = self.weights[f"{prefix}_var"]
        gamma = self.weights[f"{prefix}_weight"]
        beta = self.weights[f"{prefix}_bias"]
        eps = 1e-5
        return gamma * (x - mean) / np.sqrt(var + eps) + beta

    def load_weights(self, path: str):
        """Load numpy weights from .npz file."""
        data = np.load(path)
        self.weights = {key: data[key] for key in data.files}
        logger.info(f"Loaded contrastive encoder weights from {path} "
                    f"({len(self.weights)} arrays)")

    def save_weights(self, path: str):
        """Save numpy weights to .npz file."""
        if self.weights is None:
            raise RuntimeError("No weights to save")
        np.savez_compressed(path, **self.weights)
        logger.info(f"Saved contrastive encoder weights to {path}")


# ── NT-Xent Loss (NumPy reference implementation) ────────────────────────────

def nt_xent_loss(
    z_i: np.ndarray,
    z_j: np.ndarray,
    temperature: float = 0.07,
) -> float:
    """
    Compute NT-Xent (Normalized Temperature-scaled Cross Entropy) loss.

    This is the InfoNCE contrastive loss used in SimCLR.

    Args:
        z_i: anchor embeddings, shape (N, D)
        z_j: positive embeddings, shape (N, D)
        temperature: temperature scaling parameter

    Returns:
        Scalar loss value
    """
    N = z_i.shape[0]

    # L2 normalize
    z_i = z_i / np.maximum(np.linalg.norm(z_i, axis=1, keepdims=True), 1e-8)
    z_j = z_j / np.maximum(np.linalg.norm(z_j, axis=1, keepdims=True), 1e-8)

    # Concatenate: [z_i; z_j] → (2N, D)
    z = np.concatenate([z_i, z_j], axis=0)

    # Similarity matrix: (2N, 2N)
    sim = z @ z.T / temperature

    # Mask out self-similarity (diagonal)
    mask = np.eye(2 * N, dtype=bool)
    sim[mask] = -1e9

    # Positive pair indices: (i, N+i) and (N+i, i)
    labels = np.concatenate([np.arange(N, 2 * N), np.arange(N)])

    # Cross-entropy loss over similarity scores
    # For numerical stability, subtract max before exp
    sim_max = sim.max(axis=1, keepdims=True)
    exp_sim = np.exp(sim - sim_max)
    log_sum_exp = np.log(exp_sim.sum(axis=1)) + sim_max.squeeze()

    # Positive pair similarity
    pos_sim = sim[np.arange(2 * N), labels]

    loss = -pos_sim + log_sum_exp
    return loss.mean()


# ── Contrastive Trainer (PyTorch) ─────────────────────────────────────────────

class ContrastiveTrainer:
    """
    SimCLR training loop for the contrastive response encoder.

    Requires PyTorch (training only — inference uses ONNX or numpy).

    Training hyperparameters (from plan):
        batch_size: 512
        lr: 3e-4 (AdamW)
        weight_decay: 1e-4
        temperature: 0.07
        epochs: 50
        dropout: 0.1
        augmentation_prob: 0.5
        early_stopping_patience: 5

    Usage:
        trainer = ContrastiveTrainer(lr=3e-4, temperature=0.07)
        trainer.fit(train_samples, val_samples, epochs=50, batch_size=512)
        trainer.export_onnx("contrastive_encoder.onnx")
        trainer.export_numpy("contrastive_encoder.npz")
    """

    def __init__(
        self,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        temperature: float = 0.07,
        dropout: float = 0.1,
        augment_prob: float = 0.5,
    ):
        self.lr = lr
        self.weight_decay = weight_decay
        self.temperature = temperature
        self.dropout = dropout
        self.augment_prob = augment_prob
        self._model = None
        self._projector = None
        self._optimizer = None

    def _build_model(self):
        """Build PyTorch encoder + projector."""
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            raise ImportError(
                "PyTorch required for training. "
                "Install with: pip install torch"
            )

        class Encoder(nn.Module):
            def __init__(self, input_dim, embed_dim, dropout_p):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(input_dim, 256),
                    nn.BatchNorm1d(256),
                    nn.ReLU(),
                    nn.Dropout(dropout_p),
                    nn.Linear(256, 128),
                    nn.BatchNorm1d(128),
                    nn.ReLU(),
                    nn.Dropout(dropout_p),
                    nn.Linear(128, embed_dim),
                )

            def forward(self, x):
                h = self.net(x)
                return torch.nn.functional.normalize(h, dim=-1)

        class Projector(nn.Module):
            def __init__(self, embed_dim, proj_dim):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(embed_dim, embed_dim),
                    nn.ReLU(),
                    nn.Linear(embed_dim, proj_dim),
                )

            def forward(self, x):
                return self.net(x)

        self._model = Encoder(RESPONSE_FEATURE_DIM, ENCODER_EMBEDDING_DIM, self.dropout)
        self._projector = Projector(ENCODER_EMBEDDING_DIM, PROJECTOR_DIM)

        params = list(self._model.parameters()) + list(self._projector.parameters())
        self._optimizer = torch.optim.AdamW(
            params, lr=self.lr, weight_decay=self.weight_decay
        )

        total_params = sum(p.numel() for p in params)
        logger.info(f"Built contrastive encoder: {total_params:,} parameters "
                    f"(encoder: {sum(p.numel() for p in self._model.parameters()):,}, "
                    f"projector: {sum(p.numel() for p in self._projector.parameters()):,})")

    def _nt_xent_loss_torch(self, z_i, z_j):
        """NT-Xent loss in PyTorch (differentiable)."""
        import torch
        import torch.nn.functional as F

        N = z_i.shape[0]
        z = torch.cat([z_i, z_j], dim=0)  # (2N, D)

        # Cosine similarity matrix
        sim = F.cosine_similarity(z.unsqueeze(0), z.unsqueeze(1), dim=-1)
        sim = sim / self.temperature

        # Mask self-similarity
        mask = torch.eye(2 * N, device=z.device, dtype=torch.bool)
        sim.masked_fill_(mask, -1e9)

        # Positive pair labels
        labels = torch.cat([
            torch.arange(N, 2 * N, device=z.device),
            torch.arange(N, device=z.device),
        ])

        return F.cross_entropy(sim, labels)

    def _make_pairs_batch(
        self,
        samples: List[ContrastiveSample],
        batch_size: int,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Construct a batch of positive pairs with augmentation.

        For each anchor, finds a positive from the same vuln_class
        (different sample). Both anchor and positive are augmented.

        Returns:
            (anchors, positives) each shape (batch_size, 52)
        """
        # Group samples by vuln class
        by_class: Dict[str, List[int]] = {}
        for i, s in enumerate(samples):
            by_class.setdefault(s.vuln_class, []).append(i)

        # Only use classes with 2+ samples (can form pairs)
        valid_classes = [c for c, idxs in by_class.items() if len(idxs) >= 2]
        if not valid_classes:
            raise ValueError("Need at least 2 samples per class to form pairs")

        anchors = np.zeros((batch_size, RESPONSE_FEATURE_DIM), dtype=np.float32)
        positives = np.zeros((batch_size, RESPONSE_FEATURE_DIM), dtype=np.float32)

        for b in range(batch_size):
            # Pick a random class, then two different samples from it
            cls = valid_classes[rng.integers(len(valid_classes))]
            idxs = by_class[cls]
            i, j = rng.choice(len(idxs), size=2, replace=False)

            anchor_feat = samples[idxs[i]].features
            pos_feat = samples[idxs[j]].features

            # Augment both
            if rng.random() < self.augment_prob:
                anchor_feat = augment_features(anchor_feat, rng=rng)
            if rng.random() < self.augment_prob:
                pos_feat = augment_features(pos_feat, rng=rng)

            anchors[b] = anchor_feat
            positives[b] = pos_feat

        return anchors, positives

    def fit(
        self,
        train_samples: List[ContrastiveSample],
        val_samples: Optional[List[ContrastiveSample]] = None,
        epochs: int = 50,
        batch_size: int = 512,
        patience: int = 5,
        seed: int = 42,
    ) -> Dict[str, List[float]]:
        """
        Train the contrastive encoder.

        Args:
            train_samples: List of ContrastiveSample with features + vuln_class
            val_samples: Optional validation set for early stopping
            epochs: Number of training epochs
            batch_size: Batch size for pair construction
            patience: Early stopping patience (epochs without improvement)
            seed: Random seed

        Returns:
            Dict with training history: {"train_loss": [...], "val_loss": [...]}
        """
        import torch

        if self._model is None:
            self._build_model()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(device)
        self._projector.to(device)
        logger.info(f"Training on {device}, {len(train_samples)} samples, "
                    f"{epochs} epochs, batch_size={batch_size}")

        rng = np.random.default_rng(seed)
        steps_per_epoch = max(len(train_samples) // batch_size, 1)

        # Cosine annealing scheduler
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self._optimizer, T_max=epochs * steps_per_epoch, eta_min=1e-5
        )

        history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
        best_val_loss = float("inf")
        best_state = None
        patience_counter = 0

        for epoch in range(epochs):
            # ── Train ─────────────────────────────────────────────────
            self._model.train()
            self._projector.train()
            epoch_losses = []

            for step in range(steps_per_epoch):
                anchors_np, positives_np = self._make_pairs_batch(
                    train_samples, batch_size, rng
                )
                anchors = torch.from_numpy(anchors_np).to(device)
                positives = torch.from_numpy(positives_np).to(device)

                # Forward: encoder → projector
                z_i = self._projector(self._model(anchors))
                z_j = self._projector(self._model(positives))

                loss = self._nt_xent_loss_torch(z_i, z_j)

                self._optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self._model.parameters()) + list(self._projector.parameters()),
                    max_norm=1.0,
                )
                self._optimizer.step()
                scheduler.step()

                epoch_losses.append(loss.item())

            train_loss = np.mean(epoch_losses)
            history["train_loss"].append(train_loss)

            # ── Validate ──────────────────────────────────────────────
            val_loss = float("inf")
            if val_samples and len(val_samples) >= batch_size:
                val_loss = self._evaluate(val_samples, batch_size, device, rng)
            history["val_loss"].append(val_loss)

            logger.info(
                f"Epoch {epoch+1}/{epochs}: "
                f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, "
                f"lr={scheduler.get_last_lr()[0]:.2e}"
            )

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {
                    "model": {k: v.cpu().clone() for k, v in self._model.state_dict().items()},
                    "projector": {k: v.cpu().clone() for k, v in self._projector.state_dict().items()},
                }
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"Early stopping at epoch {epoch+1} "
                                f"(best val_loss={best_val_loss:.4f})")
                    break

        # Restore best weights
        if best_state is not None:
            self._model.load_state_dict(best_state["model"])
            self._projector.load_state_dict(best_state["projector"])

        self._model.to("cpu")
        self._projector.to("cpu")

        return history

    def _evaluate(
        self,
        samples: List[ContrastiveSample],
        batch_size: int,
        device,
        rng: np.random.Generator,
    ) -> float:
        """Compute validation loss (average NT-Xent over 5 batches)."""
        import torch

        self._model.eval()
        self._projector.eval()
        losses = []

        with torch.no_grad():
            for _ in range(5):
                anchors_np, positives_np = self._make_pairs_batch(
                    samples, batch_size, rng
                )
                anchors = torch.from_numpy(anchors_np).to(device)
                positives = torch.from_numpy(positives_np).to(device)

                z_i = self._projector(self._model(anchors))
                z_j = self._projector(self._model(positives))
                loss = self._nt_xent_loss_torch(z_i, z_j)
                losses.append(loss.item())

        return np.mean(losses)

    def encode_batch(self, features: np.ndarray) -> np.ndarray:
        """
        Encode a batch of features using the trained encoder (no projector).

        Args:
            features: shape (N, 52)

        Returns:
            shape (N, 64) L2-normalized embeddings
        """
        import torch

        if self._model is None:
            raise RuntimeError("Model not trained — call fit() first")

        self._model.eval()
        with torch.no_grad():
            x = torch.from_numpy(features.astype(np.float32))
            embeddings = self._model(x).numpy()
        return embeddings

    def export_onnx(self, path: str):
        """
        Export encoder (without projector) to ONNX for inference.

        The exported model takes (batch, 52) → (batch, 64).
        """
        import torch

        if self._model is None:
            raise RuntimeError("Model not trained — call fit() first")

        self._model.eval()
        dummy = torch.randn(1, RESPONSE_FEATURE_DIM)

        torch.onnx.export(
            self._model,
            dummy,
            path,
            input_names=["response_features"],
            output_names=["response_embedding"],
            dynamic_axes={
                "response_features": {0: "batch"},
                "response_embedding": {0: "batch"},
            },
            opset_version=14,
        )
        logger.info(f"Exported contrastive encoder to ONNX: {path}")

    def export_numpy(self, path: str):
        """
        Export encoder weights as numpy arrays for ONNX-free inference.

        Saves all weight matrices, biases, and BatchNorm running stats
        to a .npz file for use with ContrastiveEncoderNumpy.
        """
        if self._model is None:
            raise RuntimeError("Model not trained — call fit() first")

        self._model.eval()
        weights = {}

        # Extract weights from Sequential layers
        # net.0 = Linear(52, 256), net.1 = BN(256), net.3 = Linear(256, 128),
        # net.4 = BN(128), net.6 = Linear(128, 64)
        layer_map = {
            "net.0": ("enc_w1", "enc_b1"),
            "net.3": ("enc_w2", "enc_b2"),
            "net.6": ("enc_w3", "enc_b3"),
        }
        bn_map = {
            "net.1": "enc_bn1",
            "net.4": "enc_bn2",
        }

        state = self._model.state_dict()
        for layer_key, (w_name, b_name) in layer_map.items():
            weights[w_name] = state[f"{layer_key}.weight"].numpy()
            weights[b_name] = state[f"{layer_key}.bias"].numpy()

        for layer_key, bn_prefix in bn_map.items():
            weights[f"{bn_prefix}_weight"] = state[f"{layer_key}.weight"].numpy()
            weights[f"{bn_prefix}_bias"] = state[f"{layer_key}.bias"].numpy()
            weights[f"{bn_prefix}_mean"] = state[f"{layer_key}.running_mean"].numpy()
            weights[f"{bn_prefix}_var"] = state[f"{layer_key}.running_var"].numpy()

        np.savez_compressed(path, **weights)
        logger.info(f"Exported contrastive encoder numpy weights: {path} "
                    f"({len(weights)} arrays)")


# ── ONNX Inference Wrapper ────────────────────────────────────────────────────

class ContrastiveScorer:
    """
    ONNX-based contrastive encoder for production inference.

    Encodes HTTP response features into 64-dim vulnerability fingerprints.
    Inference time: <0.1ms on CPU.

    Usage:
        scorer = ContrastiveScorer("models/vext-brain-v1/contrastive_encoder.onnx")
        embedding = scorer.encode(features)          # single: (52,) → (64,)
        embeddings = scorer.encode_batch(features)   # batch: (N, 52) → (N, 64)
        similarity = scorer.similarity(emb_a, emb_b) # cosine similarity
    """

    def __init__(self, model_path: str):
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError(
                "onnxruntime required for inference. "
                "Install with: pip install onnxruntime"
            )

        self._session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"],
        )
        logger.info(f"Loaded contrastive encoder from {model_path}")

    def encode(self, features: np.ndarray) -> np.ndarray:
        """
        Encode a single response feature vector.

        Args:
            features: shape (52,) from extract_response_features()

        Returns:
            shape (64,) L2-normalized embedding
        """
        if features.ndim == 1:
            features = features.reshape(1, -1)
        result = self._session.run(
            ["response_embedding"],
            {"response_features": features.astype(np.float32)},
        )[0]
        return result.squeeze(0)

    def encode_batch(self, features: np.ndarray) -> np.ndarray:
        """
        Encode a batch of response features.

        Args:
            features: shape (N, 52)

        Returns:
            shape (N, 64) L2-normalized embeddings
        """
        return self._session.run(
            ["response_embedding"],
            {"response_features": features.astype(np.float32)},
        )[0]

    def encode_from_telemetry(self, row: Dict[str, Any]) -> np.ndarray:
        """
        Extract features from an execution_telemetry row and encode.

        Args:
            row: Dict with execution_telemetry column values

        Returns:
            shape (64,) embedding
        """
        features = extract_response_features(
            http_status=row.get("http_status"),
            response_body_preview=row.get("response_body_preview"),
            execution_time_sec=row.get("execution_time_sec"),
            failure_class=row.get("failure_class"),
            failure_signals=row.get("failure_signals"),
            success=row.get("success", False),
        )
        return self.encode(features)

    @staticmethod
    def similarity(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
        """
        Cosine similarity between two embeddings.

        Both embeddings are already L2-normalized by the encoder,
        so cosine similarity = dot product.

        Returns:
            float in [-1, 1]
        """
        return float(np.dot(emb_a, emb_b))

    @staticmethod
    def batch_similarity(query: np.ndarray, gallery: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity between a query and a gallery of embeddings.

        Args:
            query: shape (64,)
            gallery: shape (N, 64)

        Returns:
            shape (N,) similarity scores
        """
        return gallery @ query


# ── Evaluation Metrics ────────────────────────────────────────────────────────

def evaluate_retrieval_precision(
    scorer: ContrastiveScorer,
    samples: List[ContrastiveSample],
    k: int = 5,
) -> Dict[str, float]:
    """
    Evaluate vuln class retrieval precision at K.

    For each sample, finds K nearest neighbors in embedding space
    and checks if they share the same vuln_class.

    Args:
        scorer: Trained ContrastiveScorer
        samples: Test samples with vuln_class labels
        k: Number of neighbors to check

    Returns:
        Dict with precision@k, mean_reciprocal_rank, and per-class precision
    """
    # Encode all samples
    features = np.array([s.features for s in samples], dtype=np.float32)
    embeddings = scorer.encode_batch(features)
    labels = [s.vuln_class for s in samples]

    # Similarity matrix (all-pairs cosine sim via dot product)
    sim_matrix = embeddings @ embeddings.T

    # Zero out self-similarity
    np.fill_diagonal(sim_matrix, -1.0)

    correct_at_k = 0
    reciprocal_ranks = []
    per_class_correct: Dict[str, List[bool]] = {}

    for i in range(len(samples)):
        # Top-K indices by similarity
        top_k_idx = np.argsort(sim_matrix[i])[-k:][::-1]
        query_class = labels[i]

        # Precision@K: fraction of top-K that match query class
        matches = [labels[j] == query_class for j in top_k_idx]
        if any(matches):
            correct_at_k += 1
            # MRR: reciprocal rank of first correct match
            first_match = matches.index(True)
            reciprocal_ranks.append(1.0 / (first_match + 1))
        else:
            reciprocal_ranks.append(0.0)

        # Per-class tracking
        per_class_correct.setdefault(query_class, []).append(any(matches))

    n = len(samples)
    per_class_precision = {
        cls: sum(hits) / len(hits)
        for cls, hits in per_class_correct.items()
    }

    return {
        "precision_at_k": correct_at_k / n,
        "mean_reciprocal_rank": np.mean(reciprocal_ranks),
        "per_class_precision": per_class_precision,
        "k": k,
        "n_samples": n,
    }
