"""
VEXT Brain — LSTM Sequence Policy

Recurrent policy that models temporal action dependencies using LSTM.
Unlike the flat MLP in BCPolicy, this considers the sequence of
previous actions when predicting the next action.

Integrates as an additional ensemble member alongside BC and CQL.

Usage:
    trainer = LSTMTrainer(config)
    trainer.train(train_trajectories, val_trajectories)
    trainer.export_onnx()
"""

import logging
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset

from ml.rl.state_encoder import RAW_STATE_DIM, NUM_ACTIONS, NUM_ACTION_TYPES
from ml.rl.trajectory_builder import Trajectory

logger = logging.getLogger(__name__)

MAX_SEQ_LEN = 20


@dataclass
class LSTMConfig:
    """Configuration for LSTM sequence policy."""
    state_dim: int = RAW_STATE_DIM
    embed_dim: int = 256
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.2
    max_seq_len: int = MAX_SEQ_LEN

    # Training
    epochs: int = 30
    batch_size: int = 64
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    patience: int = 10

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir: str = "models/vext-lstm"
    seed: int = 42


class SequenceDataset(Dataset):
    """
    Groups trajectories into fixed-length sequences for LSTM training.

    Each sequence is a window of consecutive timesteps from a trajectory.
    Shorter trajectories are padded; longer ones are windowed.
    """

    def __init__(self, trajectories: List[Trajectory], max_len: int = MAX_SEQ_LEN):
        self.sequences: List[np.ndarray] = []  # (seq_len, state_dim)
        self.action_types: List[np.ndarray] = []  # (seq_len,)
        self.tool_indices: List[np.ndarray] = []  # (seq_len,)
        self.lengths: List[int] = []

        for traj in trajectories:
            states = np.array([ts.state for ts in traj.timesteps])
            at = np.array([ts.action_type_idx for ts in traj.timesteps])
            tools = np.array([ts.tool_idx for ts in traj.timesteps])

            if len(traj.timesteps) <= max_len:
                self.sequences.append(states)
                self.action_types.append(at)
                self.tool_indices.append(tools)
                self.lengths.append(len(traj.timesteps))
            else:
                # Sliding window for long trajectories
                for start in range(0, len(traj.timesteps) - max_len + 1, max_len // 2):
                    end = start + max_len
                    self.sequences.append(states[start:end])
                    self.action_types.append(at[start:end])
                    self.tool_indices.append(tools[start:end])
                    self.lengths.append(max_len)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "states": torch.from_numpy(self.sequences[idx]).float(),
            "action_types": torch.from_numpy(self.action_types[idx]).long(),
            "tools": torch.from_numpy(self.tool_indices[idx]).long(),
            "length": torch.tensor(self.lengths[idx], dtype=torch.long),
        }


def collate_sequences(batch):
    """Collate variable-length sequences with padding."""
    states = [b["states"] for b in batch]
    action_types = [b["action_types"] for b in batch]
    tools = [b["tools"] for b in batch]
    lengths = torch.stack([b["length"] for b in batch])

    states_padded = pad_sequence(states, batch_first=True)
    at_padded = pad_sequence(action_types, batch_first=True, padding_value=-1)
    tools_padded = pad_sequence(tools, batch_first=True, padding_value=-1)

    return {
        "states": states_padded,
        "action_types": at_padded,
        "tools": tools_padded,
        "lengths": lengths,
    }


class LSTMPolicy(nn.Module):
    """
    LSTM-based sequential action policy.

    Architecture: Linear(state_dim, embed_dim) → LSTM → action heads

    Takes a sequence of states and predicts action at each timestep,
    conditioned on all previous states in the sequence.
    """

    def __init__(
        self,
        state_dim: int = RAW_STATE_DIM,
        embed_dim: int = 256,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.state_encoder = nn.Linear(state_dim, embed_dim)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
        )
        self.action_type_head = nn.Linear(hidden_dim, NUM_ACTION_TYPES)
        self.tool_head = nn.Linear(hidden_dim, NUM_ACTIONS)

    def forward(
        self,
        states: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            states: (B, T, state_dim)
            lengths: (B,) actual sequence lengths

        Returns:
            (action_type_logits, tool_logits) — (B, T, C)
        """
        encoded = F.relu(self.state_encoder(states))  # (B, T, embed_dim)

        if lengths is not None:
            packed = pack_padded_sequence(
                encoded, lengths.cpu().clamp(min=1), batch_first=True, enforce_sorted=False,
            )
            output, _ = self.lstm(packed)
            output, _ = pad_packed_sequence(output, batch_first=True)
        else:
            output, _ = self.lstm(encoded)

        at_logits = self.action_type_head(output)  # (B, T, NUM_ACTION_TYPES)
        tool_logits = self.tool_head(output)  # (B, T, NUM_ACTIONS)
        return at_logits, tool_logits

    @torch.no_grad()
    def predict(self, state: torch.Tensor) -> Tuple[int, int]:
        """Predict for single state (unsqueeze to sequence of length 1)."""
        self.eval()
        s = state.unsqueeze(0).unsqueeze(0)  # (1, 1, state_dim)
        at_logits, tool_logits = self.forward(s)
        return at_logits[0, 0].argmax().item(), tool_logits[0, 0].argmax().item()


class LSTMTrainer:
    """LSTM sequence policy trainer."""

    def __init__(self, config: LSTMConfig = None):
        self.config = config or LSTMConfig()
        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)

        self.model = LSTMPolicy(
            state_dim=self.config.state_dim,
            embed_dim=self.config.embed_dim,
            hidden_dim=self.config.hidden_dim,
            num_layers=self.config.num_layers,
            dropout=self.config.dropout,
        ).to(self.config.device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        os.makedirs(self.config.output_dir, exist_ok=True)
        self._best_loss = float("inf")
        self._patience_counter = 0

    def train(
        self,
        train_trajectories: List[Trajectory],
        val_trajectories: Optional[List[Trajectory]] = None,
    ) -> List[Dict[str, float]]:
        """Train the LSTM policy."""
        train_ds = SequenceDataset(train_trajectories, self.config.max_seq_len)
        train_loader = DataLoader(
            train_ds, batch_size=self.config.batch_size,
            shuffle=True, collate_fn=collate_sequences, num_workers=0,
        )

        val_loader = None
        if val_trajectories:
            val_ds = SequenceDataset(val_trajectories, self.config.max_seq_len)
            val_loader = DataLoader(
                val_ds, batch_size=self.config.batch_size,
                shuffle=False, collate_fn=collate_sequences, num_workers=0,
            )

        logger.info("LSTM training: %d sequences, %d epochs", len(train_ds), self.config.epochs)
        all_metrics = []

        for epoch in range(self.config.epochs):
            t0 = time.time()
            train_loss = self._train_epoch(train_loader)
            val_loss = self._eval_epoch(val_loader) if val_loader else train_loss
            dt = time.time() - t0

            metrics = {"train_loss": train_loss, "val_loss": val_loss, "epoch": epoch + 1}
            all_metrics.append(metrics)
            logger.info("LSTM Epoch %d/%d [%.1fs] train=%.4f val=%.4f",
                        epoch + 1, self.config.epochs, dt, train_loss, val_loss)

            if val_loss < self._best_loss - 1e-4:
                self._best_loss = val_loss
                self._patience_counter = 0
                self._save("lstm_best.pt")
            else:
                self._patience_counter += 1
                if self._patience_counter >= self.config.patience:
                    logger.info("LSTM early stopping at epoch %d", epoch + 1)
                    break

        self._save("lstm_final.pt")
        return all_metrics

    def _train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss, total = 0.0, 0
        for batch in loader:
            states = batch["states"].to(self.config.device)
            at_target = batch["action_types"].to(self.config.device)
            tool_target = batch["tools"].to(self.config.device)
            lengths = batch["lengths"]

            at_logits, tool_logits = self.model(states, lengths)

            # Mask out padded positions
            mask = (at_target != -1)
            if mask.sum() == 0:
                continue

            at_loss = F.cross_entropy(
                at_logits[mask], at_target[mask],
            )
            tool_loss = F.cross_entropy(
                tool_logits[mask], tool_target[mask],
            )
            loss = at_loss + tool_loss

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item() * mask.sum().item()
            total += mask.sum().item()

        return total_loss / max(total, 1)

    @torch.no_grad()
    def _eval_epoch(self, loader: DataLoader) -> float:
        self.model.eval()
        total_loss, total = 0.0, 0
        for batch in loader:
            states = batch["states"].to(self.config.device)
            at_target = batch["action_types"].to(self.config.device)
            tool_target = batch["tools"].to(self.config.device)
            lengths = batch["lengths"]

            at_logits, tool_logits = self.model(states, lengths)
            mask = (at_target != -1)
            if mask.sum() == 0:
                continue

            loss = F.cross_entropy(at_logits[mask], at_target[mask]) + \
                   F.cross_entropy(tool_logits[mask], tool_target[mask])
            total_loss += loss.item() * mask.sum().item()
            total += mask.sum().item()

        return total_loss / max(total, 1)

    def _save(self, filename: str):
        path = os.path.join(self.config.output_dir, filename)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "config": self.config,
        }, path)

    def export_onnx(self, path: Optional[str] = None):
        """Export to ONNX with dynamic sequence length."""
        out = path or os.path.join(self.config.output_dir, "lstm_policy.onnx")
        self.model.eval().cpu()
        dummy = torch.randn(1, 5, self.config.state_dim)
        torch.onnx.export(
            self.model, (dummy,), out,
            input_names=["states"],
            output_names=["action_type_logits", "tool_logits"],
            dynamic_axes={"states": {0: "batch", 1: "seq_len"}},
            opset_version=14,
        )
        logger.info("LSTM exported to %s", out)
