"""
VEXT Brain - Conservative Q-Learning (CQL) Offline RL

Trains Q-functions from static datasets WITHOUT needing to interact with
live pentesting environments. Unlike behavioral cloning (bc_trainer.py),
CQL learns from both successes AND failures by:

  1. Learning Q-values from the offline dataset (standard Bellman backup)
  2. Adding a CQL penalty that pushes down Q-values for out-of-distribution
     actions (actions not seen in the dataset)
  3. This prevents the policy from exploiting overestimated Q-values for
     novel (potentially bad) actions

Why CQL for VEXT:
  - We have 297K+ real execution traces (many include failures)
  - We can't replay pentests live (targets change, scope expires)
  - CQL learns "what NOT to do" from failure traces — BC can't
  - Conservative estimates mean the brain won't suggest wild actions

Integration:
  - Uses same state/action spaces as bc_trainer.py and operator_policy.py
  - Trained via hierarchical_trainer.py or standalone
  - Exports to ONNX for CPU inference alongside existing models

Reference: Kumar et al., "Conservative Q-Learning for Offline RL" (NeurIPS 2020)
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
from torch.utils.data import DataLoader, Dataset

from ml.rl.state_encoder import RAW_STATE_DIM, NUM_ACTIONS, NUM_ACTION_TYPES
from ml.rl.trajectory_builder import Trajectory

logger = logging.getLogger(__name__)


# ── Configuration ────────────────────────────────────────────────────────────

@dataclass
class CQLConfig:
    """Configuration for Conservative Q-Learning."""
    # Architecture
    hidden_dims: Tuple[int, ...] = (512, 256, 128)
    dropout: float = 0.1
    state_dim: int = RAW_STATE_DIM

    # CQL-specific hyperparameters
    cql_alpha: float = 1.0        # Weight of CQL regularizer (higher = more conservative)
    cql_temperature: float = 1.0  # Temperature for logsumexp in CQL loss
    num_cql_samples: int = 10     # Number of random actions to sample for CQL penalty
    target_update_tau: float = 0.005  # Soft target network update rate
    discount: float = 0.99        # Reward discount factor (gamma)

    # Training
    epochs: int = 50
    batch_size: int = 256
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    lr_patience: int = 5
    lr_factor: float = 0.5

    # Early stopping
    patience: int = 15
    min_delta: float = 1e-4

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Output
    output_dir: str = "models/vext-cql"
    seed: int = 42


# ── Dataset ──────────────────────────────────────────────────────────────────

class CQLDataset(Dataset):
    """
    (state, action, reward, next_state, done) tuples for offline RL.

    Unlike BC which only uses (state, action), CQL needs the full
    transition tuple to compute Bellman backups and learn from rewards.
    """

    def __init__(self, trajectories: List[Trajectory]):
        self.states: List[np.ndarray] = []
        self.action_types: List[int] = []
        self.tool_indices: List[int] = []
        self.rewards: List[float] = []
        self.next_states: List[np.ndarray] = []
        self.dones: List[bool] = []

        for traj in trajectories:
            for i, ts in enumerate(traj.timesteps):
                self.states.append(ts.state)
                self.action_types.append(ts.action_type_idx)
                self.tool_indices.append(ts.tool_idx)
                self.rewards.append(ts.reward)

                # Next state (or terminal)
                if i + 1 < len(traj.timesteps):
                    self.next_states.append(traj.timesteps[i + 1].state)
                    self.dones.append(False)
                else:
                    self.next_states.append(ts.state)  # Terminal — self-loop
                    self.dones.append(True)

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "state": torch.from_numpy(self.states[idx]).float(),
            "action_type": torch.tensor(self.action_types[idx], dtype=torch.long),
            "tool": torch.tensor(self.tool_indices[idx], dtype=torch.long),
            "reward": torch.tensor(self.rewards[idx], dtype=torch.float32),
            "next_state": torch.from_numpy(self.next_states[idx]).float(),
            "done": torch.tensor(self.dones[idx], dtype=torch.float32),
        }


# ── Q-Network ────────────────────────────────────────────────────────────────

class QNetwork(nn.Module):
    """
    Dueling Q-Network for VEXT action space.

    Outputs Q-values for both action type (6) and tool selection (50).
    Uses dueling architecture: V(s) + A(s,a) - mean(A) for stability.
    """

    def __init__(
        self,
        state_dim: int = RAW_STATE_DIM,
        hidden_dims: Tuple[int, ...] = (512, 256, 128),
        dropout: float = 0.1,
    ):
        super().__init__()

        # Shared feature backbone
        layers = []
        in_dim = state_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            in_dim = h_dim

        self.backbone = nn.Sequential(*layers)

        # Dueling streams for action type
        self.at_value = nn.Linear(in_dim, 1)
        self.at_advantage = nn.Linear(in_dim, NUM_ACTION_TYPES)

        # Dueling streams for tool selection
        self.tool_value = nn.Linear(in_dim, 1)
        self.tool_advantage = nn.Linear(in_dim, NUM_ACTIONS)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self, state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Q-values for all actions.

        Args:
            state: (B, state_dim)

        Returns:
            (action_type_q, tool_q) — (B, NUM_ACTION_TYPES), (B, NUM_ACTIONS)
        """
        features = self.backbone(state)

        # Dueling: Q(s,a) = V(s) + A(s,a) - mean(A(s,:))
        at_v = self.at_value(features)
        at_a = self.at_advantage(features)
        at_q = at_v + at_a - at_a.mean(dim=-1, keepdim=True)

        tool_v = self.tool_value(features)
        tool_a = self.tool_advantage(features)
        tool_q = tool_v + tool_a - tool_a.mean(dim=-1, keepdim=True)

        return at_q, tool_q

    @torch.no_grad()
    def predict(self, state: torch.Tensor) -> Tuple[int, int]:
        """Pick greedy action from Q-values."""
        self.eval()
        at_q, tool_q = self.forward(state.unsqueeze(0))
        return at_q[0].argmax().item(), tool_q[0].argmax().item()


# ── CQL Trainer ──────────────────────────────────────────────────────────────

@dataclass
class CQLMetrics:
    """Metrics from a single training epoch."""
    total_loss: float = 0.0
    bellman_loss: float = 0.0
    cql_loss: float = 0.0
    action_type_q_mean: float = 0.0
    tool_q_mean: float = 0.0
    action_type_acc: float = 0.0
    tool_acc_top1: float = 0.0
    tool_acc_top5: float = 0.0

    def summary(self) -> str:
        return (
            f"loss={self.total_loss:.4f} "
            f"bellman={self.bellman_loss:.4f} "
            f"cql={self.cql_loss:.4f} "
            f"at_acc={self.action_type_acc:.1%} "
            f"tool_top5={self.tool_acc_top5:.1%}"
        )


class CQLTrainer:
    """
    Conservative Q-Learning trainer for offline RL.

    Key idea: standard Q-learning + CQL penalty that pushes down Q-values
    for actions not in the dataset, preventing overestimation.

    Usage:
        trainer = CQLTrainer(config)
        metrics = trainer.train(train_trajectories, val_trajectories)
        trainer.save()
        trainer.export_onnx()
    """

    def __init__(self, config: CQLConfig = None):
        self.config = config or CQLConfig()
        self.device = self.config.device

        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)

        # Online Q-network
        self.q_net = QNetwork(
            state_dim=self.config.state_dim,
            hidden_dims=self.config.hidden_dims,
            dropout=self.config.dropout,
        ).to(self.device)

        # Target Q-network (delayed copy for stable targets)
        self.target_q_net = QNetwork(
            state_dim=self.config.state_dim,
            hidden_dims=self.config.hidden_dims,
            dropout=self.config.dropout,
        ).to(self.device)
        self.target_q_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = torch.optim.AdamW(
            self.q_net.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            patience=self.config.lr_patience,
            factor=self.config.lr_factor,
        )

        os.makedirs(self.config.output_dir, exist_ok=True)

        self._best_val_loss = float("inf")
        self._patience_counter = 0

        param_count = sum(p.numel() for p in self.q_net.parameters())
        logger.info("CQL QNetwork: %d parameters", param_count)

    def train(
        self,
        train_trajectories: List[Trajectory],
        val_trajectories: Optional[List[Trajectory]] = None,
    ) -> List[CQLMetrics]:
        """
        Train CQL on offline trajectory data.

        Args:
            train_trajectories: Training trajectories with rewards.
            val_trajectories: Validation trajectories (optional).

        Returns:
            List of per-epoch metrics.
        """
        train_dataset = CQLDataset(train_trajectories)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=0,
            drop_last=True,
        )

        val_loader = None
        if val_trajectories:
            val_dataset = CQLDataset(val_trajectories)
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.config.batch_size,
                shuffle=False,
                num_workers=0,
            )

        logger.info(
            "CQL training: %d train transitions, %d val transitions, %d epochs",
            len(train_dataset),
            len(val_dataset) if val_trajectories else 0,
            self.config.epochs,
        )

        all_metrics = []

        for epoch in range(self.config.epochs):
            t0 = time.time()

            train_metrics = self._train_epoch(train_loader)

            val_metrics = None
            if val_loader:
                val_metrics = self._eval_epoch(val_loader)

            dt = time.time() - t0
            report = val_metrics or train_metrics
            all_metrics.append(report)

            lr = self.optimizer.param_groups[0]["lr"]
            logger.info(
                "CQL Epoch %d/%d [%.1fs] — train: %s | val: %s | lr=%.1e",
                epoch + 1, self.config.epochs, dt,
                train_metrics.summary(),
                val_metrics.summary() if val_metrics else "N/A",
                lr,
            )

            self.scheduler.step(report.total_loss)

            # Early stopping
            if report.total_loss < self._best_val_loss - self.config.min_delta:
                self._best_val_loss = report.total_loss
                self._patience_counter = 0
                self._save_checkpoint("cql_best.pt")
            else:
                self._patience_counter += 1
                if self._patience_counter >= self.config.patience:
                    logger.info("CQL early stopping at epoch %d", epoch + 1)
                    break

        self._save_checkpoint("cql_final.pt")
        logger.info("CQL training complete. Best val loss: %.4f", self._best_val_loss)
        return all_metrics

    def _train_epoch(self, loader: DataLoader) -> CQLMetrics:
        """One training epoch with CQL loss."""
        self.q_net.train()
        running = _CQLRunningMetrics()

        for batch in loader:
            state = batch["state"].to(self.device)
            action_type = batch["action_type"].to(self.device)
            tool = batch["tool"].to(self.device)
            reward = batch["reward"].to(self.device)
            next_state = batch["next_state"].to(self.device)
            done = batch["done"].to(self.device)

            # ── Standard Bellman loss ──
            at_q, tool_q = self.q_net(state)

            # Q-value for chosen actions
            at_q_chosen = at_q.gather(1, action_type.unsqueeze(1)).squeeze(1)
            tool_q_chosen = tool_q.gather(1, tool.unsqueeze(1)).squeeze(1)

            # Target Q-values (from frozen target network)
            with torch.no_grad():
                at_q_next, tool_q_next = self.target_q_net(next_state)
                at_q_next_max = at_q_next.max(dim=1).values
                tool_q_next_max = tool_q_next.max(dim=1).values

                at_target = reward + self.config.discount * (1 - done) * at_q_next_max
                tool_target = reward + self.config.discount * (1 - done) * tool_q_next_max

            bellman_at = F.mse_loss(at_q_chosen, at_target)
            bellman_tool = F.mse_loss(tool_q_chosen, tool_target)
            bellman_loss = bellman_at + bellman_tool

            # ── CQL penalty ──
            # Push down Q-values for random (out-of-distribution) actions
            # Push up Q-values for dataset actions
            cql_at = self._cql_penalty(at_q, action_type, NUM_ACTION_TYPES)
            cql_tool = self._cql_penalty(tool_q, tool, NUM_ACTIONS)
            cql_loss = self.config.cql_alpha * (cql_at + cql_tool)

            # Total loss
            loss = bellman_loss + cql_loss

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), 1.0)
            self.optimizer.step()

            # Soft update target network
            self._soft_update_target()

            running.update(
                at_q, tool_q, action_type, tool,
                bellman_loss.item(), cql_loss.item(), loss.item(),
            )

        return running.compute()

    @torch.no_grad()
    def _eval_epoch(self, loader: DataLoader) -> CQLMetrics:
        """Evaluation epoch (no gradient, no target update)."""
        self.q_net.eval()
        running = _CQLRunningMetrics()

        for batch in loader:
            state = batch["state"].to(self.device)
            action_type = batch["action_type"].to(self.device)
            tool = batch["tool"].to(self.device)
            reward = batch["reward"].to(self.device)
            next_state = batch["next_state"].to(self.device)
            done = batch["done"].to(self.device)

            at_q, tool_q = self.q_net(state)

            at_q_chosen = at_q.gather(1, action_type.unsqueeze(1)).squeeze(1)
            tool_q_chosen = tool_q.gather(1, tool.unsqueeze(1)).squeeze(1)

            at_q_next, tool_q_next = self.target_q_net(next_state)
            at_q_next_max = at_q_next.max(dim=1).values
            tool_q_next_max = tool_q_next.max(dim=1).values

            at_target = reward + self.config.discount * (1 - done) * at_q_next_max
            tool_target = reward + self.config.discount * (1 - done) * tool_q_next_max

            bellman_loss = F.mse_loss(at_q_chosen, at_target) + F.mse_loss(tool_q_chosen, tool_target)
            cql_loss = self.config.cql_alpha * (
                self._cql_penalty(at_q, action_type, NUM_ACTION_TYPES) +
                self._cql_penalty(tool_q, tool, NUM_ACTIONS)
            )

            running.update(
                at_q, tool_q, action_type, tool,
                bellman_loss.item(), cql_loss.item(),
                (bellman_loss + cql_loss).item(),
            )

        return running.compute()

    def _cql_penalty(
        self,
        q_values: torch.Tensor,
        dataset_actions: torch.Tensor,
        num_actions: int,
    ) -> torch.Tensor:
        """
        CQL penalty: logsumexp(Q(s, a')) - Q(s, a_data)

        This pushes down Q-values for all actions (via logsumexp)
        while pushing up Q-values for actions actually taken in the dataset.
        The net effect: conservative Q-estimates for unseen actions.
        """
        # logsumexp over all actions (soft max Q)
        logsumexp_q = torch.logsumexp(
            q_values / self.config.cql_temperature, dim=1,
        ) * self.config.cql_temperature

        # Q-value for dataset actions
        dataset_q = q_values.gather(1, dataset_actions.unsqueeze(1)).squeeze(1)

        # CQL penalty: push down OOD, push up dataset
        return (logsumexp_q - dataset_q).mean()

    def _soft_update_target(self):
        """Polyak averaging: target <- tau * online + (1-tau) * target"""
        tau = self.config.target_update_tau
        for p_online, p_target in zip(
            self.q_net.parameters(), self.target_q_net.parameters()
        ):
            p_target.data.mul_(1.0 - tau).add_(p_online.data, alpha=tau)

    def _save_checkpoint(self, filename: str):
        path = os.path.join(self.config.output_dir, filename)
        torch.save({
            "q_net_state_dict": self.q_net.state_dict(),
            "target_q_net_state_dict": self.target_q_net.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config,
            "best_val_loss": self._best_val_loss,
        }, path)

    def load_checkpoint(self, path: str):
        """Load a saved CQL checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.q_net.load_state_dict(checkpoint["q_net_state_dict"])
        self.target_q_net.load_state_dict(checkpoint["target_q_net_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "best_val_loss" in checkpoint:
            self._best_val_loss = checkpoint["best_val_loss"]
        logger.info("Loaded CQL checkpoint from %s", path)

    def save(self, path: Optional[str] = None):
        """Save the final model."""
        path = path or os.path.join(self.config.output_dir, "cql_final.pt")
        self._save_checkpoint(os.path.basename(path))

    def export_onnx(self, output_path: Optional[str] = None):
        """Export Q-network to ONNX for CPU inference."""
        out = output_path or os.path.join(self.config.output_dir, "cql_q_net.onnx")
        device = next(self.q_net.parameters()).device
        self.q_net.eval().cpu()

        dummy_state = torch.randn(1, self.config.state_dim)
        torch.onnx.export(
            self.q_net,
            (dummy_state,),
            out,
            input_names=["state"],
            output_names=["action_type_q", "tool_q"],
            dynamic_axes={"state": {0: "batch"}},
            opset_version=14,
        )
        logger.info("Exported CQL Q-network to %s", out)
        self.q_net.to(device)  # Move back to original device after export

    def evaluate(self, test_trajectories: List[Trajectory]) -> Dict[str, float]:
        """
        Evaluate CQL on test data.

        Returns dict of metrics for comparison with BC baseline.
        """
        test_dataset = CQLDataset(test_trajectories)
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=0,
        )

        metrics = self._eval_epoch(test_loader)

        results = {
            "cql_total_loss": metrics.total_loss,
            "cql_bellman_loss": metrics.bellman_loss,
            "cql_penalty": metrics.cql_loss,
            "cql_action_type_acc": metrics.action_type_acc,
            "cql_tool_acc_top1": metrics.tool_acc_top1,
            "cql_tool_acc_top5": metrics.tool_acc_top5,
            "cql_at_q_mean": metrics.action_type_q_mean,
            "cql_tool_q_mean": metrics.tool_q_mean,
        }

        logger.info("CQL Evaluation Results:")
        for k, v in results.items():
            logger.info("  %s: %.4f", k, v)

        # Check conservatism: Q-values should be moderate, not inflated
        if metrics.action_type_q_mean > 100:
            logger.warning("Q-values may be inflated — consider increasing cql_alpha")
        if metrics.action_type_q_mean < -100:
            logger.warning("Q-values may be too conservative — consider decreasing cql_alpha")

        return results


# ── Internal Helpers ─────────────────────────────────────────────────────────

class _CQLRunningMetrics:
    """Accumulates batch-level metrics during an epoch."""

    def __init__(self):
        self.total_bellman = 0.0
        self.total_cql = 0.0
        self.total_loss = 0.0
        self.total_at_q = 0.0
        self.total_tool_q = 0.0
        self.at_correct = 0
        self.tool_correct_1 = 0
        self.tool_correct_5 = 0
        self.total = 0

    def update(
        self,
        at_q: torch.Tensor,
        tool_q: torch.Tensor,
        at_target: torch.Tensor,
        tool_target: torch.Tensor,
        bellman_loss: float,
        cql_loss: float,
        total_loss: float,
    ):
        batch_size = at_target.size(0)
        self.total += batch_size
        self.total_bellman += bellman_loss * batch_size
        self.total_cql += cql_loss * batch_size
        self.total_loss += total_loss * batch_size
        self.total_at_q += at_q.mean().item() * batch_size
        self.total_tool_q += tool_q.mean().item() * batch_size

        # Action type accuracy (does argmax Q match dataset action?)
        self.at_correct += (at_q.argmax(dim=1) == at_target).sum().item()

        # Tool accuracy
        self.tool_correct_1 += (tool_q.argmax(dim=1) == tool_target).sum().item()

        k = min(5, tool_q.size(1))
        top5 = tool_q.topk(k, dim=1).indices
        self.tool_correct_5 += (top5 == tool_target.unsqueeze(1)).any(dim=1).sum().item()

    def compute(self) -> CQLMetrics:
        n = max(self.total, 1)
        return CQLMetrics(
            total_loss=self.total_loss / n,
            bellman_loss=self.total_bellman / n,
            cql_loss=self.total_cql / n,
            action_type_q_mean=self.total_at_q / n,
            tool_q_mean=self.total_tool_q / n,
            action_type_acc=self.at_correct / n,
            tool_acc_top1=self.tool_correct_1 / n,
            tool_acc_top5=self.tool_correct_5 / n,
        )
