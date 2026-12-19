"""
VEXT Brain - Decision Transformer Dataset

Converts trajectories into padded tensors for training the
hierarchical Strategist + Operator Decision Transformers.

Handles:
  - Trajectory padding/truncation to fixed context length
  - Return-To-Go (RTG) computation
  - Strategic timestep aggregation (every 10 operator steps → 1 strategic step)
  - Train/val/test splitting by run_id (prevents data leakage)
"""

import torch
from torch.utils.data import Dataset
import numpy as np
from typing import List, Optional, Tuple, Dict

from ml.rl.trajectory_builder import Trajectory, Timestep
from ml.rl.state_encoder import RAW_STATE_DIM, NUM_ACTIONS, NUM_ACTION_TYPES
from ml.rl.strategist_policy import NUM_METHODOLOGIES, NUM_APPROACHES, NUM_PHASE_DECISIONS


# ── Operator Dataset ─────────────────────────────────────────────────────────

class OperatorDataset(Dataset):
    """
    Dataset for training the Operator Decision Transformer.

    Each item is a fixed-length window of operator timesteps from a trajectory.

    Returns:
        states:     (context_len, state_dim)
        actions:    (context_len, NUM_ACTION_TYPES + NUM_ACTIONS) one-hot
        rtgs:       (context_len, 1)
        timesteps:  (context_len,) integer indices
        action_type_targets: (context_len,) integer labels
        tool_targets:        (context_len,) integer labels
        mask:       (context_len,) boolean mask (True for real steps)
    """

    def __init__(
        self,
        trajectories: List[Trajectory],
        context_length: int = 20,
        state_dim: int = RAW_STATE_DIM,
    ):
        self.context_length = context_length
        self.state_dim = state_dim

        # Build sliding windows over all trajectories
        self.windows: List[Tuple[int, int, int]] = []  # (traj_idx, start, end)
        self.trajectories = trajectories

        for traj_idx, traj in enumerate(trajectories):
            T = traj.length
            if T <= context_length:
                self.windows.append((traj_idx, 0, T))
            else:
                # Sliding windows with stride = context_length // 2
                stride = max(context_length // 2, 1)
                for start in range(0, T - context_length + 1, stride):
                    self.windows.append((traj_idx, start, start + context_length))
                # Always include the final window
                if T - context_length > 0:
                    self.windows.append((traj_idx, T - context_length, T))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        traj_idx, start, end = self.windows[idx]
        traj = self.trajectories[traj_idx]
        T = end - start

        # Initialize padded tensors
        states = torch.zeros(self.context_length, self.state_dim)
        actions = torch.zeros(self.context_length, NUM_ACTION_TYPES + NUM_ACTIONS)
        rtgs = torch.zeros(self.context_length, 1)
        timesteps = torch.zeros(self.context_length, dtype=torch.long)
        action_type_targets = torch.zeros(self.context_length, dtype=torch.long)
        tool_targets = torch.zeros(self.context_length, dtype=torch.long)
        mask = torch.zeros(self.context_length, dtype=torch.bool)

        for i, step_idx in enumerate(range(start, end)):
            ts = traj.timesteps[step_idx]

            states[i] = torch.from_numpy(ts.state)
            rtgs[i, 0] = ts.return_to_go
            timesteps[i] = step_idx
            action_type_targets[i] = ts.action_type_idx
            tool_targets[i] = ts.tool_idx
            mask[i] = True

            # Action one-hot (shifted by 1 — action at position i is the action
            # taken BEFORE state i, used as context)
            if i > 0:
                prev_ts = traj.timesteps[start + i - 1]
                actions[i, prev_ts.action_type_idx] = 1.0
                actions[i, NUM_ACTION_TYPES + prev_ts.tool_idx] = 1.0

        return {
            "states": states,
            "actions": actions,
            "rtgs": rtgs,
            "timesteps": timesteps,
            "action_type_targets": action_type_targets,
            "tool_targets": tool_targets,
            "mask": mask,
        }


# ── Strategist Dataset ───────────────────────────────────────────────────────

class StrategistDataset(Dataset):
    """
    Dataset for training the Strategist Decision Transformer.

    Aggregates every 10 operator steps into one strategic timestep.
    Strategic actions are derived from the dominant methodology/approach
    observed in each 10-step window.

    Returns:
        states:       (context_len, strategic_state_dim)
        actions:      (context_len, NUM_METHODOLOGIES + NUM_APPROACHES + 2) one-hot
        rtgs:         (context_len, 1)
        timesteps:    (context_len,) integer indices
        methodology_targets: (context_len,) labels
        approach_targets:    (context_len,) labels
        phase_targets:       (context_len,) labels
        mask:         (context_len,) boolean mask
    """

    def __init__(
        self,
        trajectories: List[Trajectory],
        strategic_context_length: int = 10,
        operator_steps_per_strategic: int = 10,
        strategic_state_dim: int = 208,  # from plan
    ):
        self.context_length = strategic_context_length
        self.state_dim = strategic_state_dim
        self.steps_per_strategic = operator_steps_per_strategic

        self.windows: List[Tuple[int, int, int]] = []
        self.trajectories = trajectories

        for traj_idx, traj in enumerate(trajectories):
            # Number of strategic timesteps in this trajectory
            num_strategic = max(1, traj.length // operator_steps_per_strategic)

            if num_strategic <= strategic_context_length:
                self.windows.append((traj_idx, 0, num_strategic))
            else:
                stride = max(strategic_context_length // 2, 1)
                for start in range(0, num_strategic - strategic_context_length + 1, stride):
                    self.windows.append((traj_idx, start, start + strategic_context_length))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        traj_idx, start, end = self.windows[idx]
        traj = self.trajectories[traj_idx]
        T = end - start

        action_dim = NUM_METHODOLOGIES + NUM_APPROACHES + NUM_PHASE_DECISIONS
        states = torch.zeros(self.context_length, self.state_dim)
        actions = torch.zeros(self.context_length, action_dim)
        rtgs = torch.zeros(self.context_length, 1)
        timesteps = torch.zeros(self.context_length, dtype=torch.long)
        methodology_targets = torch.zeros(self.context_length, dtype=torch.long)
        approach_targets = torch.zeros(self.context_length, dtype=torch.long)
        phase_targets = torch.zeros(self.context_length, dtype=torch.long)
        mask = torch.zeros(self.context_length, dtype=torch.bool)

        for i, strat_idx in enumerate(range(start, end)):
            # Get the operator steps for this strategic window
            op_start = strat_idx * self.steps_per_strategic
            op_end = min(op_start + self.steps_per_strategic, traj.length)

            if op_start >= traj.length:
                break

            window_steps = traj.timesteps[op_start:op_end]

            # Aggregate state: mean of operator states in this window
            if window_steps:
                state_stack = np.stack([ts.state for ts in window_steps])
                # Use mean state as strategic state (padded/truncated to strategic_state_dim)
                mean_state = state_stack.mean(axis=0)
                dim = min(len(mean_state), self.state_dim)
                states[i, :dim] = torch.from_numpy(mean_state[:dim])

            # Strategic RTG: return-to-go at the start of this window
            rtgs[i, 0] = window_steps[0].return_to_go if window_steps else 0.0

            timesteps[i] = strat_idx
            mask[i] = True

            # Derive strategic targets from operator behavior
            # Methodology: most common tool category in window
            methodology_targets[i] = self._infer_methodology(window_steps)
            # Approach: based on success/failure ratio
            approach_targets[i] = self._infer_approach(window_steps)
            # Phase: 0=stay, 1=advance (did the next window have different tools?)
            phase_targets[i] = 0  # default to stay

            # Previous strategic action (shifted by 1)
            if i > 0:
                prev_meth = methodology_targets[i - 1].item()
                prev_approach = approach_targets[i - 1].item()
                prev_phase = phase_targets[i - 1].item()
                if prev_meth < NUM_METHODOLOGIES:
                    actions[i, prev_meth] = 1.0
                actions[i, NUM_METHODOLOGIES + min(prev_approach, NUM_APPROACHES - 1)] = 1.0
                actions[i, NUM_METHODOLOGIES + NUM_APPROACHES + min(prev_phase, 1)] = 1.0

        return {
            "states": states,
            "actions": actions,
            "rtgs": rtgs,
            "timesteps": timesteps,
            "methodology_targets": methodology_targets,
            "approach_targets": approach_targets,
            "phase_targets": phase_targets,
            "mask": mask,
        }

    def _infer_methodology(self, steps: List[Timestep]) -> int:
        """Infer methodology from dominant tool usage in a window."""
        if not steps:
            return 0

        # Count tool categories
        tool_counts: Dict[int, int] = {}
        for ts in steps:
            # Map tool_idx to a coarse methodology category
            # Tools 0-3: recon, 4-9: enumeration, 10-18: vuln scanning, etc.
            category = min(ts.tool_idx // 3, NUM_METHODOLOGIES - 1)
            tool_counts[category] = tool_counts.get(category, 0) + 1

        return max(tool_counts, key=tool_counts.get) if tool_counts else 0

    def _infer_approach(self, steps: List[Timestep]) -> int:
        """Infer approach from success/failure pattern in a window."""
        if not steps:
            return 1  # cautious

        # Count successes
        successes = sum(1 for ts in steps if ts.reward > 0)
        total = len(steps)
        success_rate = successes / total if total > 0 else 0

        # Check if targets changed a lot (pivot indicator)
        unique_endpoints = len(set(ts.target_endpoint for ts in steps if ts.target_endpoint))

        if unique_endpoints > total * 0.7:
            return 2  # pivot
        elif success_rate > 0.5:
            return 0  # aggressive
        elif success_rate < 0.2:
            return 3  # deepen (try harder on same targets)
        else:
            return 1  # cautious


# ── Split Utilities ──────────────────────────────────────────────────────────

def split_trajectories_by_run(
    trajectories: List[Trajectory],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Trajectory], List[Trajectory], List[Trajectory]]:
    """
    Split trajectories by run_id (not by individual trajectory).

    This prevents data leakage — all trajectories from the same run
    stay in the same split.

    Returns:
        (train, val, test) lists of Trajectory.
    """
    rng = np.random.RandomState(seed)

    # Group by run_id
    runs: Dict[str, List[Trajectory]] = {}
    for traj in trajectories:
        if traj.run_id not in runs:
            runs[traj.run_id] = []
        runs[traj.run_id].append(traj)

    run_ids = sorted(runs.keys())
    rng.shuffle(run_ids)

    n = len(run_ids)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_runs = set(run_ids[:train_end])
    val_runs = set(run_ids[train_end:val_end])
    test_runs = set(run_ids[val_end:])

    train = [t for rid in train_runs for t in runs[rid]]
    val = [t for rid in val_runs for t in runs[rid]]
    test = [t for rid in test_runs for t in runs[rid]]

    return train, val, test
