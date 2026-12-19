"""
VEXT Brain - Strategic State Encoder

Aggregates operator-level state into strategic-level features for the
Strategist Decision Transformer (Layer 2).

The Strategist runs every ~10 operator steps and sees a coarser view:
  - Graph embedding from GNN (128-dim)
  - Run-level progress: phase, findings, FP rate, coverage
  - Cross-run learnings: past bypasses, hardened endpoints, technique history
  - Previous strategic outcome: was last methodology productive?

This module bridges the gap between the raw per-step state_encoder and
the Strategist's 208-dim input vector.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple

from ml.rl.state_encoder import (
    RawState,
    PHASES, PHASE_TO_IDX, NUM_PHASES,
    SPECIALTIES, SPECIALTY_TO_IDX, NUM_SPECIALTIES,
)
from ml.rl.strategist_policy import (
    DIM_GRAPH_EMBEDDING,
    DIM_RUN_STATE,
    DIM_CROSS_RUN,
    DIM_PREV_OUTCOME,
    STRATEGIST_INPUT_DIM,
)
from ml.rl.trajectory_builder import Timestep

# ── Constants ────────────────────────────────────────────────────────────────

# Run progress features (10 dims)
# findings_count, validated_count, fp_count, finding_rate,
# coverage_pct, action_count, unique_endpoints, unique_tools,
# time_since_finding, success_rate
DIM_RUN_PROGRESS = 10

# Break down DIM_RUN_STATE = phase(15) + specialty(30) + run_progress(10) = 55
assert DIM_RUN_STATE == NUM_PHASES + NUM_SPECIALTIES + DIM_RUN_PROGRESS


@dataclass
class StrategicState:
    """
    Strategic-level state for the Strategist policy.

    Aggregated from ~10 operator steps into a single feature vector.
    """
    # GNN output — injected from TechniqueGraphGNN
    graph_embedding: Optional[np.ndarray] = None  # (128,)

    # Run-level context
    current_phase: str = "PASSIVE_RECON"
    specialty: str = "GENERALIST"

    # Run progress
    total_findings: int = 0
    validated_findings: int = 0
    false_positives: int = 0
    finding_rate: float = 0.0
    coverage_pct: float = 0.0  # fraction of endpoints tested
    action_count: int = 0
    unique_endpoints: int = 0
    unique_tools: int = 0
    time_since_finding_sec: float = 0.0
    success_rate: float = 0.0  # recent action success %

    # Cross-run learnings
    past_finding_count: int = 0
    past_bypass_count: int = 0
    hardened_endpoint_count: int = 0
    past_false_positive_count: int = 0
    technique_effectiveness: Dict[str, float] = field(default_factory=dict)

    # Previous strategic outcome
    prev_methodology_productive: bool = False
    prev_methodology_findings: int = 0
    prev_methodology_successes: int = 0
    prev_methodology_failures: int = 0
    prev_approach_was_correct: bool = False


def encode_strategic_state(state: StrategicState) -> np.ndarray:
    """
    Encode a StrategicState into the Strategist's 208-dim input vector.

    Layout:
      [0:128]   Graph embedding from GNN
      [128:143]  Phase one-hot (15)
      [143:173]  Specialty one-hot (30)
      [173:183]  Run progress (10)
      [183:203]  Cross-run learnings (20)
      [203:208]  Previous strategic outcome (5)

    Returns:
        np.ndarray of shape (STRATEGIST_INPUT_DIM,) = (208,)
    """
    parts = []

    # ── Graph embedding (128) ─────────────────────────────────────────────
    if state.graph_embedding is not None:
        ge = state.graph_embedding[:DIM_GRAPH_EMBEDDING]
        if len(ge) < DIM_GRAPH_EMBEDDING:
            ge = np.pad(ge, (0, DIM_GRAPH_EMBEDDING - len(ge)))
        parts.append(ge.astype(np.float32))
    else:
        parts.append(np.zeros(DIM_GRAPH_EMBEDDING, dtype=np.float32))

    # ── Phase one-hot (15) ────────────────────────────────────────────────
    phase_vec = np.zeros(NUM_PHASES, dtype=np.float32)
    phase_key = state.current_phase.upper()
    if phase_key in PHASE_TO_IDX:
        phase_vec[PHASE_TO_IDX[phase_key]] = 1.0
    parts.append(phase_vec)

    # ── Specialty one-hot (30) ────────────────────────────────────────────
    spec_vec = np.zeros(NUM_SPECIALTIES, dtype=np.float32)
    spec_key = state.specialty.upper()
    if spec_key in SPECIALTY_TO_IDX:
        spec_vec[SPECIALTY_TO_IDX[spec_key]] = 1.0
    parts.append(spec_vec)

    # ── Run progress (10) ─────────────────────────────────────────────────
    total_actions = max(state.action_count, 1)
    progress_vec = np.array([
        min(state.total_findings / 20.0, 1.0),         # normalized findings
        min(state.validated_findings / 10.0, 1.0),      # normalized validated
        min(state.false_positives / 10.0, 1.0),         # normalized FP
        min(state.finding_rate / 5.0, 1.0),             # findings per 100 actions, capped
        state.coverage_pct,                              # 0-1 coverage
        min(state.action_count / 500.0, 1.0),           # normalized action count
        min(state.unique_endpoints / 100.0, 1.0),       # normalized unique endpoints
        min(state.unique_tools / 50.0, 1.0),            # normalized unique tools
        min(state.time_since_finding_sec / 3600.0, 1.0),  # time since finding, capped 1h
        state.success_rate,                              # 0-1 success rate
    ], dtype=np.float32)
    parts.append(progress_vec)

    # ── Cross-run learnings (20) ──────────────────────────────────────────
    cross_run_agg = np.array([
        min(state.past_finding_count / 50.0, 1.0),
        min(state.past_bypass_count / 20.0, 1.0),
        min(state.hardened_endpoint_count / 30.0, 1.0),
        min(state.past_false_positive_count / 30.0, 1.0),
        state.past_finding_count / max(
            state.past_finding_count + state.past_false_positive_count, 1
        ),  # historical precision
    ], dtype=np.float32)

    # Top-10 technique effectiveness scores (sorted by historical success rate)
    tech_scores = np.zeros(15, dtype=np.float32)
    if state.technique_effectiveness:
        sorted_techs = sorted(
            state.technique_effectiveness.values(), reverse=True,
        )[:15]
        for i, score in enumerate(sorted_techs):
            tech_scores[i] = min(score, 1.0)

    parts.append(cross_run_agg)
    parts.append(tech_scores)

    # ── Previous strategic outcome (5) ────────────────────────────────────
    prev_outcome = np.array([
        1.0 if state.prev_methodology_productive else 0.0,
        min(state.prev_methodology_findings / 5.0, 1.0),
        min(state.prev_methodology_successes / 10.0, 1.0),
        min(state.prev_methodology_failures / 10.0, 1.0),
        1.0 if state.prev_approach_was_correct else 0.0,
    ], dtype=np.float32)
    parts.append(prev_outcome)

    result = np.concatenate(parts)

    # Sanity check
    assert result.shape == (STRATEGIST_INPUT_DIM,), (
        f"Strategic state dim mismatch: got {result.shape[0]}, expected {STRATEGIST_INPUT_DIM}"
    )

    return result


# ── Aggregation from Operator Timesteps ──────────────────────────────────────

def aggregate_operator_window(
    timesteps: List[Timestep],
    graph_embedding: Optional[np.ndarray] = None,
    phase: str = "PASSIVE_RECON",
    specialty: str = "GENERALIST",
    cross_run_learnings: Optional[Dict[str, Any]] = None,
    prev_methodology_findings: int = 0,
    prev_methodology_successes: int = 0,
    prev_methodology_failures: int = 0,
) -> StrategicState:
    """
    Aggregate a window of operator timesteps into a StrategicState.

    This is called by the Strategist training pipeline to convert
    ~10 operator steps into one strategic observation.

    Args:
        timesteps: Window of operator-level timesteps.
        graph_embedding: GNN graph embedding for current run state.
        phase: Current pentesting phase.
        specialty: Agent specialty.
        cross_run_learnings: Dict with past findings, bypasses, etc.
        prev_methodology_findings: Findings from previous strategic window.
        prev_methodology_successes: Successes from previous window.
        prev_methodology_failures: Failures from previous window.

    Returns:
        StrategicState for the Strategist policy.
    """
    cross_run = cross_run_learnings or {}

    if not timesteps:
        state = StrategicState(
            graph_embedding=graph_embedding,
            current_phase=phase,
            specialty=specialty,
        )
        return state

    # Compute window statistics
    successes = sum(1 for ts in timesteps if ts.reward > 0)
    total = len(timesteps)
    findings_in_window = sum(1 for ts in timesteps if ts.reward >= 5.0)

    endpoints = set(ts.target_endpoint for ts in timesteps if ts.target_endpoint)
    tools = set(ts.tool_idx for ts in timesteps)

    state = StrategicState(
        graph_embedding=graph_embedding,
        current_phase=phase,
        specialty=specialty,
        total_findings=findings_in_window,
        validated_findings=findings_in_window,  # approximation during training
        finding_rate=findings_in_window / max(total, 1) * 100,
        action_count=total,
        unique_endpoints=len(endpoints),
        unique_tools=len(tools),
        success_rate=successes / max(total, 1),
        coverage_pct=min(len(endpoints) / 50.0, 1.0),

        # Cross-run
        past_finding_count=cross_run.get("past_finding_count", 0),
        past_bypass_count=cross_run.get("past_bypass_count", 0),
        hardened_endpoint_count=cross_run.get("hardened_endpoint_count", 0),
        past_false_positive_count=cross_run.get("past_false_positive_count", 0),
        technique_effectiveness=cross_run.get("technique_effectiveness", {}),

        # Previous methodology outcome
        prev_methodology_productive=prev_methodology_findings > 0,
        prev_methodology_findings=prev_methodology_findings,
        prev_methodology_successes=prev_methodology_successes,
        prev_methodology_failures=prev_methodology_failures,
        prev_approach_was_correct=prev_methodology_findings > 0 or successes > total * 0.5,
    )

    return state


def build_strategic_trajectory(
    timesteps: List[Timestep],
    window_size: int = 10,
    graph_embedding: Optional[np.ndarray] = None,
    phase: str = "PASSIVE_RECON",
    specialty: str = "GENERALIST",
    cross_run_learnings: Optional[Dict[str, Any]] = None,
) -> List[np.ndarray]:
    """
    Convert a full operator trajectory into a sequence of strategic state vectors.

    Each strategic state aggregates `window_size` operator steps.

    Args:
        timesteps: Full operator trajectory.
        window_size: Number of operator steps per strategic step.
        graph_embedding: GNN graph embedding (shared across all windows).
        phase: Current phase.
        specialty: Agent specialty.
        cross_run_learnings: Cross-run context.

    Returns:
        List of strategic state vectors, each of shape (STRATEGIST_INPUT_DIM,).
    """
    strategic_states = []
    prev_findings = 0
    prev_successes = 0
    prev_failures = 0

    for start in range(0, len(timesteps), window_size):
        end = min(start + window_size, len(timesteps))
        window = timesteps[start:end]

        strategic_state = aggregate_operator_window(
            timesteps=window,
            graph_embedding=graph_embedding,
            phase=phase,
            specialty=specialty,
            cross_run_learnings=cross_run_learnings,
            prev_methodology_findings=prev_findings,
            prev_methodology_successes=prev_successes,
            prev_methodology_failures=prev_failures,
        )

        state_vec = encode_strategic_state(strategic_state)
        strategic_states.append(state_vec)

        # Track for next window's "previous outcome"
        prev_findings = strategic_state.total_findings
        prev_successes = sum(1 for ts in window if ts.reward > 0)
        prev_failures = sum(1 for ts in window if ts.reward <= 0)

    return strategic_states
