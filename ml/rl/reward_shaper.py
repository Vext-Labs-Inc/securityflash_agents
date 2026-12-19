"""
VEXT Brain - Reward Shaper

Computes shaped rewards from execution telemetry and finding outcomes.

Reward signals:
  Terminal (from finding_outcomes):
    - Validated finding:     +10.0 (+ severity bonus)
    - Bounty payout:         +log(payout_usd) * 5.0
    - False positive:        -5.0
    - Duplicate:             -2.0

  Intermediate (from execution_telemetry):
    - WAF bypass:            +1.0
    - New endpoint:          +0.5
    - New parameter:         +0.3
    - New subdomain:         +0.3
    - Auth bypass:           +2.0
    - Successful execution:  +0.1
    - Tool error:            -0.2
    - Timeout:               -0.3
    - Repetitive action:     -0.5
    - Time penalty:          -0.01 per step
"""

import math
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Set, Tuple

logger = logging.getLogger(__name__)


# ── Reward Constants ─────────────────────────────────────────────────────────

# Terminal rewards
REWARD_VALIDATED_FINDING = 10.0
REWARD_SEVERITY_BONUS = {
    "CRITICAL": 10.0,
    "HIGH": 5.0,
    "MEDIUM": 2.0,
    "LOW": 0.5,
    "INFO": 0.0,
}
REWARD_FALSE_POSITIVE = -5.0
REWARD_DUPLICATE = -2.0

# Intermediate rewards
REWARD_WAF_BYPASS = 1.0
REWARD_NEW_ENDPOINT = 0.5
REWARD_NEW_PARAMETER = 0.3
REWARD_NEW_SUBDOMAIN = 0.3
REWARD_AUTH_BYPASS = 2.0
REWARD_SUCCESSFUL_EXECUTION = 0.1
REWARD_TOOL_ERROR = -0.2
REWARD_TIMEOUT = -0.3
REWARD_REPETITIVE_ACTION = -0.5
REWARD_TIME_PENALTY = -0.01

# Discount factor for reward backpropagation
GAMMA = 0.99


@dataclass
class FindingReward:
    """Terminal reward from a validated/invalidated finding."""
    finding_id: str
    reward: float
    outcome_type: str  # true_positive, false_positive, duplicate
    severity: Optional[str] = None
    bounty_usd: Optional[float] = None
    step_idx: Optional[int] = None  # which step in the trajectory discovered this


@dataclass
class StepReward:
    """Reward for a single step in a trajectory."""
    step_idx: int
    intermediate_reward: float = 0.0
    terminal_reward: float = 0.0
    reward_components: Dict[str, float] = field(default_factory=dict)

    @property
    def total(self) -> float:
        return self.intermediate_reward + self.terminal_reward


def compute_finding_reward(outcome: Dict[str, Any]) -> float:
    """
    Compute terminal reward from a finding outcome.

    Args:
        outcome: Finding outcome dict from finding_outcomes table.

    Returns:
        Terminal reward value.
    """
    outcome_type = (outcome.get("outcome_type") or "").lower()

    if outcome_type == "false_positive":
        return REWARD_FALSE_POSITIVE

    if outcome_type == "duplicate":
        return REWARD_DUPLICATE

    if outcome_type != "true_positive" and not outcome.get("validated"):
        return 0.0

    # Base reward for validated finding
    reward = REWARD_VALIDATED_FINDING

    # Severity bonus
    severity = (outcome.get("severity_confirmed") or "").upper()
    reward += REWARD_SEVERITY_BONUS.get(severity, 0.0)

    # Bounty bonus
    bounty = outcome.get("bounty_payout_usd")
    if bounty and bounty > 0:
        reward += math.log1p(bounty) * 5.0

    return reward


def compute_step_reward(
    step: Dict[str, Any],
    prev_endpoints: Set[str],
    prev_params: Set[str],
    prev_subdomains: Set[str],
    recent_actions: List[Tuple[str, str]],  # last 5 (tool, target) pairs
) -> StepReward:
    """
    Compute intermediate reward for a single execution step.

    Args:
        step: Execution telemetry record dict.
        prev_endpoints: Set of previously seen endpoints.
        prev_params: Set of previously seen parameters.
        prev_subdomains: Set of previously seen subdomains.
        recent_actions: Last 5 (tool, target) pairs for repetition detection.

    Returns:
        StepReward with itemized reward components.
    """
    reward = StepReward(step_idx=step.get("step_idx", 0))
    components = {}

    success = step.get("success", False)
    success_known = step.get("success_known", True)  # v93: False when success was NULL
    failure_class = (step.get("failure_class") or "").upper()
    action_type = step.get("action_type", "")
    command_id = step.get("command_id", "")
    target_endpoint = step.get("target_endpoint", "")

    # ── Positive signals ─────────────────────────────────────────────────

    # Successful execution
    if success:
        components["successful_execution"] = REWARD_SUCCESSFUL_EXECUTION
    elif not success_known:
        # v93: Unknown outcome — give small neutral/positive reward
        # (the agent made a decision, we don't know if it worked,
        # but it wasn't explicitly a failure)
        components["unknown_outcome"] = REWARD_SUCCESSFUL_EXECUTION * 0.3

    # WAF bypass: success after previous WAF_BLOCK on same endpoint
    parent_failure = step.get("parent_failure_class", "")
    adaptation_round = step.get("adaptation_round", 0)
    if success and adaptation_round > 0 and parent_failure == "WAF_BLOCK":
        components["waf_bypass"] = REWARD_WAF_BYPASS

    # Auth bypass: success on auth endpoint
    if success and any(kw in (target_endpoint or "").lower() for kw in
                       ["login", "auth", "signin", "session", "oauth", "token"]):
        if step.get("http_status") in (200, 201, 302):
            components["auth_bypass"] = REWARD_AUTH_BYPASS

    # New endpoint discovered
    if target_endpoint and target_endpoint not in prev_endpoints:
        components["new_endpoint"] = REWARD_NEW_ENDPOINT

    # New parameter discovered (from tool output parsing)
    new_params = _extract_new_params(step, prev_params)
    if new_params:
        components["new_parameter"] = REWARD_NEW_PARAMETER * min(len(new_params), 3)

    # New subdomain discovered
    new_subs = _extract_new_subdomains(step, prev_subdomains)
    if new_subs:
        components["new_subdomain"] = REWARD_NEW_SUBDOMAIN * min(len(new_subs), 3)

    # ── Negative signals ─────────────────────────────────────────────────

    # Tool error
    if failure_class == "TOOL_ERROR":
        components["tool_error"] = REWARD_TOOL_ERROR

    # Timeout
    if failure_class == "TIMEOUT":
        components["timeout"] = REWARD_TIMEOUT

    # Repetitive action (same tool+target within last 5 steps)
    current_pair = (command_id, target_endpoint)
    if current_pair in recent_actions and command_id:
        components["repetitive_action"] = REWARD_REPETITIVE_ACTION

    # Time penalty
    components["time_penalty"] = REWARD_TIME_PENALTY

    # Sum up
    reward.intermediate_reward = sum(components.values())
    reward.reward_components = components

    return reward


def backpropagate_returns(
    step_rewards: List[StepReward],
    finding_rewards: List[FindingReward],
    gamma: float = GAMMA,
) -> List[float]:
    """
    Compute discounted returns for each step in a trajectory.

    Backpropagates terminal rewards (from findings) through the trajectory
    using discount factor gamma. Also adds intermediate rewards.

    Args:
        step_rewards: List of StepReward for each step.
        finding_rewards: List of FindingReward with step_idx assignments.
        gamma: Discount factor (0.99 default).

    Returns:
        List of discounted returns G_t for each timestep.
    """
    n = len(step_rewards)
    if n == 0:
        return []

    # Start with intermediate rewards
    rewards = [sr.intermediate_reward for sr in step_rewards]

    # Add terminal rewards at the steps where findings were discovered
    for fr in finding_rewards:
        if fr.step_idx is not None and 0 <= fr.step_idx < n:
            rewards[fr.step_idx] += fr.reward

    # Compute discounted returns: G_t = r_t + gamma * G_{t+1}
    returns = [0.0] * n
    returns[-1] = rewards[-1]
    for t in range(n - 2, -1, -1):
        returns[t] = rewards[t] + gamma * returns[t + 1]

    return returns


def compute_trajectory_rewards(
    steps: List[Dict[str, Any]],
    finding_outcomes: Dict[str, Dict[str, Any]],
    finding_step_map: Dict[str, int],
    gamma: float = GAMMA,
) -> Tuple[List[StepReward], List[FindingReward], List[float]]:
    """
    Compute all rewards for a complete trajectory.

    Args:
        steps: Ordered list of execution telemetry dicts.
        finding_outcomes: Mapping of finding_id -> outcome dict.
        finding_step_map: Mapping of finding_id -> step index where it was discovered.
        gamma: Discount factor.

    Returns:
        Tuple of (step_rewards, finding_rewards, discounted_returns).
    """
    # Track state for intermediate rewards
    seen_endpoints: Set[str] = set()
    seen_params: Set[str] = set()
    seen_subdomains: Set[str] = set()
    recent_actions: List[Tuple[str, str]] = []

    step_rewards = []

    for i, step in enumerate(steps):
        step["step_idx"] = i

        sr = compute_step_reward(
            step,
            prev_endpoints=seen_endpoints,
            prev_params=seen_params,
            prev_subdomains=seen_subdomains,
            recent_actions=recent_actions[-5:],
        )
        step_rewards.append(sr)

        # Update tracking state
        ep = step.get("target_endpoint", "")
        if ep:
            seen_endpoints.add(ep)

        new_params = _extract_new_params(step, seen_params)
        seen_params.update(new_params)

        new_subs = _extract_new_subdomains(step, seen_subdomains)
        seen_subdomains.update(new_subs)

        cmd = step.get("command_id", "")
        recent_actions.append((cmd, ep))

    # Compute finding rewards
    finding_rewards = []
    for fid, outcome in finding_outcomes.items():
        reward = compute_finding_reward(outcome)
        if reward != 0.0:
            fr = FindingReward(
                finding_id=fid,
                reward=reward,
                outcome_type=outcome.get("outcome_type", "unknown"),
                severity=outcome.get("severity_confirmed"),
                bounty_usd=outcome.get("bounty_payout_usd"),
                step_idx=finding_step_map.get(fid),
            )
            finding_rewards.append(fr)

    # Backpropagate returns
    returns = backpropagate_returns(step_rewards, finding_rewards, gamma)

    return step_rewards, finding_rewards, returns


# ── Helpers ──────────────────────────────────────────────────────────────────

def _extract_new_params(step: Dict[str, Any], seen: Set[str]) -> Set[str]:
    """Extract newly discovered parameters from a step."""
    new = set()
    params = step.get("parameters") or {}
    if isinstance(params, dict):
        for key in params:
            if key not in seen and key not in ("url", "target", "base_url"):
                new.add(key)
    # Also check output for parameter discovery
    output = step.get("response_body_preview") or ""
    if "parameter" in output.lower() and "discovered" in output.lower():
        # Rough heuristic — real implementation would parse tool-specific output
        pass
    return new


def _extract_new_subdomains(step: Dict[str, Any], seen: Set[str]) -> Set[str]:
    """Extract newly discovered subdomains from a step."""
    new = set()
    command_id = step.get("command_id", "")
    if command_id not in ("dns.subdomain_enum", "dns.dns_resolve"):
        return new
    # Parse from output
    output = step.get("response_body_preview") or ""
    for line in output.split("\n"):
        line = line.strip()
        if "." in line and not line.startswith("#") and len(line) < 255:
            if line not in seen:
                new.add(line)
    return new
