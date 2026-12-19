"""
VEXT Brain - Monte Carlo Tree Search Planner

AlphaGo-style action planning for autonomous security agents.
Uses MCTS with PUCT selection policy, guided by:
  - ValueNetwork: provides prior Q-values and leaf evaluation
  - WorldSimulator: predicts action outcomes for tree expansion

The planner runs within a wall-clock budget (default 500ms) and returns
the most-visited root action, which is more robust than highest-value.

Feature flags:
  VEXT_MCTS_ENABLED       — enable/disable (default: false)
  VEXT_MCTS_SIMULATIONS   — max simulation count (default: 100)
  VEXT_MCTS_BUDGET_SEC    — wall-clock budget in seconds (default: 0.5)
"""

import copy
import logging
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class MCTSNode:
    """A node in the MCTS search tree."""

    state: Dict
    action: Optional[Dict] = None  # Action that led to this node (None for root)
    parent: Optional["MCTSNode"] = None
    children: List["MCTSNode"] = field(default_factory=list)
    visit_count: int = 0
    total_value: float = 0.0
    prior: float = 0.5  # Prior probability from value network

    @property
    def q_value(self) -> float:
        """Average value across visits."""
        if self.visit_count == 0:
            return 0.0
        return self.total_value / self.visit_count

    @property
    def is_leaf(self) -> bool:
        """Whether this node has no children."""
        return len(self.children) == 0


class MCTSPlanner:
    """
    Monte Carlo Tree Search planner with PUCT selection.

    Runs simulations to find the best action from a set of candidates.
    Each simulation follows four steps:
      1. Selection — walk tree via PUCT until a leaf is found
      2. Expansion — add child nodes using world simulator predictions
      3. Evaluation — value network scores the leaf state
      4. Backpropagation — update visit counts and values up the tree

    The final action is chosen by highest visit count at the root,
    which is more robust than highest average value.

    Usage:
        planner = MCTSPlanner(value_network, world_simulator)
        best_action = planner.plan(state, candidates)
    """

    def __init__(
        self,
        value_network: Any = None,
        world_simulator: Any = None,
        c_puct: float = 1.5,
        num_simulations: int = 100,
    ):
        """
        Initialize the MCTS planner.

        Args:
            value_network: ValueNetwork instance for action evaluation.
            world_simulator: WorldSimulator instance for outcome prediction.
            c_puct: Exploration constant for PUCT formula. Higher values
                    encourage more exploration vs exploitation.
            num_simulations: Maximum number of MCTS simulations per plan().
        """
        self._value_network = value_network
        self._world_simulator = world_simulator
        self._c_puct = c_puct
        self._num_simulations = int(
            os.getenv("VEXT_MCTS_SIMULATIONS", str(num_simulations))
        )
        self._enabled = os.getenv("VEXT_MCTS_ENABLED", "false").lower() == "true"
        self._default_budget_sec = float(
            os.getenv("VEXT_MCTS_BUDGET_SEC", "0.5")
        )

    def plan(
        self,
        state: Dict,
        candidate_actions: List[Dict],
        budget_sec: Optional[float] = None,
    ) -> Dict:
        """
        Run MCTS and return the best action.

        Args:
            state: Current state feature dict.
            candidate_actions: List of candidate action dicts, each with
                               at least "action_type" and "command_id"/"tool_id".
            budget_sec: Wall-clock budget in seconds. Defaults to
                        VEXT_MCTS_BUDGET_SEC env var or 0.5s.

        Returns:
            The best action dict from candidates. Returns first candidate
            as fallback if MCTS is disabled or fails.
        """
        if not candidate_actions:
            logger.warning("MCTS plan called with no candidates")
            return {}

        # Graceful fallback if components are missing or MCTS disabled
        if not self._enabled or self._value_network is None or self._world_simulator is None:
            return self._fallback_selection(state, candidate_actions)

        if budget_sec is None:
            budget_sec = self._default_budget_sec

        try:
            return self._run_mcts(state, candidate_actions, budget_sec)
        except Exception as exc:
            logger.warning("MCTS planning failed: %s — using fallback", exc)
            return self._fallback_selection(state, candidate_actions)

    def _run_mcts(
        self,
        state: Dict,
        candidate_actions: List[Dict],
        budget_sec: float,
    ) -> Dict:
        """
        Execute MCTS simulations within the time budget.

        Args:
            state: Current state features.
            candidate_actions: Available actions at root.
            budget_sec: Wall-clock budget.

        Returns:
            Best action by visit count.
        """
        start_time = time.monotonic()
        root = MCTSNode(state=state)

        # Initialize root children with priors from value network
        self._expand_root(root, state, candidate_actions)

        if not root.children:
            return candidate_actions[0]

        simulations_run = 0
        while simulations_run < self._num_simulations:
            # Check time budget
            elapsed = time.monotonic() - start_time
            if elapsed >= budget_sec:
                break

            # 1. Selection — walk tree to find a leaf
            leaf = self._select(root)

            # 2. Expansion — if leaf has been visited, expand it
            if leaf.visit_count > 0 and leaf.action is not None:
                self._expand_node(leaf, candidate_actions)
                if leaf.children:
                    leaf = leaf.children[0]

            # 3. Evaluation — get value estimate for leaf
            value = self._evaluate(leaf)

            # 4. Backpropagation
            self._backpropagate(leaf, value)

            simulations_run += 1

        best = self._best_action(root)

        logger.debug(
            "MCTS completed: %d simulations in %.3fs, best action: %s (visits=%d, Q=%.3f)",
            simulations_run,
            time.monotonic() - start_time,
            best.get("action_type", "?"),
            max((c.visit_count for c in root.children), default=0),
            max((c.q_value for c in root.children), default=0),
        )

        return best

    def _expand_root(
        self,
        root: MCTSNode,
        state: Dict,
        candidate_actions: List[Dict],
    ) -> None:
        """
        Create child nodes for each candidate action at the root.

        Each child gets a prior from the value network.
        """
        for action in candidate_actions:
            action_type = action.get("action_type", "cli_tool")
            tool_id = action.get("tool_id") or action.get("command_id", "")

            # Get prior from value network
            prior = self._get_prior(state, action_type, tool_id)

            # Simulate next state using world simulator
            next_state = self._simulate_next_state(state, action)

            child = MCTSNode(
                state=next_state,
                action=action,
                parent=root,
                prior=prior,
            )
            root.children.append(child)

    def _expand_node(
        self,
        node: MCTSNode,
        candidate_actions: List[Dict],
    ) -> None:
        """
        Expand a non-root node with simulated child actions.

        Uses a subset of candidate actions to keep the tree manageable.
        """
        if not node.is_leaf:
            return

        # For non-root nodes, use top-K actions by prior
        k = min(3, len(candidate_actions))
        scored = []
        for action in candidate_actions:
            action_type = action.get("action_type", "cli_tool")
            tool_id = action.get("tool_id") or action.get("command_id", "")
            prior = self._get_prior(node.state, action_type, tool_id)
            scored.append((action, prior))

        scored.sort(key=lambda x: x[1], reverse=True)
        top_actions = [a for a, _ in scored[:k]]

        for action in top_actions:
            next_state = self._simulate_next_state(node.state, action)
            action_type = action.get("action_type", "cli_tool")
            tool_id = action.get("tool_id") or action.get("command_id", "")

            child = MCTSNode(
                state=next_state,
                action=action,
                parent=node,
                prior=self._get_prior(node.state, action_type, tool_id),
            )
            node.children.append(child)

    def _select(self, node: MCTSNode) -> MCTSNode:
        """
        Walk tree from root to leaf using PUCT selection.

        At each node, select the child that maximizes:
          Q/N + c_puct * P * sqrt(sum_N) / (1 + N)

        where Q = total value, N = visit count, P = prior,
        sum_N = parent's visit count.
        """
        current = node
        while not current.is_leaf:
            current = self._select_child(current)
        return current

    def _select_child(self, node: MCTSNode) -> MCTSNode:
        """
        Select the best child using PUCT formula.

        Args:
            node: Parent node with children.

        Returns:
            Child node with highest PUCT score.
        """
        best_score = -float("inf")
        best_child = node.children[0]
        parent_visits = max(node.visit_count, 1)
        sqrt_parent = math.sqrt(parent_visits)

        for child in node.children:
            if child.visit_count == 0:
                # Unvisited nodes get high exploration bonus
                puct_score = child.prior * sqrt_parent * self._c_puct + 1e6
            else:
                exploitation = child.total_value / child.visit_count
                exploration = (
                    self._c_puct
                    * child.prior
                    * sqrt_parent
                    / (1 + child.visit_count)
                )
                puct_score = exploitation + exploration

            if puct_score > best_score:
                best_score = puct_score
                best_child = child

        return best_child

    def _evaluate(self, node: MCTSNode) -> float:
        """
        Evaluate a leaf node using the value network.

        Instead of random rollouts (expensive), we use the learned
        value network to estimate the leaf's value directly.

        Args:
            node: Leaf node to evaluate.

        Returns:
            Value estimate in [0, 1].
        """
        if self._value_network is None:
            return 0.5

        try:
            # Use world simulator's predicted success as a component
            sim_bonus = 0.0
            if self._world_simulator is not None and node.action is not None:
                sim_result = self._world_simulator.predict_outcome(
                    node.state, node.action
                )
                # Blend finding probability into value
                sim_bonus = sim_result.p_finding * 0.3

            # Value network evaluation
            action_type = ""
            tool_id = ""
            if node.action:
                action_type = node.action.get("action_type", "cli_tool")
                tool_id = node.action.get("tool_id") or node.action.get("command_id", "")

            q_value = self._value_network.evaluate_action(
                node.state, action_type, tool_id
            )

            # Combine value network output with simulation bonus
            return min(1.0, q_value + sim_bonus)

        except Exception as exc:
            logger.debug("Leaf evaluation failed: %s", exc)
            return 0.5

    def _backpropagate(self, node: MCTSNode, value: float) -> None:
        """
        Walk from leaf to root, updating visit counts and values.

        Args:
            node: Starting leaf node.
            value: Value to propagate.
        """
        current: Optional[MCTSNode] = node
        while current is not None:
            current.visit_count += 1
            current.total_value += value
            current = current.parent

    def _best_action(self, root: MCTSNode) -> Dict:
        """
        Select the best action at root by highest visit count.

        Visit count is more robust than average value because it
        reflects both exploration and exploitation — well-explored
        actions that consistently yield good values get more visits.

        Args:
            root: Root node of the search tree.

        Returns:
            Action dict of the most-visited child.
        """
        if not root.children:
            return {}

        best_child = max(root.children, key=lambda c: c.visit_count)
        return best_child.action or {}

    def _get_prior(self, state: Dict, action_type: str, tool_id: str) -> float:
        """
        Get prior probability for an action from the value network.

        Returns 0.5 (uniform) if value network is unavailable.
        """
        if self._value_network is None:
            return 0.5

        try:
            return self._value_network.evaluate_action(state, action_type, tool_id)
        except Exception:
            return 0.5

    def _simulate_next_state(self, state: Dict, action: Dict) -> Dict:
        """
        Simulate the next state after executing an action.

        Uses the world simulator to predict outcomes and modifies
        state features accordingly. Creates a shallow copy to avoid
        mutating the original state.

        Args:
            state: Current state features.
            action: Action to simulate.

        Returns:
            Predicted next state dict.
        """
        next_state = dict(state)

        if self._world_simulator is not None:
            try:
                sim_result = self._world_simulator.predict_outcome(state, action)

                # Update state based on simulation
                next_state["iteration"] = state.get("iteration", 0) + 1
                next_state["time_elapsed"] = (
                    state.get("time_elapsed", 0) + sim_result.expected_time_sec
                )

                # If action is predicted to succeed with findings
                if sim_result.p_finding > 0.3:
                    next_state["finding_count"] = state.get("finding_count", 0) + 1

                # Update failure counts if failure is expected
                if sim_result.p_success < 0.5:
                    fc = sim_result.expected_failure_class
                    failure_counts = dict(state.get("failure_class_counts", {}))
                    failure_counts[fc] = failure_counts.get(fc, 0) + 1
                    next_state["failure_class_counts"] = failure_counts

                # Update action history
                action_history = list(state.get("action_history", []))
                action_type = action.get("action_type", "cli_tool")
                action_history.append(action_type)
                next_state["action_history"] = action_history[-10:]

            except Exception as exc:
                logger.debug("State simulation failed: %s", exc)
                # Return minimally modified state
                next_state["iteration"] = state.get("iteration", 0) + 1
        else:
            next_state["iteration"] = state.get("iteration", 0) + 1

        return next_state

    def _fallback_selection(self, state: Dict, candidates: List[Dict]) -> Dict:
        """
        Fallback action selection when MCTS is unavailable.

        Uses value network ranking if available, otherwise returns
        the first candidate.

        Args:
            state: Current state features.
            candidates: Available actions.

        Returns:
            Selected action dict.
        """
        if self._value_network is not None:
            try:
                ranked = self._value_network.rank_actions(state, candidates)
                if ranked:
                    return ranked[0][0]
            except Exception:
                pass

        return candidates[0]

    @property
    def is_enabled(self) -> bool:
        """Whether MCTS planning is enabled."""
        return self._enabled

    @property
    def num_simulations(self) -> int:
        """Maximum number of MCTS simulations per plan() call."""
        return self._num_simulations
