"""
VEXT Brain - MCTS Planning (#10)

Monte Carlo Tree Search for lookahead planning using
the world model. Simulates future trajectories to find
the best action sequence.

Depends on: #9 (world_model.py) for transition predictions.
Integrates with: operator_policy.py — planned action selection.

Usage:
    mcts = MCTSPlanner(state_dim=205, num_actions=50, world_model=wm)
    action = mcts.plan(state, n_simulations=100)
"""

import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_C_PUCT = 1.4
DEFAULT_GAMMA = 0.99


class MCTSNode:
    """Single node in the MCTS tree."""

    __slots__ = ["state", "parent", "action", "children", "visit_count",
                 "total_value", "prior", "is_terminal"]

    def __init__(
        self,
        state: np.ndarray,
        parent: Optional["MCTSNode"] = None,
        action: int = -1,
        prior: float = 1.0,
    ):
        self.state = state
        self.parent = parent
        self.action = action
        self.children: Dict[int, "MCTSNode"] = {}
        self.visit_count = 0
        self.total_value = 0.0
        self.prior = prior
        self.is_terminal = False

    @property
    def value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.total_value / self.visit_count

    def ucb_score(self, c_puct: float = DEFAULT_C_PUCT) -> float:
        """UCB1 score for tree policy."""
        if self.visit_count == 0:
            return float("inf")
        parent_visits = self.parent.visit_count if self.parent else 1
        exploitation = self.value
        exploration = c_puct * self.prior * math.sqrt(parent_visits) / (1 + self.visit_count)
        return exploitation + exploration

    def is_leaf(self) -> bool:
        return len(self.children) == 0


class MCTSPlanner:
    """
    MCTS with world model for planning.

    Phases:
    1. SELECT: traverse tree using UCB1
    2. EXPAND: add child nodes for untried actions
    3. SIMULATE: rollout using world model
    4. BACKPROPAGATE: update values up the tree
    """

    def __init__(
        self,
        state_dim: int = 205,
        num_actions: int = 50,
        world_model=None,
        c_puct: float = DEFAULT_C_PUCT,
        gamma: float = DEFAULT_GAMMA,
        rollout_depth: int = 10,
        max_actions: int = 10,
    ):
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.world_model = world_model
        self.c_puct = c_puct
        self.gamma = gamma
        self.rollout_depth = rollout_depth
        self.max_actions = min(max_actions, num_actions)

        self._total_plans = 0

    def plan(
        self,
        state: np.ndarray,
        n_simulations: int = 100,
        policy_prior: Optional[np.ndarray] = None,
    ) -> int:
        """
        Run MCTS planning and return best action.

        Args:
            state: Current state.
            n_simulations: Number of MCTS simulations.
            policy_prior: (num_actions,) prior from policy network.

        Returns:
            Best action index.
        """
        root = MCTSNode(state=state.copy())
        self._total_plans += 1

        # Determine action subset (top-K by prior)
        if policy_prior is not None:
            action_subset = list(np.argsort(policy_prior)[-self.max_actions:][::-1])
        else:
            action_subset = list(range(self.max_actions))

        for _ in range(n_simulations):
            node = self._select(root)

            if not node.is_terminal and node.visit_count > 0:
                node = self._expand(node, action_subset, policy_prior)

            value = self._simulate(node)
            self._backpropagate(node, value)

        # Select action with most visits (robust child)
        if not root.children:
            return action_subset[0] if action_subset else 0

        best_action = max(root.children, key=lambda a: root.children[a].visit_count)
        return best_action

    def plan_sequence(
        self,
        state: np.ndarray,
        n_simulations: int = 100,
        depth: int = 3,
    ) -> List[int]:
        """Plan a sequence of actions."""
        actions = []
        current_state = state.copy()

        for _ in range(depth):
            action = self.plan(current_state, n_simulations)
            actions.append(action)

            if self.world_model:
                current_state, _ = self.world_model.predict(current_state, action)
            else:
                break

        return actions

    def _select(self, node: MCTSNode) -> MCTSNode:
        """Traverse tree using UCB1 until reaching a leaf."""
        while not node.is_leaf() and not node.is_terminal:
            best_child = max(
                node.children.values(),
                key=lambda c: c.ucb_score(self.c_puct)
            )
            node = best_child
        return node

    def _expand(
        self,
        node: MCTSNode,
        actions: List[int],
        priors: Optional[np.ndarray] = None,
    ) -> MCTSNode:
        """Expand node by adding child nodes for untried actions."""
        for action in actions:
            if action in node.children:
                continue

            prior = priors[action] if priors is not None else 1.0 / len(actions)

            if self.world_model:
                next_state, _ = self.world_model.predict(node.state, action)
            else:
                next_state = node.state.copy()

            child = MCTSNode(
                state=next_state,
                parent=node,
                action=action,
                prior=prior,
            )
            node.children[action] = child

        # Return a random unexplored child
        if node.children:
            unvisited = [c for c in node.children.values() if c.visit_count == 0]
            if unvisited:
                return unvisited[np.random.randint(len(unvisited))]
            return max(node.children.values(), key=lambda c: c.ucb_score(self.c_puct))

        return node

    def _simulate(self, node: MCTSNode) -> float:
        """Rollout from node using world model."""
        if self.world_model is None:
            return 0.0

        state = node.state.copy()
        total_reward = 0.0
        discount = 1.0

        for _ in range(self.rollout_depth):
            action = np.random.randint(self.max_actions)
            next_state, reward = self.world_model.predict(state, action)
            total_reward += discount * reward
            discount *= self.gamma
            state = next_state

        return total_reward

    def _backpropagate(self, node: MCTSNode, value: float):
        """Update values up the tree."""
        while node is not None:
            node.visit_count += 1
            node.total_value += value
            node = node.parent

    def get_action_distribution(
        self, state: np.ndarray, n_simulations: int = 100
    ) -> np.ndarray:
        """Get visit count distribution over actions."""
        root = MCTSNode(state=state.copy())
        actions = list(range(self.max_actions))

        for _ in range(n_simulations):
            node = self._select(root)
            if not node.is_terminal and node.visit_count > 0:
                node = self._expand(root if node == root else node, actions)
            value = self._simulate(node)
            self._backpropagate(node, value)

        dist = np.zeros(self.num_actions, dtype=np.float32)
        for action, child in root.children.items():
            dist[action] = child.visit_count

        total = dist.sum()
        if total > 0:
            dist /= total

        return dist

    def get_stats(self) -> Dict[str, float]:
        return {
            "total_plans": self._total_plans,
            "has_world_model": float(self.world_model is not None),
            "rollout_depth": self.rollout_depth,
            "max_actions": self.max_actions,
        }
