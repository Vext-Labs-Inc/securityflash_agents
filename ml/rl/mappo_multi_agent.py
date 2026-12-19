"""
VEXT Brain - MAPPO Multi-Agent (#13)

Multi-Agent PPO for coordinating multiple pentesting agents.
Shared critic with per-agent policies enables cooperative
exploration without redundant effort.

Integrates with: online_trainer.py — multi-agent training.

Usage:
    mappo = MAPPOTrainer(n_agents=5, state_dim=205, num_actions=50)
    actions = mappo.get_actions(agent_states)
    mappo.store_transitions(states, actions, rewards, next_states, dones)
    metrics = mappo.update()
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class MAPPOTrainer:
    """
    Multi-Agent PPO with centralized critic.

    Each agent has its own policy (decentralized execution)
    but shares a centralized value function that sees all
    agents' states (centralized training).
    """

    def __init__(
        self,
        n_agents: int = 5,
        state_dim: int = 205,
        num_actions: int = 50,
        hidden_dim: int = 256,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        lr: float = 3e-4,
        n_epochs: int = 4,
    ):
        self.n_agents = n_agents
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.lr = lr
        self.n_epochs = n_epochs

        s = np.sqrt(2.0 / state_dim)
        sh = np.sqrt(2.0 / hidden_dim)

        # Per-agent policies
        self.agent_policies = []
        for _ in range(n_agents):
            self.agent_policies.append({
                "W1": np.random.randn(hidden_dim, state_dim).astype(np.float32) * s,
                "b1": np.zeros(hidden_dim, dtype=np.float32),
                "W2": np.random.randn(num_actions, hidden_dim).astype(np.float32) * sh,
                "b2": np.zeros(num_actions, dtype=np.float32),
            })

        # Centralized critic: all states → shared value
        critic_in = state_dim * n_agents
        sc = np.sqrt(2.0 / critic_in)
        self.critic_W1 = np.random.randn(hidden_dim, critic_in).astype(np.float32) * sc
        self.critic_b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.critic_W2 = np.random.randn(1, hidden_dim).astype(np.float32) * sh
        self.critic_b2 = np.zeros(1, dtype=np.float32)

        # Buffers per agent
        self._buffers = [
            {"states": [], "actions": [], "rewards": [], "log_probs": [], "values": [], "dones": []}
            for _ in range(n_agents)
        ]
        self._joint_states: List[np.ndarray] = []
        self._total_updates = 0

    def _policy_forward(self, agent_id: int, state: np.ndarray) -> np.ndarray:
        """Forward through agent's policy. Returns action probs."""
        p = self.agent_policies[agent_id]
        h = np.maximum(0, p["W1"] @ state + p["b1"])
        logits = p["W2"] @ h + p["b2"]
        e = np.exp(logits - logits.max())
        return e / e.sum()

    def _critic_forward(self, joint_state: np.ndarray) -> float:
        """Centralized value function."""
        h = np.maximum(0, self.critic_W1 @ joint_state + self.critic_b1)
        return float((self.critic_W2 @ h + self.critic_b2)[0])

    def get_actions(self, agent_states: List[np.ndarray]) -> List[int]:
        """Get actions for all agents."""
        actions = []
        for i, state in enumerate(agent_states):
            probs = self._policy_forward(i, state)
            action = int(np.random.choice(self.num_actions, p=probs))
            actions.append(action)
        return actions

    def store_transitions(
        self,
        agent_states: List[np.ndarray],
        actions: List[int],
        rewards: List[float],
        next_states: List[np.ndarray],
        dones: List[bool],
    ):
        """Store transitions for all agents."""
        # Joint state for critic
        joint = np.concatenate(agent_states)
        self._joint_states.append(joint)

        joint_value = self._critic_forward(joint)

        for i in range(self.n_agents):
            probs = self._policy_forward(i, agent_states[i])
            log_prob = float(np.log(probs[actions[i]] + 1e-10))

            self._buffers[i]["states"].append(agent_states[i].copy())
            self._buffers[i]["actions"].append(actions[i])
            self._buffers[i]["rewards"].append(rewards[i])
            self._buffers[i]["log_probs"].append(log_prob)
            self._buffers[i]["values"].append(joint_value)
            self._buffers[i]["dones"].append(dones[i])

    def update(self) -> Dict[str, float]:
        """MAPPO update for all agents."""
        if not self._buffers[0]["states"]:
            return {}

        n_steps = len(self._buffers[0]["states"])
        total_policy_loss = 0.0
        total_value_loss = 0.0

        for agent_id in range(self.n_agents):
            buf = self._buffers[agent_id]
            values = np.array(buf["values"], dtype=np.float32)
            rewards = np.array(buf["rewards"], dtype=np.float32)
            dones = np.array(buf["dones"], dtype=np.float32)
            old_log_probs = np.array(buf["log_probs"], dtype=np.float32)

            # GAE
            advantages = np.zeros(n_steps, dtype=np.float32)
            last_gae = 0.0
            for t in reversed(range(n_steps)):
                next_val = values[t + 1] if t < n_steps - 1 else 0.0
                nonterminal = 1.0 - (dones[t + 1] if t < n_steps - 1 else 1.0)
                delta = rewards[t] + self.gamma * next_val * nonterminal - values[t]
                last_gae = delta + self.gamma * self.gae_lambda * nonterminal * last_gae
                advantages[t] = last_gae

            returns = advantages + values
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            # PPO update
            p = self.agent_policies[agent_id]
            for _ in range(self.n_epochs):
                for t in range(n_steps):
                    s = buf["states"][t]
                    a = buf["actions"][t]

                    h = np.maximum(0, p["W1"] @ s + p["b1"])
                    logits = p["W2"] @ h + p["b2"]
                    e = np.exp(logits - logits.max())
                    probs = e / e.sum()

                    new_lp = np.log(probs[a] + 1e-10)
                    ratio = np.exp(new_lp - old_log_probs[t])
                    clipped = np.clip(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon)
                    adv = advantages[t]

                    if ratio * adv < clipped * adv:
                        pg = adv
                    else:
                        pg = 0.0

                    d_logits = -probs.copy()
                    d_logits[a] += 1.0
                    d_logits *= pg / n_steps

                    p["W2"] += self.lr * np.outer(d_logits, h)
                    p["b2"] += self.lr * d_logits

                    total_policy_loss += -new_lp * adv

            # Update centralized critic
            for t in range(n_steps):
                joint = self._joint_states[t]
                h_c = np.maximum(0, self.critic_W1 @ joint + self.critic_b1)
                v = float((self.critic_W2 @ h_c + self.critic_b2)[0])
                v_err = v - returns[t]
                total_value_loss += v_err ** 2

                dv = 2.0 * v_err / (n_steps * self.n_agents)
                self.critic_W2 -= self.lr * dv * h_c.reshape(1, -1)
                self.critic_b2 -= self.lr * np.array([dv])

        # Clear buffers
        for buf in self._buffers:
            for k in buf:
                buf[k].clear()
        self._joint_states.clear()

        self._total_updates += 1
        return {
            "policy_loss": total_policy_loss / max(n_steps * self.n_agents, 1),
            "value_loss": total_value_loss / max(n_steps * self.n_agents, 1),
            "n_steps": n_steps,
        }

    def get_stats(self) -> Dict[str, float]:
        return {
            "total_updates": self._total_updates,
            "n_agents": self.n_agents,
        }

    def save(self, path: str):
        data = {"critic_W1": self.critic_W1, "critic_b1": self.critic_b1, "critic_W2": self.critic_W2, "critic_b2": self.critic_b2}
        for i, p in enumerate(self.agent_policies):
            for k, v in p.items():
                data[f"agent_{i}_{k}"] = v
        np.savez(path, **data)

    def load(self, path: str):
        d = np.load(path)
        self.critic_W1, self.critic_b1 = d["critic_W1"], d["critic_b1"]
        self.critic_W2, self.critic_b2 = d["critic_W2"], d["critic_b2"]
        for i in range(self.n_agents):
            for k in self.agent_policies[i]:
                self.agent_policies[i][k] = d[f"agent_{i}_{k}"]
