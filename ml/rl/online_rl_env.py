"""
VEXT Brain - Online RL Environment

Gym-compatible wrapper around CTF targets for online reinforcement learning.

The agent interacts with real CTF applications (Juice Shop, DVWA, etc.)
through VEXT's existing tool executor. This enables exploration beyond
what's in the offline training data.

Environment interface:
  - reset() → deploy fresh CTF target, return initial state
  - step(action) → execute tool against target, return (state, reward, done, info)
  - close() → tear down CTF target
"""

import time
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Set

import numpy as np

from ml.rl.state_encoder import (
    RawState, encode_state, encode_action, decode_action,
    RAW_STATE_DIM, NUM_ACTIONS, NUM_ACTION_TYPES,
)
from ml.rl.reward_shaper import compute_step_reward, StepReward
from ml.rl.technique_graph_gnn import TechniqueGraphData, GraphNode, GraphEdge

logger = logging.getLogger(__name__)


# ── CTF Target Definitions ──────────────────────────────────────────────────

@dataclass
class CTFTarget:
    """Definition of a CTF target for online RL."""
    name: str
    deploy_config: str  # K8s manifest or Helm values path
    base_url: str       # Base URL after deployment
    scope: Dict[str, Any] = field(default_factory=dict)
    known_vuln_count: int = 0  # For reward calibration
    max_episode_steps: int = 200
    tech_stack: List[str] = field(default_factory=list)


CTF_TARGETS = {
    "juice-shop": CTFTarget(
        name="juice-shop",
        deploy_config="infra/helm/ctf/juice-shop.yaml",
        base_url="http://juice-shop.vext-ctf.svc.cluster.local:3000",
        scope={"allowed_domains": ["juice-shop.vext-ctf.svc.cluster.local"]},
        known_vuln_count=100,
        tech_stack=["nodejs", "angular", "sqlite", "express"],
    ),
    "dvwa": CTFTarget(
        name="dvwa",
        deploy_config="infra/helm/ctf/dvwa.yaml",
        base_url="http://dvwa.vext-ctf.svc.cluster.local:80",
        scope={"allowed_domains": ["dvwa.vext-ctf.svc.cluster.local"]},
        known_vuln_count=14,
        tech_stack=["php", "mysql", "apache"],
    ),
    "webgoat": CTFTarget(
        name="webgoat",
        deploy_config="infra/helm/ctf/webgoat.yaml",
        base_url="http://webgoat.vext-ctf.svc.cluster.local:8080",
        scope={"allowed_domains": ["webgoat.vext-ctf.svc.cluster.local"]},
        known_vuln_count=30,
        tech_stack=["java", "tomcat"],
    ),
    "bwapp": CTFTarget(
        name="bwapp",
        deploy_config="infra/helm/ctf/bwapp.yaml",
        base_url="http://bwapp.vext-ctf.svc.cluster.local:80",
        scope={"allowed_domains": ["bwapp.vext-ctf.svc.cluster.local"]},
        known_vuln_count=100,
        tech_stack=["php", "mysql", "apache"],
    ),
    "tiredful-api": CTFTarget(
        name="tiredful-api",
        deploy_config="infra/helm/ctf/tiredful.yaml",
        base_url="http://tiredful.vext-ctf.svc.cluster.local:8000",
        scope={"allowed_domains": ["tiredful.vext-ctf.svc.cluster.local"]},
        known_vuln_count=10,
        tech_stack=["python", "django"],
    ),
}


# ── Environment ──────────────────────────────────────────────────────────────

@dataclass
class EnvState:
    """Observable state of the pentesting environment."""
    raw_state: RawState
    encoded_state: np.ndarray  # (RAW_STATE_DIM,)
    technique_graph: TechniqueGraphData
    step_count: int = 0
    total_reward: float = 0.0
    findings: List[Dict[str, Any]] = field(default_factory=list)


class PentestEnv:
    """
    OpenAI Gym-compatible environment for online RL on CTF targets.

    Usage:
        env = PentestEnv("juice-shop", tool_executor=executor)
        state = env.reset()
        for _ in range(max_steps):
            action = policy.predict(state)
            state, reward, done, info = env.step(action)
            if done:
                break
        env.close()
    """

    def __init__(
        self,
        target_name: str,
        tool_executor=None,
        max_episode_steps: Optional[int] = None,
        curiosity_module=None,
    ):
        """
        Args:
            target_name: Key in CTF_TARGETS.
            tool_executor: VEXT tool executor (LocalExecutor or remote).
            max_episode_steps: Override max steps per episode.
            curiosity_module: Optional CuriosityModule for exploration bonus.
        """
        if target_name not in CTF_TARGETS:
            raise ValueError(f"Unknown CTF target: {target_name}. Available: {list(CTF_TARGETS.keys())}")

        self.target = CTF_TARGETS[target_name]
        self.executor = tool_executor
        self.max_steps = max_episode_steps or self.target.max_episode_steps
        self.curiosity = curiosity_module

        # Episode state
        self._state: Optional[EnvState] = None
        self._seen_endpoints: Set[str] = set()
        self._seen_params: Set[str] = set()
        self._seen_subdomains: Set[str] = set()
        self._recent_actions: List[Tuple[str, str]] = []
        self._deployed = False

    @property
    def state_dim(self) -> int:
        return RAW_STATE_DIM

    @property
    def num_actions(self) -> int:
        return NUM_ACTIONS

    @property
    def num_action_types(self) -> int:
        return NUM_ACTION_TYPES

    def reset(self) -> np.ndarray:
        """
        Reset the environment for a new episode.

        Deploys a fresh CTF target (or reuses existing one) and
        returns the initial state vector.

        Returns:
            Initial state as np.ndarray of shape (RAW_STATE_DIM,).
        """
        # Deploy CTF target if not already running
        if not self._deployed:
            self._deploy_target()

        # Reset episode state
        raw = RawState(
            tech_stack=list(self.target.tech_stack),
            current_phase="PASSIVE_RECON",
            specialty="GENERALIST",
        )

        self._state = EnvState(
            raw_state=raw,
            encoded_state=encode_state(raw),
            technique_graph=TechniqueGraphData(),
        )
        self._seen_endpoints = set()
        self._seen_params = set()
        self._seen_subdomains = set()
        self._recent_actions = []

        logger.info("Environment reset: target=%s, max_steps=%d",
                     self.target.name, self.max_steps)

        return self._state.encoded_state.copy()

    def step(
        self,
        action_type_idx: int,
        tool_idx: int,
        target_endpoint: str = "",
    ) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Execute an action and return the result.

        Args:
            action_type_idx: Index into ACTION_TYPE_VOCAB.
            tool_idx: Index into ACTION_VOCAB.
            target_endpoint: Target endpoint URL (optional).

        Returns:
            (next_state, reward, done, info)
        """
        if self._state is None:
            raise RuntimeError("Must call reset() before step()")

        action_type, tool_name = decode_action(action_type_idx, tool_idx)

        # Build target URL
        if not target_endpoint:
            target_endpoint = self.target.base_url

        # Execute tool
        result = self._execute_tool(action_type, tool_name, target_endpoint)

        # Build step dict for reward computation
        step_dict = {
            "action_type": action_type,
            "command_id": tool_name,
            "target_endpoint": target_endpoint,
            "success": result.get("success", False),
            "http_status": result.get("http_status"),
            "failure_class": result.get("failure_class"),
            "exit_code": result.get("exit_code"),
            "adaptation_round": 0,
            "parent_failure_class": "",
            "parameters": result.get("parameters", {}),
            "response_body_preview": result.get("stdout", "")[:500],
            "execution_time_sec": result.get("duration_sec", 0),
        }

        # Compute reward
        step_reward = compute_step_reward(
            step_dict,
            self._seen_endpoints,
            self._seen_params,
            self._seen_subdomains,
            self._recent_actions[-5:],
        )

        reward = step_reward.total

        # Add curiosity bonus if available
        if self.curiosity:
            curiosity_bonus = self.curiosity.compute_bonus(
                self._state.encoded_state, action_type_idx, tool_idx,
            )
            reward += curiosity_bonus
            step_reward.reward_components["curiosity"] = curiosity_bonus

        # Update technique graph
        node = GraphNode(
            node_id=f"step_{self._state.step_count}",
            action_type=action_type,
            command_id=tool_name,
            target_endpoint=target_endpoint,
            success=result.get("success", False),
            failure_class=result.get("failure_class"),
            http_status=result.get("http_status"),
            execution_time_sec=result.get("duration_sec", 0),
        )
        self._state.technique_graph.nodes.append(node)

        # Update tracking state
        if target_endpoint:
            self._seen_endpoints.add(target_endpoint)
        self._recent_actions.append((tool_name, target_endpoint))

        # Update raw state
        self._update_state(step_dict)

        # Check if done
        self._state.step_count += 1
        self._state.total_reward += reward
        done = self._state.step_count >= self.max_steps

        # Check for findings in tool output
        findings = result.get("findings", [])
        if findings:
            self._state.findings.extend(findings)

        info = {
            "step_count": self._state.step_count,
            "total_reward": self._state.total_reward,
            "num_findings": len(self._state.findings),
            "reward_components": step_reward.reward_components,
            "action": f"{action_type}:{tool_name}",
            "target": target_endpoint,
            "success": result.get("success", False),
        }

        return self._state.encoded_state.copy(), reward, done, info

    def close(self):
        """Tear down the CTF target."""
        if self._deployed:
            logger.info("Tearing down CTF target: %s", self.target.name)
            # In production: kubectl delete -f self.target.deploy_config
            self._deployed = False

    def _deploy_target(self):
        """Deploy the CTF target to the cluster."""
        logger.info("Deploying CTF target: %s", self.target.name)
        # In production: kubectl apply -f self.target.deploy_config
        # For now, assume target is already running
        self._deployed = True

    def _execute_tool(
        self, action_type: str, tool_name: str, target: str,
    ) -> Dict[str, Any]:
        """
        Execute a security tool against the target.

        Returns result dict with success, stdout, stderr, exit_code, etc.
        """
        if self.executor is None:
            # Dry-run mode for testing
            return {
                "success": np.random.random() > 0.5,
                "exit_code": 0,
                "http_status": np.random.choice([200, 301, 403, 404, 500]),
                "stdout": "",
                "stderr": "",
                "duration_sec": np.random.uniform(0.5, 5.0),
                "findings": [],
            }

        try:
            result = self.executor.run(tool_name, target, {})
            return {
                "success": result.success,
                "exit_code": result.exit_code,
                "http_status": result.http_status,
                "stdout": result.stdout[:500] if result.stdout else "",
                "stderr": result.stderr[:200] if result.stderr else "",
                "duration_sec": result.duration_sec,
                "failure_class": result.failure_class,
                "findings": result.findings,
                "parameters": result.parameters,
            }
        except Exception as e:
            logger.warning("Tool execution failed: %s", e)
            return {
                "success": False,
                "exit_code": -1,
                "failure_class": "TOOL_ERROR",
                "stdout": "",
                "stderr": str(e),
                "duration_sec": 0,
                "findings": [],
            }

    def _update_state(self, step_dict: Dict[str, Any]):
        """Update the environment state after an action."""
        raw = self._state.raw_state

        # Append to action history
        raw.recent_actions = (raw.recent_actions + [{
            "action_type": step_dict["action_type"],
            "command_id": step_dict["command_id"],
            "success": step_dict["success"],
        }])[-10:]

        # Update HTTP code distribution
        status = step_dict.get("http_status")
        if status:
            bucket = f"{status // 100}xx"
            raw.http_code_dist[bucket] = raw.http_code_dist.get(bucket, 0) + 1

        # WAF detection
        if step_dict.get("failure_class") == "WAF_BLOCK":
            raw.waf_detected = True

        # Update findings count
        raw.total_findings = len(self._state.findings)

        # Re-encode state
        self._state.encoded_state = encode_state(raw)
