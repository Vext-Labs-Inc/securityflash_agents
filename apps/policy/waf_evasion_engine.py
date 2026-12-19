"""
VEXT Brain - RL-Trained WAF Evasion Engine

Replaces hardcoded mutation sequences with a learned policy.
The mutation policy network selects optimal payload transformations
based on WAF fingerprint, payload type, and interaction history.

Uses self-play training: attacker learns to evade WAFs, defender
learns to block payloads. Both improve adversarially.

All numpy, no PyTorch dependency. Matches codebase style.

Usage:
    engine = WAFEvasionEngine()
    rec = engine.recommend_mutation(
        waf_fingerprint="cloudflare",
        payload_type="sqli",
        previous_mutations=["case_swap", "url_encode"],
        block_history=[True, True],
    )
    # rec.mutation_name = "overlong_utf8", rec.confidence = 0.73
    engine.record_outcome(rec.mutation_id, blocked=False)
"""

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Feature flag
VEXT_WAF_EVASION_ENGINE_ENABLED = os.getenv(
    "VEXT_WAF_EVASION_ENGINE_ENABLED", "false"
).lower() in ("true", "1")

WAF_EVASION_MODEL_PATH = os.getenv(
    "VEXT_WAF_EVASION_MODEL_PATH", "/models/waf-evasion-v1"
)

# ---------------------------------------------------------------------------
# Mutation strategy catalog
# ---------------------------------------------------------------------------

# WAF-A-MoLE original mutations (0-6)
# New learned mutations (7-16)
MUTATION_STRATEGIES: Dict[int, str] = {
    0: "case_swap",
    1: "whitespace_sub",
    2: "comment_inject",
    3: "url_encode",
    4: "double_encode",
    5: "unicode_escape",
    6: "null_byte",
    7: "chunk_transfer",
    8: "header_pollution",
    9: "content_type_switch",
    10: "multipart_boundary",
    11: "json_to_xml",
    12: "parameter_pollution",
    13: "path_traversal_encode",
    14: "decimal_encode",
    15: "overlong_utf8",
    16: "newline_inject",
}

NUM_MUTATIONS = len(MUTATION_STRATEGIES)

# Reverse lookup
_MUTATION_NAME_TO_ID: Dict[str, int] = {v: k for k, v in MUTATION_STRATEGIES.items()}

# ---------------------------------------------------------------------------
# WAF fingerprint catalog
# ---------------------------------------------------------------------------

KNOWN_WAFS = [
    "cloudflare",
    "akamai",
    "imperva",
    "f5",
    "fortinet",
    "aws_waf",
    "modsecurity",
    "unknown",
]

_WAF_TO_IDX: Dict[str, int] = {w: i for i, w in enumerate(KNOWN_WAFS)}
NUM_WAFS = len(KNOWN_WAFS)

# ---------------------------------------------------------------------------
# Payload type catalog
# ---------------------------------------------------------------------------

PAYLOAD_TYPES = [
    "sqli",
    "xss",
    "rce",
    "ssrf",
    "lfi",
    "xxe",
    "ssti",
    "generic",
]

_PAYLOAD_TO_IDX: Dict[str, int] = {p: i for i, p in enumerate(PAYLOAD_TYPES)}
NUM_PAYLOAD_TYPES = len(PAYLOAD_TYPES)

# ---------------------------------------------------------------------------
# Network dimensions
# ---------------------------------------------------------------------------

# WAF fingerprint embedding: 8 one-hot + 24 behavioral features = 32
WAF_EMBED_DIM = 32
# Payload type one-hot = 8
PAYLOAD_DIM = NUM_PAYLOAD_TYPES
# Previous mutations history (last 16 steps, binary) = 16
MUTATION_HISTORY_DIM = 16
# Block/pass history (last 16 steps, binary) = 16
BLOCK_HISTORY_DIM = 16

INPUT_DIM = WAF_EMBED_DIM + PAYLOAD_DIM + MUTATION_HISTORY_DIM + BLOCK_HISTORY_DIM  # 72
HIDDEN_DIM = 128
OUTPUT_DIM = NUM_MUTATIONS  # 17


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class MutationRecommendation:
    """Output from the WAF evasion policy."""

    mutation_id: int
    mutation_name: str
    confidence: float
    reasoning: str


# ---------------------------------------------------------------------------
# WAF fingerprint encoding
# ---------------------------------------------------------------------------


def encode_waf_fingerprint(
    waf_name: str,
    response_headers: Optional[Dict[str, str]] = None,
) -> np.ndarray:
    """
    Encode a WAF fingerprint into a 32-dim vector.

    Layout: [8 one-hot WAF type | 24 behavioral features]

    Behavioral features are derived from response header patterns:
    - header count normalization (1)
    - presence of common WAF headers (server, x-cdn, via, etc.) (8)
    - response code patterns (blocked=403, challenged=429, etc.) (4)
    - cookie complexity estimate (1)
    - header name length entropy (1)
    - content-type diversity (1)
    - reserved/padding (8)
    """
    vec = np.zeros(WAF_EMBED_DIM, dtype=np.float32)

    # One-hot WAF type
    waf_key = waf_name.lower().strip()
    idx = _WAF_TO_IDX.get(waf_key, _WAF_TO_IDX["unknown"])
    vec[idx] = 1.0

    if response_headers is None:
        return vec

    headers_lower = {k.lower(): v for k, v in response_headers.items()}
    offset = NUM_WAFS  # 8

    # Header count (normalized to [0,1])
    vec[offset] = min(len(headers_lower) / 30.0, 1.0)
    offset += 1

    # Common WAF header presence signals
    waf_header_keys = [
        "server",
        "x-cdn",
        "via",
        "cf-ray",
        "x-sucuri-id",
        "x-akamai-transformed",
        "x-fw-hash",
        "x-waf-event-info",
    ]
    for i, hk in enumerate(waf_header_keys):
        vec[offset + i] = 1.0 if hk in headers_lower else 0.0
    offset += len(waf_header_keys)  # +8 = 17

    # Response code pattern features (caller can embed these)
    # Slots 17-20: reserved for 403/429/503/200 ratio features
    offset += 4  # 21

    # Cookie complexity: number of set-cookie headers (normalized)
    cookie_count = sum(1 for k in headers_lower if k == "set-cookie")
    vec[offset] = min(cookie_count / 5.0, 1.0)
    offset += 1  # 22

    # Header name length entropy
    if headers_lower:
        lengths = np.array([len(k) for k in headers_lower], dtype=np.float32)
        lengths = lengths / max(lengths.sum(), 1.0)
        entropy = -np.sum(lengths * np.log(lengths + 1e-8))
        vec[offset] = min(entropy / 4.0, 1.0)
    offset += 1  # 23

    # Content-type diversity
    ct = headers_lower.get("content-type", "")
    vec[offset] = 1.0 if ";" in ct else 0.0
    offset += 1  # 24

    # Remaining slots (25-31) are reserved/zero-padded
    return vec


def encode_payload_type(payload_type: str) -> np.ndarray:
    """One-hot encode payload type (8-dim)."""
    vec = np.zeros(NUM_PAYLOAD_TYPES, dtype=np.float32)
    idx = _PAYLOAD_TO_IDX.get(payload_type.lower().strip(), _PAYLOAD_TO_IDX["generic"])
    vec[idx] = 1.0
    return vec


def encode_mutation_history(
    previous_mutations: List[str], max_len: int = MUTATION_HISTORY_DIM
) -> np.ndarray:
    """
    Encode previous mutation names as a binary feature vector.

    Each slot corresponds to a position in the last `max_len` steps.
    Value encodes normalized mutation ID (mutation_id / NUM_MUTATIONS).
    """
    vec = np.zeros(max_len, dtype=np.float32)
    for i, name in enumerate(previous_mutations[-max_len:]):
        mid = _MUTATION_NAME_TO_ID.get(name, 0)
        vec[i] = (mid + 1) / NUM_MUTATIONS  # +1 so slot 0 != "unused"
    return vec


def encode_block_history(
    block_history: List[bool], max_len: int = BLOCK_HISTORY_DIM
) -> np.ndarray:
    """Encode block/pass history as binary vector."""
    vec = np.zeros(max_len, dtype=np.float32)
    for i, blocked in enumerate(block_history[-max_len:]):
        vec[i] = 1.0 if blocked else 0.0
    return vec


# ---------------------------------------------------------------------------
# Mutation policy network (pure numpy MLP)
# ---------------------------------------------------------------------------


class MutationPolicyNetwork:
    """
    Small MLP policy: 72 -> 128 (ReLU) -> 17 (softmax).

    Pure numpy. Supports forward pass, REINFORCE-style update,
    and weight save/load.
    """

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        hidden_dim: int = HIDDEN_DIM,
        output_dim: int = OUTPUT_DIM,
    ):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # He initialization
        s_in = np.sqrt(2.0 / input_dim)
        s_h = np.sqrt(2.0 / hidden_dim)

        self.W1 = np.random.randn(hidden_dim, input_dim).astype(np.float32) * s_in
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = np.random.randn(output_dim, hidden_dim).astype(np.float32) * s_h
        self.b2 = np.zeros(output_dim, dtype=np.float32)

    def forward(self, x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        """Forward pass, returns softmax probabilities over mutations."""
        x = x.astype(np.float32)
        if len(x) < self.input_dim:
            x = np.pad(x, (0, self.input_dim - len(x)))
        elif len(x) > self.input_dim:
            x = x[: self.input_dim]

        self._last_input = x
        self._last_hidden = np.maximum(0, self.W1 @ x + self.b1)

        logits = self.W2 @ self._last_hidden + self.b2
        logits = logits / max(temperature, 1e-4)
        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()
        return probs

    def update(self, action: int, reward: float, probs: np.ndarray, lr: float = 0.001):
        """REINFORCE policy gradient update."""
        grad = probs.copy()
        grad[action % self.output_dim] -= 1.0
        grad *= -reward

        # Update output layer
        self.W2 -= lr * np.outer(grad, self._last_hidden)
        self.b2 -= lr * grad

        # Backprop through ReLU to hidden layer
        d_hidden = (self.W2.T @ grad) * (self._last_hidden > 0).astype(np.float32)
        self.W1 -= lr * np.outer(d_hidden, self._last_input)
        self.b1 -= lr * d_hidden

    def save(self, path: str):
        """Save weights to .npz file."""
        np.savez(
            path,
            W1=self.W1,
            b1=self.b1,
            W2=self.W2,
            b2=self.b2,
        )
        logger.info("Mutation policy saved to %s", path)

    def load(self, path: str):
        """Load weights from .npz file."""
        d = np.load(path)
        self.W1 = d["W1"]
        self.b1 = d["b1"]
        self.W2 = d["W2"]
        self.b2 = d["b2"]
        self.hidden_dim = self.W1.shape[0]
        self.input_dim = self.W1.shape[1]
        self.output_dim = self.W2.shape[0]
        logger.info(
            "Mutation policy loaded from %s (input=%d, hidden=%d, output=%d)",
            path,
            self.input_dim,
            self.hidden_dim,
            self.output_dim,
        )


# ---------------------------------------------------------------------------
# WAFEvasionEngine — runtime inference
# ---------------------------------------------------------------------------


class WAFEvasionEngine:
    """
    RL-trained WAF evasion engine.

    Lazy-loads a mutation policy network and recommends payload
    transformations based on WAF fingerprint and interaction history.
    Feature-flagged via VEXT_WAF_EVASION_ENGINE_ENABLED.
    """

    def __init__(self):
        self._policy: Optional[MutationPolicyNetwork] = None
        self._loaded = False
        self._enabled = VEXT_WAF_EVASION_ENGINE_ENABLED
        self._model_path = WAF_EVASION_MODEL_PATH

        # Online tracking
        self._total_recommendations = 0
        self._total_blocked = 0
        self._total_passed = 0
        self._mutation_counts: Dict[int, int] = {}
        self._mutation_success: Dict[int, int] = {}
        self._last_probs: Optional[np.ndarray] = None
        self._last_action: Optional[int] = None
        self._load_time: Optional[float] = None

        if self._enabled:
            logger.info("WAF evasion engine enabled, will lazy-load on first call")
        else:
            logger.debug("WAF evasion engine disabled (VEXT_WAF_EVASION_ENGINE_ENABLED=false)")

    def _load(self):
        """Load the mutation policy network from checkpoint."""
        if self._loaded:
            return

        t0 = time.monotonic()
        self._policy = MutationPolicyNetwork()

        checkpoint = self._model_path.rstrip("/") + "/mutation_policy.npz"
        if os.path.exists(checkpoint):
            try:
                self._policy.load(checkpoint)
                logger.info("WAF evasion policy loaded from %s", checkpoint)
            except Exception:
                logger.warning(
                    "Failed to load WAF evasion checkpoint %s, using random init",
                    checkpoint,
                    exc_info=True,
                )
        else:
            logger.info(
                "No WAF evasion checkpoint at %s, using random init", checkpoint
            )

        self._loaded = True
        self._load_time = time.monotonic() - t0
        logger.info("WAF evasion engine ready (load_time=%.3fs)", self._load_time)

    def is_loaded(self) -> bool:
        """Check if the policy network is loaded and ready."""
        return self._loaded and self._policy is not None

    def recommend_mutation(
        self,
        waf_fingerprint: str,
        payload_type: str,
        previous_mutations: List[str],
        block_history: List[bool],
        response_headers: Optional[Dict[str, str]] = None,
        temperature: float = 0.8,
    ) -> MutationRecommendation:
        """
        Recommend the best mutation strategy for the current WAF context.

        Args:
            waf_fingerprint: WAF vendor name (e.g. "cloudflare", "aws_waf").
            payload_type: Type of payload being mutated (e.g. "sqli", "xss").
            previous_mutations: List of mutation names tried so far.
            block_history: Corresponding block outcomes (True=blocked).
            response_headers: Optional WAF response headers for richer encoding.
            temperature: Sampling temperature (lower = more greedy).

        Returns:
            MutationRecommendation with selected mutation and confidence.
        """
        if not self._enabled:
            return MutationRecommendation(
                mutation_id=0,
                mutation_name="case_swap",
                confidence=0.0,
                reasoning="WAF evasion engine disabled, returning default",
            )

        if not self._loaded:
            self._load()

        # Encode state
        waf_vec = encode_waf_fingerprint(waf_fingerprint, response_headers)
        payload_vec = encode_payload_type(payload_type)
        mut_hist = encode_mutation_history(previous_mutations)
        block_hist = encode_block_history(block_history)

        state = np.concatenate([waf_vec, payload_vec, mut_hist, block_hist])

        # Forward pass
        probs = self._policy.forward(state, temperature=temperature)

        # Mask previously-failed mutations: reduce probability of mutations
        # that were tried and blocked, to encourage exploration
        if previous_mutations and block_history:
            for mut_name, was_blocked in zip(previous_mutations, block_history):
                if was_blocked:
                    mid = _MUTATION_NAME_TO_ID.get(mut_name)
                    if mid is not None and mid < len(probs):
                        probs[mid] *= 0.3  # Penalize, don't zero out
            # Re-normalize
            total = probs.sum()
            if total > 1e-8:
                probs = probs / total

        # Sample action
        action = int(np.random.choice(NUM_MUTATIONS, p=probs))
        confidence = float(probs[action])
        mutation_name = MUTATION_STRATEGIES[action]

        # Build reasoning string
        top3_idx = np.argsort(probs)[-3:][::-1]
        top3_str = ", ".join(
            f"{MUTATION_STRATEGIES[i]}({probs[i]:.2f})" for i in top3_idx
        )
        reasoning = (
            f"WAF={waf_fingerprint}, payload={payload_type}, "
            f"history_len={len(previous_mutations)}, "
            f"block_rate={sum(block_history) / max(len(block_history), 1):.1%}, "
            f"top3=[{top3_str}]"
        )

        # Track for online update
        self._last_probs = probs
        self._last_action = action
        self._total_recommendations += 1
        self._mutation_counts[action] = self._mutation_counts.get(action, 0) + 1

        logger.debug(
            "WAF evasion: recommended %s (id=%d, conf=%.3f) for %s/%s",
            mutation_name,
            action,
            confidence,
            waf_fingerprint,
            payload_type,
        )

        return MutationRecommendation(
            mutation_id=action,
            mutation_name=mutation_name,
            confidence=confidence,
            reasoning=reasoning,
        )

    def record_outcome(self, mutation_id: int, blocked: bool, lr: float = 0.0005):
        """
        Record the outcome of a mutation attempt and update the policy online.

        Args:
            mutation_id: The mutation that was applied.
            blocked: True if the WAF blocked the mutated payload.
            lr: Learning rate for online policy update.
        """
        if not self._enabled or not self._loaded or self._policy is None:
            return

        if blocked:
            self._total_blocked += 1
            reward = -1.0
        else:
            self._total_passed += 1
            self._mutation_success[mutation_id] = (
                self._mutation_success.get(mutation_id, 0) + 1
            )
            reward = 1.0

        # Online REINFORCE update if we have the last forward pass cached
        if self._last_probs is not None and self._last_action == mutation_id:
            self._policy.update(mutation_id, reward, self._last_probs, lr=lr)
            self._last_probs = None
            self._last_action = None

        logger.debug(
            "WAF evasion outcome: mutation=%s blocked=%s reward=%.1f",
            self.get_mutation_name(mutation_id),
            blocked,
            reward,
        )

    def get_mutation_name(self, mutation_id: int) -> str:
        """Get human-readable mutation name from ID."""
        return MUTATION_STRATEGIES.get(mutation_id, f"unknown_{mutation_id}")

    def get_stats(self) -> Dict:
        """Return engine statistics."""
        total = max(self._total_recommendations, 1)
        evasion_rate = self._total_passed / total if self._total_recommendations > 0 else 0.0

        # Per-mutation success rates
        mutation_stats = {}
        for mid, count in self._mutation_counts.items():
            successes = self._mutation_success.get(mid, 0)
            mutation_stats[MUTATION_STRATEGIES[mid]] = {
                "count": count,
                "successes": successes,
                "success_rate": successes / max(count, 1),
            }

        return {
            "enabled": self._enabled,
            "loaded": self._loaded,
            "load_time_sec": self._load_time,
            "total_recommendations": self._total_recommendations,
            "total_blocked": self._total_blocked,
            "total_passed": self._total_passed,
            "evasion_rate": evasion_rate,
            "mutation_stats": mutation_stats,
        }


# ---------------------------------------------------------------------------
# SelfPlayWAFTrainer — offline training
# ---------------------------------------------------------------------------


class SelfPlayWAFTrainer:
    """
    Offline trainer that uses self-play to train the WAF evasion policy.

    Wraps SelfPlayTrainer to pit an attacker (mutation selector) against
    a defender (WAF rule selector). Trains from execution_telemetry data.
    """

    def __init__(self, hidden_dim: int = 128):
        # Import here to avoid circular deps at runtime
        from ml.rl.self_play import SelfPlayTrainer

        # Self-play uses a shared state dim covering both attacker and
        # defender observations. We use INPUT_DIM for the shared state
        # and NUM_MUTATIONS for the action space.
        self._sp = SelfPlayTrainer(
            state_dim=INPUT_DIM,
            action_dim=NUM_MUTATIONS,
            hidden_dim=hidden_dim,
        )

        # Standalone attacker policy for export
        self._attacker_policy = MutationPolicyNetwork()

        # Training stats
        self._episodes_trained = 0
        self._telemetry_processed = 0

        logger.info(
            "SelfPlayWAFTrainer initialized (state=%d, actions=%d, hidden=%d)",
            INPUT_DIM,
            NUM_MUTATIONS,
            hidden_dim,
        )

    def train_from_telemetry(
        self,
        telemetry: List[Dict],
        epochs: int = 3,
        lr: float = 0.001,
    ):
        """
        Train attacker and defender from execution_telemetry WAF interactions.

        Each telemetry entry is expected to have:
            - waf_fingerprint: str
            - payload_type: str
            - mutations_applied: List[str]
            - block_outcomes: List[bool]
            - response_headers: Optional[Dict[str, str]]

        The trainer replays each interaction sequence as a self-play episode.
        """
        if not telemetry:
            logger.warning("No telemetry data provided for training")
            return

        logger.info(
            "Training WAF evasion from %d telemetry entries (%d epochs)",
            len(telemetry),
            epochs,
        )

        for epoch in range(epochs):
            epoch_atk_reward = 0.0
            episode_count = 0

            for entry in telemetry:
                waf_fp = entry.get("waf_fingerprint", "unknown")
                payload_type = entry.get("payload_type", "generic")
                mutations = entry.get("mutations_applied", [])
                outcomes = entry.get("block_outcomes", [])
                headers = entry.get("response_headers")

                if not mutations or not outcomes:
                    continue
                if len(mutations) != len(outcomes):
                    mutations = mutations[: min(len(mutations), len(outcomes))]
                    outcomes = outcomes[: len(mutations)]

                # Replay the interaction sequence
                episode_reward = 0.0
                prev_muts: List[str] = []
                prev_blocks: List[bool] = []

                for mut_name, blocked in zip(mutations, outcomes):
                    # Encode state for this step
                    waf_vec = encode_waf_fingerprint(waf_fp, headers)
                    payload_vec = encode_payload_type(payload_type)
                    mut_hist = encode_mutation_history(prev_muts)
                    block_hist = encode_block_history(prev_blocks)
                    state = np.concatenate([waf_vec, payload_vec, mut_hist, block_hist])

                    # Get actions from both policies
                    atk_action = self._sp.attacker_act(state, temperature=1.0)
                    def_action = self._sp.defender_act(state, temperature=1.0)

                    # Reward: attacker gets +1 for evasion, -1 for block
                    atk_reward = -1.0 if blocked else 1.0
                    episode_reward += atk_reward

                    # Update both policies
                    self._sp.step(state, atk_action, def_action, atk_reward, lr=lr)

                    prev_muts.append(mut_name)
                    prev_blocks.append(blocked)
                    self._telemetry_processed += 1

                # Record episode
                self._sp.record_episode(episode_reward)
                epoch_atk_reward += episode_reward
                episode_count += 1
                self._episodes_trained += 1

            avg_reward = epoch_atk_reward / max(episode_count, 1)
            stats = self._sp.get_stats()
            logger.info(
                "Epoch %d/%d: episodes=%d, avg_atk_reward=%.3f, "
                "atk_elo=%.0f, def_elo=%.0f",
                epoch + 1,
                epochs,
                episode_count,
                avg_reward,
                stats["atk_elo"],
                stats["def_elo"],
            )

        # Sync attacker weights to the standalone policy for export
        self._sync_attacker_weights()

        logger.info(
            "Training complete: %d episodes, %d telemetry steps processed",
            self._episodes_trained,
            self._telemetry_processed,
        )

    def _sync_attacker_weights(self):
        """
        Copy attacker weights from SelfPlayTrainer to the standalone
        MutationPolicyNetwork for export.

        SelfPlayTrainer uses (action_dim x hidden_dim) shaped W2 and
        (hidden_dim x state_dim) shaped W1. We map these to the
        MutationPolicyNetwork which has the same layout.
        """
        sp = self._sp
        policy = self._attacker_policy

        # SelfPlayTrainer weight shapes: W1=(hidden, state), W2=(action, hidden)
        # MutationPolicyNetwork: same layout
        # Dimensions may differ — only copy what fits
        h = min(sp.atk_W1.shape[0], policy.W1.shape[0])
        s = min(sp.atk_W1.shape[1], policy.W1.shape[1])
        o = min(sp.atk_W2.shape[0], policy.W2.shape[0])

        policy.W1[:h, :s] = sp.atk_W1[:h, :s]
        policy.b1[:h] = sp.atk_b1[:h]
        policy.W2[:o, :h] = sp.atk_W2[:o, :h]
        policy.b2[:o] = sp.atk_b2[:o]

        logger.debug(
            "Synced attacker weights to export policy (h=%d, s=%d, o=%d)", h, s, o
        )

    def export_attacker(self, path: str):
        """
        Save the trained attacker policy for runtime use by WAFEvasionEngine.

        Args:
            path: Directory path. Writes mutation_policy.npz inside it.
        """
        self._sync_attacker_weights()

        os.makedirs(path, exist_ok=True)
        out_file = os.path.join(path, "mutation_policy.npz")
        self._attacker_policy.save(out_file)
        logger.info("Exported attacker policy to %s", out_file)

    def get_elo_stats(self) -> Dict:
        """Get Elo ratings and training statistics."""
        sp_stats = self._sp.get_stats()
        return {
            "attacker_elo": sp_stats["atk_elo"],
            "defender_elo": sp_stats["def_elo"],
            "attacker_win_rate": sp_stats["atk_win_rate"],
            "defender_win_rate": sp_stats["def_win_rate"],
            "episodes_trained": self._episodes_trained,
            "telemetry_steps_processed": self._telemetry_processed,
            "total_episodes": sp_stats["episode_count"],
        }
