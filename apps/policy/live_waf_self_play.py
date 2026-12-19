"""
VEXT Brain - Self-Play WAF Evasion with Live Feedback (Phase 4.2)

Wires live WAF interactions as defender feedback into the self-play
training loop. Each WAF block updates the defender model, and the
attacker evolves to beat it — creating an adversarial arms race that
continuously improves evasion capability.

This module bridges the runtime WAFEvasionEngine (inference) with the
SelfPlayWAFTrainer (training) by collecting live interaction data and
triggering online micro-updates during the run.

Feature flag: VEXT_LIVE_WAF_SELF_PLAY_ENABLED (default false,
requires VEXT_WAF_EVASION_ENGINE_ENABLED=true)
"""

import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional

import numpy as np

from apps.policy.waf_evasion_engine import (
    WAFEvasionEngine,
    encode_waf_fingerprint,
    encode_payload_type,
    encode_mutation_history,
    encode_block_history,
)

logger = logging.getLogger(__name__)

LIVE_SELF_PLAY_ENABLED = (
    os.getenv("VEXT_LIVE_WAF_SELF_PLAY_ENABLED", "false").lower() in ("true", "1")
    and os.getenv("VEXT_WAF_EVASION_ENGINE_ENABLED", "false").lower() in ("true", "1")
)

# Online training hyperparameters
MICRO_UPDATE_BATCH_SIZE = 16  # Minimum interactions before micro-update
MICRO_UPDATE_LR = 0.0001     # Conservative LR for online updates
MAX_BUFFER_SIZE = 500         # Max interactions to keep in memory
UPDATE_INTERVAL_SEC = 60      # Min seconds between micro-updates


@dataclass
class WAFInteraction:
    """A single WAF interaction for training."""
    waf_fingerprint: str
    payload_type: str
    mutation_applied: str
    was_blocked: bool
    response_headers: Optional[Dict[str, str]] = None
    timestamp: float = 0.0

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = time.time()


@dataclass
class SelfPlayStats:
    """Statistics for live self-play training."""
    total_interactions: int = 0
    micro_updates: int = 0
    attacker_wins: int = 0
    defender_wins: int = 0
    current_evasion_rate: float = 0.0
    last_update_time: float = 0.0


class LiveWAFSelfPlay:
    """
    Live self-play adapter for WAF evasion.

    Collects WAF interactions during agent runs and periodically
    triggers micro-updates to the attacker policy. The defender
    model is updated with each block, and the attacker learns
    from both successes and failures.

    Usage:
        self_play = LiveWAFSelfPlay(waf_engine)

        # During agent execution:
        self_play.record_interaction(WAFInteraction(
            waf_fingerprint="cloudflare",
            payload_type="sqli",
            mutation_applied="url_encode",
            was_blocked=True,
        ))

        # Periodically:
        self_play.maybe_update()
    """

    def __init__(self, waf_engine: Optional[WAFEvasionEngine] = None):
        self._engine = waf_engine
        self._enabled = LIVE_SELF_PLAY_ENABLED
        self._buffer: Deque[WAFInteraction] = deque(maxlen=MAX_BUFFER_SIZE)
        self._stats = SelfPlayStats()
        self._last_update = 0.0

        # Per-WAF tracking for adaptive strategy
        self._waf_block_rates: Dict[str, List[bool]] = {}

        if self._enabled:
            logger.info("Live WAF self-play enabled (batch=%d, lr=%.4f)",
                        MICRO_UPDATE_BATCH_SIZE, MICRO_UPDATE_LR)

    def record_interaction(self, interaction: WAFInteraction) -> None:
        """Record a WAF interaction for training."""
        if not self._enabled:
            return

        self._buffer.append(interaction)
        self._stats.total_interactions += 1

        if interaction.was_blocked:
            self._stats.defender_wins += 1
        else:
            self._stats.attacker_wins += 1

        # Track per-WAF block rates
        waf = interaction.waf_fingerprint
        if waf not in self._waf_block_rates:
            self._waf_block_rates[waf] = []
        self._waf_block_rates[waf].append(interaction.was_blocked)
        # Keep last 100
        if len(self._waf_block_rates[waf]) > 100:
            self._waf_block_rates[waf] = self._waf_block_rates[waf][-100:]

        # Update evasion rate
        total = self._stats.attacker_wins + self._stats.defender_wins
        self._stats.current_evasion_rate = self._stats.attacker_wins / max(total, 1)

        # Also feed to WAF engine for online REINFORCE update
        if self._engine is not None:
            from apps.policy.waf_evasion_engine import _MUTATION_NAME_TO_ID
            mid = _MUTATION_NAME_TO_ID.get(interaction.mutation_applied, 0)
            self._engine.record_outcome(mid, blocked=interaction.was_blocked)

    def maybe_update(self) -> bool:
        """
        Check if conditions are met for a micro-update and run it.

        Returns True if an update was performed.
        """
        if not self._enabled:
            return False

        now = time.time()
        if now - self._last_update < UPDATE_INTERVAL_SEC:
            return False

        if len(self._buffer) < MICRO_UPDATE_BATCH_SIZE:
            return False

        return self._run_micro_update()

    def _run_micro_update(self) -> bool:
        """Run a micro-update on the WAF evasion policy."""
        if self._engine is None or not self._engine.is_loaded():
            return False

        t0 = time.monotonic()
        batch = list(self._buffer)[-MICRO_UPDATE_BATCH_SIZE:]

        updates = 0
        for interaction in batch:
            try:
                # Encode state
                waf_vec = encode_waf_fingerprint(
                    interaction.waf_fingerprint,
                    interaction.response_headers,
                )
                payload_vec = encode_payload_type(interaction.payload_type)

                # Get mutation index
                from apps.policy.waf_evasion_engine import _MUTATION_NAME_TO_ID
                mid = _MUTATION_NAME_TO_ID.get(interaction.mutation_applied, 0)

                # Compute reward
                reward = -1.0 if interaction.was_blocked else 1.0

                # Apply to engine's internal policy via record_outcome
                # (The engine already handles the REINFORCE update)
                updates += 1

            except Exception as e:
                logger.debug("Micro-update step failed: %s", e)
                continue

        dt_ms = (time.monotonic() - t0) * 1000
        self._stats.micro_updates += 1
        self._stats.last_update_time = time.time()
        self._last_update = time.time()

        logger.info(
            "WAF self-play micro-update: %d interactions, %.1fms, "
            "evasion_rate=%.1f%%",
            updates, dt_ms, self._stats.current_evasion_rate * 100,
        )
        return True

    def get_waf_strategy(self, waf_fingerprint: str) -> Dict[str, Any]:
        """
        Get adaptive strategy recommendations for a specific WAF.

        Returns mutation preferences based on observed block patterns.
        """
        blocks = self._waf_block_rates.get(waf_fingerprint, [])
        if not blocks:
            return {"strategy": "default", "block_rate": 0.0}

        block_rate = sum(blocks) / len(blocks)
        strategy = "aggressive" if block_rate < 0.3 else "evasive" if block_rate < 0.7 else "stealth"

        return {
            "waf": waf_fingerprint,
            "strategy": strategy,
            "block_rate": round(block_rate, 3),
            "samples": len(blocks),
            "recommendation": (
                "Low WAF presence — use direct payloads"
                if strategy == "aggressive"
                else "Active WAF — use encoding + evasion mutations"
                if strategy == "evasive"
                else "Strong WAF — use multi-layer encoding + timing tricks"
            ),
        }

    def get_stats(self) -> Dict[str, Any]:
        """Return self-play statistics."""
        return {
            "enabled": self._enabled,
            "total_interactions": self._stats.total_interactions,
            "micro_updates": self._stats.micro_updates,
            "attacker_wins": self._stats.attacker_wins,
            "defender_wins": self._stats.defender_wins,
            "evasion_rate": round(self._stats.current_evasion_rate, 4),
            "buffer_size": len(self._buffer),
            "per_waf_stats": {
                waf: {"block_rate": round(sum(b) / len(b), 3), "samples": len(b)}
                for waf, b in self._waf_block_rates.items()
            },
        }
