"""
Strategy Voting System — Confidence-weighted collective decision-making for swarm directives.

Agents publish votes on strategic proposals (e.g., "pivot to API fuzzing", "escalate WAF
bypass attempts on /admin"). The orchestrator tallies votes using confidence-weighted
majority and broadcasts the winning strategy as a swarm directive.

Redis keys:
    disc:{run_id}:strategy_votes  — Stream of agent votes
    swarm_directive:{run_id}      — Winning strategy text (300s TTL)

Integrates with the existing swarm_directive mechanism from v43 Self-Correction System.
"""
import json
import logging
import os
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

STRATEGY_VOTING_ENABLED = os.getenv(
    "STRATEGY_VOTING_ENABLED", "false"
).lower() in ("true", "1")

# Minimum total confidence weight required for a vote to produce a directive
_MIN_CONFIDENCE_THRESHOLD = 1.5

# Maximum stream length to prevent unbounded growth
_MAX_STREAM_LEN = 500

# Similarity threshold for grouping proposals (ratio of shared words)
_SIMILARITY_THRESHOLD = 0.5

# TTL for the swarm directive key
_DIRECTIVE_TTL_SEC = 300


def _word_similarity(a: str, b: str) -> float:
    """Compute Jaccard similarity between two strings based on word tokens."""
    words_a = set(a.lower().split())
    words_b = set(b.lower().split())
    if not words_a or not words_b:
        return 0.0
    intersection = words_a & words_b
    union = words_a | words_b
    return len(intersection) / len(union)


class StrategyVotingSystem:
    """Confidence-weighted strategy voting across the agent swarm.

    Usage in orchestrator polling loop:
        voting = StrategyVotingSystem(redis_client)
        # Periodically tally and broadcast:
        directive = voting.tally_and_broadcast(run_id)

    Usage in agents:
        voting.publish_vote(run_id, agent_id, "Focus on auth bypass for /api/admin", 0.8)
    """

    def __init__(self, redis_client=None):
        self._redis = redis_client
        self._enabled = STRATEGY_VOTING_ENABLED

    @property
    def enabled(self) -> bool:
        return self._enabled

    def publish_vote(
        self,
        run_id: str,
        agent_id: str,
        proposal: str,
        confidence: float,
        evidence: str = "",
    ) -> bool:
        """Publish a strategy vote to the voting stream.

        Args:
            run_id: Current run identifier.
            agent_id: Voting agent's identifier.
            proposal: The strategy proposal text.
            confidence: Agent's confidence in the proposal (0.0-1.0).
            evidence: Optional supporting evidence or reasoning.

        Returns:
            True if the vote was published successfully.
        """
        if not self._enabled:
            return False

        if not self._redis:
            logger.debug("StrategyVoting: no Redis client, skipping vote")
            return False

        confidence = max(0.0, min(1.0, confidence))
        stream_key = f"disc:{run_id}:strategy_votes"

        try:
            self._redis.xadd(
                stream_key,
                {
                    "agent_id": agent_id,
                    "proposal": proposal[:500],  # Cap proposal length
                    "confidence": str(confidence),
                    "evidence": evidence[:300],
                    "timestamp": str(time.time()),
                },
                maxlen=_MAX_STREAM_LEN,
            )
            logger.debug(
                "Vote published by %s (conf=%.2f): %s",
                agent_id, confidence, proposal[:80],
            )
            return True

        except Exception as e:
            logger.warning("Failed to publish strategy vote: %s", e)
            return False

    def collect_votes(
        self, run_id: str, window_sec: int = 60,
    ) -> List[Dict[str, Any]]:
        """Collect recent votes from the voting stream.

        Args:
            run_id: Current run identifier.
            window_sec: Only include votes from the last N seconds.

        Returns:
            List of vote dicts with agent_id, proposal, confidence, evidence, timestamp.
        """
        if not self._redis:
            return []

        stream_key = f"disc:{run_id}:strategy_votes"
        cutoff = time.time() - window_sec

        try:
            # Read all entries in the stream
            entries = self._redis.xrange(stream_key)
            if not entries:
                return []

            votes: List[Dict[str, Any]] = []
            for entry_id, fields in entries:
                ts = float(fields.get("timestamp", "0"))
                if ts < cutoff:
                    continue

                votes.append({
                    "entry_id": entry_id,
                    "agent_id": fields.get("agent_id", ""),
                    "proposal": fields.get("proposal", ""),
                    "confidence": float(fields.get("confidence", "0")),
                    "evidence": fields.get("evidence", ""),
                    "timestamp": ts,
                })

            return votes

        except Exception as e:
            logger.warning("Failed to collect strategy votes: %s", e)
            return []

    def tally_and_broadcast(self, run_id: str) -> Optional[str]:
        """Tally collected votes and broadcast the winning strategy.

        Groups proposals by word-level similarity, sums confidence-weighted
        scores per group, and selects the group with the highest total.
        The winning proposal is written to `swarm_directive:{run_id}`.

        Returns:
            Winning strategy text, or None if insufficient votes.
        """
        if not self._enabled:
            return None

        votes = self.collect_votes(run_id)
        if not votes:
            return None

        # Group proposals by similarity
        groups: List[Dict[str, Any]] = []
        for vote in votes:
            placed = False
            for group in groups:
                if _word_similarity(vote["proposal"], group["representative"]) >= _SIMILARITY_THRESHOLD:
                    group["votes"].append(vote)
                    group["total_confidence"] += vote["confidence"]
                    # Update representative to the highest-confidence vote
                    if vote["confidence"] > group["max_confidence"]:
                        group["representative"] = vote["proposal"]
                        group["max_confidence"] = vote["confidence"]
                    placed = True
                    break

            if not placed:
                groups.append({
                    "representative": vote["proposal"],
                    "votes": [vote],
                    "total_confidence": vote["confidence"],
                    "max_confidence": vote["confidence"],
                })

        if not groups:
            return None

        # Select the group with the highest total confidence
        winner = max(groups, key=lambda g: g["total_confidence"])

        if winner["total_confidence"] < _MIN_CONFIDENCE_THRESHOLD:
            logger.debug(
                "No strategy reached confidence threshold (best: %.2f < %.2f)",
                winner["total_confidence"], _MIN_CONFIDENCE_THRESHOLD,
            )
            return None

        directive_text = winner["representative"]
        voter_count = len(winner["votes"])
        agent_ids = [v["agent_id"] for v in winner["votes"]]

        # Write to swarm directive
        if self._redis:
            try:
                directive_key = f"swarm_directive:{run_id}"
                directive_payload = json.dumps({
                    "strategy": directive_text,
                    "voter_count": voter_count,
                    "total_confidence": round(winner["total_confidence"], 2),
                    "agents": agent_ids[:10],
                    "source": "strategy_voting",
                    "created_at": time.time(),
                })
                self._redis.set(
                    directive_key, directive_payload, ex=_DIRECTIVE_TTL_SEC,
                )
                logger.info(
                    "Strategy directive broadcast: '%s' (voters=%d, conf=%.2f)",
                    directive_text[:80], voter_count,
                    winner["total_confidence"],
                )
            except Exception as e:
                logger.warning("Failed to broadcast strategy directive: %s", e)
                return None

        return directive_text

    def get_current_directive(self, run_id: str) -> Optional[str]:
        """Read the current swarm directive for a run.

        Returns:
            The current strategy text, or None if no directive is active.
        """
        if not self._redis:
            return None

        directive_key = f"swarm_directive:{run_id}"
        try:
            raw = self._redis.get(directive_key)
            if not raw:
                return None

            payload = json.loads(raw)
            return payload.get("strategy")

        except Exception as e:
            logger.debug("Failed to read swarm directive: %s", e)
            return None

    def get_stats(self, run_id: str) -> Dict[str, Any]:
        """Return voting statistics for the current run."""
        votes = self.collect_votes(run_id, window_sec=3600)
        current = self.get_current_directive(run_id)
        return {
            "enabled": self._enabled,
            "total_votes_1h": len(votes),
            "unique_voters": len({v["agent_id"] for v in votes}),
            "current_directive": current[:100] if current else None,
        }
