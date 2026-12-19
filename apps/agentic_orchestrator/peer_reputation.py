"""
Peer Reputation Tracker — Tracks and normalizes agent performance scores within a run.

Each agent earns or loses reputation points based on their contributions:
validated findings, false positives, bypass propagation, unique discoveries, etc.
Scores are normalized 0-1 and tiered into expert/competent/novice.

Cross-run reputation is persisted to client_memory with Bayesian shrinkage so
new agents start at the population mean rather than zero.

Redis keys:
    reputation:{run_id}:{agent_id}  — Hash with event counts and total score

Feature flag: PEER_REPUTATION_ENABLED (default: false)
"""
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

from sqlalchemy import text as sa_text
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

PEER_REPUTATION_ENABLED = os.getenv(
    "PEER_REPUTATION_ENABLED", "false"
).lower() in ("true", "1")

# Event type scoring weights
EVENT_SCORES: Dict[str, int] = {
    "findings_validated": 10,
    "findings_false_positive": -5,
    "bypass_propagated": 3,
    "unique_endpoints": 2,
    "escalation_useful": 5,
}

# Bayesian shrinkage parameters for cross-run reputation
_SHRINKAGE_WEIGHT = 5  # Equivalent sample size for the prior
_DEFAULT_PRIOR_SCORE = 0.5  # Population mean (neutral)

# TTL for reputation hashes (4 hours, matching run lifetime)
_REPUTATION_TTL = 4 * 60 * 60


class PeerReputationTracker:
    """Tracks agent reputation within a run and persists cross-run history.

    Usage in orchestrator:
        tracker = PeerReputationTracker(redis_client)
        tracker.update_score(run_id, agent_id, "findings_validated")
        tier = tracker.get_tier(run_id, agent_id)  # "expert", "competent", "novice"

    At run finalization:
        tracker.persist_to_memory(db, run_id, customer_id)
    """

    def __init__(self, redis_client=None):
        self._redis = redis_client
        self._enabled = PEER_REPUTATION_ENABLED

    @property
    def enabled(self) -> bool:
        return self._enabled

    def update_score(
        self,
        run_id: str,
        agent_id: str,
        event_type: str,
        value: int = 1,
    ) -> bool:
        """Update an agent's reputation score based on an event.

        Args:
            run_id: Current run identifier.
            agent_id: Agent whose reputation is being updated.
            event_type: One of the EVENT_SCORES keys.
            value: Multiplier for the event (default 1).

        Returns:
            True if the score was updated successfully.
        """
        if not self._enabled:
            return False

        if not self._redis:
            logger.debug("PeerReputation: no Redis client, skipping update")
            return False

        if event_type not in EVENT_SCORES:
            logger.warning(
                "Unknown reputation event type: %s (valid: %s)",
                event_type, list(EVENT_SCORES.keys()),
            )
            return False

        score_delta = EVENT_SCORES[event_type] * value
        hash_key = f"reputation:{run_id}:{agent_id}"

        try:
            pipe = self._redis.pipeline()
            pipe.hincrby(hash_key, "total_score", score_delta)
            pipe.hincrby(hash_key, f"count_{event_type}", value)
            pipe.hset(hash_key, "last_updated", str(time.time()))
            pipe.expire(hash_key, _REPUTATION_TTL)
            pipe.execute()

            logger.debug(
                "Reputation update: %s %+d (%s x%d) run=%s",
                agent_id, score_delta, event_type, value, run_id[:8],
            )
            return True

        except Exception as e:
            logger.warning("Failed to update reputation for %s: %s", agent_id, e)
            return False

    def get_reputation(self, run_id: str, agent_id: str) -> float:
        """Get an agent's normalized reputation score (0.0-1.0).

        Normalization: agent_score / max(all_agent_scores_in_run).
        Returns 0.5 if no scores exist (neutral default).
        """
        all_scores = self.get_all_reputations(run_id)
        if not all_scores:
            return 0.5

        agent_score = all_scores.get(agent_id, 0.0)
        max_score = max(all_scores.values())

        if max_score <= 0:
            return 0.5

        return round(max(0.0, min(1.0, agent_score / max_score)), 3)

    def get_tier(self, run_id: str, agent_id: str) -> str:
        """Get an agent's tier based on their reputation.

        Returns:
            "expert" (top 25%), "competent" (middle 50%), or "novice" (bottom 25%).
        """
        all_scores = self.get_all_reputations(run_id)
        if not all_scores:
            return "competent"

        scores = sorted(all_scores.values(), reverse=True)
        agent_raw = all_scores.get(agent_id, 0.0)

        if not scores:
            return "competent"

        rank = sum(1 for s in scores if s > agent_raw)
        percentile = rank / len(scores)

        if percentile < 0.25:
            return "expert"
        elif percentile < 0.75:
            return "competent"
        else:
            return "novice"

    def get_all_reputations(self, run_id: str) -> Dict[str, float]:
        """Get raw scores for all agents in a run.

        Returns:
            Dict mapping agent_id to raw total score.
        """
        if not self._redis:
            return {}

        try:
            # Scan for all reputation keys for this run
            pattern = f"reputation:{run_id}:*"
            scores: Dict[str, float] = {}

            cursor = 0
            while True:
                cursor, keys = self._redis.scan(
                    cursor=cursor, match=pattern, count=100,
                )
                for key in keys:
                    # Extract agent_id from key: reputation:{run_id}:{agent_id}
                    parts = key.split(":", 2) if isinstance(key, str) else key.decode().split(":", 2)
                    if len(parts) >= 3:
                        agent_id = parts[2]
                        raw_score = self._redis.hget(key, "total_score")
                        if raw_score is not None:
                            scores[agent_id] = float(raw_score)

                if cursor == 0:
                    break

            return scores

        except Exception as e:
            logger.warning("Failed to get all reputations: %s", e)
            return {}

    def persist_to_memory(
        self, db: Session, run_id: str, customer_id: str,
    ) -> bool:
        """Persist run reputation data to client_memory with Bayesian shrinkage.

        New agents start at the population mean (_DEFAULT_PRIOR_SCORE) rather
        than zero. As an agent accumulates more runs, its prior exerts less
        influence and observed performance dominates.

        Args:
            db: Database session.
            run_id: Completed run identifier.
            customer_id: Customer identifier for client_memory.

        Returns:
            True if persistence succeeded.
        """
        if not self._enabled:
            return False

        all_scores = self.get_all_reputations(run_id)
        if not all_scores:
            logger.debug("No reputation data to persist for run %s", run_id[:8])
            return False

        try:
            # Load existing cross-run reputation history
            existing_row = db.execute(sa_text(
                "SELECT memory_value FROM client_memory "
                "WHERE customer_id = :cid AND memory_key = 'AGENT_REPUTATION_HISTORY'"
            ), {"cid": customer_id}).fetchone()

            history: Dict[str, Any] = {}
            if existing_row and existing_row[0]:
                raw = existing_row[0]
                history = json.loads(raw) if isinstance(raw, str) else raw

            # Normalize current run scores
            max_score = max(all_scores.values()) if all_scores else 1.0
            max_score = max(max_score, 1.0)  # Avoid division by zero

            # Apply Bayesian shrinkage and update history
            for agent_id, raw_score in all_scores.items():
                normalized = raw_score / max_score
                agent_history = history.get(agent_id, {
                    "runs_participated": 0,
                    "cumulative_score": 0.0,
                    "bayesian_score": _DEFAULT_PRIOR_SCORE,
                })

                runs = agent_history.get("runs_participated", 0) + 1
                cumulative = agent_history.get("cumulative_score", 0.0) + normalized

                # Bayesian shrinkage: weighted average of prior and observed
                observed_mean = cumulative / runs
                bayesian_score = (
                    (_SHRINKAGE_WEIGHT * _DEFAULT_PRIOR_SCORE + runs * observed_mean)
                    / (_SHRINKAGE_WEIGHT + runs)
                )

                history[agent_id] = {
                    "runs_participated": runs,
                    "cumulative_score": round(cumulative, 3),
                    "bayesian_score": round(bayesian_score, 3),
                    "last_run_id": run_id,
                    "last_raw_score": raw_score,
                    "updated_at": time.time(),
                }

            # Cap history size (keep top 100 agents by recency)
            if len(history) > 100:
                sorted_agents = sorted(
                    history.items(),
                    key=lambda x: x[1].get("updated_at", 0),
                    reverse=True,
                )
                history = dict(sorted_agents[:100])

            # Persist to client_memory
            value = json.dumps(history, default=str)
            db.execute(sa_text("""
                INSERT INTO client_memory (customer_id, memory_key, memory_value, updated_at)
                VALUES (:cid, 'AGENT_REPUTATION_HISTORY', :val, NOW())
                ON CONFLICT (customer_id, memory_key)
                DO UPDATE SET memory_value = :val, updated_at = NOW()
            """), {"cid": customer_id, "val": value})
            db.commit()

            logger.info(
                "Persisted reputation for %d agents in run %s (customer %s)",
                len(all_scores), run_id[:8], customer_id[:8],
            )
            return True

        except Exception as e:
            logger.warning("Failed to persist reputation: %s", e)
            try:
                db.rollback()
            except Exception:
                pass
            return False

    def load_prior_reputation(
        self, db: Session, customer_id: str,
    ) -> Dict[str, float]:
        """Load cross-run Bayesian reputation scores from client_memory.

        Returns:
            Dict mapping agent_id to bayesian_score (0.0-1.0).
        """
        try:
            row = db.execute(sa_text(
                "SELECT memory_value FROM client_memory "
                "WHERE customer_id = :cid AND memory_key = 'AGENT_REPUTATION_HISTORY'"
            ), {"cid": customer_id}).fetchone()

            if not row or not row[0]:
                return {}

            raw = row[0]
            history = json.loads(raw) if isinstance(raw, str) else raw

            return {
                agent_id: data.get("bayesian_score", _DEFAULT_PRIOR_SCORE)
                for agent_id, data in history.items()
                if isinstance(data, dict)
            }

        except Exception as e:
            logger.warning("Failed to load prior reputation: %s", e)
            return {}

    def get_stats(self, run_id: str) -> Dict[str, Any]:
        """Return reputation statistics for the current run."""
        all_scores = self.get_all_reputations(run_id)
        return {
            "enabled": self._enabled,
            "agents_tracked": len(all_scores),
            "scores": {
                agent_id: {"raw": score, "normalized": self.get_reputation(run_id, agent_id)}
                for agent_id, score in all_scores.items()
            },
        }
