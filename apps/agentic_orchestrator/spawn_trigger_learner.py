"""
Spawn Trigger Learner -- Learns new sub-agent spawn triggers from run outcomes.

Analyzes which discoveries led to validated findings and proposes new
SpawnTrigger entries when the existing SPAWN_TRIGGER_REGISTRY would have
missed a valuable spawn. Over time, builds a learned trigger registry
that supplements the static one, with priorities adjusted by historical
effectiveness.

Persists learned triggers to ``client_memory`` under the
LEARNED_SPAWN_TRIGGERS key. Outcomes are tracked and periodically flushed
so that effective triggers gain priority and ineffective ones decay.

Feature flag: SPAWN_TRIGGER_LEARNING_ENABLED (default false)
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set

from sqlalchemy import text as sa_text
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SPAWN_TRIGGER_LEARNING_ENABLED = os.getenv(
    "SPAWN_TRIGGER_LEARNING_ENABLED", "false"
).lower() in ("true", "1")

_CLIENT_MEMORY_KEY = "LEARNED_SPAWN_TRIGGERS"
_OUTCOME_FLUSH_THRESHOLD = 20  # flush to DB after this many in-memory outcomes
_MIN_PRIORITY = 0
_MAX_PRIORITY = 15


class SpawnTriggerLearner:
    """Learns new spawn triggers from run outcomes and adjusts priorities.

    Usage in orchestrator finalization::

        learner = SpawnTriggerLearner(db)
        new_triggers = learner.learn_new_triggers(run_id)
        registry = learner.get_effective_registry()
    """

    def __init__(self, db: Session):
        self._db = db
        self._enabled = SPAWN_TRIGGER_LEARNING_ENABLED
        # In-memory outcome buffer: trigger_key -> list of outcomes
        self._outcomes: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self._outcome_count = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    # ------------------------------------------------------------------
    # 1. Record spawn outcomes
    # ------------------------------------------------------------------

    def record_spawn_outcome(
        self,
        trigger_key: str,
        led_to_finding: bool,
        finding_severity: Optional[str] = None,
    ) -> None:
        """Record whether a spawn trigger led to a finding.

        Args:
            trigger_key: Identifier for the trigger (e.g. "recon:discovery:wordpress")
            led_to_finding: Whether the spawned agent produced a validated finding
            finding_severity: Severity of the finding if one was produced
        """
        if not self._enabled:
            return

        outcome = {
            "led_to_finding": led_to_finding,
            "finding_severity": finding_severity,
            "timestamp": time.time(),
        }
        self._outcomes[trigger_key].append(outcome)
        self._outcome_count += 1

        # Flush to DB when buffer is full
        if self._outcome_count >= _OUTCOME_FLUSH_THRESHOLD:
            self._flush_outcomes()

    # ------------------------------------------------------------------
    # 2. Learn new triggers from run analysis
    # ------------------------------------------------------------------

    def learn_new_triggers(self, run_id: str) -> List[Dict[str, Any]]:
        """Analyze a run to discover triggers that the static registry missed.

        Queries findings + execution_telemetry to find discoveries that
        led to validated findings but had NO matching spawn trigger in
        the static registry. Proposes new SpawnTrigger entries.

        Returns list of proposed trigger dicts.
        """
        if not self._enabled:
            return []

        proposed: List[Dict[str, Any]] = []
        try:
            # Get validated findings with their discovery context
            finding_rows = self._db.execute(sa_text("""
                SELECT f.finding_type, f.affected_target, f.title,
                       CAST(f.severity AS TEXT) AS severity
                FROM findings f
                WHERE f.run_id = :rid
                  AND f.validation_status = 'VALIDATED'
                ORDER BY CASE CAST(f.severity AS TEXT)
                    WHEN 'critical' THEN 1 WHEN 'high' THEN 2
                    WHEN 'medium' THEN 3 ELSE 4 END
                LIMIT 50
            """), {"rid": run_id}).fetchall()

            if not finding_rows:
                return []

            # Get the execution telemetry that preceded findings
            telemetry_rows = self._db.execute(sa_text("""
                SELECT DISTINCT et.command_id, et.target_endpoint,
                       et.action_type, et.agent_specialty
                FROM execution_telemetry et
                WHERE et.run_id = :rid
                  AND et.success = true
                ORDER BY et.created_at ASC
                LIMIT 200
            """), {"rid": run_id}).fetchall()

            # Build set of successful command+endpoint pairs
            successful_actions: Set[str] = set()
            action_details: Dict[str, Dict] = {}
            for row in telemetry_rows:
                cmd_id = row[0] or ""
                endpoint = row[1] or ""
                key = f"{cmd_id}:{endpoint}"
                successful_actions.add(key)
                action_details[key] = {
                    "command_id": cmd_id,
                    "endpoint": endpoint,
                    "action_type": row[2] or "",
                    "agent_specialty": row[3] or "",
                }

            # Load static registry to check what already exists
            static_triggers = self._load_static_registry_keys()

            # For each finding, check if a static trigger would have covered it
            for f_row in finding_rows:
                finding_type = (f_row[0] or "").lower()
                target = f_row[1] or ""
                severity = f_row[3] or "medium"

                # Extract technology/path signals from the finding
                tech_signals = self._extract_tech_signals(finding_type, target)

                # Check if any static trigger matches these signals
                already_covered = False
                for sig in tech_signals:
                    if sig in static_triggers:
                        already_covered = True
                        break

                if already_covered:
                    continue

                # Propose a new trigger
                match_conditions = self._derive_match_conditions(
                    finding_type, target, tech_signals,
                )
                if not match_conditions:
                    continue

                # Determine parent specialty from telemetry
                parent_specialty = "recon"  # default
                for key, detail in action_details.items():
                    if target and detail["endpoint"] and target in detail["endpoint"]:
                        parent_specialty = detail.get("agent_specialty", "recon").lower()
                        break

                proposed.append({
                    "trigger_key": f"{parent_specialty}:discovery:{finding_type}",
                    "subspecialty": f"{finding_type}_specialist",
                    "trigger_type": "discovery",
                    "match_conditions": match_conditions,
                    "priority": self._severity_to_priority(severity),
                    "auto_spawn": True,
                    "source_run_id": run_id,
                    "source_finding_type": finding_type,
                    "learned_at": time.time(),
                })

            # Persist learned triggers
            if proposed:
                self._persist_learned_triggers(proposed)
                logger.info(
                    "SpawnTriggerLearner: proposed %d new triggers from run %s",
                    len(proposed), run_id[:8],
                )

        except Exception as exc:
            logger.warning(
                "SpawnTriggerLearner: learn_new_triggers failed for run %s: %s",
                run_id[:8], exc,
            )
            try:
                self._db.rollback()
            except Exception:
                pass

        return proposed

    # ------------------------------------------------------------------
    # 3. Build effective registry (static + learned)
    # ------------------------------------------------------------------

    def get_effective_registry(self) -> Dict[str, List[Dict[str, Any]]]:
        """Load static SPAWN_TRIGGER_REGISTRY + learned triggers from client_memory.

        Adjusts priorities based on historical effectiveness:
        - Triggers that led to findings get priority +1
        - Triggers that did not lead to findings get priority -1 (min 0)

        Returns a dict keyed by (parent_specialty, event_type) as a string,
        with lists of trigger dicts as values.
        """
        registry: Dict[str, List[Dict[str, Any]]] = {}

        # Load static registry
        try:
            from apps.unified_agent.spawn_config import SPAWN_TRIGGER_REGISTRY
            for (specialty, event_type), triggers in SPAWN_TRIGGER_REGISTRY.items():
                key = f"{specialty}:{event_type}"
                registry[key] = []
                for t in triggers:
                    registry[key].append({
                        "subspecialty": t.subspecialty,
                        "trigger_type": t.trigger_type,
                        "match_conditions": t.match_conditions,
                        "priority": t.priority,
                        "auto_spawn": t.auto_spawn,
                        "source": "static",
                    })
        except ImportError:
            logger.debug("SpawnTriggerLearner: could not import static registry")

        # Load learned triggers
        learned = self._load_learned_triggers()
        for trigger in learned:
            tkey = trigger.get("trigger_key", "")
            if not tkey:
                continue
            if tkey not in registry:
                registry[tkey] = []
            trigger["source"] = "learned"
            registry[tkey].append(trigger)

        # Adjust priorities from outcome history
        outcome_stats = self._load_outcome_stats()
        for tkey, triggers in registry.items():
            stats = outcome_stats.get(tkey)
            if not stats:
                continue
            for trigger in triggers:
                successes = stats.get("successes", 0)
                failures = stats.get("failures", 0)
                delta = successes - failures
                adjusted = trigger.get("priority", 0) + delta
                trigger["priority"] = max(_MIN_PRIORITY, min(_MAX_PRIORITY, adjusted))

        return registry

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _extract_tech_signals(
        self, finding_type: str, target: str,
    ) -> List[str]:
        """Extract technology/path signals from a finding for trigger matching."""
        signals = []
        target_lower = target.lower()

        # URL path signals
        path_indicators = {
            "wordpress": ["wp-json", "wp-content", "wp-admin", "wordpress"],
            "graphql": ["/graphql", "/graphiql", "/gql"],
            "api": ["/api/", "/v1/", "/v2/", "/v3/", "/rest/"],
            "swagger": ["/swagger", "/openapi", "/api-docs"],
            "jwt": ["jwt", "token"],
        }
        for tech, patterns in path_indicators.items():
            for p in patterns:
                if p in target_lower:
                    signals.append(tech)
                    break

        # Finding type signals
        if finding_type:
            signals.append(finding_type)

        return list(set(signals))

    def _derive_match_conditions(
        self, finding_type: str, target: str, tech_signals: List[str],
    ) -> Dict[str, Any]:
        """Build match_conditions for a new SpawnTrigger from finding context."""
        conditions: Dict[str, Any] = {}

        # URL path conditions
        from urllib.parse import urlparse
        try:
            parsed = urlparse(target)
            path = parsed.path or ""
            if path and len(path) > 1:
                # Generalize the path: take first two segments
                segments = [s for s in path.split("/") if s][:2]
                if segments:
                    conditions["url_path_contains"] = [f"/{segments[0]}"]
        except Exception:
            pass

        # Technology conditions from signals
        tech_keywords = [s for s in tech_signals if s != finding_type]
        if tech_keywords:
            conditions["technology_name_contains"] = tech_keywords[:3]

        # Finding type condition
        if finding_type:
            conditions["finding_type"] = [finding_type]

        return conditions if conditions else {}

    def _severity_to_priority(self, severity: str) -> int:
        """Map finding severity to spawn trigger priority."""
        return {
            "critical": 10,
            "high": 8,
            "medium": 5,
            "low": 3,
        }.get(severity.lower(), 5)

    def _load_static_registry_keys(self) -> Set[str]:
        """Load keys from the static SPAWN_TRIGGER_REGISTRY for dedup."""
        keys: Set[str] = set()
        try:
            from apps.unified_agent.spawn_config import SPAWN_TRIGGER_REGISTRY
            for (specialty, event_type), triggers in SPAWN_TRIGGER_REGISTRY.items():
                for t in triggers:
                    # Build a fingerprint from conditions
                    tech = t.match_conditions.get("technology_name_contains", [])
                    path = t.match_conditions.get("url_path_contains", [])
                    for item in tech + path:
                        keys.add(item.lower())
        except ImportError:
            pass
        return keys

    def _load_learned_triggers(self) -> List[Dict[str, Any]]:
        """Load learned triggers from client_memory."""
        try:
            row = self._db.execute(sa_text("""
                SELECT memory_value FROM client_memory
                WHERE memory_key = :key
                LIMIT 1
            """), {"key": _CLIENT_MEMORY_KEY}).fetchone()

            if row and row[0]:
                data = json.loads(row[0]) if isinstance(row[0], str) else row[0]
                if isinstance(data, list):
                    return data
        except Exception as exc:
            logger.debug("SpawnTriggerLearner: failed to load learned triggers: %s", exc)
            try:
                self._db.rollback()
            except Exception:
                pass
        return []

    def _persist_learned_triggers(self, new_triggers: List[Dict[str, Any]]) -> None:
        """Persist learned triggers to client_memory, merging with existing."""
        try:
            existing = self._load_learned_triggers()

            # Deduplicate by trigger_key + subspecialty
            existing_keys: Set[str] = set()
            for t in existing:
                ekey = f"{t.get('trigger_key', '')}:{t.get('subspecialty', '')}"
                existing_keys.add(ekey)

            for t in new_triggers:
                ekey = f"{t.get('trigger_key', '')}:{t.get('subspecialty', '')}"
                if ekey not in existing_keys:
                    existing.append(t)
                    existing_keys.add(ekey)

            # Cap at 200 learned triggers
            existing = existing[-200:]
            value = json.dumps(existing, default=str)

            self._db.execute(sa_text("""
                INSERT INTO client_memory (customer_id, memory_key, memory_value, updated_at)
                VALUES ('__system__', :key, :val, NOW())
                ON CONFLICT (customer_id, memory_key)
                DO UPDATE SET memory_value = :val, updated_at = NOW()
            """), {"key": _CLIENT_MEMORY_KEY, "val": value})
            self._db.commit()
        except Exception as exc:
            logger.debug("SpawnTriggerLearner: persist failed: %s", exc)
            try:
                self._db.rollback()
            except Exception:
                pass

    def _flush_outcomes(self) -> None:
        """Flush in-memory outcome buffer to client_memory."""
        if not self._outcomes:
            return

        try:
            # Load existing outcome stats
            stats = self._load_outcome_stats()

            for trigger_key, outcomes in self._outcomes.items():
                if trigger_key not in stats:
                    stats[trigger_key] = {"successes": 0, "failures": 0}
                for outcome in outcomes:
                    if outcome.get("led_to_finding"):
                        stats[trigger_key]["successes"] += 1
                    else:
                        stats[trigger_key]["failures"] += 1

            value = json.dumps(stats, default=str)
            self._db.execute(sa_text("""
                INSERT INTO client_memory (customer_id, memory_key, memory_value, updated_at)
                VALUES ('__system__', :key, :val, NOW())
                ON CONFLICT (customer_id, memory_key)
                DO UPDATE SET memory_value = :val, updated_at = NOW()
            """), {"key": f"{_CLIENT_MEMORY_KEY}_OUTCOMES", "val": value})
            self._db.commit()

            self._outcomes.clear()
            self._outcome_count = 0

        except Exception as exc:
            logger.debug("SpawnTriggerLearner: outcome flush failed: %s", exc)
            try:
                self._db.rollback()
            except Exception:
                pass

    def _load_outcome_stats(self) -> Dict[str, Dict[str, int]]:
        """Load aggregated outcome stats from client_memory."""
        try:
            row = self._db.execute(sa_text("""
                SELECT memory_value FROM client_memory
                WHERE memory_key = :key
                LIMIT 1
            """), {"key": f"{_CLIENT_MEMORY_KEY}_OUTCOMES"}).fetchone()

            if row and row[0]:
                data = json.loads(row[0]) if isinstance(row[0], str) else row[0]
                if isinstance(data, dict):
                    return data
        except Exception as exc:
            logger.debug("SpawnTriggerLearner: outcome stats load failed: %s", exc)
            try:
                self._db.rollback()
            except Exception:
                pass
        return {}
