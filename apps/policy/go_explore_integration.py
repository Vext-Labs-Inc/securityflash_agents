"""
VEXT Brain - Go-Explore Integration

Wires the Go-Explore systematic exploration algorithm into the VEXT
agent runtime. Go-Explore maintains an archive of interesting states
(cells) and deterministically returns to under-explored regions before
branching out — preventing the "detachment" problem where agents
forget how to reach promising but rarely-visited areas.

Cell keys are pentesting-specific:
  (endpoint_depth, auth_state, http_method_cluster, response_pattern)

Cross-agent archive sharing via Redis allows multiple concurrent
agents on the same run to benefit from each other's exploration.

Feature flag: VEXT_GO_EXPLORE_ENABLED (default false)

Feeds into:
  - hybrid_decider.py  UtilityScorer (novelty bonus term)
  - meta-strategist     frontier cells broadcast as high-priority targets

Usage:
    runtime = GoExploreRuntime(run_id="abc123", redis_url="redis://...")
    bonus = runtime.process_agent_state(state, trajectory, reward=0.5)
    target = runtime.get_frontier_target()
"""

import json
import logging
import os
import pickle
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ── Feature Flag ──────────────────────────────────────────────────────────────

GO_EXPLORE_ENABLED = os.getenv("VEXT_GO_EXPLORE_ENABLED", "false").lower() in ("true", "1")

# ── Constants ─────────────────────────────────────────────────────────────────

# Archive sizes by target class
ARCHIVE_SIZE_DEFAULT = 1000
ARCHIVE_SIZE_ENTERPRISE = 10000

# State vector dimension layout offsets (from ml.rl.state_encoder)
# Target context: 30 (tech) + 6 (waf) + 4 (http codes) + 1 (waf flag) = 41
_DIM_TARGET_CONTEXT = 41
# Phase context: 15 (phases) + 30 (specialties) = 45
_DIM_PHASE_CONTEXT = 45
# Action history: 30 (last 10 actions * 3) + 50 (per-tool rates) = 80
_DIM_ACTION_HISTORY = 80
# Endpoint context starts at offset 166
_OFFSET_ENDPOINT_CONTEXT = _DIM_TARGET_CONTEXT + _DIM_PHASE_CONTEXT + _DIM_ACTION_HISTORY  # 166

# Key positions within the state vector
_POS_ENDPOINT_DEPTH = _OFFSET_ENDPOINT_CONTEXT + 3      # 169: endpoint_depth (normalized /10)
_POS_ENDPOINT_ACTION_COUNT = _OFFSET_ENDPOINT_CONTEXT    # 166: endpoint_action_count (normalized /20)
_POS_ENDPOINT_HAS_PARAMS = _OFFSET_ENDPOINT_CONTEXT + 1  # 167
_POS_ENDPOINT_HAS_FORMS = _OFFSET_ENDPOINT_CONTEXT + 2   # 168
_POS_ENDPOINT_SUCCESS = _OFFSET_ENDPOINT_CONTEXT + 4      # 170

# Phase one-hot starts at offset 41, AUTH phases at indices 5-7
_OFFSET_PHASE_ONEHOT = _DIM_TARGET_CONTEXT  # 41
_POS_AUTH_TESTING = _OFFSET_PHASE_ONEHOT + 5   # AUTHENTICATION_TESTING
_POS_AUTHZ_TESTING = _OFFSET_PHASE_ONEHOT + 6  # AUTHORIZATION_TESTING

# HTTP code distribution (within target context, after tech + waf one-hots)
_OFFSET_HTTP_CODES = 36  # 30 (tech) + 6 (waf)
_POS_HTTP_2XX = _OFFSET_HTTP_CODES       # 36
_POS_HTTP_4XX = _OFFSET_HTTP_CODES + 2   # 38
_POS_HTTP_5XX = _OFFSET_HTTP_CODES + 3   # 39

# Cross-agent sync interval
SYNC_INTERVAL = 50  # sync to Redis every N states processed

# Redis key TTL (2 hours — outlives most runs)
REDIS_TTL_SECONDS = 7200


# ── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class FrontierTarget:
    """A promising frontier cell for an agent to explore."""
    cell_key: Tuple
    trajectory: List[int]   # action sequence to reach this cell
    score: float
    visit_count: int
    estimated_novelty: float


# ── Go-Explore Runtime ───────────────────────────────────────────────────────

class GoExploreRuntime:
    """
    Runtime integration of Go-Explore for VEXT agents.

    Maintains a pentesting-specific archive of exploration cells and
    shares state across agents via Redis. Provides novelty bonuses
    and frontier targets to the hybrid decision engine.
    """

    def __init__(self, run_id: str, redis_url: str = None) -> None:
        self._run_id = run_id
        self._redis_url = redis_url or os.getenv("REDIS_URL", "")
        self._redis = None
        self._go_explore = None
        self._loaded = False
        self._states_since_sync = 0
        self._total_processed = 0
        self._last_sync_time = 0.0

    # ── Lazy Loading ──────────────────────────────────────────────────────

    def _load(self) -> None:
        """Initialize GoExplore instance and optional Redis connection."""
        if self._loaded:
            return

        if not GO_EXPLORE_ENABLED:
            logger.debug("Go-Explore disabled via VEXT_GO_EXPLORE_ENABLED")
            return

        try:
            from ml.rl.go_explore import GoExplore

            # Enterprise targets get larger archives for deeper exploration
            archive_size = ARCHIVE_SIZE_ENTERPRISE
            self._go_explore = GoExplore(
                state_dim=205,
                num_actions=50,
                archive_size=archive_size,
            )
            self._loaded = True
            logger.info(
                "GoExploreRuntime initialized: run_id=%s, archive_size=%d",
                self._run_id, archive_size,
            )
        except ImportError as exc:
            logger.warning("Could not import GoExplore: %s", exc)
            return
        except Exception:
            logger.exception("Failed to initialize GoExploreRuntime")
            return

        # Connect to Redis for cross-agent sharing
        self._connect_redis()

        # Attempt to load existing archive from peers
        self.sync_from_redis()

    def _connect_redis(self) -> None:
        """Establish Redis connection for cross-agent archive sharing."""
        if not self._redis_url:
            logger.debug("No Redis URL configured, cross-agent sharing disabled")
            return

        try:
            import redis
            self._redis = redis.Redis.from_url(
                self._redis_url,
                decode_responses=False,
                socket_timeout=2.0,
                socket_connect_timeout=2.0,
            )
            self._redis.ping()
            logger.info("Go-Explore Redis connection established")
        except Exception:
            logger.warning("Go-Explore Redis connection failed, running in local-only mode")
            self._redis = None

    # ── Cell Key Computation ──────────────────────────────────────────────

    def _compute_cell_key(self, state: np.ndarray) -> Tuple:
        """
        Extract pentesting-meaningful cell features from the 205-dim
        state vector.

        Cell key components:
          1. endpoint_depth: how deep in the URL hierarchy (0-10, bucketed)
          2. auth_state: unauthenticated / authenticated / admin
          3. http_method_cluster: derived from response code patterns
          4. response_pattern: success-heavy, error-heavy, or mixed

        These dimensions capture the most meaningful axes of pentesting
        exploration space while keeping the cell grid coarse enough for
        effective archival.
        """
        # 1. Endpoint depth (normalized to [0,1] with /10 scaling)
        raw_depth = state[_POS_ENDPOINT_DEPTH] if len(state) > _POS_ENDPOINT_DEPTH else 0.0
        # Bucket into 5 levels: 0, 1-2, 3-4, 5-7, 8+
        depth_val = raw_depth * 10.0  # un-normalize
        if depth_val < 1:
            endpoint_depth = 0
        elif depth_val < 3:
            endpoint_depth = 1
        elif depth_val < 5:
            endpoint_depth = 2
        elif depth_val < 8:
            endpoint_depth = 3
        else:
            endpoint_depth = 4

        # 2. Auth state: infer from phase one-hot and endpoint success
        auth_testing = state[_POS_AUTH_TESTING] if len(state) > _POS_AUTH_TESTING else 0.0
        authz_testing = state[_POS_AUTHZ_TESTING] if len(state) > _POS_AUTHZ_TESTING else 0.0
        endpoint_success = state[_POS_ENDPOINT_SUCCESS] if len(state) > _POS_ENDPOINT_SUCCESS else 0.0

        if authz_testing > 0.5 and endpoint_success > 0.3:
            auth_state = 2  # admin / privilege-escalated
        elif auth_testing > 0.5 or endpoint_success > 0.1:
            auth_state = 1  # authenticated
        else:
            auth_state = 0  # unauthenticated

        # 3. HTTP method cluster: derived from response code distribution
        http_2xx = state[_POS_HTTP_2XX] if len(state) > _POS_HTTP_2XX else 0.0
        http_4xx = state[_POS_HTTP_4XX] if len(state) > _POS_HTTP_4XX else 0.0
        http_5xx = state[_POS_HTTP_5XX] if len(state) > _POS_HTTP_5XX else 0.0

        if http_5xx > 0.3:
            http_cluster = 3  # server-error heavy (interesting for exploitation)
        elif http_4xx > 0.5:
            http_cluster = 2  # auth-wall (lots of 403/401)
        elif http_2xx > 0.7:
            http_cluster = 1  # success-heavy (open surface)
        else:
            http_cluster = 0  # mixed / early recon

        # 4. Response pattern: has_params + has_forms encodes input surface
        has_params = state[_POS_ENDPOINT_HAS_PARAMS] if len(state) > _POS_ENDPOINT_HAS_PARAMS else 0.0
        has_forms = state[_POS_ENDPOINT_HAS_FORMS] if len(state) > _POS_ENDPOINT_HAS_FORMS else 0.0

        if has_params > 0.5 and has_forms > 0.5:
            response_pattern = 3  # rich input surface
        elif has_forms > 0.5:
            response_pattern = 2  # form-based input
        elif has_params > 0.5:
            response_pattern = 1  # parameterized endpoint
        else:
            response_pattern = 0  # static / no input surface

        return (endpoint_depth, auth_state, http_cluster, response_pattern)

    # ── Core API ──────────────────────────────────────────────────────────

    def process_agent_state(
        self,
        state: np.ndarray,
        trajectory: List[int],
        reward: float = 0.0,
    ) -> float:
        """
        Process an agent state observation through Go-Explore.

        Updates the archive with the new state and returns a novelty
        bonus that the hybrid decider can use for action prioritization.

        Args:
            state: 205-dim state vector from state_encoder
            trajectory: Action indices taken to reach this state
            reward: External reward signal (e.g., finding severity)

        Returns:
            Novelty bonus >= 0. Higher means more novel state. 0.0 if disabled.
        """
        self._load()
        if not self._loaded or self._go_explore is None:
            return 0.0

        try:
            bonus = self._go_explore.process_state(state, trajectory, reward)
            self._total_processed += 1
            self._states_since_sync += 1

            # Periodic sync to Redis for cross-agent sharing
            if self._redis is not None and self._states_since_sync >= SYNC_INTERVAL:
                self.sync_to_redis()
                self._states_since_sync = 0

            return float(bonus)

        except Exception:
            logger.debug("Go-Explore process_state failed", exc_info=True)
            return 0.0

    def get_frontier_target(self) -> Optional[FrontierTarget]:
        """
        Select the most promising frontier cell for the agent to explore.

        Returns the highest-scoring under-explored cell from the archive,
        packaged with the trajectory to reach it and an estimated novelty
        score. Returns None if the archive is empty or engine is disabled.
        """
        self._load()
        if not self._loaded or self._go_explore is None:
            return None

        try:
            # Refresh from Redis to include other agents' discoveries
            if self._redis is not None:
                self.sync_from_redis()

            cell = self._go_explore.select_go_target()
            if cell is None:
                return None

            estimated_novelty = cell.score / max(cell.visit_count, 1)

            return FrontierTarget(
                cell_key=cell.cell_key,
                trajectory=list(cell.trajectory),
                score=cell.score,
                visit_count=cell.visit_count,
                estimated_novelty=estimated_novelty,
            )
        except Exception:
            logger.debug("Go-Explore frontier selection failed", exc_info=True)
            return None

    def should_redirect_to_frontier(self, consecutive_failures: int) -> bool:
        """
        Determine whether an agent should abandon its current exploration
        path and redirect to a frontier cell.

        Returns True when the agent appears stuck (>10 consecutive failures),
        indicating it should use Go-Explore's "go" phase to return to a
        promising archived state and explore from there.

        Args:
            consecutive_failures: Number of consecutive failed actions

        Returns:
            True if agent should redirect to a frontier cell.
        """
        if not GO_EXPLORE_ENABLED:
            return False

        self._load()
        if not self._loaded or self._go_explore is None:
            return False

        # Only redirect if there are frontier cells worth visiting
        if len(self._go_explore._archive) < 3:
            return False

        return consecutive_failures > 10

    # ── Redis Cross-Agent Sharing ─────────────────────────────────────────

    def sync_to_redis(self) -> None:
        """
        Serialize the Go-Explore archive to Redis for cross-agent sharing.

        Stores the archive as a pickled dict under `goexplore:{run_id}:archive`
        and publishes top frontier cells to a sorted set for fast lookup.
        """
        if self._redis is None or self._go_explore is None:
            return

        try:
            archive_key = f"goexplore:{self._run_id}:archive"
            frontier_key = f"goexplore:{self._run_id}:frontier"

            # Serialize archive entries (cell_key, trajectory, score, visits, reward)
            entries = {}
            for cell_key, entry in self._go_explore._archive.items():
                key_str = json.dumps(cell_key)
                entries[key_str] = {
                    "trajectory": entry.trajectory,
                    "score": float(entry.score),
                    "visit_count": entry.visit_count,
                    "best_reward": float(entry.best_reward),
                }

            serialized = pickle.dumps(entries)
            self._redis.set(archive_key, serialized, ex=REDIS_TTL_SECONDS)

            # Publish top frontier cells as a sorted set (score = novelty priority)
            pipe = self._redis.pipeline()
            pipe.delete(frontier_key)
            for cell_key, entry in self._go_explore._archive.items():
                priority = entry.score / max(entry.visit_count, 1)
                member = json.dumps({
                    "cell_key": cell_key,
                    "trajectory": entry.trajectory[:20],  # truncate long trajectories
                    "visit_count": entry.visit_count,
                })
                pipe.zadd(frontier_key, {member: priority})
            pipe.expire(frontier_key, REDIS_TTL_SECONDS)
            pipe.execute()

            self._last_sync_time = time.time()
            logger.debug(
                "Go-Explore synced to Redis: %d cells, run_id=%s",
                len(entries), self._run_id,
            )

        except Exception:
            logger.debug("Go-Explore Redis sync failed", exc_info=True)

    def sync_from_redis(self) -> None:
        """
        Load shared archive data from Redis, merging with the local archive.

        Entries from other agents are merged: if a cell key exists in both
        local and remote archives, the entry with the better score/visit
        ratio is kept.
        """
        if self._redis is None or self._go_explore is None:
            return

        try:
            archive_key = f"goexplore:{self._run_id}:archive"
            raw = self._redis.get(archive_key)
            if raw is None:
                return

            entries = pickle.loads(raw)
            merged_count = 0

            for key_str, data in entries.items():
                cell_key = tuple(json.loads(key_str))

                if cell_key not in self._go_explore._archive:
                    # New cell from another agent — create a synthetic state
                    # (we don't have the full state vector, but the cell exists)
                    from ml.rl.go_explore import CellEntry

                    entry = CellEntry(
                        cell_key=cell_key,
                        state=np.zeros(self._go_explore.state_dim, dtype=np.float32),
                        trajectory=data["trajectory"],
                        score=data["score"],
                        visit_count=data["visit_count"],
                        best_reward=data["best_reward"],
                    )
                    self._go_explore._archive[cell_key] = entry
                    merged_count += 1
                else:
                    # Merge: update visit count and keep best trajectory
                    local = self._go_explore._archive[cell_key]
                    remote_score = data["score"]
                    remote_visits = data["visit_count"]

                    # Add remote visits to local count
                    local.visit_count = max(local.visit_count, remote_visits)

                    # Keep better trajectory
                    if data["best_reward"] > local.best_reward:
                        local.trajectory = data["trajectory"]
                        local.best_reward = data["best_reward"]

            if merged_count > 0:
                logger.debug(
                    "Go-Explore merged %d cells from Redis, run_id=%s",
                    merged_count, self._run_id,
                )

            # Enforce archive size after merge
            while len(self._go_explore._archive) > self._go_explore.archive_size:
                worst_key = min(
                    self._go_explore._archive,
                    key=lambda k: (
                        self._go_explore._archive[k].score
                        / max(self._go_explore._archive[k].visit_count, 1)
                    ),
                )
                del self._go_explore._archive[worst_key]

        except Exception:
            logger.debug("Go-Explore Redis load failed", exc_info=True)

    # ── Coverage and Stats ────────────────────────────────────────────────

    def get_coverage(self) -> float:
        """
        Return exploration coverage as archive utilization ratio.

        Returns:
            Float in [0, 1] representing fraction of archive capacity used.
            0.0 if engine is disabled.
        """
        self._load()
        if not self._loaded or self._go_explore is None:
            return 0.0

        return self._go_explore.compute_coverage()

    def get_stats(self) -> Dict:
        """
        Return diagnostic stats for logging, telemetry, and the
        meta-strategist dashboard.
        """
        self._load()
        stats: Dict = {
            "enabled": GO_EXPLORE_ENABLED,
            "loaded": self._loaded,
            "run_id": self._run_id,
            "total_processed": self._total_processed,
            "states_since_sync": self._states_since_sync,
            "redis_connected": self._redis is not None,
            "last_sync_time": self._last_sync_time,
        }

        if self._loaded and self._go_explore is not None:
            ge_stats = self._go_explore.get_stats()
            stats.update({
                "archive_size": ge_stats.get("archive_size", 0),
                "archive_capacity": self._go_explore.archive_size,
                "coverage": ge_stats.get("coverage", 0.0),
                "mean_visits": ge_stats.get("mean_visits", 0.0),
                "max_visits": ge_stats.get("max_visits", 0.0),
                "total_cells_discovered": ge_stats.get("total_states", 0),
            })

        return stats
