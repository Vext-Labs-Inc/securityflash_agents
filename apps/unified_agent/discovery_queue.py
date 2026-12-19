"""
Discovery Queue — Redis Streams-based coordination between specialist agents.

Each agent publishes discoveries to typed streams (e.g., "form_field", "login_form").
Other specialists subscribed to those types auto-consume via consumer groups.
Consumer groups ensure each discovery is delivered to exactly ONE agent of each specialty —
no duplicate work.

Redis Streams chosen over pub/sub because:
- Persistent (survives Redis restarts)
- Consumer groups (exactly-once delivery per group)
- ACK-based (retries if agent crashes)
- XLEN for monitoring queue depth
"""
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

try:
    from redis import Redis, ResponseError
except ImportError:
    Redis = None
    ResponseError = Exception
    logger.warning("redis package not available — discovery queue will be disabled")


class DiscoveryQueue:
    """Redis Streams-based discovery routing between specialist agents.

    Each specialty has its own consumer group on each stream it subscribes to.
    Within a consumer group, messages are load-balanced across consumers.
    """

    def __init__(
        self,
        run_id: str,
        agent_id: str,
        specialty: str,
        redis_url: str = None,
    ):
        self.run_id = run_id
        self.agent_id = agent_id
        self.specialty = specialty  # Used as consumer group name
        self._redis = None
        self._redis_url = redis_url or os.getenv("REDIS_URL", "")
        self._initialized_groups: set = set()  # Track which groups we've created
        self._publish_count = 0
        self._publish_fail_count = 0

    @property
    def redis(self) -> Optional["Redis"]:
        """Lazy Redis connection."""
        if self._redis is None and Redis and self._redis_url:
            try:
                self._redis = Redis.from_url(
                    self._redis_url,
                    decode_responses=True,
                    socket_connect_timeout=5,
                    socket_timeout=5,
                    retry_on_timeout=True,
                )
                self._redis.ping()
                logger.info("Discovery queue connected to Redis: %s", self._redis_url)
            except Exception as e:
                logger.warning("Discovery queue Redis connection failed: %s — running without coordination", e)
                self._redis = None
        return self._redis

    @property
    def available(self) -> bool:
        """Check if Redis is available."""
        return self.redis is not None

    def verify_connection(self) -> bool:
        """Verify Redis connection with actual write/read test."""
        if not self.available:
            logger.warning("Discovery queue NOT available (no Redis connection)")
            return False
        try:
            test_key = f"_healthcheck:{self.run_id}:{self.agent_id}"
            self.redis.set(test_key, "ok", ex=60)
            val = self.redis.get(test_key)
            if val != "ok":
                logger.error("Discovery queue write test FAILED (got %s)", val)
                return False
            logger.info("Discovery queue write test PASSED (Redis URL: %s)", self._redis_url[:40])
            return True
        except Exception as e:
            logger.error("Discovery queue verification FAILED: %s", e)
            return False

    def _stream_key(self, discovery_type: str) -> str:
        """Redis stream key for a discovery type within this run."""
        return f"disc:{self.run_id}:{discovery_type}"

    def _ensure_group(self, stream_key: str) -> None:
        """Create consumer group if it doesn't exist."""
        group_key = f"{stream_key}:{self.specialty}"
        if group_key in self._initialized_groups:
            return
        try:
            self.redis.xgroup_create(
                stream_key,
                self.specialty,
                id="0",
                mkstream=True,
            )
        except ResponseError as e:
            if "BUSYGROUP" not in str(e):
                raise  # Group already exists is fine
        self._initialized_groups.add(group_key)

    def publish(self, discovery_type: str, data: Dict[str, Any]) -> bool:
        """Publish a discovery to the typed stream.

        Other specialists subscribed to this type will pick it up automatically.
        Returns True if published, False if Redis unavailable.
        """
        if not self.available:
            return False

        stream_key = self._stream_key(discovery_type)
        try:
            msg_id = self.redis.xadd(
                stream_key,
                {
                    "data": json.dumps(data, default=str),
                    "agent_id": self.agent_id,
                    "specialty": self.specialty,
                    "ts": datetime.now(timezone.utc).isoformat(),
                },
                maxlen=10000,  # Cap stream at 10K entries per type per run
            )
            self._publish_count += 1
            if self._publish_count % 10 == 0:
                logger.info("Discovery stats: %d published, %d failed (stream=%s)",
                           self._publish_count, self._publish_fail_count, stream_key)
            else:
                logger.debug(
                    "Published %s discovery to %s (msg_id=%s, total=%d)",
                    discovery_type, stream_key, msg_id, self._publish_count,
                )
            return True
        except Exception as e:
            self._publish_fail_count += 1
            logger.warning("Publish FAILED %s (failures: %d): %s", discovery_type, self._publish_fail_count, e)
            return False

    def consume(
        self,
        discovery_types: List[str],
        count: int = 5,
        block_ms: int = 2000,
    ) -> List[Dict[str, Any]]:
        """Read pending discoveries from subscribed streams.

        Consumer group ensures each item is delivered to ONE agent of this specialty.
        Returns list of discovery dicts with metadata (_type, _msg_id, _stream).
        """
        if not self.available or not discovery_types:
            return []

        results = []
        for dtype in discovery_types:
            stream_key = self._stream_key(dtype)
            try:
                self._ensure_group(stream_key)

                msgs = self.redis.xreadgroup(
                    groupname=self.specialty,
                    consumername=self.agent_id,
                    streams={stream_key: ">"},
                    count=count,
                    block=block_ms,
                )

                if not msgs:
                    continue

                for stream, entries in msgs:
                    for msg_id, fields in entries:
                        try:
                            data = json.loads(fields.get("data", "{}"))
                        except (json.JSONDecodeError, TypeError):
                            data = {}

                        data["_type"] = dtype
                        data["_msg_id"] = msg_id
                        data["_stream"] = stream_key
                        data["_from_agent"] = fields.get("agent_id", "unknown")
                        data["_from_specialty"] = fields.get("specialty", "unknown")
                        results.append(data)

                        # ACK immediately — we have it
                        self.redis.xack(stream_key, self.specialty, msg_id)

            except Exception as e:
                logger.warning("Error consuming from %s: %s", stream_key, e)

        if results:
            logger.info(
                "Agent %s (%s) consumed %d discoveries from %s",
                self.agent_id, self.specialty, len(results),
                [r["_type"] for r in results],
            )

        return results

    def publish_many(self, discoveries: List[Dict[str, Any]]) -> int:
        """Publish multiple discoveries at once.

        Each dict must have a "type" key for routing.
        Returns count of successfully published.
        """
        count = 0
        for disc in discoveries:
            dtype = disc.pop("_publish_type", disc.get("type", "endpoint"))
            if self.publish(dtype, disc):
                count += 1
        return count

    def get_queue_depth(self, discovery_type: str) -> int:
        """Check how many unprocessed items in a queue (total, all groups)."""
        if not self.available:
            return 0
        stream_key = self._stream_key(discovery_type)
        try:
            return self.redis.xlen(stream_key)
        except Exception:
            return 0

    def get_pending_count(self, discovery_type: str) -> int:
        """Check how many items are pending for THIS specialty's consumer group."""
        if not self.available:
            return 0
        stream_key = self._stream_key(discovery_type)
        try:
            info = self.redis.xpending(stream_key, self.specialty)
            return info.get("pending", 0) if isinstance(info, dict) else 0
        except Exception:
            return 0

    def cleanup_run(self) -> int:
        """Delete all streams for this run. Called by orchestrator on run completion."""
        if not self.available:
            return 0
        deleted = 0
        try:
            # Find all streams for this run
            cursor = 0
            prefix = f"disc:{self.run_id}:"
            while True:
                cursor, keys = self.redis.scan(cursor, match=f"{prefix}*", count=100)
                for key in keys:
                    self.redis.delete(key)
                    deleted += 1
                if cursor == 0:
                    break
            if deleted:
                logger.info("Cleaned up %d discovery streams for run %s", deleted, self.run_id)
        except Exception as e:
            logger.warning("Error cleaning up streams: %s", e)
        return deleted
