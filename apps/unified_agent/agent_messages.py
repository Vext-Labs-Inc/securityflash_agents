"""
Typed inter-agent message protocol for VEXT's 27-agent swarm.

Replaces unstructured Redis Streams with a structured MessageBus that
enforces typed payloads, deduplication, and per-agent rate limiting.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Message types and their required payload keys
# ---------------------------------------------------------------------------

MESSAGE_TYPES = {
    "CLAIM",
    "RELEASE",
    "FINDING",
    "WAF_ALERT",
    "CRED_SHARE",
    "STRATEGY",
    "CHAIN_REQ",
}

PAYLOAD_SCHEMAS: Dict[str, set] = {
    "CLAIM": {"endpoint", "technique", "estimated_duration_sec"},
    "RELEASE": {"endpoint", "result"},
    "FINDING": {"endpoint", "vuln_type", "severity", "evidence_id"},
    "WAF_ALERT": {"domain", "technique", "waf_fingerprint", "mutations_tried"},
    "CRED_SHARE": {"username", "auth_type", "access_level"},
    "STRATEGY": {"directive", "target_endpoint", "reason"},
    "CHAIN_REQ": {"chain_id", "vuln_type", "precondition_data"},
}

VALID_RELEASE_RESULTS = {"finding", "nothing", "blocked"}

# Rate-limit: max messages per agent per window
RATE_LIMIT_MAX = 10
RATE_LIMIT_WINDOW_SEC = 60

# Dedup: rolling window of recently-seen message IDs
SEEN_SET_MAX = 1000


# ---------------------------------------------------------------------------
# AgentMessage dataclass
# ---------------------------------------------------------------------------

@dataclass
class AgentMessage:
    """A single typed message exchanged between swarm agents."""

    message_type: str
    sender_id: str
    payload: Dict[str, Any]
    target_id: Optional[str] = None
    message_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    timestamp: float = field(default_factory=time.time)
    ttl_seconds: int = 300

    def __post_init__(self) -> None:
        if self.message_type not in MESSAGE_TYPES:
            raise ValueError(
                f"Unknown message_type '{self.message_type}'. "
                f"Must be one of {sorted(MESSAGE_TYPES)}"
            )
        required = PAYLOAD_SCHEMAS.get(self.message_type, set())
        missing = required - set(self.payload.keys())
        if missing:
            raise ValueError(
                f"{self.message_type} payload missing required keys: {sorted(missing)}"
            )
        if self.message_type == "RELEASE":
            result = self.payload.get("result")
            if result not in VALID_RELEASE_RESULTS:
                raise ValueError(
                    f"RELEASE result must be one of {sorted(VALID_RELEASE_RESULTS)}, "
                    f"got '{result}'"
                )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentMessage":
        return cls(
            message_type=data["message_type"],
            sender_id=data["sender_id"],
            payload=data["payload"],
            target_id=data.get("target_id"),
            message_id=data.get("message_id", uuid.uuid4().hex),
            timestamp=data.get("timestamp", time.time()),
            ttl_seconds=data.get("ttl_seconds", 300),
        )

    @classmethod
    def from_json(cls, raw: str) -> "AgentMessage":
        return cls.from_dict(json.loads(raw))

    def is_expired(self) -> bool:
        return (time.time() - self.timestamp) > self.ttl_seconds


# ---------------------------------------------------------------------------
# MessageBus
# ---------------------------------------------------------------------------

class MessageBus:
    """
    Redis-backed message bus for inter-agent communication.

    Uses a single Redis Stream per run (``msgs:{run_id}``) with a consumer
    group (``agents:{run_id}``). Each agent is a consumer within the group,
    guaranteeing at-most-once delivery per consumer.
    """

    def __init__(
        self,
        run_id: str,
        agent_id: str,
        redis_url: str = None,
    ) -> None:
        self.run_id = run_id
        self.agent_id = agent_id
        self._redis_url = redis_url or os.getenv("REDIS_URL", "")
        self._stream_key = f"msgs:{run_id}"
        self._group_name = f"agents:{run_id}"
        self._redis = None

        # Dedup: set of recently-seen message IDs
        self._seen: set = set()
        self._seen_order: List[str] = []

        # Rate limiting: timestamps of recent sends
        self._send_timestamps: List[float] = []

        self._ensure_connection()

    # -- connection helpers --------------------------------------------------

    def _ensure_connection(self) -> None:
        if self._redis is not None:
            return
        if not self._redis_url:
            logger.warning("MessageBus: no REDIS_URL — operating in no-op mode")
            return
        try:
            import redis as redis_lib

            self._redis = redis_lib.Redis.from_url(
                self._redis_url, decode_responses=True
            )
            self._redis.ping()
            # Create consumer group (MKSTREAM creates the stream if absent)
            try:
                self._redis.xgroup_create(
                    self._stream_key, self._group_name, id="0", mkstream=True
                )
            except Exception:
                # Group already exists — that's fine
                pass
            logger.info(
                "MessageBus connected: stream=%s group=%s consumer=%s",
                self._stream_key,
                self._group_name,
                self.agent_id,
            )
        except Exception as exc:
            logger.error("MessageBus: Redis connection failed: %s", exc)
            self._redis = None

    # -- rate limiting -------------------------------------------------------

    def _check_rate_limit(self) -> bool:
        """Return True if send is allowed under rate limit."""
        now = time.time()
        cutoff = now - RATE_LIMIT_WINDOW_SEC
        self._send_timestamps = [t for t in self._send_timestamps if t > cutoff]
        if len(self._send_timestamps) >= RATE_LIMIT_MAX:
            logger.warning(
                "MessageBus: rate limit reached (%d/%d in %ds) for agent %s",
                len(self._send_timestamps),
                RATE_LIMIT_MAX,
                RATE_LIMIT_WINDOW_SEC,
                self.agent_id,
            )
            return False
        return True

    # -- dedup ---------------------------------------------------------------

    def _mark_seen(self, message_id: str) -> bool:
        """Mark a message as seen. Returns True if it was already seen."""
        if message_id in self._seen:
            return True
        self._seen.add(message_id)
        self._seen_order.append(message_id)
        # Evict oldest entries beyond the cap
        while len(self._seen_order) > SEEN_SET_MAX:
            oldest = self._seen_order.pop(0)
            self._seen.discard(oldest)
        return False

    # -- send ----------------------------------------------------------------

    def send(self, message: AgentMessage) -> bool:
        """
        Publish a message to the run's Redis stream.

        Returns True on success, False if rate-limited or Redis unavailable.
        """
        if not self._redis:
            logger.debug("MessageBus.send: no Redis connection, dropping message")
            return False

        if not self._check_rate_limit():
            return False

        try:
            data = {"data": message.to_json()}
            self._redis.xadd(self._stream_key, data)
            self._send_timestamps.append(time.time())
            self._mark_seen(message.message_id)
            logger.debug(
                "MessageBus.send: %s from %s (target=%s)",
                message.message_type,
                message.sender_id,
                message.target_id or "broadcast",
            )
            return True
        except Exception as exc:
            logger.error("MessageBus.send failed: %s", exc)
            return False

    def broadcast(self, message_type: str, payload: Dict[str, Any]) -> bool:
        """Convenience: send a broadcast message (target_id=None)."""
        msg = AgentMessage(
            message_type=message_type,
            sender_id=self.agent_id,
            payload=payload,
            target_id=None,
        )
        return self.send(msg)

    # -- receive -------------------------------------------------------------

    def receive(
        self,
        message_types: List[str] = None,
        limit: int = 50,
    ) -> List[AgentMessage]:
        """
        Read new messages from the stream using the consumer group.

        Filters by ``message_types`` if provided. Skips expired and
        already-seen messages. Auto-acknowledges consumed entries.
        """
        if not self._redis:
            return []

        results: List[AgentMessage] = []
        try:
            raw = self._redis.xreadgroup(
                self._group_name,
                self.agent_id,
                {self._stream_key: ">"},
                count=limit,
                block=0,
            )
        except Exception as exc:
            logger.error("MessageBus.receive: xreadgroup failed: %s", exc)
            return []

        if not raw:
            return []

        ack_ids: List[str] = []
        for _stream_name, entries in raw:
            for entry_id, fields in entries:
                ack_ids.append(entry_id)
                raw_data = fields.get("data")
                if not raw_data:
                    continue
                try:
                    msg = AgentMessage.from_json(raw_data)
                except Exception as exc:
                    logger.warning("MessageBus.receive: bad message: %s", exc)
                    continue

                # Skip own messages
                if msg.sender_id == self.agent_id:
                    continue

                # Skip messages targeted at a different agent
                if msg.target_id is not None and msg.target_id != self.agent_id:
                    continue

                # Skip expired
                if msg.is_expired():
                    continue

                # Dedup
                if self._mark_seen(msg.message_id):
                    continue

                # Type filter
                if message_types and msg.message_type not in message_types:
                    continue

                results.append(msg)

        # Acknowledge all consumed entries
        if ack_ids:
            try:
                self._redis.xack(self._stream_key, self._group_name, *ack_ids)
            except Exception as exc:
                logger.warning("MessageBus.receive: xack failed: %s", exc)

        return results

    # -- convenience methods -------------------------------------------------

    def claim_endpoint(
        self, endpoint: str, technique: str, estimated_duration_sec: int = 120
    ) -> bool:
        """Broadcast a CLAIM for an endpoint/technique pair."""
        return self.broadcast(
            "CLAIM",
            {
                "endpoint": endpoint,
                "technique": technique,
                "estimated_duration_sec": estimated_duration_sec,
            },
        )

    def release_endpoint(self, endpoint: str, result: str) -> bool:
        """Broadcast a RELEASE for an endpoint."""
        return self.broadcast("RELEASE", {"endpoint": endpoint, "result": result})

    def share_finding(
        self,
        endpoint: str,
        vuln_type: str,
        severity: str,
        evidence_id: str,
    ) -> bool:
        """Broadcast a FINDING to all agents."""
        return self.broadcast(
            "FINDING",
            {
                "endpoint": endpoint,
                "vuln_type": vuln_type,
                "severity": severity,
                "evidence_id": evidence_id,
            },
        )

    def alert_waf(
        self,
        domain: str,
        technique: str,
        waf_fingerprint: str,
        mutations_tried: int = 0,
    ) -> bool:
        """Broadcast a WAF_ALERT so other agents can adapt."""
        return self.broadcast(
            "WAF_ALERT",
            {
                "domain": domain,
                "technique": technique,
                "waf_fingerprint": waf_fingerprint,
                "mutations_tried": mutations_tried,
            },
        )

    # -- queries -------------------------------------------------------------

    def get_active_claims(self) -> Dict[str, str]:
        """
        Return a dict of endpoint -> agent_id for currently active claims.

        Scans the full stream for CLAIM/RELEASE pairs. A claim is active
        if no corresponding RELEASE has been seen and the claim is not expired.
        """
        if not self._redis:
            return {}

        claims: Dict[str, AgentMessage] = {}
        try:
            entries = self._redis.xrange(self._stream_key)
        except Exception as exc:
            logger.error("MessageBus.get_active_claims: xrange failed: %s", exc)
            return {}

        for _entry_id, fields in entries:
            raw_data = fields.get("data")
            if not raw_data:
                continue
            try:
                msg = AgentMessage.from_json(raw_data)
            except Exception:
                continue

            ep = msg.payload.get("endpoint")
            if not ep:
                continue

            if msg.message_type == "CLAIM" and not msg.is_expired():
                claims[ep] = msg
            elif msg.message_type == "RELEASE" and ep in claims:
                del claims[ep]

        return {ep: msg.sender_id for ep, msg in claims.items()}

    def get_stats(self) -> Dict[str, Any]:
        """Return basic stream statistics."""
        stats: Dict[str, Any] = {
            "run_id": self.run_id,
            "agent_id": self.agent_id,
            "stream_key": self._stream_key,
            "connected": self._redis is not None,
            "seen_count": len(self._seen),
            "sends_in_window": len(self._send_timestamps),
        }
        if self._redis:
            try:
                stats["stream_length"] = self._redis.xlen(self._stream_key)
            except Exception:
                stats["stream_length"] = -1
            try:
                groups = self._redis.xinfo_groups(self._stream_key)
                stats["consumer_count"] = sum(
                    g.get("consumers", 0) for g in groups
                )
            except Exception:
                stats["consumer_count"] = -1
        return stats
