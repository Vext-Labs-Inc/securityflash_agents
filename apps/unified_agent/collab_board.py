"""
Multi-Agent Collaboration Board — Real-time intelligence sharing between swarm agents.

Uses Redis pub/sub for real-time broadcast + Redis Streams for persistent state,
so agents can both receive live updates AND catch up on missed messages.

Design:
  - Pub/sub channel ``collab:{run_id}`` for real-time push
  - Stream ``collab_stream:{run_id}`` for persistent log (agents can replay on join)
  - Hash ``collab_state:{run_id}`` for aggregated shared state snapshot

Message types:
  ENDPOINT_DISCOVERED — new endpoint found, all agents should know
  VULN_FOUND         — finding discovered, test related areas
  AUTH_TOKEN_OBTAINED — creds/tokens obtained, share with auth agents
  TECH_IDENTIFIED    — tech stack identified, adapt strategies
  WAF_BYPASS_FOUND   — WAF bypass discovered, all agents use it
  DEAD_END           — endpoint is hardened/dead, skip it
  CHAIN_OPPORTUNITY  — potential attack chain, needs another agent's capability

Redis keys:
  collab:{run_id}                — Pub/sub channel
  collab_stream:{run_id}         — Persistent Stream of all messages
  collab_state:{run_id}:endpoints — Set of discovered endpoints
  collab_state:{run_id}:dead_ends — Set of dead-end endpoints
  collab_state:{run_id}:tokens    — Hash of auth tokens
  collab_state:{run_id}:tech      — Hash of tech stack identifications
  collab_state:{run_id}:bypasses  — Hash of WAF bypass payloads
  collab_state:{run_id}:findings  — Stream of finding summaries
  collab_specialist:{run_id}      — Stream of specialist requests
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set
from uuid import uuid4

logger = logging.getLogger(__name__)

_REDIS_TTL_S = 7200  # 2 hours
_STREAM_MAXLEN = 5000
_PUBSUB_THREAD_SLEEP = 0.01


# ---------------------------------------------------------------------------
# Message types
# ---------------------------------------------------------------------------

class MsgType:
    ENDPOINT_DISCOVERED = "ENDPOINT_DISCOVERED"
    VULN_FOUND = "VULN_FOUND"
    AUTH_TOKEN_OBTAINED = "AUTH_TOKEN_OBTAINED"
    TECH_IDENTIFIED = "TECH_IDENTIFIED"
    WAF_BYPASS_FOUND = "WAF_BYPASS_FOUND"
    DEAD_END = "DEAD_END"
    CHAIN_OPPORTUNITY = "CHAIN_OPPORTUNITY"
    STRATEGY_UPDATE = "STRATEGY_UPDATE"
    BYPASS_DISCOVERED = "BYPASS_DISCOVERED"

    ALL = [
        ENDPOINT_DISCOVERED, VULN_FOUND, AUTH_TOKEN_OBTAINED,
        TECH_IDENTIFIED, WAF_BYPASS_FOUND, DEAD_END, CHAIN_OPPORTUNITY,
        STRATEGY_UPDATE, BYPASS_DISCOVERED,
    ]


# ---------------------------------------------------------------------------
# Typed message schemas — structured accessors for inter-agent messages
# ---------------------------------------------------------------------------

@dataclass
class FindingMessage:
    """Structured data for VULN_FOUND messages."""
    finding_type: str = ""
    severity: str = ""
    target: str = ""
    evidence: str = ""
    chain_opportunity: bool = False

    @classmethod
    def from_data(cls, data: Dict[str, Any]) -> "FindingMessage":
        return cls(
            finding_type=data.get("finding_type", data.get("vuln_type", "")),
            severity=data.get("severity", ""),
            target=data.get("target", data.get("endpoint", "")),
            evidence=data.get("evidence", ""),
            chain_opportunity=bool(data.get("chain_opportunity", False)),
        )


@dataclass
class EndpointMessage:
    """Structured data for ENDPOINT_DISCOVERED messages."""
    url: str = ""
    method: str = "GET"
    params: List[str] = field(default_factory=list)
    tech_stack: List[str] = field(default_factory=list)

    @classmethod
    def from_data(cls, data: Dict[str, Any]) -> "EndpointMessage":
        return cls(
            url=data.get("url", data.get("endpoint", "")),
            method=data.get("method", "GET"),
            params=data.get("params", []),
            tech_stack=data.get("tech_stack", []),
        )


@dataclass
class StrategyMessage:
    """Structured data for STRATEGY_UPDATE messages."""
    directive: str = ""
    priority_targets: List[str] = field(default_factory=list)
    avoid_targets: List[str] = field(default_factory=list)

    @classmethod
    def from_data(cls, data: Dict[str, Any]) -> "StrategyMessage":
        return cls(
            directive=data.get("directive", ""),
            priority_targets=data.get("priority_targets", []),
            avoid_targets=data.get("avoid_targets", []),
        )


@dataclass
class BypassMessage:
    """Structured data for WAF_BYPASS_FOUND / BYPASS_DISCOVERED messages."""
    waf_type: str = ""
    blocked_payload: str = ""
    bypass_payload: str = ""
    success_rate: float = 0.0

    @classmethod
    def from_data(cls, data: Dict[str, Any]) -> "BypassMessage":
        return cls(
            waf_type=data.get("waf", data.get("waf_type", "")),
            blocked_payload=data.get("blocked_payload", ""),
            bypass_payload=data.get("payload", data.get("bypass_payload", data.get("bypass", ""))),
            success_rate=float(data.get("success_rate", 0.0)),
        )


@dataclass
class CollabMessage:
    """A message on the collaboration board with typed accessors."""
    msg_type: str
    agent_id: str
    data: Dict[str, Any] = field(default_factory=dict)
    ts: float = 0.0
    msg_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "msg_type": self.msg_type,
            "agent_id": self.agent_id,
            "data": json.dumps(self.data, default=str),
            "ts": str(self.ts or time.time()),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], msg_id: str = "") -> "CollabMessage":
        data_raw = raw.get("data", "{}")
        if isinstance(data_raw, str):
            try:
                data = json.loads(data_raw)
            except (json.JSONDecodeError, TypeError):
                data = {"raw": data_raw}
        else:
            data = data_raw
        return cls(
            msg_type=raw.get("msg_type", ""),
            agent_id=raw.get("agent_id", ""),
            data=data,
            ts=float(raw.get("ts", 0)),
            msg_id=msg_id,
        )

    # -- Typed accessors ---------------------------------------------------

    def as_finding(self) -> FindingMessage:
        """Parse data as a FindingMessage (for VULN_FOUND messages)."""
        return FindingMessage.from_data(self.data)

    def as_endpoint(self) -> EndpointMessage:
        """Parse data as an EndpointMessage (for ENDPOINT_DISCOVERED messages)."""
        return EndpointMessage.from_data(self.data)

    def as_strategy(self) -> StrategyMessage:
        """Parse data as a StrategyMessage (for STRATEGY_UPDATE messages)."""
        return StrategyMessage.from_data(self.data)

    def as_bypass(self) -> BypassMessage:
        """Parse data as a BypassMessage (for WAF_BYPASS_FOUND messages)."""
        return BypassMessage.from_data(self.data)


@dataclass
class SpecialistRequest:
    """Request for a specialist sub-agent."""
    requesting_agent_id: str
    specialty: str
    target: str
    context: Dict[str, Any] = field(default_factory=dict)
    priority: int = 5
    request_id: str = ""


@dataclass
class SharedState:
    """Aggregated shared intelligence across all agents in the run."""
    endpoints: Set[str] = field(default_factory=set)
    dead_ends: Set[str] = field(default_factory=set)
    auth_tokens: Dict[str, str] = field(default_factory=dict)
    tech_stack: Dict[str, str] = field(default_factory=dict)
    waf_bypasses: Dict[str, str] = field(default_factory=dict)
    findings_count: int = 0
    recent_messages: List[CollabMessage] = field(default_factory=list)


# ---------------------------------------------------------------------------
# CollaborationBoard
# ---------------------------------------------------------------------------

class CollaborationBoard:
    """
    Real-time intelligence sharing board for agents in a swarm.

    Usage:
        board = CollaborationBoard(
            run_id="abc123",
            agent_id="xss-01",
            redis_url="redis://...",
        )

        # Publish discoveries
        board.publish(MsgType.ENDPOINT_DISCOVERED, {"url": "/api/admin", "method": "GET"})
        board.publish(MsgType.DEAD_END, {"endpoint": "/health", "reason": "static page"})

        # Subscribe for real-time updates
        board.subscribe(my_callback)

        # Get aggregated state
        state = board.get_shared_state()
        if "/api/target" in state.dead_ends:
            skip_it()

        # Request specialist help
        board.request_specialist("sqli_deep", "/api/users?id=1", {"param": "id"})
    """

    def __init__(
        self,
        run_id: str,
        agent_id: str,
        redis_url: str = "",
    ):
        self.run_id = run_id
        self.agent_id = agent_id
        self._redis_url = redis_url or os.getenv("REDIS_URL", "")
        self._redis = None
        self._pubsub = None
        self._subscriber_thread: Optional[threading.Thread] = None
        self._callbacks: List[Callable[[CollabMessage], None]] = []
        self._running = False

        # Local cache to reduce Redis reads
        self._local_dead_ends: Set[str] = set()
        self._local_endpoints: Set[str] = set()
        self._local_bypasses: Dict[str, str] = {}
        self._publish_count = 0
        self._receive_count = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def publish_typed(
        self,
        msg_type: str,
        typed_msg: Any,
    ) -> bool:
        """Publish a typed message (FindingMessage, EndpointMessage, etc.).

        Convenience wrapper that converts a typed dataclass to a dict
        before calling publish().
        """
        data = asdict(typed_msg) if hasattr(typed_msg, "__dataclass_fields__") else dict(typed_msg)
        return self.publish(msg_type, data)

    def publish(self, msg_type: str, data: Dict[str, Any]) -> bool:
        """
        Broadcast a message to all agents in the run.

        Publishes to both pub/sub (real-time) and stream (persistent).
        Returns True if published successfully.
        """
        r = self._get_redis()
        if r is None:
            return False

        msg = CollabMessage(
            msg_type=msg_type,
            agent_id=self.agent_id,
            data=data,
            ts=time.time(),
        )
        payload = msg.to_dict()

        try:
            # Persistent stream (survives disconnects, allows replay)
            stream_key = f"collab_stream:{self.run_id}"
            r.xadd(stream_key, payload, maxlen=_STREAM_MAXLEN)
            r.expire(stream_key, _REDIS_TTL_S)

            # Real-time pub/sub push
            channel = f"collab:{self.run_id}"
            r.publish(channel, json.dumps(payload, default=str))

            # Update aggregated state
            self._update_shared_state(msg_type, data)

            self._publish_count += 1
            if self._publish_count % 20 == 0:
                logger.info(
                    "[collab] Agent %s published %d messages (latest: %s)",
                    self.agent_id, self._publish_count, msg_type,
                )
            else:
                logger.debug("[collab] Published %s: %s", msg_type, data)

            return True
        except Exception as exc:
            logger.warning("[collab] Publish failed: %s", exc)
            return False

    def subscribe(self, callback: Callable[[CollabMessage], None]) -> None:
        """
        Register a callback to receive messages from other agents.

        The callback runs in a background thread. It receives CollabMessage
        objects for every message published by other agents in the run.

        Messages from this agent (self.agent_id) are filtered out to avoid
        processing own messages.
        """
        self._callbacks.append(callback)

        if self._subscriber_thread is not None and self._subscriber_thread.is_alive():
            return  # Already subscribed

        r = self._get_redis()
        if r is None:
            logger.warning("[collab] Cannot subscribe — Redis unavailable")
            return

        try:
            self._pubsub = r.pubsub()
            channel = f"collab:{self.run_id}"
            self._pubsub.subscribe(channel)
            self._running = True

            self._subscriber_thread = threading.Thread(
                target=self._listen_loop,
                daemon=True,
                name=f"collab-{self.agent_id[:8]}",
            )
            self._subscriber_thread.start()
            logger.info("[collab] Subscribed to channel %s", channel)
        except Exception as exc:
            logger.warning("[collab] Subscribe failed: %s", exc)

    def unsubscribe(self) -> None:
        """Stop listening for messages."""
        self._running = False
        if self._pubsub:
            try:
                self._pubsub.unsubscribe()
                self._pubsub.close()
            except Exception:
                pass
            self._pubsub = None

    def get_shared_state(self) -> SharedState:
        """
        Get aggregated state from all agents in the run.

        Combines Redis-persisted state with local cache for fast access.
        """
        state = SharedState()
        r = self._get_redis()
        if r is None:
            # Return local cache only
            state.endpoints = set(self._local_endpoints)
            state.dead_ends = set(self._local_dead_ends)
            state.waf_bypasses = dict(self._local_bypasses)
            return state

        try:
            # Endpoints
            ep_key = f"collab_state:{self.run_id}:endpoints"
            endpoints = r.smembers(ep_key)
            state.endpoints = set(endpoints) if endpoints else set()
            self._local_endpoints = state.endpoints

            # Dead ends
            de_key = f"collab_state:{self.run_id}:dead_ends"
            dead_ends = r.smembers(de_key)
            state.dead_ends = set(dead_ends) if dead_ends else set()
            self._local_dead_ends = state.dead_ends

            # Auth tokens
            tok_key = f"collab_state:{self.run_id}:tokens"
            tokens = r.hgetall(tok_key)
            state.auth_tokens = dict(tokens) if tokens else {}

            # Tech stack
            tech_key = f"collab_state:{self.run_id}:tech"
            tech = r.hgetall(tech_key)
            state.tech_stack = dict(tech) if tech else {}

            # WAF bypasses
            bypass_key = f"collab_state:{self.run_id}:bypasses"
            bypasses = r.hgetall(bypass_key)
            state.waf_bypasses = dict(bypasses) if bypasses else {}
            self._local_bypasses = state.waf_bypasses

            # Findings count
            findings_key = f"collab_state:{self.run_id}:findings"
            state.findings_count = r.xlen(findings_key)

            # Recent messages (last 20)
            stream_key = f"collab_stream:{self.run_id}"
            recent = r.xrevrange(stream_key, count=20)
            if recent:
                state.recent_messages = [
                    CollabMessage.from_dict(data, msg_id=mid)
                    for mid, data in recent
                ]

        except Exception as exc:
            logger.debug("[collab] get_shared_state error: %s", exc)

        return state

    def is_dead_end(self, endpoint: str) -> bool:
        """Quick check if an endpoint has been marked as a dead end."""
        if endpoint in self._local_dead_ends:
            return True
        # Refresh from Redis periodically
        r = self._get_redis()
        if r:
            try:
                de_key = f"collab_state:{self.run_id}:dead_ends"
                if r.sismember(de_key, endpoint):
                    self._local_dead_ends.add(endpoint)
                    return True
            except Exception:
                pass
        return False

    def get_waf_bypasses(self) -> Dict[str, str]:
        """Get all known WAF bypass payloads from the swarm."""
        r = self._get_redis()
        if r:
            try:
                key = f"collab_state:{self.run_id}:bypasses"
                bypasses = r.hgetall(key)
                if bypasses:
                    self._local_bypasses = dict(bypasses)
            except Exception:
                pass
        return dict(self._local_bypasses)

    def request_specialist(
        self,
        specialty: str,
        target: str,
        context: Optional[Dict[str, Any]] = None,
        priority: int = 5,
    ) -> Optional[str]:
        """
        Request a specialist sub-agent to investigate a specific target.

        Returns the request_id if published, None if Redis unavailable.
        The sub_agent_spawner watches this stream and spawns accordingly.
        """
        r = self._get_redis()
        if r is None:
            return None

        request_id = f"req-{uuid4().hex[:8]}"
        req = SpecialistRequest(
            requesting_agent_id=self.agent_id,
            specialty=specialty,
            target=target,
            context=context or {},
            priority=priority,
            request_id=request_id,
        )

        try:
            stream_key = f"collab_specialist:{self.run_id}"
            r.xadd(stream_key, {
                "request_id": request_id,
                "agent_id": self.agent_id,
                "specialty": specialty,
                "target": target,
                "context": json.dumps(req.context, default=str),
                "priority": str(priority),
                "ts": str(time.time()),
            }, maxlen=500)
            r.expire(stream_key, _REDIS_TTL_S)

            # Also publish as CHAIN_OPPORTUNITY for immediate awareness
            self.publish(MsgType.CHAIN_OPPORTUNITY, {
                "request_id": request_id,
                "specialty": specialty,
                "target": target,
                "context": req.context,
            })

            logger.info(
                "[collab] Specialist requested: %s for %s (req=%s)",
                specialty, target, request_id,
            )
            return request_id
        except Exception as exc:
            logger.warning("[collab] Specialist request failed: %s", exc)
            return None

    def consume_specialist_requests(self, count: int = 10) -> List[SpecialistRequest]:
        """
        Consume pending specialist requests from the stream.

        Called by the sub_agent_spawner to pick up requests and spawn agents.
        """
        r = self._get_redis()
        if r is None:
            return []

        requests: List[SpecialistRequest] = []
        stream_key = f"collab_specialist:{self.run_id}"
        group_name = "spawner"

        try:
            # Ensure consumer group exists
            try:
                r.xgroup_create(stream_key, group_name, id="0", mkstream=True)
            except Exception as e:
                if "BUSYGROUP" not in str(e):
                    raise

            msgs = r.xreadgroup(
                groupname=group_name,
                consumername=f"spawner-{self.agent_id}",
                streams={stream_key: ">"},
                count=count,
                block=1000,
            )
            if not msgs:
                return []

            for _stream, entries in msgs:
                for msg_id, data in entries:
                    req = SpecialistRequest(
                        requesting_agent_id=data.get("agent_id", ""),
                        specialty=data.get("specialty", ""),
                        target=data.get("target", ""),
                        context=json.loads(data.get("context", "{}")),
                        priority=int(data.get("priority", 5)),
                        request_id=data.get("request_id", ""),
                    )
                    requests.append(req)
                    r.xack(stream_key, group_name, msg_id)

        except Exception as exc:
            logger.debug("[collab] consume_specialist_requests error: %s", exc)

        return requests

    def get_recent_messages(
        self,
        count: int = 50,
        msg_types: Optional[List[str]] = None,
    ) -> List[CollabMessage]:
        """Read recent messages from the persistent stream, optionally filtered by type."""
        r = self._get_redis()
        if r is None:
            return []

        messages: List[CollabMessage] = []
        try:
            stream_key = f"collab_stream:{self.run_id}"
            entries = r.xrevrange(stream_key, count=count * 2 if msg_types else count)
            if not entries:
                return []

            for msg_id, data in entries:
                msg = CollabMessage.from_dict(data, msg_id=msg_id)
                if msg_types and msg.msg_type not in msg_types:
                    continue
                messages.append(msg)
                if len(messages) >= count:
                    break
        except Exception as exc:
            logger.debug("[collab] get_recent_messages error: %s", exc)

        return messages

    # ------------------------------------------------------------------
    # Shared state update (called on every publish)
    # ------------------------------------------------------------------

    def _update_shared_state(self, msg_type: str, data: Dict[str, Any]) -> None:
        """Update the aggregated Redis state based on message type."""
        r = self._get_redis()
        if r is None:
            return

        try:
            if msg_type == MsgType.ENDPOINT_DISCOVERED:
                url = data.get("url", data.get("endpoint", ""))
                if url:
                    key = f"collab_state:{self.run_id}:endpoints"
                    r.sadd(key, url)
                    r.expire(key, _REDIS_TTL_S)
                    self._local_endpoints.add(url)

            elif msg_type == MsgType.DEAD_END:
                endpoint = data.get("endpoint", data.get("url", ""))
                if endpoint:
                    key = f"collab_state:{self.run_id}:dead_ends"
                    r.sadd(key, endpoint)
                    r.expire(key, _REDIS_TTL_S)
                    self._local_dead_ends.add(endpoint)

            elif msg_type == MsgType.AUTH_TOKEN_OBTAINED:
                token_type = data.get("type", data.get("token_type", "bearer"))
                token_value = data.get("token", data.get("value", ""))
                if token_value:
                    key = f"collab_state:{self.run_id}:tokens"
                    r.hset(key, token_type, token_value)
                    r.expire(key, _REDIS_TTL_S)

            elif msg_type == MsgType.TECH_IDENTIFIED:
                tech_name = data.get("name", data.get("technology", ""))
                tech_version = data.get("version", "unknown")
                if tech_name:
                    key = f"collab_state:{self.run_id}:tech"
                    r.hset(key, tech_name, tech_version)
                    r.expire(key, _REDIS_TTL_S)

            elif msg_type == MsgType.WAF_BYPASS_FOUND:
                waf_type = data.get("waf", data.get("waf_type", "generic"))
                bypass = data.get("payload", data.get("bypass", ""))
                if bypass:
                    key = f"collab_state:{self.run_id}:bypasses"
                    r.hset(key, waf_type, bypass)
                    r.expire(key, _REDIS_TTL_S)
                    self._local_bypasses[waf_type] = bypass

            elif msg_type == MsgType.VULN_FOUND:
                key = f"collab_state:{self.run_id}:findings"
                r.xadd(key, {
                    "agent_id": self.agent_id,
                    "vuln_type": data.get("vuln_type", "unknown"),
                    "severity": data.get("severity", "unknown"),
                    "endpoint": data.get("endpoint", ""),
                    "ts": str(time.time()),
                }, maxlen=1000)
                r.expire(key, _REDIS_TTL_S)

        except Exception as exc:
            logger.debug("[collab] state update error for %s: %s", msg_type, exc)

    # ------------------------------------------------------------------
    # Pub/sub listener (background thread)
    # ------------------------------------------------------------------

    def _listen_loop(self) -> None:
        """Background thread that listens for pub/sub messages."""
        logger.info("[collab] Listener thread started for agent %s", self.agent_id)
        while self._running:
            try:
                if self._pubsub is None:
                    break
                message = self._pubsub.get_message(
                    ignore_subscribe_messages=True,
                    timeout=1.0,
                )
                if message is None:
                    continue

                if message["type"] != "message":
                    continue

                raw = message.get("data", "")
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8")
                if isinstance(raw, str):
                    try:
                        payload = json.loads(raw)
                    except (json.JSONDecodeError, TypeError):
                        continue
                else:
                    payload = raw

                msg = CollabMessage.from_dict(payload)

                # Skip own messages
                if msg.agent_id == self.agent_id:
                    continue

                self._receive_count += 1

                # Update local caches
                if msg.msg_type == MsgType.DEAD_END:
                    ep = msg.data.get("endpoint", msg.data.get("url", ""))
                    if ep:
                        self._local_dead_ends.add(ep)
                elif msg.msg_type == MsgType.ENDPOINT_DISCOVERED:
                    ep = msg.data.get("url", msg.data.get("endpoint", ""))
                    if ep:
                        self._local_endpoints.add(ep)
                elif msg.msg_type == MsgType.WAF_BYPASS_FOUND:
                    waf = msg.data.get("waf", "generic")
                    bypass = msg.data.get("payload", "")
                    if bypass:
                        self._local_bypasses[waf] = bypass

                # Dispatch to callbacks
                for cb in self._callbacks:
                    try:
                        cb(msg)
                    except Exception as exc:
                        logger.debug("[collab] Callback error: %s", exc)

            except Exception as exc:
                logger.debug("[collab] Listener error: %s", exc)
                time.sleep(1)

        logger.info("[collab] Listener thread stopped for agent %s", self.agent_id)

    # ------------------------------------------------------------------
    # Redis
    # ------------------------------------------------------------------

    def _get_redis(self):
        if self._redis is not None:
            return self._redis
        if not self._redis_url:
            return None
        try:
            from redis import Redis
            self._redis = Redis.from_url(
                self._redis_url,
                decode_responses=True,
                socket_connect_timeout=5,
                socket_timeout=5,
                retry_on_timeout=True,
            )
        except Exception as exc:
            logger.debug("[collab] Redis unavailable: %s", exc)
        return self._redis

    def cleanup(self) -> int:
        """Clean up all collab state for this run. Called by orchestrator at finalization."""
        self.unsubscribe()
        r = self._get_redis()
        if r is None:
            return 0
        deleted = 0
        prefixes = [
            f"collab_stream:{self.run_id}",
            f"collab_state:{self.run_id}:endpoints",
            f"collab_state:{self.run_id}:dead_ends",
            f"collab_state:{self.run_id}:tokens",
            f"collab_state:{self.run_id}:tech",
            f"collab_state:{self.run_id}:bypasses",
            f"collab_state:{self.run_id}:findings",
            f"collab_specialist:{self.run_id}",
        ]
        for key in prefixes:
            try:
                if r.delete(key):
                    deleted += 1
            except Exception:
                pass
        if deleted:
            logger.info("[collab] Cleaned up %d keys for run %s", deleted, self.run_id)
        return deleted
