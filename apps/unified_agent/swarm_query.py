"""
Swarm Query Channel — Inter-agent question-and-answer system.

When an agent encounters a situation outside its specialty (e.g., an XSS agent
finds a potential SQLi), it can ask the swarm for help. Other agents with
relevant specialties can respond with guidance.

Redis keys:
    disc:{run_id}:swarm_queries              — Stream of queries from agents
    disc:{run_id}:swarm_responses:{query_id} — Stream of responses per query

Rate-limited to 1 query per 60 seconds per agent to avoid spamming.

Feature flag: SWARM_QUERY_ENABLED (default: false)
"""
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)

SWARM_QUERY_ENABLED = os.getenv(
    "SWARM_QUERY_ENABLED", "false"
).lower() in ("true", "1")

# Rate limit: minimum seconds between queries per agent
_QUERY_RATE_LIMIT_SEC = 60

# Maximum stream lengths
_MAX_QUERY_STREAM_LEN = 200
_MAX_RESPONSE_STREAM_LEN = 50

# Consumer group name for query consumption
_CONSUMER_GROUP = "swarm_query_consumers"

# Specialty-to-topics mapping for answer relevance heuristic
_SPECIALTY_TOPICS: Dict[str, List[str]] = {
    "xss": ["xss", "cross-site", "script", "dom", "reflected", "stored", "csp", "sanitiz"],
    "injection": ["sql", "injection", "sqli", "nosql", "ldap", "xpath", "command", "rce"],
    "auth": ["auth", "login", "session", "cookie", "token", "jwt", "oauth", "password", "credential"],
    "ssrf": ["ssrf", "server-side", "request forgery", "internal", "redirect", "url"],
    "idor": ["idor", "insecure direct", "object reference", "access control", "authorization"],
    "recon": ["subdomain", "endpoint", "port", "service", "technology", "fingerprint", "dns"],
    "crypto": ["crypto", "tls", "ssl", "certificate", "cipher", "hash", "encrypt"],
    "api": ["api", "rest", "graphql", "endpoint", "parameter", "header", "rate limit"],
    "file_upload": ["upload", "file", "mime", "extension", "path traversal", "lfi", "rfi"],
    "deserialization": ["deserializ", "pickle", "yaml", "xml", "xxe", "object"],
}


class SwarmQueryChannel:
    """Inter-agent question-and-answer channel via Redis streams.

    Usage in agent loop:
        channel = SwarmQueryChannel(redis, run_id, agent_id, "xss")

        # Ask a question:
        query_id = channel.ask_swarm("Is /api/search vulnerable to SQLi?")

        # Check for questions from others:
        queries = channel.check_for_queries()
        for q in queries:
            if channel._can_answer(q):
                channel.respond_to_query(q["query_id"], "Yes, try UNION-based...")

        # Collect responses to your question:
        responses = channel.get_responses(query_id, timeout_sec=5)
    """

    def __init__(
        self,
        redis_client,
        run_id: str,
        agent_id: str,
        specialty: str,
    ):
        self._redis = redis_client
        self._run_id = run_id
        self._agent_id = agent_id
        self._specialty = specialty.lower()
        self._last_query_time: float = 0.0
        self._enabled = SWARM_QUERY_ENABLED
        self._query_stream = f"disc:{run_id}:swarm_queries"
        self._group_initialized = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    def ask_swarm(
        self, query: str, context: Dict[str, Any] = None,
    ) -> Optional[str]:
        """Publish a query to the swarm.

        Rate-limited to 1 query per 60 seconds per agent.

        Args:
            query: The question text.
            context: Optional context dict (endpoint, findings, etc.).

        Returns:
            query_id string if published, None if rate-limited or disabled.
        """
        if not self._enabled:
            return None

        if not self._redis:
            logger.debug("SwarmQuery: no Redis client")
            return None

        # Rate limiting
        now = time.time()
        if now - self._last_query_time < _QUERY_RATE_LIMIT_SEC:
            remaining = _QUERY_RATE_LIMIT_SEC - (now - self._last_query_time)
            logger.debug(
                "SwarmQuery rate-limited for %s (%.0fs remaining)",
                self._agent_id, remaining,
            )
            return None

        query_id = str(uuid4())[:12]
        context_str = json.dumps(context or {}, default=str)[:500]

        try:
            self._redis.xadd(
                self._query_stream,
                {
                    "query_id": query_id,
                    "agent_id": self._agent_id,
                    "specialty": self._specialty,
                    "query": query[:500],
                    "context": context_str,
                    "timestamp": str(now),
                },
                maxlen=_MAX_QUERY_STREAM_LEN,
            )
            self._last_query_time = now
            logger.info(
                "Swarm query [%s] from %s (%s): %s",
                query_id, self._agent_id, self._specialty, query[:80],
            )
            return query_id

        except Exception as e:
            logger.warning("Failed to publish swarm query: %s", e)
            return None

    def check_for_queries(self) -> List[Dict[str, Any]]:
        """Check for queries from other agents that this agent might answer.

        Uses XREADGROUP for consumer-group semantics so each query is only
        delivered to one potential responder.

        Returns:
            List of query dicts from other agents.
        """
        if not self._enabled or not self._redis:
            return []

        # Ensure consumer group exists
        if not self._group_initialized:
            try:
                self._redis.xgroup_create(
                    self._query_stream, _CONSUMER_GROUP, id="0", mkstream=True,
                )
            except Exception:
                pass  # Group may already exist
            self._group_initialized = True

        try:
            results = self._redis.xreadgroup(
                _CONSUMER_GROUP,
                self._agent_id,
                {self._query_stream: ">"},
                count=5,
                block=0,  # Non-blocking
            )

            if not results:
                return []

            queries: List[Dict[str, Any]] = []
            for stream_name, entries in results:
                for entry_id, fields in entries:
                    # Skip own queries
                    if fields.get("agent_id") == self._agent_id:
                        # ACK immediately so others can pick it up
                        self._redis.xack(
                            self._query_stream, _CONSUMER_GROUP, entry_id,
                        )
                        continue

                    queries.append({
                        "entry_id": entry_id,
                        "query_id": fields.get("query_id", ""),
                        "agent_id": fields.get("agent_id", ""),
                        "specialty": fields.get("specialty", ""),
                        "query": fields.get("query", ""),
                        "context": fields.get("context", "{}"),
                        "timestamp": float(fields.get("timestamp", "0")),
                    })

                    # ACK the message
                    self._redis.xack(
                        self._query_stream, _CONSUMER_GROUP, entry_id,
                    )

            return queries

        except Exception as e:
            logger.debug("Failed to check swarm queries: %s", e)
            return []

    def respond_to_query(self, query_id: str, response: str) -> bool:
        """Respond to another agent's query.

        Args:
            query_id: The query_id to respond to.
            response: The response text.

        Returns:
            True if the response was published.
        """
        if not self._enabled or not self._redis:
            return False

        response_stream = f"disc:{self._run_id}:swarm_responses:{query_id}"

        try:
            self._redis.xadd(
                response_stream,
                {
                    "responder_id": self._agent_id,
                    "specialty": self._specialty,
                    "response": response[:1000],
                    "timestamp": str(time.time()),
                },
                maxlen=_MAX_RESPONSE_STREAM_LEN,
            )
            logger.debug(
                "Swarm response to [%s] from %s: %s",
                query_id, self._agent_id, response[:80],
            )
            return True

        except Exception as e:
            logger.warning("Failed to respond to swarm query %s: %s", query_id, e)
            return False

    def get_responses(
        self, query_id: str, timeout_sec: float = 5.0,
    ) -> List[Dict[str, Any]]:
        """Poll for responses to a previously published query.

        Args:
            query_id: The query_id to check for responses.
            timeout_sec: Maximum time to wait for responses.

        Returns:
            List of response dicts.
        """
        if not self._redis:
            return []

        response_stream = f"disc:{self._run_id}:swarm_responses:{query_id}"
        deadline = time.time() + timeout_sec
        responses: List[Dict[str, Any]] = []

        while time.time() < deadline:
            try:
                entries = self._redis.xrange(response_stream)
                if entries:
                    for entry_id, fields in entries:
                        resp = {
                            "responder_id": fields.get("responder_id", ""),
                            "specialty": fields.get("specialty", ""),
                            "response": fields.get("response", ""),
                            "timestamp": float(fields.get("timestamp", "0")),
                        }
                        # Deduplicate by responder
                        if not any(
                            r["responder_id"] == resp["responder_id"]
                            for r in responses
                        ):
                            responses.append(resp)

                    if responses:
                        return responses

            except Exception as e:
                logger.debug("Error polling swarm responses: %s", e)
                break

            # Brief sleep before retrying
            time.sleep(min(1.0, deadline - time.time()))

        return responses

    def _can_answer(self, query: Dict[str, Any]) -> bool:
        """Heuristic: can this agent answer the given query?

        Checks if the query text mentions topics related to this agent's
        specialty. Returns False for queries from agents with the same
        specialty (they should already know).
        """
        # Don't answer queries from same specialty
        if query.get("specialty", "").lower() == self._specialty:
            return False

        query_text = query.get("query", "").lower()
        if not query_text:
            return False

        # Check if query mentions topics in our specialty
        topics = _SPECIALTY_TOPICS.get(self._specialty, [])
        if not topics:
            return False

        matches = sum(1 for topic in topics if topic in query_text)
        return matches >= 1

    def get_stats(self) -> Dict[str, Any]:
        """Return channel statistics."""
        return {
            "enabled": self._enabled,
            "agent_id": self._agent_id,
            "specialty": self._specialty,
            "last_query_time": self._last_query_time,
        }
