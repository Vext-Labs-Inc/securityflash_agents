"""
Escalation Channel — Multi-responder agent escalation publisher.

When agents get stuck (WAF blocks, reflection without execution, auth barriers),
they publish an escalation request via Redis. Three responders can respond:
1. Opus Auto-Responder — instant tactical guidance
2. Human via Analyst Chat — expert human perspective
3. Slack Notification — async team awareness + optional input

Agent takes the FIRST response. Later responses are stored for training data.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)

ESCALATION_CHANNEL_ENABLED = os.getenv("ESCALATION_CHANNEL_ENABLED", "true").lower() in ("true", "1", "yes")
ESCALATION_TIMEOUT_SEC = int(os.getenv("ESCALATION_TIMEOUT_SEC", "30"))


@dataclass
class EscalationContext:
    """Context for an escalation request."""
    target_url: str
    vuln_type: str
    failure_class: str  # WAF_BLOCK, SANITIZATION, AUTH_BARRIER, etc.
    question: str  # "How do I bypass this CSP?"
    chain_state: Optional[str] = None
    chain_group: Optional[str] = None
    chain_id: Optional[str] = None
    prior_attempts: List[Dict] = field(default_factory=list)
    iterations_stuck: int = 0
    affected_param: Optional[str] = None


@dataclass
class Guidance:
    """Guidance received from a responder."""
    source: str  # "opus", "human", "slack"
    technique: str  # What to try next
    payload: Optional[str] = None  # Specific payload if applicable
    reasoning: str = ""  # Why this should work
    alternative_vectors: List[str] = field(default_factory=list)
    priority: str = "try_first"  # "try_first", "fallback", "abandon_chain"
    confidence: float = 0.5

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str) -> Guidance:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        data = json.loads(raw)
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def to_directive(self) -> str:
        """Format guidance as a directive string for agent LLM context."""
        parts = [
            f"GUIDANCE FROM {self.source.upper()}: {self.technique}",
            f"Reasoning: {self.reasoning}",
        ]
        if self.payload:
            parts.append(f"Suggested payload: {self.payload}")
        if self.alternative_vectors:
            parts.append(f"Alternative approaches: {', '.join(self.alternative_vectors)}")
        if self.priority == "abandon_chain":
            parts.append("RECOMMENDATION: Abandon this chain and try a different attack vector.")
        return "\n".join(parts)


class EscalationChannel:
    """
    Allows agents to request guidance when stuck.
    Publishes to Redis stream; polls for responses with timeout.
    """

    def __init__(self, redis_client, run_id: str, agent_id: str):
        self.redis = redis_client
        self.run_id = run_id
        self.agent_id = agent_id
        self.request_stream = f"escalation:{run_id}:requests"
        self.guidance_key = f"escalation:{run_id}:guidance:{agent_id}"
        self.all_guidance_key = f"escalation:{run_id}:all_guidance:{agent_id}"
        self._escalation_count = 0

    async def request_help(self, context: EscalationContext) -> Optional[Guidance]:
        """
        Publish escalation request to all responders simultaneously.
        Wait up to ESCALATION_TIMEOUT_SEC for FIRST response.
        Returns None if no response within timeout (agent continues autonomously).
        """
        if not ESCALATION_CHANNEL_ENABLED:
            return None

        if not self.redis:
            logger.debug("Escalation channel: no Redis client available")
            return None

        self._escalation_count += 1
        request_id = str(uuid4())[:12]

        request = {
            "request_id": request_id,
            "agent_id": self.agent_id,
            "run_id": self.run_id,
            "target_url": context.target_url,
            "vuln_type": context.vuln_type,
            "failure_class": context.failure_class,
            "chain_state": context.chain_state or "",
            "chain_group": context.chain_group or "",
            "chain_id": context.chain_id or "",
            "iterations_stuck": str(context.iterations_stuck),
            "affected_param": context.affected_param or "",
            "attempts_tried": json.dumps(context.prior_attempts[-5:]),  # Last 5
            "question": context.question,
            "ts": str(time.time()),
        }

        try:
            self.redis.xadd(self.request_stream, request, maxlen=500)
            logger.info(
                "ESCALATION REQUEST [%s]: %s on %s (chain=%s, stuck=%d iterations) — '%s'",
                request_id, context.vuln_type, context.target_url[:60],
                context.chain_state or "no_chain", context.iterations_stuck,
                context.question[:80],
            )
        except Exception as e:
            logger.warning("Failed to publish escalation request: %s", e)
            return None

        # Poll for first guidance response
        poll_interval = 5  # seconds
        max_polls = ESCALATION_TIMEOUT_SEC // poll_interval
        first_guidance = None

        for _ in range(max_polls):
            try:
                raw = self.redis.lpop(self.guidance_key)
                if raw:
                    first_guidance = Guidance.from_json(raw)
                    logger.info(
                        "ESCALATION RESPONSE [%s] from %s: %s (priority=%s)",
                        request_id, first_guidance.source,
                        first_guidance.technique[:80], first_guidance.priority,
                    )
                    break
            except Exception as e:
                logger.debug("Error polling escalation response: %s", e)
            await asyncio.sleep(poll_interval)

        # Collect late responses in background (for training data)
        if first_guidance:
            asyncio.ensure_future(self._collect_late_responses(request_id))

        return first_guidance

    async def _collect_late_responses(self, request_id: str) -> None:
        """Collect additional responses after the first one for training data."""
        try:
            for _ in range(12):  # Up to 60s more
                raw = self.redis.lpop(self.guidance_key)
                if raw:
                    self.redis.rpush(self.all_guidance_key, raw)
                    self.redis.expire(self.all_guidance_key, 3600)  # 1h TTL
                await asyncio.sleep(5)
        except Exception:
            pass  # Fire and forget

    @property
    def escalation_count(self) -> int:
        return self._escalation_count
