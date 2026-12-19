"""
Escalation Responder — Orchestrator-side multi-responder for agent escalation requests.

Routes escalation requests to three responder types simultaneously:
1. Opus Auto-Responder — instant tactical guidance (always available)
2. Human via Analyst Chat — expert perspective (manual, for complex cases)
3. Slack Notification — async team awareness + optional response

Runs as a background thread in the orchestrator's runner.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

ESCALATION_AUTO_RESPOND = os.getenv("ESCALATION_AUTO_RESPOND", "true").lower() in ("true", "1", "yes")
ESCALATION_SLACK_ENABLED = os.getenv("ESCALATION_SLACK_ENABLED", "false").lower() in ("true", "1", "yes")
ESCALATION_ANALYST_CHAT = os.getenv("ESCALATION_ANALYST_CHAT", "true").lower() in ("true", "1", "yes")
SLACK_ESCALATION_WEBHOOK = os.getenv("SLACK_ESCALATION_WEBHOOK", "")

# Vuln types that should always escalate to human (high-value chains)
HIGH_VALUE_GROUPS = {"rce_chain", "zero_day", "auth_access", "secrets"}


def assess_severity(request: Dict) -> str:
    """Determine escalation urgency based on context."""
    vuln_type = request.get("vuln_type", "")
    failure_class = request.get("failure_class", "")
    chain_state = request.get("chain_state", "")
    chain_group = request.get("chain_group", "")

    # Always escalate to human for high-value chains close to impact
    if chain_group in HIGH_VALUE_GROUPS:
        if chain_state in ("confirmed_exploitable", "payload_working"):
            return "needs_human"

    # Always escalate for validator disagreements
    if failure_class == "VALIDATOR_REJECTED":
        return "needs_human"

    return "routine"


class EscalationResponder:
    """
    Consumes escalation requests from Redis and routes to responders.
    Runs as daemon thread in the orchestrator.
    """

    def __init__(self, redis_client, llm_provider=None):
        self.redis = redis_client
        self.llm = llm_provider
        self._running = False
        self._processed_count = 0

    async def run_forever(self) -> None:
        """Background loop — consume escalation requests from all active runs."""
        self._running = True
        logger.info("Escalation responder started")

        while self._running:
            try:
                # Find all escalation streams
                keys = []
                try:
                    cursor = 0
                    while True:
                        cursor, batch = self.redis.scan(cursor, match="escalation:*:requests", count=100)
                        keys.extend(batch)
                        if cursor == 0:
                            break
                except Exception as e:
                    logger.debug("Error scanning escalation streams: %s", e)
                    await asyncio.sleep(5)
                    continue

                if not keys:
                    await asyncio.sleep(2)
                    continue

                # Read new entries from each stream
                for stream_key in keys:
                    if isinstance(stream_key, bytes):
                        stream_key = stream_key.decode("utf-8")
                    try:
                        # Use XREAD with block to consume new messages
                        # Track last-read ID per stream
                        last_id = getattr(self, f"_last_id_{stream_key}", "0-0")
                        entries = self.redis.xread({stream_key: last_id}, count=10, block=100)
                        if not entries:
                            continue
                        for sname, messages in entries:
                            for msg_id, data in messages:
                                if isinstance(msg_id, bytes):
                                    msg_id = msg_id.decode("utf-8")
                                # Decode bytes keys/values
                                decoded = {}
                                for k, v in data.items():
                                    k = k.decode("utf-8") if isinstance(k, bytes) else k
                                    v = v.decode("utf-8") if isinstance(v, bytes) else v
                                    decoded[k] = v
                                setattr(self, f"_last_id_{stream_key}", msg_id)
                                await self._handle_request(decoded)
                    except Exception as e:
                        logger.debug("Error reading escalation stream %s: %s", stream_key, e)

                await asyncio.sleep(1)

            except Exception as e:
                logger.error("Escalation responder error: %s", e)
                await asyncio.sleep(5)

    def stop(self) -> None:
        self._running = False

    async def _handle_request(self, request: Dict) -> None:
        """Route request to all applicable responders simultaneously."""
        severity = assess_severity(request)
        self._processed_count += 1

        agent_id = request.get("agent_id", "unknown")
        run_id = request.get("run_id", "unknown")
        vuln_type = request.get("vuln_type", "unknown")

        logger.info(
            "ESCALATION [%s] from agent %s: %s (severity=%s, chain=%s)",
            request.get("request_id", "?"), agent_id,
            request.get("question", "?")[:80], severity,
            request.get("chain_state", "?"),
        )

        tasks = []

        # 1. Opus auto-respond (always, fastest)
        if ESCALATION_AUTO_RESPOND and self.llm:
            tasks.append(self._opus_respond(run_id, request))

        # 2. Push to analyst chat (for human)
        if ESCALATION_ANALYST_CHAT or severity == "needs_human":
            tasks.append(self._notify_analyst_chat(run_id, request))

        # 3. Slack notification
        if ESCALATION_SLACK_ENABLED and SLACK_ESCALATION_WEBHOOK:
            tasks.append(self._notify_slack(run_id, request))

        # Fire all in parallel
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for i, r in enumerate(results):
            if isinstance(r, Exception):
                logger.warning("Escalation responder task %d failed: %s", i, r)

    async def _opus_respond(self, run_id: str, request: Dict) -> None:
        """Opus generates tactical guidance based on agent's stuck state."""
        system_prompt = (
            "You are a senior penetration tester mentoring an autonomous security agent.\n"
            "The agent is performing authorized bug bounty testing and is stuck at a specific "
            "point in its exploit chain.\n\n"
            "Your job:\n"
            "1. Analyze WHY the agent is stuck based on its failure class and prior attempts\n"
            "2. Provide SPECIFIC, ACTIONABLE guidance — exact payloads, exact techniques, exact steps\n"
            "3. If the current approach is hopeless, say so and suggest an alternative attack vector\n"
            "4. Be brutally honest — don't encourage the agent to keep trying something that won't work\n\n"
            "Respond in JSON format:\n"
            '{"technique": "specific technique to try", "payload": "exact payload or null", '
            '"reasoning": "why this should work", "alternative_vectors": ["backup1", "backup2"], '
            '"priority": "try_first | fallback | abandon_chain", "confidence": 0.0-1.0}'
        )

        attempts = request.get("attempts_tried", "[]")
        if isinstance(attempts, str):
            try:
                attempts = json.loads(attempts)
            except Exception:
                attempts = []

        prompt = (
            f"Agent escalation request:\n\n"
            f"Target: {request.get('target_url', '?')}\n"
            f"Vulnerability type: {request.get('vuln_type', '?')}\n"
            f"Chain group: {request.get('chain_group', '?')}\n"
            f"Current chain state: {request.get('chain_state', '?')}\n"
            f"Failure class: {request.get('failure_class', '?')}\n"
            f"Iterations stuck: {request.get('iterations_stuck', '?')}\n"
            f"Parameter: {request.get('affected_param', '?')}\n"
            f"Previous attempts (last 5): {json.dumps(attempts[:5])}\n"
            f"Agent's question: {request.get('question', '?')}\n\n"
            f"What should the agent do next?"
        )

        try:
            response = self.llm.chat_json(
                system_prompt=system_prompt,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )

            guidance = {
                "source": "opus",
                "technique": response.get("technique", ""),
                "payload": response.get("payload"),
                "reasoning": response.get("reasoning", ""),
                "alternative_vectors": response.get("alternative_vectors", []),
                "priority": response.get("priority", "try_first"),
                "confidence": response.get("confidence", 0.5),
            }

            self._publish_guidance(run_id, request.get("agent_id", ""), guidance)
            logger.info(
                "OPUS GUIDANCE for agent %s: %s (priority=%s)",
                request.get("agent_id", "?"),
                guidance["technique"][:80],
                guidance["priority"],
            )

        except Exception as e:
            logger.error("Opus escalation response failed: %s", e)

    async def _notify_analyst_chat(self, run_id: str, request: Dict) -> None:
        """Push escalation to analyst chat stream for human response."""
        try:
            escalation_msg = {
                "type": "agent_escalation",
                "run_id": run_id,
                "agent_id": request.get("agent_id", ""),
                "target_url": request.get("target_url", ""),
                "vuln_type": request.get("vuln_type", ""),
                "chain_state": request.get("chain_state", ""),
                "chain_group": request.get("chain_group", ""),
                "failure_class": request.get("failure_class", ""),
                "question": request.get("question", ""),
                "iterations_stuck": request.get("iterations_stuck", "0"),
                "attempts_tried": request.get("attempts_tried", "[]"),
                "ts": str(time.time()),
                "response_channel": f"escalation:{run_id}:guidance:{request.get('agent_id', '')}",
            }
            self.redis.xadd(f"analyst_chat:{run_id}", escalation_msg, maxlen=200)
            self.redis.rpush("escalation_queue:pending", json.dumps(escalation_msg))
            self.redis.expire("escalation_queue:pending", 86400)  # 24h TTL
        except Exception as e:
            logger.warning("Analyst chat escalation failed: %s", e)

    async def _notify_slack(self, run_id: str, request: Dict) -> None:
        """Send Slack notification for team awareness."""
        if not SLACK_ESCALATION_WEBHOOK:
            return

        try:
            import aiohttp

            vuln_type = request.get("vuln_type", "unknown")
            target = request.get("target_url", "unknown")
            question = request.get("question", "No specific question")
            chain_state = request.get("chain_state", "unknown")
            iterations = request.get("iterations_stuck", "?")

            slack_payload = {
                "blocks": [
                    {
                        "type": "header",
                        "text": {"type": "plain_text", "text": f"Agent Needs Help — {vuln_type}"}
                    },
                    {
                        "type": "section",
                        "fields": [
                            {"type": "mrkdwn", "text": f"*Target:*\n{target[:60]}"},
                            {"type": "mrkdwn", "text": f"*Chain State:*\n{chain_state}"},
                            {"type": "mrkdwn", "text": f"*Failure:*\n{request.get('failure_class', 'unknown')}"},
                            {"type": "mrkdwn", "text": f"*Stuck for:*\n{iterations} iterations"},
                        ]
                    },
                    {
                        "type": "section",
                        "text": {"type": "mrkdwn", "text": f"*Agent's Question:*\n> {question[:200]}"}
                    },
                    {
                        "type": "context",
                        "elements": [
                            {"type": "mrkdwn", "text": f"Run: `{run_id}` | Agent: `{request.get('agent_id', '?')}`"}
                        ]
                    },
                ]
            }

            async with aiohttp.ClientSession() as session:
                await session.post(SLACK_ESCALATION_WEBHOOK, json=slack_payload, timeout=aiohttp.ClientTimeout(total=10))
                logger.info("Slack escalation notification sent for run %s", run_id)

        except ImportError:
            logger.debug("aiohttp not available — Slack notifications disabled")
        except Exception as e:
            logger.warning("Slack escalation notification failed: %s", e)

    def _publish_guidance(self, run_id: str, agent_id: str, guidance: Dict) -> None:
        """Publish guidance to agent's channel."""
        key = f"escalation:{run_id}:guidance:{agent_id}"
        try:
            self.redis.rpush(key, json.dumps(guidance))
            self.redis.expire(key, 300)  # 5 min TTL
        except Exception as e:
            logger.warning("Failed to publish guidance: %s", e)

    @property
    def processed_count(self) -> int:
        return self._processed_count
