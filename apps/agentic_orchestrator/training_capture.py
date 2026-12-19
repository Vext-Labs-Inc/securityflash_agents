"""Fire-and-forget training data capture client.

Sends LLM inference and agent decision data to the control plane
for model training purposes. All calls are non-blocking and
failures are logged but never raise.
"""
import logging
import os
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import uuid4

import requests

logger = logging.getLogger(__name__)


class TrainingDataClient:
    """HTTP client that POSTs training data to the control plane API."""

    def __init__(self, base_url: str, internal_token: str, timeout: float = 5.0):
        self.base_url = base_url.rstrip("/")
        self.internal_token = internal_token
        self.timeout = timeout
        self._headers = {"X-Internal-Token": internal_token, "Content-Type": "application/json"}

    def _post_async(self, path: str, data: Dict[str, Any]) -> None:
        """Fire-and-forget POST in a background thread."""
        def _do_post():
            try:
                url = f"{self.base_url}/api/v1/training-data{path}"
                resp = requests.post(url, json=data, headers=self._headers, timeout=self.timeout)
                if resp.status_code not in (200, 201):
                    logger.warning("Training capture %s failed: %s %s", path, resp.status_code, resp.text[:200])
                else:
                    logger.debug("Training capture %s OK: %s", path, resp.json().get("id", ""))
            except Exception as exc:
                logger.warning("Training capture %s error: %s", path, exc)

        thread = threading.Thread(target=_do_post, daemon=True)
        thread.start()

    @staticmethod
    def _default_lineage() -> Dict[str, Any]:
        """Build immutable lineage metadata for captured traces."""
        return {
            "source_sha": (
                os.getenv("GIT_COMMIT_SHA")
                or os.getenv("SOURCE_SHA")
                or os.getenv("IMAGE_TAG")
                or "unknown"
            ),
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "source": "agentic_orchestrator",
        }

    def log_inference(
        self,
        run_id: str,
        provider: str,
        model: str,
        system_prompt: str,
        messages: List[Dict[str, str]],
        response: str,
        latency_ms: int,
        tool_calls: Optional[List[Dict]] = None,
        reasoning: Optional[str] = None,
        context: Optional[Dict] = None,
        action_executed: bool = True,
        execution_success: bool = True,
        finding_discovered: Optional[bool] = None,
    ) -> None:
        """Log an LLM inference call (fire-and-forget)."""
        trace_id = str(uuid4())
        self._post_async("/inferences/ingest", {
            "run_id": run_id,
            "trace_id": trace_id,
            "agent_id": "strategist",
            "provider": provider,
            "model": model,
            "prompt_raw": system_prompt,
            "messages_raw": messages,
            "context": context,
            "response_raw": response,
            "tool_calls_raw": tool_calls,
            "reasoning": reasoning,
            "latency_ms": latency_ms,
            "action_executed": action_executed,
            "execution_success": execution_success,
            "finding_discovered": finding_discovered,
            "lineage": self._default_lineage(),
        })

    def log_decision(
        self,
        run_id: str,
        chosen_tool: str,
        tool_arguments: Dict[str, Any],
        reasoning: str,
        state_snapshot: Optional[Dict] = None,
        available_tools: Optional[List[str]] = None,
        confidence: Optional[float] = None,
        brain_mode: Optional[str] = None,
        policy_confidence: Optional[float] = None,
        policy_action: Optional[Dict[str, Any]] = None,
        final_action: Optional[Dict[str, Any]] = None,
        llm_fallback_used: Optional[bool] = None,
        canary_bucket: Optional[str] = None,
        replay_outcome: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Log an agent decision (fire-and-forget)."""
        trace_id = str(uuid4())
        self._post_async("/decisions/ingest", {
            "run_id": run_id,
            "trace_id": trace_id,
            "agent_id": "strategist",
            "decision_type": "tool_call",
            "chosen_tool": chosen_tool,
            "tool_arguments": tool_arguments,
            "reasoning": reasoning,
            "state_snapshot": state_snapshot or {},
            "available_tools": available_tools or [],
            "confidence": confidence,
            "brain_mode": brain_mode,
            "policy_confidence": policy_confidence,
            "policy_action": policy_action,
            "final_action": final_action,
            "llm_fallback_used": llm_fallback_used,
            "canary_bucket": canary_bucket,
            "replay_outcome": replay_outcome,
            "executed": True,
            "lineage": self._default_lineage(),
        })

    def log_outcome(
        self,
        finding_id: str,
        outcome_type: str,
        severity_confirmed: Optional[str] = None,
        discovery_path: Optional[List[Dict]] = None,
        time_to_discover_seconds: Optional[int] = None,
        tools_used: Optional[List[str]] = None,
    ) -> None:
        """Log a finding outcome (fire-and-forget)."""
        trace_id = str(uuid4())
        self._post_async("/outcomes/ingest", {
            "finding_id": finding_id,
            "trace_id": trace_id,
            "validated": outcome_type == "true_positive",
            "validated_by": "automated",
            "outcome_type": outcome_type,
            "severity_confirmed": severity_confirmed,
            "discovery_path": discovery_path,
            "time_to_discover_seconds": time_to_discover_seconds,
            "tools_used": tools_used,
            "lineage": self._default_lineage(),
        })
