"""Trajectory Recorder — captures desktop agent screenshot→action pairs for training.

Uploads screenshots to S3 and persists frame metadata to the API for later
export as SFT or DPO training data.

Usage:
    recorder = TrajectoryRecorder(run_id, agent_id, api_url, internal_token)
    await recorder.record_frame(screenshot_b64, action, reasoning, confidence)
"""

import asyncio
import base64
import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)


@dataclass
class TrajectoryFrame:
    """A single frame in a desktop agent trajectory."""

    frame_index: int
    screenshot_b64: str
    action_taken: Dict[str, Any]
    llm_reasoning: str = ""
    grounding_confidence: float = 0.0
    window_info: Optional[Dict[str, Any]] = None
    reward_signal: Optional[float] = None
    screenshot_s3_key: Optional[str] = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class TrajectoryRecorder:
    """Records desktop agent trajectories for training data generation.

    Two persistence paths:
    1. Screenshots → S3 (vext-evidence bucket, trajectories/ prefix)
    2. Frame metadata → API (operator_trajectories table)
    """

    def __init__(
        self,
        run_id: str,
        agent_id: str,
        api_url: Optional[str] = None,
        internal_token: Optional[str] = None,
        s3_bucket: Optional[str] = None,
    ):
        self.run_id = run_id
        self.agent_id = agent_id
        self.api_url = (
            api_url
            or os.getenv("CONTROL_PLANE_INTERNAL_URL", "http://vext-api.vext.svc.cluster.local:8000")
        ).rstrip("/")
        self.internal_token = internal_token or os.getenv("INTERNAL_SERVICE_TOKEN", "")
        self.s3_bucket = s3_bucket or os.getenv("S3_BUCKET", "vext-evidence-prod-123456789012")

        self._frame_count = 0
        self._frames: List[TrajectoryFrame] = []
        self._client = httpx.AsyncClient(timeout=15.0)
        self._s3_client = None  # Lazy-init boto3

    async def record_frame(
        self,
        screenshot_b64: str,
        action_taken: Dict[str, Any],
        llm_reasoning: str = "",
        grounding_confidence: float = 0.0,
        window_info: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Record a single trajectory frame.

        Returns the frame index.
        """
        frame = TrajectoryFrame(
            frame_index=self._frame_count,
            screenshot_b64=screenshot_b64,
            action_taken=action_taken,
            llm_reasoning=llm_reasoning,
            grounding_confidence=grounding_confidence,
            window_info=window_info,
        )
        self._frame_count += 1
        self._frames.append(frame)

        # Persist asynchronously (fire-and-forget, don't block agent loop)
        asyncio.create_task(self._persist_frame(frame))

        return frame.frame_index

    async def _persist_frame(self, frame: TrajectoryFrame) -> None:
        """Upload screenshot to S3 and persist metadata to API."""
        s3_key = None
        try:
            s3_key = await self._upload_screenshot(frame)
        except Exception as e:
            logger.warning("Failed to upload trajectory screenshot: %s", e)

        try:
            await self._persist_metadata(frame, s3_key)
        except Exception as e:
            logger.warning("Failed to persist trajectory metadata: %s", e)

    async def _upload_screenshot(self, frame: TrajectoryFrame) -> Optional[str]:
        """Upload screenshot PNG to S3."""
        if not frame.screenshot_b64:
            return None

        try:
            import boto3

            if self._s3_client is None:
                self._s3_client = boto3.client("s3")

            s3_key = (
                f"trajectories/{self.run_id}/{self.agent_id}/"
                f"frame_{frame.frame_index:05d}.png"
            )

            png_bytes = base64.b64decode(frame.screenshot_b64)

            # Run synchronous S3 upload in executor
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: self._s3_client.put_object(
                    Bucket=self.s3_bucket,
                    Key=s3_key,
                    Body=png_bytes,
                    ContentType="image/png",
                ),
            )

            frame.screenshot_s3_key = s3_key
            return s3_key

        except ImportError:
            logger.debug("boto3 not available — skipping S3 upload")
            return None

    async def _persist_metadata(
        self, frame: TrajectoryFrame, s3_key: Optional[str]
    ) -> None:
        """Persist frame metadata to API."""
        payload = {
            "agent_id": self.agent_id,
            "frame_index": frame.frame_index,
            "screenshot_s3_key": s3_key or "",
            "action_taken": frame.action_taken,
            "llm_reasoning": frame.llm_reasoning,
            "grounding_confidence": frame.grounding_confidence,
            "window_info": frame.window_info,
        }

        headers = {"X-Internal-Token": self.internal_token}

        try:
            resp = await self._client.post(
                f"{self.api_url}/api/v1/internal/runs/{self.run_id}/trajectories",
                json=payload,
                headers=headers,
            )
            if resp.status_code >= 400:
                logger.warning(
                    "Trajectory persist failed (status=%d): %s",
                    resp.status_code,
                    resp.text[:200],
                )
        except Exception as e:
            logger.warning("Trajectory persist request failed: %s", e)

    def get_trajectory(self) -> List[Dict[str, Any]]:
        """Get all recorded frames as dicts (for local export)."""
        return [
            {
                "frame_index": f.frame_index,
                "action_taken": f.action_taken,
                "llm_reasoning": f.llm_reasoning,
                "grounding_confidence": f.grounding_confidence,
                "window_info": f.window_info,
                "screenshot_s3_key": f.screenshot_s3_key,
                "reward_signal": f.reward_signal,
                "timestamp": f.timestamp.isoformat(),
            }
            for f in self._frames
        ]

    def export_sft_jsonl(self) -> str:
        """Export trajectory as SFT JSONL for fine-tuning.

        Each line: {"messages": [{"role": "user", "content": <observation>},
                                  {"role": "assistant", "content": <action>}]}
        """
        lines = []
        for frame in self._frames:
            observation = json.dumps({
                "window_info": frame.window_info or {},
                "reasoning": frame.llm_reasoning,
            })
            action = json.dumps(frame.action_taken)
            line = json.dumps({
                "messages": [
                    {"role": "user", "content": observation},
                    {"role": "assistant", "content": action},
                ]
            })
            lines.append(line)
        return "\n".join(lines)

    async def close(self) -> None:
        """Clean up HTTP client."""
        await self._client.aclose()
