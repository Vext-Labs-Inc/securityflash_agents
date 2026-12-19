"""
Session events client for tool jobs (HTTP-based).

This client enables tool jobs to emit session events for real-time
monitoring in the UI. Since tool jobs run as K8s Jobs without direct
database access, events are posted to the Control Plane API.

Events support:
- SESSION_START: When a tool execution begins
- TERMINAL: Tool stdout/stderr output
- SESSION_END: When a tool execution completes
"""
import os
import logging
import time
import requests
from typing import Optional

logger = logging.getLogger(__name__)


class SessionEventsClient:
    """
    HTTP-based client for emitting session events from tool jobs.

    Uses the Control Plane API to post events, which are then stored
    in the run_events table and streamed via SSE to the UI.
    """

    def __init__(self, run_id: str, agent_id: str):
        """
        Initialize the session events client.

        Args:
            run_id: ID of the run (UUID string)
            agent_id: ID of the agent/tool job (e.g., "tool-abc12345")
        """
        base_url = os.getenv("CONTROL_PLANE_API_URL", "").rstrip("/")
        if base_url.endswith("/api/v1"):
            base_url = base_url[: -len("/api/v1")]
        self.base_url = base_url
        self.run_id = run_id
        self.agent_id = agent_id
        self.internal_token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
        self._session_started = False
        self._last_frame_time: float = 0
        self._min_frame_interval = float(os.getenv("LIVE_FRAME_MIN_INTERVAL_SEC", "0.2"))

    def _post_event(self, event_type: str, data: dict) -> bool:
        """
        Post a session event to the Control Plane API.

        Args:
            event_type: Type of event (session_start, terminal, session_end)
            data: Event-specific data

        Returns:
            True if event was posted successfully
        """
        if not self.base_url:
            logger.warning("CONTROL_PLANE_API_URL not configured, skipping session event")
            return False

        try:
            response = requests.post(
                f"{self.base_url}/api/v1/sessions/{self.run_id}/events",
                headers={
                    "X-Internal-Token": self.internal_token,
                    "Content-Type": "application/json",
                },
                json={
                    "events": [
                        {
                            "event_type": event_type,
                            "severity": "INFO",
                            "payload": {
                                "agent_id": self.agent_id,
                                **data,
                            },
                            "actor": self.agent_id,
                        }
                    ]
                },
                timeout=10,
            )
            if response.ok:
                logger.debug(f"Session event posted: {event_type}")
                return True
            else:
                logger.warning(f"Failed to post session event: {response.status_code} {response.text}")
                return False
        except requests.exceptions.Timeout:
            logger.warning(f"Timeout posting session event: {event_type}")
            return False
        except requests.exceptions.ConnectionError as e:
            logger.warning(f"Connection error posting session event: {e}")
            return False
        except Exception as e:
            logger.warning(f"Failed to emit session event: {e}")
            return False

    def emit_session_start(
        self,
        session_type: str,
        tool_name: Optional[str] = None,
        execution_id: Optional[str] = None,
    ) -> bool:
        """
        Emit a session start event.

        Args:
            session_type: Type of session ("tool" or "browser")
            tool_name: Name of the tool being executed

        Returns:
            True if event was emitted successfully
        """
        if self._session_started:
            return True

        self._session_started = True
        data = {"session_type": session_type}
        if tool_name:
            data["tool_name"] = tool_name
        if execution_id:
            data["execution_id"] = execution_id
        return self._post_event("tool.call.started", data)

    def emit_terminal(
        self,
        output: str,
        command: Optional[str] = None,
        exit_code: Optional[int] = None
    ) -> bool:
        """
        Emit a terminal output event.

        Args:
            output: Terminal output text
            command: The command that was executed
            exit_code: Exit code if available

        Returns:
            True if event was emitted successfully
        """
        truncated = False
        if len(output) > 8000:
            output = output[:8000] + "\n... (truncated)"
            truncated = True

        data = {
            "line": output,
            "truncated": truncated,
        }
        if command:
            data["command"] = command
        if exit_code is not None:
            data["exit_code"] = exit_code
        return self._post_event("agent.log", data)

    def emit_screenshot(
        self,
        s3_key: str,
        frame_url: str,
        frame_number: int,
        label: str = "",
    ) -> bool:
        """
        Emit a screenshot/artifact event so the UI shows the browser frame.

        Args:
            s3_key: S3 key where screenshot was uploaded
            frame_url: Presigned download URL for the screenshot
            frame_number: Sequential frame number
            label: Description of what's on screen
        """
        return self._post_event("artifact.created", {
            "session_event_type": "screenshot",
            "s3_key": s3_key,
            "frame_url": frame_url,
            "frame_number": frame_number,
            "label": label,
        })

    def emit_reasoning(self, reasoning: str, action: str = "", iteration: int = 0) -> bool:
        """
        Emit a reasoning/thinking event so the UI shows the AI's thought process.

        Args:
            reasoning: The AI's reasoning text
            action: The action decided upon
            iteration: Current iteration number
        """
        line = f"[Iteration {iteration}] {action}: {reasoning}" if action else reasoning
        return self._post_event("agent.log", {
            "line": line[:4000],
            "output": line[:4000],
            "reasoning": reasoning[:2000],
            "action": action,
            "iteration": iteration,
            "session_event_type": "terminal",
        })

    def emit_live_frame(self, frame_data: str, frame_number: int) -> bool:
        """
        Emit a live browser frame (base64 JPEG) via SSE without S3 upload.
        Throttled to max ~5 FPS to avoid overwhelming the event pipeline.
        """
        now = time.time()
        if (now - self._last_frame_time) < self._min_frame_interval:
            return False
        self._last_frame_time = now

        # Skip frames that are too large (>100KB base64 ≈ ~75KB JPEG)
        if len(frame_data) > 100_000:
            logger.debug("Live frame too large (%d chars), skipping", len(frame_data))
            return False

        return self._post_event("browser.frame.live", {
            "frame_data": frame_data,
            "frame_number": frame_number,
            "session_event_type": "live_frame",
        })

    def get_upload_url(self, frame_number: int, content_type: str = "image/jpeg") -> Optional[dict]:
        """
        Get a presigned S3 upload URL from the control plane.

        Returns dict with upload_url, s3_key, expires_in or None on failure.
        """
        if not self.base_url:
            return None
        try:
            response = requests.get(
                f"{self.base_url}/api/v1/sessions/runs/{self.run_id}/upload-url",
                params={
                    "agent_id": self.agent_id,
                    "frame_number": frame_number,
                    "content_type": content_type,
                },
                headers={"X-Internal-Token": self.internal_token},
                timeout=10,
            )
            if response.ok:
                return response.json()
            logger.warning("Failed to get upload URL: %s %s", response.status_code, response.text[:200])
            return None
        except Exception as e:
            logger.warning("Error getting upload URL: %s", e)
            return None

    def upload_screenshot(self, screenshot_bytes: bytes, frame_number: int, label: str = "") -> bool:
        """
        Upload a screenshot to S3 and emit the artifact event.

        Full pipeline: get presigned URL → PUT bytes → emit event.
        Returns True if screenshot was uploaded and event emitted.
        """
        upload_info = self.get_upload_url(frame_number, content_type="image/jpeg")
        if not upload_info:
            logger.warning("Could not get upload URL for frame %d", frame_number)
            return False

        upload_url = upload_info.get("upload_url")
        s3_key = upload_info.get("s3_key", "")
        if not upload_url:
            return False

        # Upload to S3
        try:
            resp = requests.put(
                upload_url,
                data=screenshot_bytes,
                headers={"Content-Type": "image/jpeg"},
                timeout=30,
            )
            if not resp.ok:
                logger.warning("S3 upload failed: %s", resp.status_code)
                return False
        except Exception as e:
            logger.warning("S3 upload error: %s", e)
            return False

        # Get download URL for the UI
        download_url = self._get_download_url(s3_key)

        # Emit artifact event
        return self.emit_screenshot(
            s3_key=s3_key,
            frame_url=download_url or "",
            frame_number=frame_number,
            label=label,
        )

    def _get_download_url(self, s3_key: str) -> Optional[str]:
        """Get presigned download URL for an uploaded artifact."""
        if not self.base_url:
            return None
        try:
            response = requests.get(
                f"{self.base_url}/api/v1/sessions/runs/{self.run_id}/download-url",
                params={"s3_key": s3_key},
                headers={"X-Internal-Token": self.internal_token},
                timeout=10,
            )
            if response.ok:
                return response.json().get("download_url")
            return None
        except Exception:
            return None

    def emit_session_end(self, reason: str, final_status: str) -> bool:
        """
        Emit a session end event.

        Args:
            reason: Reason the session ended (e.g., "tool_complete", "tool_error")
            final_status: Final status (e.g., "SUCCESS", "ERROR", "TIMEOUT")

        Returns:
            True if event was emitted successfully
        """
        if not self._session_started:
            return True

        status = final_status.lower()
        event_type = "tool.call.completed" if status == "success" else "tool.call.failed"
        result = self._post_event(event_type, {
            "reason": reason,
            "final_status": final_status,
        })
        self._session_started = False
        return result


def create_session_client(run_id: str, execution_id: str) -> SessionEventsClient:
    """
    Factory function to create a SessionEventsClient for a tool job.

    Args:
        run_id: ID of the run
        execution_id: ID of the tool execution (used to generate agent_id)

    Returns:
        SessionEventsClient instance
    """
    agent_id = f"tool-{execution_id[:8]}"
    return SessionEventsClient(run_id=run_id, agent_id=agent_id)
