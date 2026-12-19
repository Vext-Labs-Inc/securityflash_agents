"""
VEXT Brain - Automated PoC Video Recording (Phase 4.4)

Records Playwright browser sessions as videos during finding
validation. Uploads to S3 as finding evidence. Bug bounty triagers
strongly prefer video PoCs over screenshots + text.

Uses Playwright's built-in record_video option for zero-overhead
recording. Videos are automatically saved on context close.

Feature flag: VEXT_POC_VIDEO_ENABLED (default false)

Usage:
    recorder = PoCVideoRecorder(s3_bucket="vext-evidence")
    context = await recorder.create_recording_context(browser, run_id, finding_id)
    page = await context.new_page()
    # ... reproduce the vulnerability ...
    video_url = await recorder.finalize_and_upload(context, finding_id)
"""

import logging
import os
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

POC_VIDEO_ENABLED = os.getenv(
    "VEXT_POC_VIDEO_ENABLED", "false"
).lower() in ("true", "1")

DEFAULT_VIDEO_SIZE = {"width": 1280, "height": 720}
MAX_VIDEO_DURATION_SEC = 120  # Stop recording after 2 minutes
DEFAULT_S3_PREFIX = "evidence/videos/"


@dataclass
class VideoRecording:
    """Metadata for a recorded PoC video."""
    finding_id: str
    run_id: str
    local_path: str
    s3_key: Optional[str] = None
    s3_url: Optional[str] = None
    duration_sec: float = 0.0
    file_size_bytes: int = 0


class PoCVideoRecorder:
    """
    Records browser sessions as video evidence for findings.

    Wraps Playwright's record_video functionality with S3 upload
    and metadata tracking.
    """

    def __init__(
        self,
        s3_bucket: str = "vext-evidence",
        s3_prefix: str = DEFAULT_S3_PREFIX,
        video_size: Optional[Dict[str, int]] = None,
    ):
        self._s3_bucket = s3_bucket
        self._s3_prefix = s3_prefix
        self._video_size = video_size or DEFAULT_VIDEO_SIZE
        self._enabled = POC_VIDEO_ENABLED
        self._recordings: Dict[str, VideoRecording] = {}
        self._temp_dir = tempfile.mkdtemp(prefix="vext-poc-video-")

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    async def create_recording_context(
        self,
        browser: Any,
        run_id: str,
        finding_id: str,
        **browser_context_kwargs: Any,
    ) -> Any:
        """
        Create a Playwright browser context with video recording enabled.

        Args:
            browser: Playwright Browser instance.
            run_id: Current run ID.
            finding_id: Finding being validated.
            **browser_context_kwargs: Additional BrowserContext options.

        Returns:
            Playwright BrowserContext with video recording.
        """
        video_dir = os.path.join(self._temp_dir, finding_id)
        os.makedirs(video_dir, exist_ok=True)

        context = await browser.new_context(
            record_video_dir=video_dir,
            record_video_size=self._video_size,
            **browser_context_kwargs,
        )

        self._recordings[finding_id] = VideoRecording(
            finding_id=finding_id,
            run_id=run_id,
            local_path=video_dir,
        )

        logger.info(
            "PoC video recording started: finding=%s, dir=%s",
            finding_id, video_dir,
        )
        return context

    async def finalize_and_upload(
        self,
        context: Any,
        finding_id: str,
    ) -> Optional[str]:
        """
        Close the context (triggers video save) and upload to S3.

        Args:
            context: Playwright BrowserContext to close.
            finding_id: Finding ID to associate the video with.

        Returns:
            S3 URL of the uploaded video, or None on failure.
        """
        if not self._enabled:
            return None

        recording = self._recordings.get(finding_id)
        if recording is None:
            logger.warning("No recording found for finding %s", finding_id)
            return None

        try:
            # Get all pages and their videos
            pages = context.pages
            video_paths = []
            for page in pages:
                video = page.video
                if video:
                    path = await video.path()
                    video_paths.append(path)

            # Close context (triggers video finalization)
            await context.close()

            if not video_paths:
                logger.warning("No video files generated for finding %s", finding_id)
                return None

            # Upload the first video (primary recording)
            video_path = video_paths[0]
            if not os.path.exists(video_path):
                logger.warning("Video file not found at %s", video_path)
                return None

            file_size = os.path.getsize(video_path)
            recording.file_size_bytes = file_size

            # Upload to S3
            s3_key = f"{self._s3_prefix}{recording.run_id}/{finding_id}.webm"
            s3_url = await self._upload_to_s3(video_path, s3_key)

            recording.s3_key = s3_key
            recording.s3_url = s3_url

            logger.info(
                "PoC video uploaded: finding=%s, size=%d bytes, s3=%s",
                finding_id, file_size, s3_key,
            )

            # Cleanup local file
            try:
                os.remove(video_path)
            except OSError:
                pass

            return s3_url

        except Exception as e:
            logger.error("PoC video finalization failed for %s: %s", finding_id, e)
            return None

    async def _upload_to_s3(self, local_path: str, s3_key: str) -> Optional[str]:
        """Upload video file to S3."""
        try:
            import boto3

            s3 = boto3.client("s3", region_name="us-east-1")
            s3.upload_file(
                local_path,
                self._s3_bucket,
                s3_key,
                ExtraArgs={
                    "ContentType": "video/webm",
                    "ContentDisposition": f"inline; filename=\"{os.path.basename(s3_key)}\"",
                },
            )
            url = f"s3://{self._s3_bucket}/{s3_key}"
            return url

        except Exception as e:
            logger.error("S3 upload failed for %s: %s", s3_key, e)
            return None

    def get_recording(self, finding_id: str) -> Optional[VideoRecording]:
        """Get recording metadata for a finding."""
        return self._recordings.get(finding_id)

    def get_stats(self) -> Dict[str, Any]:
        """Return recorder statistics."""
        uploaded = sum(1 for r in self._recordings.values() if r.s3_key)
        total_bytes = sum(r.file_size_bytes for r in self._recordings.values())
        return {
            "enabled": self._enabled,
            "total_recordings": len(self._recordings),
            "uploaded": uploaded,
            "total_bytes": total_bytes,
        }
