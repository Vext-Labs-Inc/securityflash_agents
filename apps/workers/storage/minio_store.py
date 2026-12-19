"""
MinIO storage client for evidence artifacts.

MUST-FIX C: MinIO bucket configured to deny delete operations.
"""
from minio import Minio
from minio.error import S3Error
from datetime import datetime
import io
import json
from typing import Dict, Any, Optional
from apps.api.core.config import settings


class MinIOStore:
    """MinIO storage client for MinIO and AWS S3."""

    def __init__(self):
        """Initialize MinIO/S3 client."""
        # Parse endpoint (remove http:// or https://)
        raw_endpoint = settings.MINIO_ENDPOINT or ""
        endpoint = raw_endpoint.replace("http://", "").replace("https://", "").rstrip("/")

        # Determine if we should use HTTPS:
        # - Always use HTTPS for AWS S3 endpoints (*.amazonaws.com)
        # - Use HTTPS if endpoint was specified with https://
        # - Default to HTTP for local MinIO (localhost, 127.0.0.1, docker internal)
        use_https = (
            "amazonaws.com" in endpoint
            or "s3." in endpoint
            or raw_endpoint.startswith("https://")
        )

        # For local development, don't use HTTPS
        if any(local in endpoint for local in ["localhost", "127.0.0.1", "minio:", "host.docker.internal"]):
            use_https = False

        self.client = Minio(
            endpoint,
            access_key=settings.MINIO_ACCESS_KEY,
            secret_key=settings.MINIO_SECRET_KEY,
            secure=use_https
        )

        self.bucket = settings.MINIO_BUCKET
        self.is_aws = "amazonaws.com" in endpoint

        # Ensure bucket exists (skip for AWS S3 - bucket should already exist)
        if not self.is_aws:
            self._ensure_bucket()

    def _ensure_bucket(self):
        """Create bucket if it doesn't exist."""
        try:
            if not self.client.bucket_exists(self.bucket):
                self.client.make_bucket(self.bucket)
        except S3Error as e:
            print(f"Warning: Could not verify bucket {self.bucket}: {e}")

    def write_evidence(self, run_id: str, evidence_id: str, data: Dict[str, Any], tenant_id: Optional[str] = None, tool_name: Optional[str] = None) -> str:
        """
        Write evidence artifact to MinIO.

        Args:
            run_id: Run ID
            evidence_id: Evidence ID
            data: Evidence data (will be JSON serialized)

        Returns:
            S3 URI: s3://bucket/{tenant_id}/{run_id}/{tool_name}/evidence/{evidence_id}.json
        """
        # Build object path
        if tenant_id:
            tool_segment = tool_name or "unknown_tool"
            object_name = f"{tenant_id}/{run_id}/{tool_segment}/evidence/{evidence_id}.json"
        else:
            object_name = f"{run_id}/{evidence_id}.json"

        # Serialize data
        json_data = json.dumps(data, indent=2)
        json_bytes = json_data.encode('utf-8')

        # Upload to MinIO
        try:
            self.client.put_object(
                self.bucket,
                object_name,
                io.BytesIO(json_bytes),
                length=len(json_bytes),
                content_type="application/json"
            )

            # Return S3 URI
            return f"s3://{self.bucket}/{object_name}"

        except S3Error as e:
            raise Exception(f"Failed to write evidence to MinIO: {e}")

    def write_artifact_file(self, run_id: str, evidence_id: str, filename: str, file_path: str, tenant_id: Optional[str] = None, tool_name: Optional[str] = None) -> str:
        """
        Write a raw artifact file to MinIO.

        Args:
            run_id: Run ID
            evidence_id: Evidence ID
            filename: Artifact filename
            file_path: Local path to artifact

        Returns:
            S3 URI: s3://bucket/{tenant_id}/{run_id}/{tool_name}/artifacts/{evidence_id}/{filename}
        """
        if tenant_id:
            tool_segment = tool_name or "unknown_tool"
            object_name = f"{tenant_id}/{run_id}/{tool_segment}/artifacts/{evidence_id}/{filename}"
        else:
            object_name = f"{run_id}/{evidence_id}/{filename}"
        with open(file_path, "rb") as handle:
            data = handle.read()

        try:
            self.client.put_object(
                self.bucket,
                object_name,
                io.BytesIO(data),
                length=len(data),
                content_type="application/octet-stream",
            )
            return f"s3://{self.bucket}/{object_name}"
        except S3Error as e:
            raise Exception(f"Failed to write artifact to MinIO: {e}")

    def read_evidence(self, run_id: str, evidence_id: str, tenant_id: Optional[str] = None, tool_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Read evidence artifact from MinIO.

        Args:
            run_id: Run ID
            evidence_id: Evidence ID

        Returns:
            Evidence data dict
        """
        if tenant_id and tool_name:
            object_name = f"{tenant_id}/{run_id}/{tool_name}/evidence/{evidence_id}.json"
        else:
            object_name = f"{run_id}/{evidence_id}.json"

        try:
            response = self.client.get_object(self.bucket, object_name)
            data = response.read()
            return json.loads(data.decode('utf-8'))
        except S3Error as e:
            raise Exception(f"Failed to read evidence from MinIO: {e}")
        finally:
            response.close()
            response.release_conn()

    def get_presigned_url(self, artifact_uri: str, expires_seconds: int = 3600) -> str:
        """
        Generate presigned URL for downloading evidence artifact.

        Args:
            artifact_uri: S3 URI (e.g., s3://bucket/run_id/evidence_id.json)
            expires_seconds: URL expiration time in seconds (default: 1 hour)

        Returns:
            Presigned URL string
        """
        from datetime import timedelta

        # Parse S3 URI: s3://bucket/path
        if not artifact_uri.startswith("s3://"):
            raise ValueError(f"Invalid S3 URI: {artifact_uri}")

        parts = artifact_uri[5:].split("/", 1)  # Remove "s3://" and split
        if len(parts) != 2:
            raise ValueError(f"Invalid S3 URI format: {artifact_uri}")

        bucket_name, object_name = parts

        try:
            url = self.client.presigned_get_object(
                bucket_name,
                object_name,
                expires=timedelta(seconds=expires_seconds)
            )
            return url
        except S3Error as e:
            raise Exception(f"Failed to generate presigned URL: {e}")
