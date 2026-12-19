"""
VEXT Brain - Model Registry (#95)

Versioned model management for all VEXT Brain ML models.
Tracks model versions, metadata, performance metrics, and
enables promotion/rollback of deployed models.

Integrates with: policy_inference.py — loads models by version tag.
Also used by: ml/deploy/ — promotion pipeline.

Usage:
    registry = ModelRegistry(base_path="/models/vext-brain-v1")
    registry.register("operator_v3", "operator.onnx", metrics={"acc": 0.85})
    model_path = registry.get_model_path("operator", version="latest")
    registry.promote("operator_v3", stage="production")
"""

import json
import logging
import os
import shutil
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, List, Optional, Any

logger = logging.getLogger(__name__)


@dataclass
class ModelVersion:
    """Metadata for a registered model version."""
    name: str                   # e.g., "operator_v3"
    model_type: str             # e.g., "operator", "strategist", "gnn"
    file_path: str              # path to model file
    version: int                # auto-incrementing version number
    stage: str = "staging"      # staging, production, archived
    metrics: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    promoted_at: str = ""
    file_size_bytes: int = 0


class ModelRegistry:
    """
    File-based model registry for VEXT Brain models.

    Models are stored in a base directory with versioned subdirectories.
    A registry.json file tracks all registered versions and their metadata.

    Directory structure:
        base_path/
        ├── registry.json
        ├── operator/
        │   ├── v1/
        │   │   └── model.onnx
        │   ├── v2/
        │   │   └── model.onnx
        │   └── latest -> v2/
        ├── strategist/
        │   └── ...
        └── gnn/
            └── ...
    """

    def __init__(self, base_path: str = "/models/vext-brain-v1"):
        self.base_path = base_path
        self._registry_path = os.path.join(base_path, "registry.json")
        self._versions: Dict[str, ModelVersion] = {}
        self._load_registry()

    def _load_registry(self):
        """Load registry from disk, falling back to S3."""
        if os.path.exists(self._registry_path):
            with open(self._registry_path, "r") as f:
                data = json.load(f)
            for name, v_data in data.get("versions", {}).items():
                self._versions[name] = ModelVersion(**v_data)
            logger.info(f"Loaded registry: {len(self._versions)} versions")
        else:
            self._load_from_s3()

    def _save_registry(self):
        """Persist registry to disk and optionally to S3."""
        os.makedirs(self.base_path, exist_ok=True)
        data = {
            "versions": {k: asdict(v) for k, v in self._versions.items()},
            "updated_at": datetime.utcnow().isoformat(),
        }
        with open(self._registry_path, "w") as f:
            json.dump(data, f, indent=2)

        # Sync to S3 for cross-job sharing
        self._save_to_s3(data)

    def _save_to_s3(self, data: dict):
        """Upload registry to S3 (best-effort)."""
        s3_bucket = os.environ.get("BRAIN_S3_BUCKET", "vext-training-data")
        s3_key = "models/registry.json"
        try:
            import boto3
            s3 = boto3.client("s3", region_name="us-east-1")
            s3.put_object(
                Bucket=s3_bucket,
                Key=s3_key,
                Body=json.dumps(data, indent=2),
                ContentType="application/json",
            )
            logger.debug("Registry synced to s3://%s/%s", s3_bucket, s3_key)
        except Exception as e:
            logger.debug("S3 registry sync skipped: %s", e)

    def _load_from_s3(self):
        """Try to load registry from S3 if local file doesn't exist."""
        if os.path.exists(self._registry_path):
            return  # Local takes precedence

        s3_bucket = os.environ.get("BRAIN_S3_BUCKET", "vext-training-data")
        s3_key = "models/registry.json"
        try:
            import boto3
            s3 = boto3.client("s3", region_name="us-east-1")
            resp = s3.get_object(Bucket=s3_bucket, Key=s3_key)
            data = json.loads(resp["Body"].read())
            for name, v_data in data.get("versions", {}).items():
                self._versions[name] = ModelVersion(**v_data)
            logger.info("Loaded registry from S3: %d versions", len(self._versions))
        except Exception as e:
            logger.debug("S3 registry load skipped: %s", e)

    def register(
        self,
        name: str,
        source_path: str,
        model_type: Optional[str] = None,
        metrics: Optional[Dict[str, float]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        copy_file: bool = True,
    ) -> ModelVersion:
        """
        Register a new model version.

        Args:
            name: Unique version name (e.g., "operator_v3").
            source_path: Path to the model file.
            model_type: Model category. Inferred from name if not provided.
            metrics: Performance metrics (e.g., {"accuracy": 0.85}).
            metadata: Additional metadata (training config, etc.).
            copy_file: Whether to copy the file into the registry.

        Returns:
            Registered ModelVersion.
        """
        if model_type is None:
            model_type = name.rsplit("_", 1)[0] if "_" in name else name

        # Auto-increment version
        existing = [
            v.version for v in self._versions.values()
            if v.model_type == model_type
        ]
        version = max(existing, default=0) + 1

        # Destination path
        dest_dir = os.path.join(self.base_path, model_type, f"v{version}")
        os.makedirs(dest_dir, exist_ok=True)

        filename = os.path.basename(source_path)
        dest_path = os.path.join(dest_dir, filename)

        if copy_file and os.path.exists(source_path):
            shutil.copy2(source_path, dest_path)
            file_size = os.path.getsize(dest_path)
        else:
            dest_path = source_path
            file_size = os.path.getsize(source_path) if os.path.exists(source_path) else 0

        mv = ModelVersion(
            name=name,
            model_type=model_type,
            file_path=dest_path,
            version=version,
            stage="staging",
            metrics=metrics or {},
            metadata=metadata or {},
            created_at=datetime.utcnow().isoformat(),
            file_size_bytes=file_size,
        )

        self._versions[name] = mv
        self._save_registry()

        logger.info(
            f"Registered model: {name} (type={model_type}, v{version}, "
            f"{file_size / 1024:.1f}KB)"
        )
        return mv

    def get_model_path(
        self, model_type: str, version: str = "latest", stage: str = "production"
    ) -> Optional[str]:
        """
        Get path to a model file.

        Args:
            model_type: Model category (e.g., "operator").
            version: "latest" or specific version name.
            stage: Filter by stage ("production", "staging", "any").

        Returns:
            File path, or None if not found.
        """
        candidates = [
            v for v in self._versions.values()
            if v.model_type == model_type
            and (stage == "any" or v.stage == stage)
        ]

        if not candidates:
            # Fall back to any stage
            candidates = [
                v for v in self._versions.values()
                if v.model_type == model_type
            ]

        if not candidates:
            return None

        if version == "latest":
            best = max(candidates, key=lambda v: v.version)
        else:
            matching = [v for v in candidates if v.name == version]
            best = matching[0] if matching else None

        return best.file_path if best else None

    def promote(self, name: str, stage: str = "production"):
        """
        Promote a model version to a stage.

        Automatically demotes any existing model of the same type
        in the target stage to "archived".
        """
        if name not in self._versions:
            raise ValueError(f"Model {name} not found")

        model = self._versions[name]

        # Demote current holder of this stage+type
        for v in self._versions.values():
            if v.model_type == model.model_type and v.stage == stage and v.name != name:
                v.stage = "archived"

        model.stage = stage
        model.promoted_at = datetime.utcnow().isoformat()
        self._save_registry()
        logger.info(f"Promoted {name} to {stage}")

    def rollback(self, model_type: str) -> Optional[str]:
        """
        Roll back to the previous production version.

        Returns:
            Name of the restored version, or None.
        """
        candidates = sorted(
            [v for v in self._versions.values()
             if v.model_type == model_type and v.stage in ("production", "archived")],
            key=lambda v: v.version,
            reverse=True,
        )

        if len(candidates) < 2:
            logger.warning(f"No previous version to roll back to for {model_type}")
            return None

        # Current production → archived
        current = candidates[0]
        current.stage = "archived"

        # Previous → production
        previous = candidates[1]
        previous.stage = "production"
        previous.promoted_at = datetime.utcnow().isoformat()

        self._save_registry()
        logger.info(f"Rolled back {model_type}: {current.name} → {previous.name}")
        return previous.name

    def list_models(self, model_type: Optional[str] = None) -> List[ModelVersion]:
        """List all registered model versions."""
        models = list(self._versions.values())
        if model_type:
            models = [m for m in models if m.model_type == model_type]
        return sorted(models, key=lambda m: (m.model_type, m.version))

    def get_production_models(self) -> Dict[str, ModelVersion]:
        """Get current production model for each type."""
        result = {}
        for v in self._versions.values():
            if v.stage == "production":
                result[v.model_type] = v
        return result
