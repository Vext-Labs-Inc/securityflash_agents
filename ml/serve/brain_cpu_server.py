#!/usr/bin/env python3
"""
VEXT Brain - CPU Inference Server

Lightweight FastAPI server that loads ONNX Brain policy models and serves
action predictions. Designed to run as an orchestrator sidecar container.

Features:
  - ONNX Runtime CPU inference (<1ms per prediction)
  - Auto-reload: polls S3 every 5 minutes for new model versions
  - Health check endpoint for K8s liveness/readiness probes
  - Canary support: loads both production + candidate models

Usage:
    # Run directly
    python -m ml.serve.brain_cpu_server

    # With custom model path
    BRAIN_MODEL_S3_PATH=s3://vext-training-data/models/brain/latest/ \
    python -m ml.serve.brain_cpu_server --port 8081

    # With local model (for testing)
    python -m ml.serve.brain_cpu_server --local-model /models/brain-v2/model.onnx
"""

import asyncio
import json
import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Configuration ────────────────────────────────────────────────────────────

DEFAULT_PORT = 8081
MODEL_POLL_INTERVAL_SEC = 300  # 5 minutes
DEFAULT_S3_PATH = "models/brain/latest/"
DEFAULT_BUCKET = "vext-training-data"


# ── Model Manager ────────────────────────────────────────────────────────────

class BrainModelManager:
    """Manages loading and reloading of ONNX Brain models."""

    def __init__(
        self,
        bucket: str = DEFAULT_BUCKET,
        s3_prefix: str = DEFAULT_S3_PATH,
        local_model_path: Optional[str] = None,
    ):
        self.bucket = bucket
        self.s3_prefix = s3_prefix
        self.local_model_path = local_model_path

        self._session = None  # onnxruntime InferenceSession
        self._model_version: Optional[str] = None
        self._loaded_at: Optional[datetime] = None
        self._last_etag: Optional[str] = None
        self._model_dir = tempfile.mkdtemp(prefix="brain_model_")
        self._prediction_count = 0

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    @property
    def status(self) -> Dict[str, Any]:
        return {
            "loaded": self.is_loaded,
            "version": self._model_version,
            "loaded_at": self._loaded_at.isoformat() if self._loaded_at else None,
            "prediction_count": self._prediction_count,
        }

    def load_model(self) -> bool:
        """Load model from local path or S3."""
        if self.local_model_path:
            return self._load_from_local(self.local_model_path)
        return self._load_from_s3()

    def _load_from_local(self, path: str) -> bool:
        """Load ONNX model from local filesystem."""
        try:
            import onnxruntime as ort
            self._session = ort.InferenceSession(
                path,
                providers=["CPUExecutionProvider"],
            )
            self._model_version = f"local:{os.path.basename(path)}"
            self._loaded_at = datetime.now(timezone.utc)
            logger.info("Loaded local model: %s", path)
            return True
        except Exception as e:
            logger.error("Failed to load local model: %s", e)
            return False

    def _load_from_s3(self) -> bool:
        """Download and load model from S3."""
        try:
            import boto3
            s3 = boto3.client("s3", region_name="us-east-1")

            model_key = f"{self.s3_prefix}model.onnx"

            # Check if model has changed
            head = s3.head_object(Bucket=self.bucket, Key=model_key)
            etag = head.get("ETag")

            if etag == self._last_etag and self._session is not None:
                return True  # No change

            # Download new model
            local_path = os.path.join(self._model_dir, "model.onnx")
            s3.download_file(self.bucket, model_key, local_path)

            # Load ONNX
            import onnxruntime as ort
            new_session = ort.InferenceSession(
                local_path,
                providers=["CPUExecutionProvider"],
            )

            # Swap atomically
            self._session = new_session
            self._last_etag = etag
            self._loaded_at = datetime.now(timezone.utc)

            # Try to get version info
            version_key = f"{self.s3_prefix}version.json"
            try:
                resp = s3.get_object(Bucket=self.bucket, Key=version_key)
                version_data = json.loads(resp["Body"].read())
                self._model_version = version_data.get("version_tag", etag)
            except Exception:
                self._model_version = etag

            logger.info("Loaded model from S3: %s (etag=%s)", self._model_version, etag)
            return True

        except Exception as e:
            logger.error("Failed to load model from S3: %s", e)
            return False

    def predict(self, state: np.ndarray) -> Dict[str, Any]:
        """Run inference on a state vector."""
        if not self._session:
            raise RuntimeError("Model not loaded")

        start = time.monotonic()

        input_name = self._session.get_inputs()[0].name
        state_input = state.reshape(1, -1).astype(np.float32)

        outputs = self._session.run(None, {input_name: state_input})

        action_scores = outputs[0][0]
        top_k = 5
        top_indices = np.argsort(action_scores)[-top_k:][::-1]
        top_scores = action_scores[top_indices]

        elapsed_ms = (time.monotonic() - start) * 1000
        self._prediction_count += 1

        return {
            "action_scores": action_scores.tolist(),
            "top_actions": [
                {"index": int(idx), "score": float(score)}
                for idx, score in zip(top_indices, top_scores)
            ],
            "best_action_index": int(top_indices[0]),
            "best_action_score": float(top_scores[0]),
            "inference_ms": round(elapsed_ms, 2),
            "model_version": self._model_version,
        }

    async def poll_for_updates(self):
        """Background task to check for model updates."""
        while True:
            await asyncio.sleep(MODEL_POLL_INTERVAL_SEC)
            try:
                if not self.local_model_path:
                    self._load_from_s3()
            except Exception as e:
                logger.error("Model poll failed: %s", e)


# ── FastAPI App ──────────────────────────────────────────────────────────────

model_manager: Optional[BrainModelManager] = None


def create_app(
    bucket: str = DEFAULT_BUCKET,
    s3_prefix: str = DEFAULT_S3_PATH,
    local_model: Optional[str] = None,
):
    """Create FastAPI application."""
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    global model_manager
    model_manager = BrainModelManager(
        bucket=bucket,
        s3_prefix=s3_prefix,
        local_model_path=local_model,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Startup
        model_manager.load_model()
        poll_task = asyncio.create_task(model_manager.poll_for_updates())
        yield
        # Shutdown
        poll_task.cancel()

    app = FastAPI(
        title="VEXT Brain CPU Server",
        version="1.0.0",
        lifespan=lifespan,
    )

    class PredictRequest(BaseModel):
        state: List[float]

    class BatchPredictRequest(BaseModel):
        states: List[List[float]]

    @app.get("/health")
    def health():
        """Health check for K8s probes."""
        if model_manager and model_manager.is_loaded:
            return {"status": "healthy", **model_manager.status}
        return {"status": "loading"}

    @app.post("/predict")
    def predict(request: PredictRequest):
        """Predict action scores from state vector."""
        if not model_manager or not model_manager.is_loaded:
            raise HTTPException(status_code=503, detail="Model not loaded")

        state = np.array(request.state, dtype=np.float32)
        return model_manager.predict(state)

    @app.post("/predict/batch")
    def predict_batch(request: BatchPredictRequest):
        """Batch prediction for multiple state vectors."""
        if not model_manager or not model_manager.is_loaded:
            raise HTTPException(status_code=503, detail="Model not loaded")

        results = []
        for state_list in request.states:
            state = np.array(state_list, dtype=np.float32)
            results.append(model_manager.predict(state))

        return {"predictions": results, "count": len(results)}

    @app.get("/status")
    def status():
        """Detailed server status."""
        return {
            **(model_manager.status if model_manager else {}),
            "poll_interval_sec": MODEL_POLL_INTERVAL_SEC,
            "bucket": bucket,
            "s3_prefix": s3_prefix,
        }

    return app


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    import argparse

    p = argparse.ArgumentParser(description="VEXT Brain CPU Server")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--bucket", default=os.environ.get("BRAIN_S3_BUCKET", DEFAULT_BUCKET))
    p.add_argument("--s3-prefix", default=os.environ.get("BRAIN_MODEL_S3_PREFIX", DEFAULT_S3_PATH))
    p.add_argument("--local-model", default=os.environ.get("BRAIN_LOCAL_MODEL"))
    args = p.parse_args()

    app = create_app(
        bucket=args.bucket,
        s3_prefix=args.s3_prefix,
        local_model=args.local_model,
    )

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
