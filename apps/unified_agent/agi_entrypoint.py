"""
AGI Agent Entrypoint
====================

Drop-in replacement for autonomous_entrypoint.py that runs the unified AGI
loop (Vision + Brain v4 + Cipher + Best-of-N + CoVe + RAG + learning flywheel)
instead of the original AutonomousHybridAgent loop.

Env vars (same as autonomous_entrypoint.py, extended):
  RUN_ID                      - Required. The run to operate on.
  AGENT_SPECIALTY             - Specialty name (default: agi_unified)
  AGENT_MODE                  - Should be "autonomous" or "agi"
  AGENT_INDEX                 - Pod index within the swarm (default: 0)
  REDIS_URL                   - Redis URL for discovery queues and stop signals
  CONTROL_PLANE_INTERNAL_URL  - API base URL
  INTERNAL_SERVICE_TOKEN      - Auth token for internal API calls
  DATABASE_URL                - PostgreSQL connection string (for RAG)
  S3_TRAINING_BUCKET          - S3 bucket for training data (default: vext-training-data)

AGI-specific env vars:
  AGI_BRAIN_URL               - Brain v4 sidecar URL (default: http://localhost:8081)
  AGI_VISION_URL              - Vision sidecar URL   (default: http://localhost:8082)
  AGI_VLLM_URL                - Cipher vLLM URL      (default: http://localhost:8083)
  AGI_VLLM_MODEL              - Cipher model ID      (default: vext/cipher-32b)
  AGI_MAX_ITERATIONS          - Max loop iterations  (default: 500)
  AGI_BON_N                   - Best-of-N candidates (default: 5)
  AGI_BRAIN_CONFIDENCE        - Fast-path threshold  (default: 0.9)
  VEXT_LLM_PROVIDER           - bedrock | alloy | openai (controls Cipher fallback)
  BEDROCK_MODEL_ID            - Override Bedrock model (default: us.anthropic.claude-sonnet-4-6)

Usage:
  python -m apps.unified_agent.agi_entrypoint

K8s job structure: identical to autonomous_entrypoint — same pod spec, same
RBAC, same service account. Only AGENT_MODE env var differentiates this pod
from the legacy autonomous agent pods.
"""

import asyncio
import json
import logging
import os
import random
import sys
import time
from uuid import uuid4

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("agi_agent")


def _is_ctf_run() -> bool:
    run_profile = os.getenv("RUN_PROFILE", "").upper()
    engagement = os.getenv("ENGAGEMENT_PROFILE", "").upper()
    return (
        run_profile in ("CTF_HUNTER", "CTF_EXPLOIT", "CTF_EXHAUSTIVE", "CTF_FLAG", "CTF")
        or engagement in ("CTF_EXPLOIT", "CTF_FLAG")
    )


def _resolve_llm_config() -> dict:
    """
    Resolve LLM configuration based on VEXT_LLM_PROVIDER env var.

    Returns dict with keys:
        provider: "cipher" or "bedrock"
        cipher_model: CIPHER model name (when provider=cipher)
        cipher_url: CIPHER vLLM URL (when provider=cipher)
        bedrock_model_id: Bedrock model ID (fallback, or when provider=bedrock)
        bedrock_region: AWS region for Bedrock
    """
    provider = os.getenv("VEXT_LLM_PROVIDER", "cipher").lower()

    # CIPHER config
    cipher_model = os.getenv("CIPHER_MODEL", "cipher-v100")
    cipher_url = os.getenv("CIPHER_VLLM_URL", "http://cipher-vllm.vext.svc.cluster.local:8000/v1")

    # Bedrock fallback config (always resolved for fallback path)
    bedrock_model = os.getenv("BEDROCK_MODEL_ID", "").strip()
    if not bedrock_model:
        brain_model = os.getenv("VEXT_BRAIN_MODEL", "").strip()
        _model_map = {
            "claude-sonnet": "us.anthropic.claude-sonnet-4-6",
            "claude-sonnet-4-6": "us.anthropic.claude-sonnet-4-6",
            "claude-opus": "us.anthropic.claude-opus-4-6",
            "claude-opus-4-6": "us.anthropic.claude-opus-4-6",
        }
        if brain_model in _model_map:
            bedrock_model = _model_map[brain_model]
        else:
            specialty = os.getenv("AGENT_SPECIALTY", "")
            if specialty == "sast_analyst":
                bedrock_model = os.getenv("SAST_BEDROCK_MODEL_ID", "us.anthropic.claude-opus-4-6")
            else:
                bedrock_model = "us.anthropic.claude-sonnet-4-6"

    return {
        "provider": provider,
        "cipher_model": cipher_model,
        "cipher_url": cipher_url,
        "bedrock_model_id": bedrock_model,
        "bedrock_region": os.getenv("AWS_DEFAULT_REGION", "us-east-1"),
    }


def _resolve_bedrock_model() -> str:
    """Legacy helper — resolves Bedrock model ID for backward compatibility."""
    return _resolve_llm_config()["bedrock_model_id"]


async def main():
    t_start = time.monotonic()

    # ------------------------------------------------------------------
    # 1. Required env vars
    # ------------------------------------------------------------------
    run_id = os.environ.get("RUN_ID")
    if not run_id:
        logger.error("RUN_ID environment variable is required")
        sys.exit(1)

    agent_id = f"agi-{run_id[:8]}-{uuid4().hex[:6]}"
    specialty = os.getenv("AGENT_SPECIALTY", "agi_unified")
    agent_index = int(os.getenv("AGENT_INDEX", "0"))
    is_ctf = _is_ctf_run()

    logger.info(
        "Starting AGI agent: run_id=%s agent_id=%s specialty=%s ctf=%s",
        run_id, agent_id, specialty, is_ctf,
    )

    # ------------------------------------------------------------------
    # 2. Anti-detection startup jitter (same logic as autonomous_entrypoint)
    # ------------------------------------------------------------------
    is_auth_setup = (
        specialty == "auth_login"
        or os.getenv("AGENT_PIPELINE_STAGE", "").upper() == "AUTH_SETUP"
    )
    if is_auth_setup or is_ctf:
        jitter_s = random.uniform(0, 3)
    else:
        jitter_s = min(30, agent_index * 3 + random.uniform(0, 10))

    if jitter_s > 0:
        logger.info("TIMING: jitter=%.1fs (index=%d ctf=%s)", jitter_s, agent_index, is_ctf)
        time.sleep(jitter_s)

    t_after_jitter = time.monotonic()
    logger.info("TIMING: jitter_phase=%.1fs", t_after_jitter - t_start)

    # ------------------------------------------------------------------
    # 3. Fetch run scope and metadata from control plane
    # ------------------------------------------------------------------
    api_url = os.getenv(
        "CONTROL_PLANE_INTERNAL_URL",
        "http://vext-api.vext.svc.cluster.local:8000",
    )
    scope: dict = {}
    run_objective: str = ""
    mission_brief: str = ""
    tech_stack: dict = {}
    customer_id: str = ""
    program_id: str = run_id

    try:
        from apps.clients.control_plane_client import ControlPlaneClient

        client = ControlPlaneClient(base_url=api_url)
        run_data = client.get_run(run_id)

        scope = run_data.get("scope") or {}
        run_objective = run_data.get("objective") or ""
        mission_brief = str(
            run_data.get("mission_brief")
            or os.getenv("AGENT_MISSION_BRIEF", "")
        )
        customer_id = str(run_data.get("customer_id") or "")
        program_id = str(run_data.get("project_id") or run_id)

        if run_objective:
            os.environ["RUN_OBJECTIVE"] = run_objective
            logger.info("Run objective: %s", run_objective[:200])

        # Fallback scope from env
        if not scope:
            scope_env = os.getenv("RUN_SCOPE", "")
            if scope_env:
                try:
                    scope = json.loads(scope_env)
                    logger.info("Loaded scope from RUN_SCOPE env var")
                except Exception:
                    pass

        if not scope:
            logger.warning("Run %s has no scope", run_id)
        else:
            allowed = scope.get("allowed_domains", scope.get("domains", []))
            start_url = scope.get("start_url", scope.get("target_url", ""))
            logger.info("Scope: domains=%s start_url=%s", allowed, start_url)

    except Exception as exc:
        logger.error("Failed to fetch run metadata: %s — continuing with env fallback", exc)

    t_after_scope = time.monotonic()
    logger.info("TIMING: scope_fetch=%.1fs", t_after_scope - t_after_jitter)

    # ------------------------------------------------------------------
    # 4. Build AGIAgentConfig
    # ------------------------------------------------------------------
    try:
        from apps.unified_agent.agi_loop import (
            AGIAgentConfig,
            AGISecurityAgent,
            LLMConfig,
            TargetConfig,
        )
    except ImportError as exc:
        logger.error(
            "Failed to import AGI loop components. Ensure agi_loop.py and its "
            "dependencies (httpx, boto3) are installed in the agent image. "
            "Error: %s",
            exc,
        )
        sys.exit(2)

    _llm_config = _resolve_llm_config()
    logger.info(
        "LLM config resolved: provider=%s, cipher_model=%s, bedrock_fallback=%s",
        _llm_config["provider"], _llm_config["cipher_model"], _llm_config["bedrock_model_id"],
    )

    llm_cfg = LLMConfig(
        vllm_url=os.getenv("AGI_VLLM_URL", "http://localhost:8083"),
        vllm_model=os.getenv("AGI_VLLM_MODEL", "vext/cipher-32b"),
        vllm_timeout_s=float(os.getenv("AGI_VLLM_TIMEOUT_S", "30")),
        cipher_model=_llm_config["cipher_model"],
        cipher_url=_llm_config["cipher_url"],
        bedrock_model_id=_llm_config["bedrock_model_id"],
        bedrock_region=_llm_config["bedrock_region"],
        temperature=float(os.getenv("AGI_TEMPERATURE", "0.3")),
        max_tokens=int(os.getenv("AGI_MAX_TOKENS", "2048")),
    )

    cfg = AGIAgentConfig(
        run_id=run_id,
        agent_id=agent_id,
        specialty=specialty,
        brain_url=os.getenv("AGI_BRAIN_URL", "http://localhost:8081"),
        vision_url=os.getenv("AGI_VISION_URL", "http://localhost:8082"),
        llm_config=llm_cfg,
        max_iterations=int(os.getenv("AGI_MAX_ITERATIONS", "500")),
        decision_interval_s=float(os.getenv("AGENT_DECISION_INTERVAL", "0.5")),
        brain_confidence_threshold=float(os.getenv("AGI_BRAIN_CONFIDENCE", "0.9")),
        bon_n=int(os.getenv("AGI_BON_N", "5")),
        curiosity_threshold=float(os.getenv("AGI_CURIOSITY_THRESHOLD", "0.7")),
        training_flush_interval=int(os.getenv("AGI_TRAINING_FLUSH_INTERVAL", "50")),
        db_url=os.getenv("DATABASE_URL", ""),
        redis_url=os.getenv("REDIS_URL", ""),
        api_base_url=api_url,
        internal_token=os.getenv("INTERNAL_SERVICE_TOKEN", ""),
        s3_training_bucket=os.getenv("S3_TRAINING_BUCKET", "vext-training-data"),
    )

    # ------------------------------------------------------------------
    # 5. Build TargetConfig from scope
    # ------------------------------------------------------------------
    start_url = (
        scope.get("start_url")
        or scope.get("target_url")
        or ""
    )
    # Also check targets array (new scope format)
    if not start_url:
        for t in scope.get("targets", []):
            if isinstance(t, dict) and t.get("value"):
                start_url = t["value"]
                break

    # Fall back to AGENT_START_URL env (set by orchestrator in some pipelines)
    if not start_url:
        start_url = os.getenv("AGENT_START_URL", "")

    target = TargetConfig(
        start_url=start_url,
        scope=scope,
        tech_stack=tech_stack,
        customer_id=customer_id,
        program_id=program_id,
        mission_brief=mission_brief,
        objective=run_objective,
    )

    t_after_config = time.monotonic()
    logger.info(
        "TIMING: config_build=%.1fs | start_url=%s",
        t_after_config - t_after_scope,
        start_url or "(none)",
    )

    # ------------------------------------------------------------------
    # 5b. Sidecar health checks (non-blocking, informational)
    # ------------------------------------------------------------------
    import httpx as _hx

    for sidecar_name, sidecar_url in [
        ("brain-v4", cfg.brain_url),
        ("vision", cfg.vision_url),
        ("cipher-vllm", cfg.llm_config.vllm_url),
    ]:
        try:
            with _hx.Client(timeout=2.0) as hc:
                r = hc.get(f"{sidecar_url}/health")
                if r.status_code == 200:
                    logger.info("Sidecar %s at %s is healthy", sidecar_name, sidecar_url)
                else:
                    logger.warning(
                        "Sidecar %s at %s returned status %d — will use fallback",
                        sidecar_name, sidecar_url, r.status_code,
                    )
        except Exception as exc:
            logger.warning(
                "Sidecar %s at %s is not reachable: %s — will use fallback",
                sidecar_name, sidecar_url, exc,
            )

    # ------------------------------------------------------------------
    # 6. Initialize AGI agent
    # ------------------------------------------------------------------
    agent = AGISecurityAgent(config=cfg)

    t_after_init = time.monotonic()
    logger.info(
        "TIMING: agent_init=%.1fs total_startup=%.1fs",
        t_after_init - t_after_config,
        t_after_init - t_start,
    )

    # ------------------------------------------------------------------
    # 7. Run the AGI loop
    # ------------------------------------------------------------------
    result = await agent.run(target)

    logger.info(
        "AGI agent finished: iterations=%d findings=%d training_samples=%d "
        "stop=%s elapsed=%.1fs",
        result.iterations,
        result.findings_submitted,
        result.training_samples_buffered,
        result.stop_reason,
        result.elapsed_s,
    )


if __name__ == "__main__":
    asyncio.run(main())
