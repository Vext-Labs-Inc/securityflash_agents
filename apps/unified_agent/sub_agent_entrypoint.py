"""
Sub-Agent Entrypoint — lightweight pod entrypoint for dynamically spawned sub-agents.

Sub-agents are short-lived (5-10 min), focused agents spawned by parent agents
for specific deep-dive tasks (verification, data extraction, schema mapping, etc.).

Key differences from autonomous_entrypoint.py:
- No startup jitter (sub-agents are spawned on-demand, not in a batch)
- No discovery queue consumption (single focused task)
- Reads context from Redis (not env vars — context can be large)
- Hard timeout enforced via asyncio.wait_for()
- Publishes result to Redis Stream, then exits

Usage: python -m apps.unified_agent.sub_agent_entrypoint
Env vars:
  RUN_ID                      - Required
  SUB_AGENT_ID                - Unique ID for this sub-agent instance
  AGENT_SPECIALTY             - Sub-specialty name (e.g., "sqli_differential_verifier")
  SUB_AGENT_CONTEXT_REF       - Redis key where parent stored the task context
  SUB_AGENT_TIMEOUT_MINUTES   - Hard timeout (default: 10)
  REDIS_URL                   - Redis URL
  CONTROL_PLANE_INTERNAL_URL  - API base URL
  INTERNAL_SERVICE_TOKEN      - Auth token
"""
import asyncio
import json
import logging
import os
import sys
import time
import traceback

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("sub_agent")


def _get_redis_client():
    """Create Redis client from REDIS_URL."""
    redis_url = os.getenv("REDIS_URL", "")
    if not redis_url:
        return None
    try:
        import redis
        return redis.Redis.from_url(redis_url, decode_responses=True)
    except Exception as e:
        logger.error("Failed to create Redis client: %s", e)
        return None


def _load_context(r, context_ref: str) -> dict:
    """Load task context from Redis."""
    if not r or not context_ref:
        return {}
    try:
        raw = r.get(context_ref)
        if raw:
            return json.loads(raw)
    except Exception as e:
        logger.error("Failed to load context from %s: %s", context_ref, e)
    return {}


def _publish_result(r, run_id: str, sub_agent_id: str, result: dict):
    """Publish result to the sub-agent's Redis Stream."""
    if not r:
        return
    stream_key = f"sub:{run_id}:{sub_agent_id}"
    try:
        r.xadd(stream_key, {
            "type": "RESULT",
            "data": json.dumps(result, default=str),
        })
        # Set TTL on the stream (30 min — enough for parent to read)
        r.expire(stream_key, 1800)
        logger.info("Published result to %s", stream_key)
    except Exception as e:
        logger.error("Failed to publish result: %s", e)


def _publish_error(r, run_id: str, sub_agent_id: str, error: str):
    """Publish error to the sub-agent's Redis Stream."""
    if not r:
        return
    stream_key = f"sub:{run_id}:{sub_agent_id}"
    try:
        r.xadd(stream_key, {
            "type": "ERROR",
            "data": json.dumps({"error": error}, default=str),
        })
        r.expire(stream_key, 1800)
    except Exception as e:
        logger.error("Failed to publish error: %s", e)


def _decrement_active_count(r, run_id: str):
    """Decrement the active sub-agent counter."""
    if not r:
        return
    try:
        key = f"sub_budget:{run_id}:active_count"
        val = r.decr(key)
        if val < 0:
            r.set(key, 0)
    except Exception as e:
        logger.debug("Failed to decrement active count: %s", e)


async def main():
    t_start = time.monotonic()

    run_id = os.environ.get("RUN_ID")
    sub_agent_id = os.environ.get("SUB_AGENT_ID")
    subspecialty_name = os.getenv("AGENT_SPECIALTY", "")
    context_ref = os.getenv("SUB_AGENT_CONTEXT_REF", "")
    timeout_minutes = int(os.getenv("SUB_AGENT_TIMEOUT_MINUTES", "10"))

    if not run_id or not sub_agent_id or not subspecialty_name:
        logger.error("Missing required env vars: RUN_ID=%s, SUB_AGENT_ID=%s, AGENT_SPECIALTY=%s",
                      run_id, sub_agent_id, subspecialty_name)
        sys.exit(1)

    logger.info("Sub-agent starting: run=%s, id=%s, specialty=%s, timeout=%dmin",
                run_id, sub_agent_id, subspecialty_name, timeout_minutes)

    # Load subspecialty definition
    from apps.unified_agent.subspecialties import SUBSPECIALTY_REGISTRY
    spec = SUBSPECIALTY_REGISTRY.get(subspecialty_name)
    if not spec:
        logger.error("Unknown subspecialty: %s", subspecialty_name)
        sys.exit(1)

    # Redis client
    r = _get_redis_client()

    # Load context from Redis
    context = _load_context(r, context_ref)
    if not context:
        logger.warning("No context loaded from %s — sub-agent may have limited information", context_ref)

    # Extract scope from context (inherited from parent)
    scope = context.get("scope", {})

    # Create LLM provider
    # v93l: Apply VEXT_BRAIN_MODEL override
    _brain_model = os.getenv("VEXT_BRAIN_MODEL", "").strip()
    if _brain_model and os.getenv("VEXT_LLM_PROVIDER") == "alloy":
        os.environ["VEXT_LLM_PROVIDER"] = "bedrock"
        _model_map = {
            "claude-sonnet": "us.anthropic.claude-sonnet-4-6",
            "claude-sonnet-4-6": "us.anthropic.claude-sonnet-4-6",
            "claude-opus": "us.anthropic.claude-opus-4-6",
            "claude-opus-4-6": "us.anthropic.claude-opus-4-6",
        }
        os.environ["BEDROCK_MODEL_ID"] = _model_map.get(_brain_model, _brain_model)
        logger.info("BRAIN MODEL: %s → Bedrock %s", _brain_model, os.environ["BEDROCK_MODEL_ID"])

    from apps.llm.provider_factory import LLMProviderFactory
    llm = LLMProviderFactory.create()

    t_after_init = time.monotonic()
    logger.info("TIMING: init=%.1fs", t_after_init - t_start)

    # Create sub-agent
    from apps.unified_agent.sub_agent import SubAgent
    agent = SubAgent(
        run_id=run_id,
        sub_agent_id=sub_agent_id,
        spec=spec,
        context=context,
        scope=scope,
        llm_provider=llm,
        api_base_url=os.getenv(
            "CONTROL_PLANE_INTERNAL_URL",
            "http://vext-api.vext.svc.cluster.local:8000",
        ),
        redis_url=os.getenv("REDIS_URL", ""),
    )

    try:
        result = await asyncio.wait_for(
            agent.execute(),
            timeout=timeout_minutes * 60,
        )
        logger.info("Sub-agent completed: verdict=%s, confidence=%s",
                     result.get("verdict", "N/A"), result.get("confidence", "N/A"))
        _publish_result(r, run_id, sub_agent_id, result)
    except asyncio.TimeoutError:
        logger.warning("Sub-agent timed out after %d minutes", timeout_minutes)
        _publish_error(r, run_id, sub_agent_id, f"timeout after {timeout_minutes} minutes")
    except Exception as e:
        logger.error("Sub-agent failed: %s\n%s", e, traceback.format_exc())
        _publish_error(r, run_id, sub_agent_id, str(e))
    finally:
        _decrement_active_count(r, run_id)
        elapsed = time.monotonic() - t_start
        logger.info("Sub-agent exiting after %.1fs", elapsed)


if __name__ == "__main__":
    asyncio.run(main())
