"""
Autonomous Agent Entrypoint (v19-fastpath).

Launches a fully autonomous specialist agent pod that:
- Consumes work from Redis Streams discovery queues
- Uses LLM + Playwright browser as primary attack vector
- Executes CLI tools in-process via LocalExecutor (~2ms overhead)
- Publishes discoveries back to queues for other specialists
- Reports findings directly to the control plane API

v19-fastpath: CTF fast path — reduced jitter, timing instrumentation.

Usage: python -m apps.unified_agent.autonomous_entrypoint
Env vars:
  RUN_ID                      - Required. The run to operate on.
  AGENT_SPECIALTY             - Specialty name (default: crawl_specialist)
  AGENT_MODE                  - Should be "autonomous"
  REDIS_URL                   - Redis URL for discovery queues
  CONTROL_PLANE_INTERNAL_URL  - API base URL
  INTERNAL_SERVICE_TOKEN      - Auth token for internal API calls
"""
import asyncio
import logging
import os
import random
import sys
import time

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("autonomous_agent")


def _is_ctf_run() -> bool:
    """Check if this is a CTF/benchmark run that should use fast-path settings."""
    run_profile = os.getenv("RUN_PROFILE", "").upper()
    engagement = os.getenv("ENGAGEMENT_PROFILE", "").upper()
    return run_profile in ("CTF_HUNTER", "CTF_EXPLOIT", "CTF_EXHAUSTIVE", "CTF_FLAG", "CTF") or \
        engagement in ("CTF_EXPLOIT", "CTF_FLAG")


async def main():
    """Main entry point for autonomous specialist agent."""
    t_start = time.monotonic()

    run_id = os.environ.get("RUN_ID")
    if not run_id:
        logger.error("RUN_ID environment variable is required")
        sys.exit(1)

    specialty_name = os.getenv("AGENT_SPECIALTY", "crawl_specialist")
    redis_url = os.getenv("REDIS_URL", "")
    api_url = os.getenv(
        "CONTROL_PLANE_INTERNAL_URL",
        "http://vext-api.vext.svc.cluster.local:8000",
    )

    is_ctf = _is_ctf_run()
    logger.info("Starting autonomous agent for run %s (specialty=%s, ctf=%s)",
                run_id, specialty_name, is_ctf)

    # === Anti-detection: Startup jitter ===
    # CTF/benchmark runs: minimal jitter (no WAF on Docker CTF containers).
    # Bug bounty runs: stagger to prevent thundering herd on target WAFs.
    agent_index = int(os.getenv("AGENT_INDEX", "0"))
    is_auth_setup = (
        specialty_name == "auth_login"
        or os.getenv("AGENT_PIPELINE_STAGE", "").upper() == "AUTH_SETUP"
    )
    if is_auth_setup:
        jitter_sec = random.uniform(0, 3)
    elif is_ctf:
        # CTF fast path: minimal jitter — no WAFs, no need to stagger
        jitter_sec = random.uniform(0, 3)
    else:
        jitter_sec = min(30, agent_index * 3 + random.uniform(0, 10))
    if jitter_sec > 0:
        logger.info("TIMING: jitter=%.1fs (index=%d, ctf=%s)", jitter_sec, agent_index, is_ctf)
        time.sleep(jitter_sec)

    t_after_jitter = time.monotonic()
    logger.info("TIMING: jitter_phase=%.1fs", t_after_jitter - t_start)

    # Fetch run scope from control plane API
    scope = {}
    try:
        from apps.clients.control_plane_client import ControlPlaneClient

        client = ControlPlaneClient(base_url=api_url)
        run_data = client.get_run(run_id)
        scope = run_data.get("scope") or {}
        # Extract objective for agent prompt injection (CVE-Bench, XBOW, etc.)
        run_objective = run_data.get("objective") or ""
        if run_objective:
            os.environ["RUN_OBJECTIVE"] = run_objective
            logger.info("Run objective loaded: %s", run_objective[:200])
        if not scope:
            # Fallback: try env var (orchestrator passes RUN_SCOPE)
            scope_env = os.getenv("RUN_SCOPE", "")
            if scope_env:
                import json
                try:
                    scope = json.loads(scope_env)
                    logger.info("Loaded scope from RUN_SCOPE env var")
                except Exception:
                    pass
        if not scope:
            logger.warning("Run %s has no scope — agent will have no target constraints", run_id)
        else:
            # Extract domains for logging (handle all formats including targets array)
            scope_domains = list(scope.get("allowed_domains", scope.get("domains", [])))
            for t in scope.get("targets", []):
                if isinstance(t, dict) and t.get("value"):
                    scope_domains.append(t["value"])
            start_url = scope.get("start_url", scope.get("target_url", ""))
            logger.info("Scope domains: %s, start_url: %s", scope_domains, start_url)
    except Exception as e:
        logger.error("Failed to fetch run scope: %s", e)
        logger.info("Continuing with empty scope — agent will derive target from environment")

    t_after_scope = time.monotonic()
    logger.info("TIMING: scope_fetch=%.1fs", t_after_scope - t_after_jitter)

    # Create LLM provider — routes through VEXT_LLM_PROVIDER env var.
    # "cipher" (default) → self-hosted CIPHER vLLM with Bedrock fallback
    # "bedrock" → direct Bedrock (Claude models)
    # "alloy" → multi-model Bedrock rotation (legacy)
    from apps.llm.provider_factory import LLMProviderFactory

    _provider = os.getenv("VEXT_LLM_PROVIDER", "cipher").lower()

    _opus_specialties = {"sast_analyst"}
    if specialty_name in _opus_specialties and _provider in ("bedrock", "alloy"):
        # SAST agents use pure Bedrock Opus for deep code analysis — no alloy rotation.
        os.environ["VEXT_LLM_PROVIDER"] = "bedrock"
        os.environ["BEDROCK_MODEL_ID"] = os.getenv(
            "SAST_BEDROCK_MODEL_ID", "us.anthropic.claude-opus-4-6"
        )
        logger.info("SAST agent: pure Bedrock Opus (deep code analysis)")
    elif specialty_name in _opus_specialties and _provider == "cipher":
        # SAST agents on CIPHER — route through ModelRouter (CIPHER has Bedrock fallback built in)
        logger.info("SAST agent: CIPHER provider (Bedrock fallback built-in)")

    # v93: VEXT_BRAIN_MODEL override — forces consistent model for agent reasoning.
    _brain_model = os.getenv("VEXT_BRAIN_MODEL", "").strip()
    if _brain_model and os.getenv("VEXT_LLM_PROVIDER") == "alloy":
        # Override alloy with pure bedrock for consistent reasoning
        os.environ["VEXT_LLM_PROVIDER"] = "bedrock"
        _model_map = {
            "claude-sonnet": "us.anthropic.claude-sonnet-4-6",
            "claude-sonnet-4-6": "us.anthropic.claude-sonnet-4-6",
            "claude-opus": "us.anthropic.claude-opus-4-6",
            "claude-opus-4-6": "us.anthropic.claude-opus-4-6",
        }
        _bedrock_model = _model_map.get(_brain_model, _brain_model)
        os.environ["BEDROCK_MODEL_ID"] = _bedrock_model
        logger.info(
            "BRAIN MODEL OVERRIDE: Alloy → pure Bedrock (%s) for consistent reasoning chain",
            _bedrock_model,
        )

    llm = LLMProviderFactory.create()
    logger.info("LLM provider: %s (provider=%s, model=%s)",
                type(llm).__name__,
                os.getenv("VEXT_LLM_PROVIDER", "cipher"),
                os.getenv("CIPHER_MODEL", os.getenv("BEDROCK_MODEL_ID", "unknown")))

    t_after_llm = time.monotonic()
    logger.info("TIMING: llm_init=%.1fs", t_after_llm - t_after_scope)

    # Create and run the autonomous specialist agent
    from apps.unified_agent.autonomous_agent import AutonomousHybridAgent

    agent = AutonomousHybridAgent(
        program_id=run_id,
        scope=scope,
        llm_provider=llm,
        specialty_name=specialty_name,
        run_id=run_id,
        api_base_url=api_url,
        redis_url=redis_url,
    )

    t_after_init = time.monotonic()
    logger.info("TIMING: agent_init=%.1fs, total_startup=%.1fs",
                t_after_init - t_after_llm, t_after_init - t_start)
    logger.info("Agent %s initialized (specialty=%s), entering autonomous loop",
               agent.agent_id, specialty_name)
    await agent.run_forever()


if __name__ == "__main__":
    asyncio.run(main())
