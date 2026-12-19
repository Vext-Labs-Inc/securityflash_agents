"""Build environment variables for agent pods.

Pure-function extraction from SwarmManager._build_agent_env_vars().
No class state — everything comes from the run object, DB, and env vars.
"""
import json
import logging
import os
from typing import Any, Dict, Optional

from sqlalchemy import text as sa_text

logger = logging.getLogger(__name__)


def build_agent_env_vars(
    run,
    scope_policy=None,
    extra: Optional[Dict[str, str]] = None,
    db=None,
) -> Dict[str, str]:
    """Build environment variables for agent pods.

    Includes: run identity, LLM config, proxy/VPN routing, scope, engagement profile.
    """
    env_vars: Dict[str, str] = {
        "RUN_ID": str(run.id),
        "CONTROL_PLANE_INTERNAL_URL": os.getenv(
            "CONTROL_PLANE_INTERNAL_URL",
            "http://vext-api.vext.svc.cluster.local:8000",
        ),
        "CONTROL_PLANE_API_URL": os.getenv(
            "CONTROL_PLANE_INTERNAL_URL",
            "http://vext-api.vext.svc.cluster.local:8000",
        ),
        "INTERNAL_SERVICE_TOKEN": os.getenv("INTERNAL_SERVICE_TOKEN", ""),
        "PYTHONUNBUFFERED": "1",
    }

    # ── SCOPE DATA ──
    scope_data = getattr(run, "scope", None) or {}
    if not scope_data and run.scope_id and db:
        try:
            _row = db.execute(
                sa_text("SELECT scope_json FROM scopes WHERE id = :sid"),
                {"sid": str(run.scope_id)},
            ).fetchone()
            if _row:
                scope_data = _row[0] if isinstance(_row[0], dict) else json.loads(_row[0])
        except Exception as _e:
            logger.error("Failed to load scope: %s", _e)
    if scope_data:
        env_vars["RUN_SCOPE"] = json.dumps(scope_data)

    # ── CUSTOMER ID ──
    if db:
        try:
            row = db.execute(sa_text(
                "SELECT customer_id FROM projects WHERE id = :pid"
            ), {"pid": str(run.project_id)}).fetchone()
            cid = row[0] if row else None
            if cid:
                env_vars["CUSTOMER_ID"] = cid
        except Exception:
            pass

    # ── LLM CONFIGURATION ──
    for var in (
        "VEXT_LLM_PROVIDER", "VEXT_BRAIN_MODEL",  # v93: consistent brain model override
        "VEXT_OLLAMA_URL", "VEXT_LOCAL_LLM_MODEL",
        "VEXT_OLLAMA_TIMEOUT", "AWS_REGION", "VEXT_MODEL_NAME",
        "BEDROCK_MODEL_ID", "OPENAI_API_KEY", "OPENAI_BASE_URL",
        "OPENAI_MODEL", "OPENAI_TIMEOUT", "OPENAI_MAX_TIMEOUT",
        "OPENAI_TIMEOUT_PER_1K_CHARS",
        "OPENAI_MAX_RETRIES", "OPENAI_MAX_RETRIES_VISION",
        "OPENAI_MAX_TOKENS",
        "OPENAI_MAX_TOKENS_JSON", "OPENAI_MAX_TOKENS_JSON_CAP",
        "OPENAI_MAX_TOKENS_TEXT",
        "OPENAI_MAX_TOKENS_VISION", "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_BASE_URL", "GEMINI_TIMEOUT",
        "GEMINI_MAX_RETRIES", "GEMINI_MAX_RETRIES_JSON",
        "GEMINI_FALLBACK_MODELS", "GEMINI_GLOBAL_COOLDOWN_SECONDS",
        "GEMINI_GLOBAL_COOLDOWN_KEY", "GEMINI_MAX_COOLDOWN_SECONDS",
        "GEMINI_RPM_LIMIT", "GEMINI_RPS_LIMIT",
        "GEMINI_USE_REDIS_THROTTLE",
        "AGENT_LLM_RATE_LIMIT_COOLDOWN_SECONDS",
        "VLLM_DEEPSEEK_URL", "VLLM_DEEPSEEK_MODEL",
        "VLLM_DEEPSEEK_R1_URL", "VLLM_DEEPSEEK_R1_MODEL",
        "GROQ_API_KEY",
        "SOURCE_ANALYST_LLM_BASE_URL", "SOURCE_ANALYST_LLM_MODEL",
        "SOURCE_ANALYST_LLM_PROVIDER", "SOURCE_ANALYST_BEDROCK_MODEL_ID",
        "PLANNER_LLM_PROVIDER", "PLANNER_BEDROCK_MODEL_ID",
        "BEDROCK_ALLOY_MODELS", "BEDROCK_ALLOY_WEIGHTS",
        "BEDROCK_MAX_TOKENS",
        "SOLVER_RETIREMENT_THRESHOLD", "SAST_REACHABILITY_ENABLED",
        "SAST_ALLOY_MODELS", "SAST_ALLOY_WEIGHTS",
    ):
        val = os.getenv(var)
        if val:
            env_vars[var] = val

    # Dual-model routing: agent pods use AGENT_LLM_BASE_URL if set
    agent_llm_url = os.getenv("AGENT_LLM_BASE_URL")
    agent_llm_model = os.getenv("AGENT_LLM_MODEL")
    if agent_llm_url:
        env_vars["OPENAI_BASE_URL"] = agent_llm_url
    if agent_llm_model:
        env_vars["OPENAI_MODEL"] = agent_llm_model

    # Token defaults
    token_defaults = {
        "OPENAI_MAX_TOKENS": "4096",
        "OPENAI_MAX_TOKENS_JSON": "4096",
        "OPENAI_MAX_TOKENS_JSON_CAP": "8192",
        "OPENAI_MAX_TOKENS_TEXT": "4096",
        "OPENAI_MAX_TOKENS_VISION": "4096",
    }
    for var, default_val in token_defaults.items():
        val = os.getenv(var, "").strip()
        env_vars[var] = val if val else default_val

    # ── PROXY / VPN ROUTING ──
    if _is_htb_target(run, scope_policy):
        vpn_proxy = os.getenv(
            "HTB_VPN_PROXY_URL",
            "socks5://vpn-gateway.vext-runs.svc.cluster.local:1080",
        )
        env_vars["HTTP_PROXY"] = vpn_proxy
        env_vars["HTTPS_PROXY"] = vpn_proxy
        env_vars["BROWSER_PROXY_URL"] = vpn_proxy
        env_vars["NO_PROXY"] = (
            "localhost,127.0.0.1,.svc.cluster.local,.cluster.local,"
            "10.0.0.0/8,172.16.0.0/12,192.168.0.0/16,"
            ".amazonaws.com"
        )
    else:
        env_vars["BROWSER_ENGINE"] = os.getenv("BROWSER_ENGINE", "auto")

    # mitmproxy sidecar
    if os.getenv("MITMPROXY_SIDECAR_ENABLED", "false").lower() == "true":
        env_vars["MITMPROXY_SIDECAR_ENABLED"] = "true"
        if "HTTP_PROXY" not in env_vars:
            env_vars["HTTP_PROXY"] = "http://127.0.0.1:8080"
            env_vars["HTTPS_PROXY"] = "http://127.0.0.1:8080"
        env_vars.setdefault("NO_PROXY", (
            "localhost,127.0.0.1,.svc.cluster.local,.cluster.local,"
            "10.0.0.0/8,172.16.0.0/12,192.168.0.0/16,"
            ".amazonaws.com"
        ))

    # ── INTERACTSH OOB ──
    for var in ("INTERACTSH_SERVER_URL", "INTERACTSH_CALLBACK_DOMAIN"):
        val = os.getenv(var, "")
        if val:
            env_vars[var] = val

    # ── BROWSER TIMEOUTS ──
    env_vars["BROWSER_NAV_TIMEOUT_MS"] = os.getenv("BROWSER_NAV_TIMEOUT_MS", "60000")
    env_vars["BROWSER_SECONDARY_NAV_TIMEOUT_MS"] = os.getenv("BROWSER_SECONDARY_NAV_TIMEOUT_MS", "45000")
    env_vars["BROWSER_ACTION_TIMEOUT_MS"] = os.getenv("BROWSER_ACTION_TIMEOUT_MS", "10000")
    env_vars["BROWSER_MAX_RUNTIME_SECONDS"] = os.getenv("BROWSER_MAX_RUNTIME_SECONDS", "900")
    env_vars["BROWSER_LLM_TIMEOUT_SEC"] = os.getenv("BROWSER_LLM_TIMEOUT_SEC", "240")
    env_vars["AGENT_REQUIRE_ACTION_AUTH"] = os.getenv("AGENT_REQUIRE_ACTION_AUTH", "true")

    # ── ENGAGEMENT PROFILE ──
    env_vars["ENGAGEMENT_PROFILE"] = _resolve_run_profile(run, scope_policy)
    intent_value = getattr(run, "engagement_intent", "")
    if hasattr(intent_value, "value"):
        intent_value = intent_value.value
    source_value = getattr(run, "intent_source", "")
    if hasattr(source_value, "value"):
        source_value = source_value.value
    env_vars["ENGAGEMENT_INTENT"] = str(intent_value or "")
    env_vars["INTENT_SOURCE"] = str(source_value or "")
    if getattr(run, "compliance_frameworks", None):
        env_vars["COMPLIANCE_FRAMEWORKS"] = json.dumps(run.compliance_frameworks)

    # ── CTF FLAGS ──
    for var in ("CTF_FLAG_EXTRACTION", "CTF_MODE"):
        val = os.getenv(var, "")
        if val:
            env_vars[var] = val

    run_profile = getattr(run, "run_profile", "") or ""
    if run_profile:
        env_vars["RUN_PROFILE"] = str(run_profile)

    # CTF LLM routing
    _eng_profile = env_vars.get("ENGAGEMENT_PROFILE", "")
    _intent = env_vars.get("ENGAGEMENT_INTENT", "")
    _is_ctf = (
        _intent == "ctf"
        or _eng_profile in ("CTF_EXPLOIT", "CTF_HUNTER")
        or str(run_profile).upper().startswith("CTF")
    )
    if _is_ctf and os.getenv("CTF_LLM_BASE_URL"):
        env_vars["OPENAI_BASE_URL"] = os.getenv("CTF_LLM_BASE_URL")
        env_vars["OPENAI_MODEL"] = os.getenv(
            "CTF_LLM_MODEL", env_vars.get("OPENAI_MODEL", "")
        )

    # ── REDIS ──
    redis_url = os.getenv("REDIS_URL", os.getenv("REDIS_RATE_LIMIT_URL", ""))
    if redis_url:
        env_vars["REDIS_URL"] = redis_url
        env_vars["REDIS_RATE_LIMIT_URL"] = redis_url

    # ── CAPSOLVER ──
    capsolver_key = os.getenv("CAPSOLVER_API_KEY", "")
    if capsolver_key:
        env_vars["CAPSOLVER_API_KEY"] = capsolver_key

    # ── ADAPTIVE LEARNING FLAGS ──
    for var in (
        "REFLECTION_ENABLED", "BYPASS_PROPAGATION_ENABLED",
        "LEARNING_CURATION_ENABLED", "TELEMETRY_ETR_ENABLED",
        "EXPLOIT_CHAINING_ENABLED", "STRATEGIC_PLANNER_ENABLED",
        "AGENT_CONVERSATIONAL_MODE", "AGENT_REASONING_CAPTURE",
        "AGENT_PLANNING_ENABLED", "ENABLE_JSON_RESPONSE_FORMAT",
        "POC_GENERATION_ENABLED", "POC_SCORING_ENABLED",
        "SAST_OPUS_TRIAGE_ENABLED", "SAST_TRIAGE_MODEL_ID",
        # VEXT Brain policy network (GNN + Strategist + Operator)
        "VEXT_BRAIN_MODE", "VEXT_BRAIN_CANARY_PERCENT",
        "VEXT_BRAIN_MODEL_PATH", "VEXT_BRAIN_ALLOWED_PHASES",
        "VEXT_POLICY_ENGINE_ENABLED", "VEXT_POLICY_SHADOW_MODE",
        "VEXT_POLICY_CONFIDENCE_THRESHOLD", "VEXT_POLICY_MODEL_S3_PATH",
        "VEXT_POLICY_BACKEND",
    ):
        val = os.getenv(var)
        if val:
            env_vars[var] = val

    # ── RATE LIMIT PROFILE ──
    pipeline_stage = (extra or {}).get("AGENT_PIPELINE_STAGE", "")
    default_rate_profile = os.getenv("DEFAULT_RATE_LIMIT_PROFILE", "")
    if default_rate_profile:
        env_vars["RATE_LIMIT_PROFILE"] = default_rate_profile
    elif pipeline_stage == "RECON":
        env_vars["RATE_LIMIT_PROFILE"] = "passive"
    elif pipeline_stage == "ATTACK":
        env_vars["RATE_LIMIT_PROFILE"] = os.getenv("ATTACK_RATE_LIMIT_PROFILE", "active")

    # ── AUTH ──
    auth_email = os.getenv("AUTH_EMAIL_ALIAS", "")
    if auth_email:
        env_vars["AUTH_EMAIL"] = auth_email
    auth_creds = (run.scope or {}).get("auth", {})
    if auth_creds and isinstance(auth_creds, dict) and auth_creds.get("auth_credentials"):
        env_vars["AUTH_CREDENTIALS"] = json.dumps(auth_creds["auth_credentials"])

    # ── PROGRAM INTELLIGENCE ──
    program_config = (run.scope or {}).get("program", {})
    if program_config and isinstance(program_config, dict):
        env_vars["PROGRAM_INTELLIGENCE"] = json.dumps(program_config)

    # ── SHODAN ──
    shodan_key = os.getenv("SHODAN_API_KEY", "")
    if shodan_key:
        env_vars["SHODAN_API_KEY"] = shodan_key

    if extra:
        env_vars.update(extra)

    return env_vars


# ── HELPERS ──

HTB_SUBNETS = ("10.10.10.", "10.10.11.", "10.129.")


def _is_htb_target(run, scope_policy) -> bool:
    """Check if target is on HTB VPN subnets."""
    scope = getattr(run, "scope", {}) or {}
    for url_key in ("start_url", "target_url", "base_url"):
        url_val = scope.get(url_key, "")
        if url_val:
            for subnet in HTB_SUBNETS:
                if subnet in url_val:
                    return True
    return False


def _resolve_run_profile(run, scope_policy) -> str:
    """Resolve engagement profile for this run."""
    # Check explicit run_profile first
    run_profile = getattr(run, "run_profile", "") or ""
    if run_profile:
        return str(run_profile)

    # Derive from engagement_intent
    intent = getattr(run, "engagement_intent", None)
    if hasattr(intent, "value"):
        intent = intent.value
    raw = str(intent or "").strip().upper()

    if raw in ("CTF", "CTF_FLAG", "CTF_HUNTER", "CTF_EXPLOIT"):
        return "CTF_EXPLOIT"
    if raw in ("CLIENT", "CLIENT_COMPLIANCE", "COMPLIANCE"):
        return "CLIENT_COMPLIANCE"
    return "BUG_BOUNTY"
