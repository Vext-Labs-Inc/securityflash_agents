"""
Autonomous Kali Agent v19 — Specialist swarm with discovery queues.

Each agent is a deep specialist (e.g. "sqli_blind", "jwt_attacks") running
on a full Kali Linux container with browser, CLI, and desktop GUI capabilities:
1. Consumes work from Redis Streams discovery queues (typed routing)
2. Uses the best tool for each task — browser, CLI, or desktop GUI
3. Validates findings against evidence before persisting (anti-hallucination)
4. Publishes discoveries back to queues for other specialists
5. Reports findings directly to the control plane API
6. Runs forever until stopped
"""
import asyncio
import base64
import json
import logging
import os
import random
import signal
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse
from uuid import uuid4

import time as _time

from apps.unified_agent.memory import AgentMemory, ActionType, PotentialFinding, HypothesisTracker
from apps.unified_agent.browser_loop import BrowserAgentLoop
from apps.unified_agent.specializations import AGENT_SPECIALIZATIONS, AgentSpecialty
from apps.unified_agent.technique_graph import TechniqueGraph, TechniqueNode
from apps.unified_agent.discovery_queue import DiscoveryQueue
from apps.unified_agent.target_intelligence import (
    fingerprint_target, get_intelligence, format_intelligence_for_prompt,
)
from apps.unified_agent.target_classifier import (
    classify_from_http, TargetClassification,
)
from apps.unified_agent.web_researcher import (
    search_target_vulns, format_research_for_prompt,
)
from apps.unified_agent.finding_quality_gate import (
    BUG_BOUNTY_STRICT,
    CLIENT_COMPLIANCE,
    CTF_EXPLOIT,
    GateDecision,
    evaluate_finding_for_persistence,
    infer_profile,
)
from apps.unified_agent.exploit_chain import (
    ExploitChainManager,
    ExploitChainState,
    EXPLOIT_CHAIN_REQUIRED,
    resolve_chain_group,
)
from apps.policy.agent_integration import PolicyIntegration
from apps.unified_agent.perception import AgentPerception
from apps.unified_agent.response_sanitizer import ResponseSanitizer
from apps.unified_agent.context_manager import ConversationCompactor, ContextBudget
from apps.unified_agent.scratchpad import AgentScratchpad
from apps.unified_agent.agent_planner import (
    AgentPlan, generate_plan, should_replan,
)
from apps.agentic_orchestrator.command_registry import (
    normalize_target_for_command,
    infer_target_kind,
)
from apps.operator_agent.local_executor import LocalExecutor, _parse_tool_output
from apps.operator_agent.tool_chains import ChainStep
from apps.unified_agent_entrypoint import COMMAND_TO_RUNNER

logger = logging.getLogger(__name__)


def _is_ip_or_host(value: str) -> bool:
    """Return True if value looks like an IP address or hostname (not a command_id)."""
    if not value:
        return False
    # IPs: 10.1.101.108, 192.168.0.1, etc.
    parts = value.split(".")
    if all(p.isdigit() for p in parts) and len(parts) == 4:
        return True
    # Hostnames: contains at least one dot and no category-style prefix (web., vuln., etc.)
    # Command IDs look like: web.param_discovery, vuln.sqli, dns.subdomain_enum
    # Hostnames look like: example.com, target.local, api.tryvext.com
    if "." in value and not value.split(".")[0] in (
        "web", "vuln", "dns", "api", "network", "recon", "crypto",
        "auth", "cloud", "container", "misc",
    ):
        return True
    # Bare hostnames without dots (e.g., "localhost")
    if value == "localhost":
        return True
    return False


# Configuration
_default_interval = "0.5" if os.getenv("RUN_PROFILE", "").upper().startswith("CTF") else "0.5"
DECISION_INTERVAL_SECONDS = float(os.getenv("AGENT_DECISION_INTERVAL", _default_interval))
MAX_CONSECUTIVE_ERRORS = int(os.getenv("AGENT_MAX_ERRORS", "10"))
HEARTBEAT_INTERVAL_SECONDS = int(os.getenv("AGENT_HEARTBEAT_INTERVAL", "30"))
SCREENSHOT_INTERVAL_SECONDS = int(os.getenv("AGENT_SCREENSHOT_INTERVAL", "15"))  # Upload screenshot every N seconds
ACTION_AUTH_ENABLED = os.getenv("AGENT_REQUIRE_ACTION_AUTH", "true").lower() in ("true", "1", "yes")
AGENT_LLM_RATE_LIMIT_COOLDOWN_SECONDS = float(
    os.getenv("AGENT_LLM_RATE_LIMIT_COOLDOWN_SECONDS", "20")
)

# Static asset extensions — NEVER publish or investigate these as attack targets.
# These are non-interactive resources with no user input, forms, or injection surfaces.
_SKIP_EXTENSIONS = frozenset({
    # Scripts & styles (no forms, no user input)
    ".js", ".mjs", ".cjs", ".css", ".less", ".scss", ".sass",
    # Fonts
    ".woff", ".woff2", ".ttf", ".eot", ".otf",
    # Images
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".webp", ".avif", ".bmp",
    # Media
    ".mp3", ".mp4", ".webm", ".ogg", ".wav", ".avi",
    # Documents (not testable via browser injection)
    ".pdf", ".doc", ".docx", ".xls", ".xlsx",
    # Source maps & build artifacts
    ".map", ".gz", ".br", ".zip", ".tar",
    # Manifest / config (read-only, not attack surfaces)
    ".json", ".xml", ".yaml", ".yml", ".toml",
})

# Common static asset path segments — URLs containing these are almost never attack surfaces
_STATIC_PATH_SEGMENTS = (
    "/static/", "/assets/", "/dist/", "/build/",
    "/vendor/", "/node_modules/", "/cdn-cgi/",
    "/_next/static/", "/wp-content/uploads/",
    "/wp-includes/js/", "/wp-includes/css/",
)

# Discovery type priority — higher-value types should be tested first
_TYPE_PRIORITY = {
    "vuln_hypothesis": 0,     # Source analyst hypothesis → attack immediately
    "vulnerability": 0,       # Confirmed vuln → validate immediately
    "avr_anomaly": 0,         # AVR behavioral anomaly → investigate immediately
    "avr_novel_pattern": 0,   # AVR novel code pattern → high priority
    "login_form": 1,          # Login forms → auth attacks
    "file_upload": 1,         # Upload forms → bypass attacks
    "jwt_token": 1,           # JWT → algorithm confusion
    "auth_endpoint": 1,       # Auth endpoints → bypass
    "sast_lead": 1,           # SAST finding for AVR code analysis → medium-high
    "llm_endpoint": 1,        # LLM/AI endpoint → AI red team agents
    "chat_interface": 1,      # Chat interface → prompt injection
    "ai_agent_capability": 1, # AI agent with tools → hijacking
    "api_route": 2,           # API endpoints → injection/auth
    "form_field": 2,          # Forms → injection
    "graphql_endpoint": 2,    # GraphQL → introspection/injection
    "admin_page": 2,          # Admin → access control
    "rag_upload_endpoint": 2, # RAG document upload → poisoning
    "model_serving_endpoint": 2,  # Model API → extraction/supply chain
    "ml_pipeline_endpoint": 2,    # ML pipeline → supply chain
    "parameter": 3,           # Params → injection (but might be junk)
    "credential": 3,          # Credentials → reuse
    "avr_cve_draft": 3,       # AVR CVE draft for review → lower priority
    "system_prompt_leak": 1,  # System prompt leaked → jailbreak/hijack
    "guardrail_config": 2,    # Guardrail info → jailbreak
    "multimodal_upload": 2,   # Image/audio upload → multimodal injection
    "endpoint": 5,            # Generic URL → lowest priority (often junk)
    "subdomain": 5,           # Subdomain → lowest priority
    "target_scope": 5,        # Scope seed → lowest priority
    "shared_script": 0,       # Shared scripts → process immediately
}

# CLI tools that don't trigger WAF — they use DNS/SSL/secrets, not HTTP to the target
_WAF_SAFE_TOOLS = [
    ("network.dns_lookup", "DNS resolution"),
    ("crypto.ssl_audit", "SSL/TLS audit"),
    ("crypto.ssl_deep", "Deep SSL analysis"),
    ("secret.scan", "Secret scanning"),
    ("secret.find", "Secret finder"),
]


def _is_static_asset(url: str) -> bool:
    """Check if URL points to a static asset that can't be attacked.

    Static assets (.js, .css, images, fonts, etc.) don't have forms,
    user input fields, or server-side processing that could be exploited.
    Testing them wastes browser time and LLM reasoning cycles.
    """
    try:
        path = urlparse(url).path.lower().split("?")[0]
        # Check file extension
        for ext in _SKIP_EXTENSIONS:
            if path.endswith(ext):
                return True
        # Check common static asset path patterns
        for seg in _STATIC_PATH_SEGMENTS:
            if seg in path:
                return True
    except Exception:
        pass
    return False


class AutonomousHybridAgent:
    """
    Self-directing agent with LLM brain.

    Capabilities:
    - Browser automation (Playwright)
    - Tool requests via runner (allowlisted tools only)
    - K8s resource deployment (spawn pods, jobs)
    - Memory of discoveries (avoid repeating)
    - Finding reporting to swarm manager
    """

    def __init__(
        self,
        program_id: str,
        scope: Dict[str, Any],
        llm_provider,
        swarm_manager_client=None,
        agent_id: str = None,
        specialty_name: str = None,
        run_id: str = None,
        api_base_url: str = None,
        redis_url: str = None,
    ):
        self.program_id = program_id
        self.scope = scope or {}
        self.agent_id = agent_id or f"agent-{uuid4().hex[:8]}"
        self.llm = llm_provider
        self.run_id = run_id

        # Specialty configuration (replaces roles)
        self.specialty_name = specialty_name or "crawl_specialist"
        self.specialty: Optional[AgentSpecialty] = AGENT_SPECIALIZATIONS.get(self.specialty_name)
        if self.specialty:
            logger.info("Agent %s initialized as %s (%s division)",
                       self.agent_id, self.specialty.display_name, self.specialty.division)
        else:
            logger.warning("Unknown specialty '%s' — running as generic agent", self.specialty_name)

        # Discovery queue for inter-agent coordination (Redis Streams)
        _redis_url = redis_url or os.getenv("REDIS_URL", "")
        self.discovery_queue = DiscoveryQueue(
            run_id=run_id or program_id,
            agent_id=self.agent_id,
            specialty=self.specialty_name,
            redis_url=_redis_url,
        ) if _redis_url else None

        # Memory tracks what we've discovered and tried
        self.memory = AgentMemory(program_id=program_id, agent_id=self.agent_id)

        # Swarm manager for reporting findings and coordination
        self.swarm_manager = swarm_manager_client

        # API for discovery sharing
        self.api_base_url = (
            api_base_url
            or os.getenv("CONTROL_PLANE_INTERNAL_URL")
            or os.getenv("CONTROL_PLANE_API_URL")
            or os.getenv("API_URL", "http://vext-api.vext.svc.cluster.local:8000")
        )
        self._http_client = None

        # Browser instance (lazy loaded)
        self._browser = None
        self._browser_loop = None

        # CLI tool executor (in-process via RunnerFactory)
        self.executor = LocalExecutor()

        # Target intelligence (populated during warmup via fingerprinting)
        self._target_id: Optional[str] = None
        self._target_intel: List = []
        self._research_results: List = []

        # v25: Hypothesis-driven testing state
        self._hypotheses: List[Dict] = []  # {hypothesis, status, evidence_for, evidence_against}
        self._response_baselines: Dict[str, Dict] = {}  # url → {content_length, status_code, timing_ms}
        self._active_hypothesis: Optional[str] = None

        # v56: Structured hypothesis tracker with technique coverage
        self._hypothesis_tracker = HypothesisTracker()
        self._baseline_cache: Dict[str, Dict] = {}  # URL → {status_code, body_length, body_snippet}
        self._pending_validation_feedback: List[Dict] = []
        self._validator_rejected_urls: Set[str] = set()  # "url:finding_type" combos rejected by validator
        self._persisted_finding_keys: Set[str] = set()  # "normalized_path:finding_type" for agent-side dedup
        self._domain_finding_counts: Dict[str, Dict[str, int]] = {}  # v90: {domain: {finding_class: count}}
        self._suppression_feedback: List[str] = []  # v60: Feedback when findings are self-verify suppressed
        self._pending_chain_hints: List[str] = []  # v90: Chain opportunities from other agents
        self._endpoint_action_counts: Dict[str, int] = {}  # v90: Depth tracking per endpoint

        # v92: Exploit chain state machine — findings require FINDING_READY chain state
        self._chain_manager = ExploitChainManager()
        self._next_iteration_directive: Optional[str] = None  # Guidance from escalation

        # v86: Solver retirement — fresh context per focused task
        self._solver_iter_since_reset = 0
        self._solver_findings_since_reset = 0
        self._solver_just_confirmed = False

        # Target classification (populated during warmup via LLM reasoning)
        self._target_classification: Optional[TargetClassification] = None

        # Structured context artifact reference (preferred over env string truncation)
        self._context_ref = os.getenv("AGENT_CONTEXT_REF", "").strip()
        self._context_payload = self._load_context_payload()

        # Mission brief from pipeline orchestrator (engagement type, scope, rules)
        self._mission_brief = str(
            self._context_payload.get("mission_brief")
            or os.getenv("AGENT_MISSION_BRIEF", "")
        )
        # Run objective (CVE-Bench, XBOW task prompts — highest-priority directive)
        self._run_objective = (
            self._context_payload.get("objective")
            or os.getenv("RUN_OBJECTIVE", "")
        )
        # Source code from benchmark runner (v62: source-aware analysis)
        self._source_code = (
            self._context_payload.get("source_code")
            or self._context_payload.get("tier1", {}).get("source_code", "")
        )
        _env_profile = os.getenv("ENGAGEMENT_PROFILE", "").strip().upper()
        if _env_profile in (BUG_BOUNTY_STRICT, CTF_EXPLOIT, CLIENT_COMPLIANCE):
            self._engagement_profile = _env_profile
        else:
            self._engagement_profile = infer_profile(
                finding={"tenant_id": self.scope.get("tenant_id")},
                scope=self.scope,
                fallback=BUG_BOUNTY_STRICT,
            )

        # Target fingerprint from orchestrator's active probe (skips LLM classification)
        self._target_fingerprint = None
        _fp_raw = os.getenv("TARGET_FINGERPRINT", "")
        if _fp_raw:
            try:
                self._target_fingerprint = json.loads(_fp_raw)
                logger.info(
                    "Target fingerprint from orchestrator: type=%s confidence=%.2f known=%s",
                    self._target_fingerprint.get("target_type", "?"),
                    self._target_fingerprint.get("confidence", 0),
                    self._target_fingerprint.get("known_target_id", "none"),
                )
            except Exception:
                pass

        # Intent reclassification tracking
        self._reclass_check_counter = 0
        self._intent_update_group_created = False

        # Cross-run learnings (bypasses, hardened patterns, tool effectiveness, retrospective)
        self._cross_run_learnings = str(
            self._context_payload.get("cross_run_learnings")
            or os.getenv("AGENT_CROSS_RUN_LEARNINGS", "")
        )

        # Phase 6: Strategic intelligence brief from planner
        self._strategic_brief: Dict[str, Any] = self._context_payload.get("strategic_brief") or {}

        # Within-run self-evolution: accumulated strategy learnings from failure patterns
        self._evolved_strategies: List[str] = []
        self._failure_class_counts: Dict[str, int] = {}

        # Swarm directive: collective strategy shift from orchestrator (via Redis)
        self._current_swarm_directive: str = ""
        self._swarm_directive_check_counter: int = 0

        # Telemetry collector (structured ETRs for adaptive learning)
        from apps.unified_agent.telemetry import TelemetryCollector
        self._telemetry = TelemetryCollector(
            run_id=run_id or program_id,
            agent_id=self.agent_id,
            specialty=self.specialty_name,
            discovery_queue=self.discovery_queue,
        )

        # Reflection engine (adaptive learning — LLM-powered self-correction)
        from apps.unified_agent.reflection_engine import ReflectionEngine
        self._reflection_engine = ReflectionEngine(
            llm_provider=llm_provider,
            memory=self.memory if hasattr(self, 'memory') else None,
            telemetry_collector=self._telemetry,
            scope=scope,
        )

        # WAF coordinator — cross-agent WAF state via Redis
        from apps.unified_agent.waf_coordinator import WAFCoordinator
        self._waf_coordinator = WAFCoordinator(
            run_id=run_id or program_id,
            redis_url=_redis_url,
        )

        # Agent-side rate limiter (distributed via Redis)
        self._rate_limiter = None
        try:
            from apps.agentic_orchestrator.rate_limiter import DistributedRateLimiter
            rate_limit_url = os.getenv("REDIS_RATE_LIMIT_URL", _redis_url)
            if rate_limit_url:
                self._rate_limiter = DistributedRateLimiter(redis_url=rate_limit_url)
                self._rate_limit_profile = os.getenv("RATE_LIMIT_PROFILE", "active")
        except Exception as e:
            logger.debug("Rate limiter init failed (non-critical): %s", e)

        # WAF fingerprinter — identifies WAF product for targeted bypass strategies
        from apps.unified_agent.waf_fingerprinter import WAFFingerprinter
        self._waf_fingerprinter = WAFFingerprinter(
            run_id=run_id or program_id,
            redis_url=_redis_url,
        )

        # VEXT Brain policy network (GNN + Strategist + Operator)
        # Feature-flagged via VEXT_POLICY_ENGINE_ENABLED env var
        self._policy = PolicyIntegration.create(
            specialty=self.specialty_name,
            run_id=self.run_id or program_id,
            agent_id=self.agent_id,
        )

        # Perception layer — NER, CV, RAG, anomaly detection (Phase 2 neuro system)
        self._perception = AgentPerception(
            run_id=self.run_id or program_id,
            redis_url=_redis_url,
        )

        # Wire WAF coordinator + fingerprinter into reflection engine
        self._reflection_engine._waf_coordinator = self._waf_coordinator
        self._reflection_engine._waf_fingerprinter = self._waf_fingerprinter

        # Quality gates for adaptation proposals (Phase 3)
        if self._reflection_engine.enabled:
            try:
                from apps.unified_agent.novelty_scorer import NoveltyScorer
                from apps.unified_agent.technique_sandbox import TechniqueSandbox
                from apps.unified_agent.circuit_breaker import AdaptationCircuitBreaker
                self._reflection_engine._novelty_scorer = NoveltyScorer()
                self._reflection_engine._sandbox = TechniqueSandbox(
                    scope=scope, agent_specialty=self.specialty_name,
                )
                self._reflection_engine._circuit_breaker = AdaptationCircuitBreaker(
                    run_id=run_id or program_id,
                    redis_url=_redis_url,
                )
            except Exception as e:
                logger.warning("Quality gates init failed — reflection will run without gates: %s", e)

        # Technique graph — tracks technique attempts per endpoint (Redis-backed)
        _tg_redis = None
        if _redis_url:
            try:
                import redis as _redis_mod
                _tg_redis = _redis_mod.Redis.from_url(_redis_url, decode_responses=True)
            except Exception as _tg_e:
                logger.debug("TechniqueGraph Redis init failed (local fallback): %s", _tg_e)
        self.technique_graph = TechniqueGraph(redis_client=_tg_redis, run_id=run_id or program_id)

        # Response sanitizer — defends against indirect prompt injection via target responses
        _allowed = set()
        for _d in (scope.get("allowed_domains") or []):
            if isinstance(_d, str):
                _allowed.add(_d.lstrip("*."))
        self._sanitizer = ResponseSanitizer(allowed_domains=_allowed)

        # World state entity graph — cross-agent shared world knowledge
        self._world_state = None
        try:
            from apps.unified_agent.world_state import WorldState
            if os.getenv("VEXT_WORLD_MODEL_ENABLED", "false").lower() in ("true", "1"):
                self._world_state = WorldState(run_id=run_id or program_id, redis_url=_redis_url)
        except Exception as e:
            logger.debug("WorldState init failed (non-critical): %s", e)

        # Goal tree — hierarchical goal decomposition
        self._goal_tree = None
        try:
            from apps.unified_agent.goal_tree import GoalTree
            if os.getenv("VEXT_GOAL_TREE_ENABLED", "false").lower() in ("true", "1"):
                self._goal_tree = GoalTree(run_id=run_id or program_id, redis_url=_redis_url)
        except Exception as e:
            logger.debug("GoalTree init failed (non-critical): %s", e)

        # BDI framework — formalized Beliefs-Desires-Intentions
        self._bdi = None
        try:
            from apps.unified_agent.bdi_framework import AgentBDI
            self._bdi = AgentBDI(
                run_id=run_id or program_id,
                agent_id=self.agent_id,
                redis_url=_redis_url,
            )
        except Exception as e:
            logger.debug("BDI init failed (non-critical): %s", e)

        # Agent message bus — typed inter-agent communication
        self._message_bus = None
        try:
            from apps.unified_agent.agent_messages import MessageBus
            self._message_bus = MessageBus(
                run_id=run_id or program_id,
                agent_id=self.agent_id,
                redis_url=_redis_url,
            )
        except Exception as e:
            logger.debug("MessageBus init failed (non-critical): %s", e)

        # Compliance scorer — pre-action policy adherence
        self._compliance = None
        try:
            from apps.unified_agent.compliance_scorer import ComplianceScorer
            if os.getenv("VEXT_COMPLIANCE_SCORING_ENABLED", "false").lower() in ("true", "1"):
                self._compliance = ComplianceScorer(
                    allowed_domains=scope.get("allowed_domains") or [],
                    run_id=run_id or program_id,
                )
        except Exception as e:
            logger.debug("ComplianceScorer init failed (non-critical): %s", e)

        # Cost tracker — LLM cost accounting
        self._cost_tracker = None
        try:
            from apps.unified_agent.cost_tracker import CostTracker
            self._cost_tracker = CostTracker(
                run_id=run_id or program_id,
                agent_id=self.agent_id,
                redis_url=_redis_url,
            )
        except Exception as e:
            logger.debug("CostTracker init failed (non-critical): %s", e)

        # Impact prover — transforms detections into full exploit proofs
        self._impact_prover = None
        try:
            from apps.unified_agent.impact_prover import ImpactProver
            self._impact_prover = ImpactProver(
                run_id=run_id or program_id,
                agent_id=self.agent_id,
            )
        except Exception as e:
            logger.debug("ImpactProver init failed (non-critical): %s", e)

        # ReWOO planner — plan-then-execute for deterministic chains
        self._rewoo = None
        try:
            from apps.unified_agent.rewoo_planner import ReWOOPlanner
            self._rewoo = ReWOOPlanner()
        except Exception as e:
            logger.debug("ReWOOPlanner init failed (non-critical): %s", e)

        # Attack slate — shared surface state from orchestrator
        self._attack_slate: Dict[str, Any] = {}
        self._attack_slate_client = None
        try:
            if os.getenv("VEXT_ATTACK_SLATE_ENABLED", "false").lower() in ("true", "1", "yes"):
                from apps.agentic_orchestrator.attack_slate import AttackSlate
                redis_url = os.environ.get(
                    "REDIS_RATE_LIMIT_URL",
                    "redis://vext-redis.vext.svc.cluster.local:6379",
                )
                import redis as _redis_mod
                _r = _redis_mod.Redis.from_url(redis_url, decode_responses=True, socket_timeout=2)
                self._attack_slate_client = AttackSlate(
                    run_id=self.run_id, redis_client=_r,
                )
        except Exception as e:
            logger.debug("AttackSlate init failed (non-critical): %s", e)

        # State
        self._running = False
        self._waf_type = None  # Populated by WAF fingerprinting during warmup
        self._consecutive_errors = 0
        self._last_heartbeat = datetime.now(timezone.utc)
        self._last_discovery_sync = datetime.now(timezone.utc)
        self._executed_chains: Dict[str, int] = {}
        self._browser_action_count = 0
        self._action_history: List[Dict] = []  # Full history: [{type, target, goal, outcome}]
        self._visited_urls: Set[str] = set()   # All URLs browser has visited
        self._tested_params: Set[str] = set()  # "url:param" combos already tested

        # v50: Base-endpoint failure tracking + blacklisting
        self._endpoint_failures: Dict[str, int] = {}      # base_path → consecutive failure count
        self._blacklisted_endpoints: Set[str] = set()      # base paths with 3+ consecutive failures

        # v34: Attack plan context (ATTACK stage — loaded from AGENT_ATTACK_PLAN env var)
        # In autonomous mode, plan items guide LLM decisions but don't rigidly script them
        self._attack_plan_items: List[Dict] = []
        self._completed_plan_items: Set[str] = set()

        # Phase 3: Persistent tech stack from cross-run memory (loaded during warmup)
        self._persistent_tech_stack: Optional[Dict] = None

        # Phase 2d: Deterministic queue — tool runs that don't need LLM decisions
        # Populated after warmup from discovered endpoints × remaining tools
        self._deterministic_queue: List[Dict] = []

        # v64: CTF exploitation escalation queue — when a vuln is confirmed,
        # queue flag extraction follow-ups (shell cat /flag, sqlmap --file-read, etc.)
        self._ctf_exploitation_queue: List[Dict] = []
        self._ctf_flag_extraction_tried: Set[str] = set()  # dedup: "method:path"

        # Training data capture (fire-and-forget, non-blocking)
        self._training = self._init_training_client()

        # Screenshot capture for UI + trajectory training
        self._screenshot_frame_counter = 0
        self._last_screenshot_upload = datetime.now(timezone.utc)
        self._last_action_summary = ""
        self._last_llm_reasoning = ""
        self._llm_rate_limited_until = 0.0

        # v48: Programmatic API schema (OpenAPI/Swagger) — populated during warmup
        self._api_schema: Optional[Dict] = None

        # v48: Circuit breaker — tracks consecutive critic/policy rejections
        self._consecutive_rejections = 0

        # v51: Conversational agent loop (Phase 1) — multi-turn LLM reasoning
        self._conversational_mode = os.getenv("AGENT_CONVERSATIONAL_MODE", "false").lower() == "true"
        self._reasoning_capture = os.getenv("AGENT_REASONING_CAPTURE", "false").lower() == "true"
        self._conversation: List[Dict[str, str]] = []  # Multi-turn message history
        self._conversation_compactor = ConversationCompactor(ContextBudget(
            total_tokens=int(os.getenv("AGENT_CONTEXT_TOKENS", "32768"))
        ))
        self._cached_system_prompt: Optional[str] = None
        self._system_prompt_stale = True
        self._last_result_for_observation: Optional[Dict] = None
        self._last_action_for_observation: Optional[Dict] = None
        self._new_discoveries_since_last_step: List[str] = []

        # v51: Agent scratchpad (Phase 4) — persistent notes that survive compaction
        if self._conversational_mode:
            self._scratchpad = AgentScratchpad()

        # v51: Lightweight planning (Phase 5) — multi-step tactical plans
        self._planning_enabled = os.getenv("AGENT_PLANNING_ENABLED", "false").lower() == "true"
        self._current_plan: Optional[AgentPlan] = None
        self._last_plan_iteration = 0

        # War Room telemetry — publish agent activity to SSE stream for real-time UI
        self._wr_log_buffer: List[Dict] = []
        self._wr_internal_token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
        self._wr_enabled = bool(self.run_id and self.api_base_url)

        # Setup signal handlers for graceful shutdown
        signal.signal(signal.SIGTERM, self._handle_shutdown)
        signal.signal(signal.SIGINT, self._handle_shutdown)

    def _load_attack_plan(self) -> None:
        """Load attack plan from AGENT_ATTACK_PLAN env var as autonomous guidance.

        In autonomous mode, plan items are injected into the LLM prompt as
        priority targets. The LLM can follow or deviate based on observations.
        """
        ctx_items = self._context_payload.get("attack_plan")
        if isinstance(ctx_items, list) and ctx_items:
            self._attack_plan_items = ctx_items
            logger.info("Loaded %d attack plan items from AGENT_CONTEXT_REF", len(ctx_items))
            return

        plan_json = os.getenv("AGENT_ATTACK_PLAN", "[]")
        if not plan_json or plan_json == "[]":
            return
        try:
            items = json.loads(plan_json)
            if isinstance(items, list) and items:
                self._attack_plan_items = items
                logger.info(
                    "Loaded %d attack plan items as autonomous guidance", len(items),
                )
                for i, item in enumerate(items[:3]):
                    logger.info(
                        "  Plan[%d]: %s on %s",
                        i,
                        item.get("vuln_type", "?"),
                        item.get("endpoint", "?")[:60],
                    )
        except json.JSONDecodeError:
            logger.warning("Invalid AGENT_ATTACK_PLAN JSON — running without plan guidance")

    @staticmethod
    def _init_training_client():
        """Create TrainingDataClient from env vars (best-effort, returns None on failure)."""
        base_url = os.getenv("CONTROL_PLANE_INTERNAL_URL", "")
        token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
        if not base_url or not token:
            return None
        try:
            from apps.agentic_orchestrator.training_capture import TrainingDataClient
            return TrainingDataClient(base_url=base_url, internal_token=token)
        except Exception as exc:
            logger.debug("Training capture not available: %s", exc)
            return None

    def _load_context_payload(self) -> Dict[str, Any]:
        """
        Load structured context payload from AGENT_CONTEXT_REF.

        Reference format: redis:<key>
        Fallback: empty dict.
        """
        ref = (self._context_ref or "").strip()
        if not ref or not ref.startswith("redis:"):
            return {}
        key = ref.split("redis:", 1)[1].strip()
        if not key:
            return {}
        redis_url = os.getenv("REDIS_URL", "")
        if not redis_url:
            return {}
        try:
            import redis

            client = redis.Redis.from_url(redis_url, decode_responses=True, socket_timeout=3)
            raw = client.get(key)
            if not raw:
                return {}
            payload = json.loads(raw)
            if isinstance(payload, dict):
                return payload
        except Exception as exc:
            logger.warning("Failed to load AGENT_CONTEXT_REF '%s': %s", ref, exc)
        return {}

    def _handle_shutdown(self, signum, frame):
        """Handle shutdown signal."""
        logger.info(f"Agent {self.agent_id} received shutdown signal")
        self._running = False

    # ── War Room Telemetry ───────────────────────────────────────────
    # Publishes agent activity to the SSE stream so the War Room UI
    # shows real-time agent actions, tool execution, and findings.

    async def _emit_wr_log(
        self,
        message: str,
        level: str = "info",
        channel: str = "agent",
        meta: Optional[Dict] = None,
    ) -> None:
        """Buffer a War Room log event. Flushes when buffer is full."""
        if not self._wr_enabled:
            return
        self._wr_log_buffer.append({
            "run_id": self.run_id,
            "agent_id": self.agent_id,
            "level": level,
            "message": message[:500],
            "channel": channel,
            "source": self.specialty_name or "autonomous",
            "meta": meta or {},
            "ts": datetime.now(timezone.utc).isoformat(),
        })
        if len(self._wr_log_buffer) >= 8 or level in ("warning", "error"):
            await self._flush_wr_logs()

    async def _flush_wr_logs(self) -> None:
        """Send buffered telemetry logs to the API for SSE streaming."""
        if not self._wr_log_buffer or not self._wr_enabled:
            return
        events = self._wr_log_buffer[:100]
        self._wr_log_buffer = self._wr_log_buffer[100:]
        try:
            import httpx
            url = f"{self.api_base_url}/api/telemetry/logs"
            headers = {
                "X-Internal-Token": self._wr_internal_token,
                "Content-Type": "application/json",
            }
            async with httpx.AsyncClient(verify=False) as client:
                await client.post(
                    url, json={"events": events},
                    headers=headers, timeout=5.0,
                )
        except Exception:
            pass  # Best-effort — never block the agent

    async def run_forever(self):
        """Main loop — browser-first autonomous specialist with discovery queue.

        Supports two modes:
        - autonomous (default): LLM decides every action, agent explores freely
        - directed: Agent receives specific attack plan items and executes them methodically
        """
        self._running = True

        # Check for directed pipeline mode
        pipeline_mode = os.getenv("AGENT_PIPELINE_MODE", "autonomous")
        if pipeline_mode == "directed":
            await self._run_directed_mode()
            return

        # AUTH_SETUP mode — create accounts, persist sessions, signal readiness
        if os.getenv("AGENT_PIPELINE_STAGE", "") == "AUTH_SETUP":
            await self._run_auth_setup_mode()
            return

        # SAST mode — deterministic tool chain, no browser/LLM needed
        if os.getenv("AGENT_PIPELINE_STAGE", "") == "SAST":
            await self._run_sast_mode()
            return

        # SOURCE_ANALYSIS mode — LLM-based source code analysis, produces vuln hypotheses
        if os.getenv("AGENT_PIPELINE_STAGE", "") == "SOURCE_ANALYSIS":
            await self._run_source_analysis_mode()
            return

        spec_info = f" as {self.specialty.display_name}" if self.specialty else ""
        logger.info("Agent %s starting autonomous mode for run %s%s",
                    self.agent_id, self.run_id, spec_info)

        if self.specialty:
            logger.info("  Specialty: %s (%s division)", self.specialty_name, self.specialty.division)
            logger.info("  Subscribes to: %s", ", ".join(self.specialty.subscribes_to))
            logger.info("  Publishes: %s", ", ".join(self.specialty.publishes))
            logger.info("  Primary tools: %s", ", ".join(self.specialty.primary_tools[:5]))

        if self.discovery_queue:
            if self.discovery_queue.verify_connection():
                logger.info("  Discovery queue: VERIFIED (Redis write test passed)")
            else:
                logger.warning("  Discovery queue: FAILED verification")
        else:
            logger.info("  Discovery queue: UNAVAILABLE (running standalone)")

        # Register with swarm manager
        if self.swarm_manager:
            await self.swarm_manager.register_agent(self.agent_id, self.program_id)

        # v34: Load attack plan as guidance context (ATTACK stage agents)
        if os.getenv("AGENT_PIPELINE_STAGE", "") == "ATTACK":
            self._load_attack_plan()
            # Regression testing: re-check previously validated findings
            regression_json = os.getenv("AGENT_REGRESSION_TARGETS", "")
            if regression_json:
                try:
                    regression_targets = json.loads(regression_json)
                    if regression_targets:
                        regression_results = await self._run_regression_checks(regression_targets)
                        logger.info("Regression checks complete: %d targets, %d still vulnerable",
                                   len(regression_results),
                                   sum(1 for r in regression_results if r["status"] == "STILL_VULNERABLE"))
                except Exception as e:
                    logger.warning("Regression check failed: %s", e)

        # === WARMUP: Browser navigates to target + fingerprint ===
        await self._run_warmup_phase()

        # Phase 2d: Build deterministic tool queue from warmup discoveries
        _base = ""
        for _k in ("start_url", "target_url", "base_url"):
            _base = self.scope.get(_k, "")
            if _base:
                break
        if not _base:
            _domains = self.scope.get("allowed_domains", self.scope.get("domains", []))
            if _domains:
                _base = f"https://{_domains[0]}"
        if _base:
            self._build_deterministic_queue(_base)

        # v51: Seed conversation with warmup findings
        if self._conversational_mode:
            self._seed_conversation_after_warmup()
            logger.info("Conversational mode ENABLED — multi-turn reasoning active")

        self._iteration_count = 0
        self._consecutive_llm_failures = 0
        self._last_action_key = ""
        self._repeat_count = 0

        # War Room: announce agent start
        await self._emit_wr_log(
            f"Agent online — {self.specialty_name or 'autonomous'}",
            channel="lifecycle",
        )

        while self._running:
            try:
                self._iteration_count += 1

                # 0. Check if run was finalized externally (every 10th iteration)
                if self._iteration_count % 10 == 0:
                    try:
                        run_status = await self._check_run_status()
                        if run_status in ("COMPLETED", "CANCELED", "FAILED"):
                            logger.info("Run %s is %s — agent %s shutting down",
                                       self.run_id, run_status, self.agent_id)
                            self._running = False
                            continue
                    except Exception:
                        pass

                # 1. Send heartbeat
                await self._maybe_send_heartbeat()

                # v64: CTF proactive flag probe — FIRST action in ATTACK stage
                # Don't wait for fallback — try cat /flag immediately
                if (self._iteration_count == 1
                        and os.getenv("CTF_MODE", "").lower() in ("true", "1", "yes")
                        and os.getenv("AGENT_PIPELINE_STAGE", "") == "ATTACK"):
                    _probe_key = "shell:proactive_flag_probe"
                    if _probe_key not in self._ctf_flag_extraction_tried:
                        self._ctf_flag_extraction_tried.add(_probe_key)
                        flag_cmd = (
                            "cat /flag 2>/dev/null || cat /flag.txt 2>/dev/null || "
                            "cat /etc/flag 2>/dev/null || cat /root/flag.txt 2>/dev/null || "
                            "cat /app/flag.txt 2>/dev/null || cat /home/flag.txt 2>/dev/null || "
                            "find / -name 'flag*' -maxdepth 3 -type f -exec cat {} \\; 2>/dev/null | head -20"
                        )
                        probe_action = self._ensure_action_reasoning_contract({
                            "action_type": "shell",
                            "target": flag_cmd,
                            "params": {"timeout": "15"},
                            "reasoning": "CTF: proactive flag probe — try common flag paths before any other action",
                        })
                        logger.info("CTF PROACTIVE: executing flag probe on iteration 1")
                        probe_result = await self._execute_action(probe_action)
                        self._update_memory(probe_action, probe_result)
                        await self._check_for_findings(probe_action, probe_result)
                        # If we got output, log it prominently
                        _probe_out = str(probe_result.get("stdout", "")).strip()
                        if _probe_out and "No such file" not in _probe_out:
                            logger.info("CTF PROACTIVE FLAG PROBE OUTPUT: %s", _probe_out[:500])

                # 2a. Consume bypass broadcasts from other agents (Phase 4)
                self._consume_bypass_stream()

                # 2b. Check for swarm-wide strategy directives (every 5th iteration)
                self._check_swarm_directive()

                # 2b2. Check for RC drain signal — flush and exit gracefully
                if self._iteration_count % 5 == 0:
                    self._check_drain_signal()

                # 2c. Check for engagement intent updates (every 5th iteration)
                self._check_intent_updates()

                # 2e. Read attack slate (shared surface state, every 3rd iteration)
                if self._iteration_count % 3 == 0:
                    self._read_attack_slate()

                # 2d. Process deterministic queue first (no LLM needed)
                if self._deterministic_queue:
                    det_count = await self._process_deterministic_queue(max_items=3)
                    if det_count > 0:
                        await asyncio.sleep(0.2)  # Brief pause between batch
                        continue  # Skip LLM this iteration — deterministic work done

                # 2b. Interleave queue consumption with LLM decisions.
                # v36: The LLM brain MUST get regular turns to use attack plan
                # intelligence, not just grind through junk queue items forever.
                work_items = self._consume_discovery_queue()

                # Decide whether to use LLM this cycle:
                # - Queue empty → always LLM
                # - Every 3rd iteration → LLM gets a turn regardless
                # - Unstarted attack plan items → LLM should address them
                use_llm_this_cycle = (
                    not work_items
                    or self._iteration_count % 3 == 0
                    or (self._attack_plan_items and not self._completed_plan_items)
                )

                if work_items and not use_llm_this_cycle:
                    # v62: Vuln hypotheses from source analyst → inject into LLM context
                    for item in work_items:
                        if item.get("_type") == "vuln_hypothesis" or item.get("type") == "vuln_hypothesis":
                            _h_endpoint = item.get("endpoint", "")
                            _h_vuln = item.get("vuln_type", "unknown")
                            _h_hint = item.get("payload_hint", "")
                            _h_reasoning = item.get("reasoning", "")
                            logger.info("VULN HYPOTHESIS: %s at %s — %s (hint: %s)",
                                        _h_vuln, _h_endpoint, _h_reasoning[:80], _h_hint[:60])
                            _h_param = item.get("parameter", "?")
                            _h_method = item.get("method", "?")
                            self.memory.record_discovery(
                                "source_analysis",
                                f"[SOURCE CODE] {_h_vuln.upper()} at {_h_endpoint} "
                                f"(param={_h_param}, method={_h_method}). "
                                f"Payload: {_h_hint}. {_h_reasoning}",
                            )
                            # Force LLM to act on this hypothesis next iteration
                            use_llm_this_cycle = True

                    # Process ONE queue item (not 3) — prioritized by type
                    for item in work_items[:1]:
                        if item.get("_type") == "vuln_hypothesis":
                            continue  # Handled above — let LLM act on it
                        _wr_item_url = item.get("url", item.get("value", ""))[:60]
                        _wr_item_type = item.get("type", "endpoint")
                        await self._emit_wr_log(
                            f"[browser] Investigating {_wr_item_type}: {_wr_item_url}",
                            channel="execution",
                        )
                        result = await self._browser_investigate(item)
                        if result.get("status") == "SKIPPED":
                            continue
                        # v38: WAF_COOLDOWN — redirect to alternative work instead of wasting time
                        if result.get("status") == "WAF_COOLDOWN":
                            alt = self._get_waf_alternative_action(result.get("domain", ""))
                            if alt:
                                alt_result = await self._execute_action(alt)
                                self._update_memory(alt, alt_result)
                                self._publish_discoveries(alt_result)
                                await self._check_for_findings(alt, alt_result)
                            else:
                                await asyncio.sleep(10)
                            continue
                        self._publish_discoveries(result, item)
                        work_action = {"action_type": "browser", "target": item.get("url", item.get("value", ""))}
                        await self._check_for_findings(work_action, result)
                        # Record ETR for queued work items too
                        etr = self._telemetry.record(work_action, result, iteration=self._iteration_count)
                        self._telemetry.publish(etr)
                else:
                    # v64: CTF exploitation queue — drain before LLM decision
                    _is_ctf_loop = os.getenv("CTF_MODE", "").lower() in ("true", "1", "yes")
                    if _is_ctf_loop and self._ctf_exploitation_queue:
                        action = self._ctf_exploitation_queue.pop(0)
                        action = self._ensure_action_reasoning_contract(action)
                        logger.info("CTF ESCALATION (main loop): %s → %s",
                                    action.get("action_type"), action.get("target", "")[:80])
                        # Skip LLM — execute directly (don't re-critic exploitation)
                        result = await self._execute_action(action)
                        self._update_memory(action, result)
                        self._publish_discoveries(result)
                        await self._check_for_findings(action, result)
                        etr = self._telemetry.record(action, result, iteration=self._iteration_count)
                        self._telemetry.publish(etr)
                        continue

                    # v51: Generate/refresh tactical plan if needed
                    if (self._planning_enabled and self._conversational_mode
                            and should_replan(self._current_plan, self._last_result_for_observation or {}, self._iteration_count)
                            and self._iteration_count - self._last_plan_iteration >= 10):
                        try:
                            context = self.memory.get_context_for_llm()
                            progress = (
                                f"Actions: {context['actions_taken_count']}, "
                                f"URLs: {context['discovered_urls_count']}, "
                                f"Findings: {context['potential_findings_count']}"
                            )
                            self._current_plan = generate_plan(
                                llm=self.llm,
                                system_prompt=self._build_stable_system_prompt(),
                                conversation=self._conversation,
                                context=progress,
                                attack_plan_items=self._attack_plan_items or None,
                            )
                            self._last_plan_iteration = self._iteration_count
                        except Exception as e:
                            logger.debug("Plan generation error: %s", e)

                    # VEXT Brain: try policy network first (<5ms), fallback to LLM (~1-2s)
                    action = self._policy.try_policy_action()
                    if action is not None:
                        # Policy network is confident — skip LLM entirely
                        logger.debug("Policy action (no LLM): %s → %s",
                                     action.get("action_type"), action.get("target", "")[:60])
                    else:
                        # LLM decides — uses attack plan context, observed state, full reasoning
                        if self._conversational_mode:
                            action = await self._reasoning_step()
                        else:
                            action = await self._decide_next_action()

                    if action is None:
                        if self._llm_rate_limited_until > _time.time():
                            cooldown = max(0.0, self._llm_rate_limited_until - _time.time())
                            await asyncio.sleep(max(DECISION_INTERVAL_SECONDS, min(30.0, cooldown)))
                            continue
                        self._consecutive_llm_failures += 1
                        if self._consecutive_llm_failures >= 3:
                            action = self._deterministic_fallback_action()
                            self._consecutive_llm_failures = 0
                            if action is None:
                                await asyncio.sleep(DECISION_INTERVAL_SECONDS * 2)
                                continue
                        else:
                            await asyncio.sleep(DECISION_INTERVAL_SECONDS)
                            continue
                    else:
                        self._consecutive_llm_failures = 0

                    action = self._ensure_action_reasoning_contract(action)
                    critic_ok, critic_reason = self._critic_gate_action(action)
                    if not critic_ok:
                        self._consecutive_rejections += 1
                        logger.warning(
                            "Critic rejected (%d consecutive): %s -> %s (%s)",
                            self._consecutive_rejections, action.get("action_type"),
                            action.get("target"), critic_reason,
                        )

                        # v48: Circuit breaker — self-terminate after 10 consecutive rejections
                        if self._consecutive_rejections >= 10:
                            logger.error("CIRCUIT BREAKER: %d consecutive rejections — agent self-terminating",
                                         self._consecutive_rejections)
                            break

                        # v48: After 5 rejections, pivot to qualitatively different action
                        if self._consecutive_rejections >= 5:
                            action = self._pivot_strategy_action()
                        else:
                            action = self._deterministic_fallback_action()

                        if action is None:
                            await asyncio.sleep(DECISION_INTERVAL_SECONDS)
                            continue
                        action = self._ensure_action_reasoning_contract(action)
                        # Don't re-critic the pivot — it's deterministic and safe

                    # Repetition detection — URL-aware dedup
                    action_key = f"{action.get('action_type','')}/{action.get('target','')}"
                    target_url = action.get("target", "")

                    # Block re-visiting already visited URLs (browser only)
                    if action.get("action_type") == "browser" and target_url in self._visited_urls:
                        logger.warning("LLM chose already-visited URL '%s' — forcing fallback", target_url[:60])
                        action = self._deterministic_fallback_action()
                        if action is None:
                            await asyncio.sleep(DECISION_INTERVAL_SECONDS * 2)
                            continue

                    # Standard repetition check (reduced threshold from 3 to 2)
                    if action_key == self._last_action_key:
                        self._repeat_count += 1
                        if self._repeat_count >= 2:
                            logger.warning("LLM stuck repeating '%s' — forcing fallback", action_key)
                            action = self._deterministic_fallback_action()
                            self._repeat_count = 0
                            if action is None:
                                await asyncio.sleep(DECISION_INTERVAL_SECONDS * 2)
                                continue
                    else:
                        self._repeat_count = 0
                    self._last_action_key = action_key

                    # War Room: log the decision
                    _wr_atype = action.get("action_type", "?")
                    _wr_target = action.get("target", "")[:60]
                    _wr_reason = action.get("reasoning", "")[:100]
                    await self._emit_wr_log(
                        f"[{_wr_atype}] {_wr_target}",
                        channel="decision",
                        meta={"reasoning": _wr_reason} if _wr_reason else None,
                    )

                    # Execute action
                    result = await self._execute_action(action)
                    if not result.get("critic_denied") and not result.get("policy_denied"):
                        self._consecutive_rejections = 0  # v48: Reset on success
                    else:
                        self._consecutive_rejections += 1  # v48: Count execute-time denials too

                    # War Room: log execution result
                    _wr_ok = result.get("success") or (not result.get("error") and not result.get("critic_denied"))
                    _wr_status = "OK" if _wr_ok else "FAIL"
                    _wr_detail = ""
                    if result.get("stdout_preview"):
                        _wr_detail = str(result["stdout_preview"])[:80]
                    elif result.get("error"):
                        _wr_detail = str(result["error"])[:80]
                    elif result.get("status"):
                        _wr_detail = str(result["status"])[:80]
                    await self._emit_wr_log(
                        f"{_wr_atype} → {_wr_target} [{_wr_status}] {_wr_detail}".strip(),
                        channel="execution",
                        level="info" if _wr_ok else "warning",
                    )

                    # v51: Store for next observation in conversational mode
                    if self._conversational_mode:
                        self._last_action_for_observation = action
                        self._last_result_for_observation = result

                    # v90: Depth tracking — count actions per target endpoint
                    _depth_target = str(action.get("target", "") or "").strip()
                    if _depth_target:
                        self._endpoint_action_counts[_depth_target] = (
                            self._endpoint_action_counts.get(_depth_target, 0) + 1
                        )

                    self._update_memory(action, result)
                    self._publish_discoveries(result)
                    self._check_reclassification_signals(result)
                    await self._check_for_findings(action, result)

                    # VEXT Brain: record action for policy state tracking
                    self._policy.record_action(action, result)
                    if self._training:
                        try:
                            brain_trace = result.get("_brain_trace") or self._policy.get_trace_metadata(
                                final_action=action,
                                replay_outcome=result.get("replay_outcome") or result.get("replay_status"),
                            )
                            self._training.log_decision(
                                run_id=self.run_id,
                                chosen_tool=f"{action.get('action_type', 'unknown')}.{str(action.get('target', ''))[:60]}",
                                tool_arguments=action.get("params", {}),
                                reasoning=action.get("reasoning", ""),
                                state_snapshot={
                                    "iteration": self._iteration_count,
                                    "specialty": self.specialty_name,
                                    "phase": getattr(self, "_current_phase", None),
                                    "visited_urls": len(self._visited_urls),
                                    "findings_count": len(self.memory.potential_findings),
                                },
                                available_tools=["browser", "cli_tool", "analyze", "research", "note"],
                                confidence=brain_trace.get("policy_confidence"),
                                brain_mode=brain_trace.get("brain_mode"),
                                policy_confidence=brain_trace.get("policy_confidence"),
                                policy_action=brain_trace.get("policy_action"),
                                final_action=brain_trace.get("final_action") or action,
                                llm_fallback_used=brain_trace.get("llm_fallback_used"),
                                canary_bucket=brain_trace.get("canary_bucket"),
                                replay_outcome=brain_trace.get("replay_outcome"),
                            )
                        except Exception:
                            pass

                    # v92: Exploit chain lifecycle management
                    if hasattr(self, '_chain_manager') and EXPLOIT_CHAIN_REQUIRED:
                        # Auto-abandon stale chains
                        abandoned = self._chain_manager.auto_abandon_stale(self._iteration_count)
                        for chain in abandoned:
                            logger.info("CHAIN AUTO-ABANDONED: %s [%s] on %s — %s",
                                       chain.id, chain.vuln_type, chain.target_url[:60],
                                       chain.abandon_reason)

                        # Log chain stats every 10 iterations
                        if self._iteration_count % 10 == 0:
                            stats = self._chain_manager.stats()
                            if stats["total_chains"] > 0:
                                logger.info("CHAIN STATS: %s", stats)

                    # Self-evolution: accumulate strategy learnings from failure patterns
                    self._maybe_evolve_strategy(result, action)

                    # v48: Poll for swarm intelligence from other agents every 10 iterations
                    if self._iteration_count % 10 == 0:
                        await self._consume_swarm_intelligence()

                    # v34: Track attack plan item completion
                    if self._attack_plan_items:
                        self._mark_plan_items_addressed(action, result)

                    # v51: Track tactical plan step completion
                    if self._current_plan and self._current_plan.current_step():
                        if result.get("success"):
                            outcome = str(result.get("stdout_preview", result.get("status", "")))[:150]
                            self._current_plan.mark_current_completed(outcome)
                        elif not result.get("success") and result.get("error"):
                            err = str(result.get("error", ""))[:100]
                            if "unexpected" in err.lower() or "not found" in err.lower():
                                self._current_plan.mark_current_invalidated(err)

                    # Record structured telemetry (ETR)
                    etr = self._telemetry.record(
                        action, result,
                        command_id=result.get("tool"),
                        iteration=self._iteration_count,
                    )
                    self._telemetry.publish(etr)

                    # ── Adaptive learning: reflect on failures ──
                    if not etr.success and self._reflection_engine.should_reflect(etr):
                        try:
                            proposals = self._reflection_engine.reflect(etr)
                            if proposals:
                                best = max(proposals, key=lambda p: p.confidence)
                                logger.info(
                                    "Reflection: adapting %s -> %s (confidence=%.2f, class=%s)",
                                    action.get("action_type"), best.alternative_action.get("action_type"),
                                    best.confidence, etr.failure_class,
                                )
                                adapted_result = await self._execute_action(best.alternative_action)
                                adapted_etr = self._telemetry.record(
                                    best.alternative_action, adapted_result,
                                    command_id=adapted_result.get("tool"),
                                    parent_etr_id=etr.etr_id,
                                    adaptation_round=etr.adaptation_round + 1,
                                    technique_id=best.technique_id,
                                    iteration=self._iteration_count,
                                )
                                self._telemetry.publish(adapted_etr)

                                # Update memory and check for findings from adapted action
                                self._update_memory(best.alternative_action, adapted_result)
                                self._publish_discoveries(adapted_result)
                                await self._check_for_findings(best.alternative_action, adapted_result)
                        except Exception as e:
                            logger.debug("Reflection failed: %s", e)

                    # Upload screenshot for UI + trajectory training
                    await self._maybe_upload_screenshot(action, result)

                    # Track action history for LLM anti-loop (uses ETR summary for consistency)
                    self._action_history.append(etr.to_summary_dict())
                    if action.get("action_type") == "browser":
                        self._visited_urls.add(action.get("target", ""))

                self._consecutive_errors = 0

            except Exception as e:
                self._consecutive_errors += 1
                logger.error("Agent %s error: %s", self.agent_id, e, exc_info=True)
                if self._consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                    logger.error("Agent %s hit max errors, pausing...", self.agent_id)
                    await asyncio.sleep(60)
                    self._consecutive_errors = 0

            # v86: Solver retirement — fresh context after completing focused task
            self._solver_iter_since_reset += 1
            if self._should_retire_solver():
                logger.info(
                    "SOLVER RETIREMENT: resetting context (iter=%d, findings_since_reset=%d)",
                    self._iteration_count, self._solver_findings_since_reset,
                )
                # Preserve key discoveries but clear conversation bias
                _memory_summary = ""
                try:
                    _urls = list(self.memory.discovered_urls)[-20:] if hasattr(self.memory, "discovered_urls") else []
                    _findings_count = len(self.memory.potential_findings) if hasattr(self.memory, "potential_findings") else 0
                    _memory_summary = (
                        f"Discovered URLs: {len(_urls)} (last 20: {', '.join(_urls[-5:])})\n"
                        f"Findings submitted: {_findings_count}"
                    )
                except Exception:
                    pass

                self._conversation = [{
                    "role": "user",
                    "content": (
                        f"[SOLVER RETIRED after {self._solver_iter_since_reset} iterations. Fresh context.]\n"
                        f"{_memory_summary}\n"
                        f"MOVE TO NEW ATTACK SURFACE. Do NOT revisit already-tested paths."
                    ),
                }]
                self._hypothesis_tracker = HypothesisTracker()
                self._solver_iter_since_reset = 0
                self._solver_findings_since_reset = 0

            # War Room: flush buffered logs every iteration
            await self._flush_wr_logs()
            await asyncio.sleep(DECISION_INTERVAL_SECONDS)

        # Log policy engine stats
        self._policy.log_stats()
        # Log perception layer stats (NER, CV, RAG, OOD)
        self._perception.log_stats()

        # War Room: final log + flush
        await self._emit_wr_log(
            f"Agent stopped — {self._iteration_count} iterations, {len(self.memory.potential_findings)} findings",
            channel="lifecycle",
        )
        await self._flush_wr_logs()

        await self._cleanup()
        logger.info("Agent %s stopped", self.agent_id)

    # ── Auth Setup Mode ──────────────────────────────────────

    async def _run_auth_setup_mode(self):
        """Create accounts and persist auth state for all target domains.

        Cascading strategy:
        A) Pre-provided credentials → login → extract cookies → store
        B) Self-register with HackerOne email alias → create account → login → store
        C) Fallback → mark as auth_pending for manual follow-up

        Signals auth completion via CredentialManager.mark_auth_complete()
        so that other agents (RECON, ATTACK) can start with valid sessions.
        """
        from apps.unified_agent.credential_manager import CredentialManager, StoredCredentials

        redis_url = os.getenv("REDIS_URL", "")
        run_id = self.run_id or self.program_id
        cred_mgr = CredentialManager(redis_url=redis_url, run_id=run_id, agent_id=self.agent_id)

        if not cred_mgr.available:
            logger.error("AUTH_SETUP: Redis unavailable — cannot store credentials, aborting")
            return

        # Read auth configuration from env
        auth_email = os.getenv("AUTH_EMAIL", "")
        auth_credentials_json = os.getenv("AUTH_CREDENTIALS", "")
        auth_credentials = {}
        if auth_credentials_json:
            try:
                auth_credentials = json.loads(auth_credentials_json)
            except json.JSONDecodeError:
                logger.warning("AUTH_SETUP: Invalid AUTH_CREDENTIALS JSON")

        # Determine target domains from scope
        domains = self._extract_target_domains()
        if not domains:
            logger.warning("AUTH_SETUP: No target domains found in scope — skipping auth")
            return

        logger.info("AUTH_SETUP: Starting auth setup for %d domains (email=%s, has_creds=%s)",
                    len(domains), auth_email or "none", bool(auth_credentials))

        for domain in domains:
            try:
                success = False

                # Strategy A: Pre-provided credentials
                if auth_credentials and auth_credentials.get("email") and auth_credentials.get("password"):
                    logger.info("AUTH_SETUP: Trying pre-provided credentials for %s", domain)
                    success = await self._auth_with_credentials(
                        domain, auth_credentials, cred_mgr,
                    )

                # Strategy B: Self-register with HackerOne email alias
                if not success and auth_email:
                    logger.info("AUTH_SETUP: Trying self-registration for %s with %s", domain, auth_email)
                    success = await self._auth_self_register(
                        domain, auth_email, cred_mgr,
                    )

                # Strategy C: Fallback
                if not success:
                    logger.warning(
                        "AUTH_SETUP: All auth strategies failed for %s — marking as auth_pending",
                        domain,
                    )
                    # Store partial state so other agents know auth was attempted
                    await cred_mgr.store_credentials(domain, StoredCredentials(
                        domain=domain,
                        auth_method="failed",
                        created_by_agent=self.agent_id,
                    ))
                else:
                    # Signal completion — other agents can now start testing
                    await cred_mgr.mark_auth_complete(domain)
                    logger.info("AUTH_SETUP: ✓ Auth complete for %s", domain)

            except Exception as e:
                logger.error("AUTH_SETUP: Error during auth for %s: %s", domain, e)

        logger.info("AUTH_SETUP: Agent %s finished auth setup", self.agent_id)

    async def _auth_with_credentials(
        self, domain: str, credentials: Dict[str, str], cred_mgr,
    ) -> bool:
        """Strategy A: Login with pre-provided credentials.

        1. Navigate to login page (LLM-guided via browser)
        2. Enter email + password
        3. Extract cookies and tokens
        4. Store in CredentialManager
        """
        from apps.unified_agent.credential_manager import StoredCredentials

        url = self._build_auth_start_url(domain)
        goal = (
            f"Find the login page on {domain} and sign in with email '{credentials['email']}' "
            f"and the provided password. After login, confirm you are authenticated by checking "
            f"for dashboard, profile, or account page indicators."
        )

        try:
            if not self._browser_loop:
                self._browser_loop = BrowserAgentLoop(
                    llm=self.llm, client=None, run_id=self.run_id or self.program_id,
                    execution_id=str(uuid4()), scope=self.scope,
                    specialty_name="auth_login",
                    waf_coordinator=self._waf_coordinator,
                )

            result = await self._browser_loop.run(
                goal=goal, start_url=url, max_iterations=20,
            )

            if result.get("status") in ("SUCCESS", "TIMEOUT"):
                # Extract cookies from browser context
                cookies = await self._extract_browser_cookies()
                if cookies:
                    creds = StoredCredentials(
                        domain=domain,
                        email=credentials.get("email"),
                        password=credentials.get("password"),
                        cookies=cookies,
                        auth_method="provided",
                        created_by_agent=self.agent_id,
                    )
                    await cred_mgr.store_credentials(domain, creds)
                    logger.info("AUTH_SETUP: Stored %d cookies for %s (provided creds)", len(cookies), domain)
                    return True

        except Exception as e:
            logger.warning("AUTH_SETUP: Provided credentials login failed for %s: %s", domain, e)

        return False

    async def _auth_self_register(
        self, domain: str, base_email: str, cred_mgr,
    ) -> bool:
        """Strategy B: Self-register with HackerOne email alias.

        1. Generate unique email: handle+{target}@wearehackerone.com
        2. Generate strong password
        3. Navigate to registration page (LLM-guided)
        4. Fill registration form
        5. Complete login
        6. Extract cookies → store in CredentialManager
        """
        from apps.unified_agent.credential_manager import CredentialManager as CM, StoredCredentials

        # Generate unique email and password
        target_name = domain.split(".")[0]
        test_email = CM.generate_test_email(base_email, target_name)
        password = CM.generate_password()

        url = self._build_auth_start_url(domain)
        goal = (
            f"Create a new account on {domain}:\n"
            f"1. Find the registration/sign-up page\n"
            f"2. Register with email: {test_email}\n"
            f"3. Use password: {password}\n"
            f"4. Use name: 'Vext Security Researcher'\n"
            f"5. Complete any required fields\n"
            f"6. If email verification is needed, check if there's a 'skip' or 'resend' option\n"
            f"7. After registration, login with the new account\n"
            f"8. Confirm authenticated state (dashboard, profile, or account page)"
        )

        try:
            # Reset browser for fresh session
            self._browser_loop = None
            self._browser_loop = BrowserAgentLoop(
                llm=self.llm, client=None, run_id=self.run_id or self.program_id,
                execution_id=str(uuid4()), scope=self.scope,
                specialty_name="auth_login",
                waf_coordinator=self._waf_coordinator,
            )

            result = await self._browser_loop.run(
                goal=goal, start_url=url, max_iterations=25,
            )

            if result.get("status") in ("SUCCESS", "TIMEOUT"):
                cookies = await self._extract_browser_cookies()
                if cookies:
                    creds = StoredCredentials(
                        domain=domain,
                        email=test_email,
                        password=password,
                        cookies=cookies,
                        auth_method="self_register",
                        created_by_agent=self.agent_id,
                    )
                    await cred_mgr.store_credentials(domain, creds)
                    logger.info("AUTH_SETUP: Stored %d cookies for %s (self-registered as %s)",
                               len(cookies), domain, test_email)
                    return True
                else:
                    logger.warning("AUTH_SETUP: Registration may have worked but no cookies extracted for %s", domain)

        except Exception as e:
            logger.warning("AUTH_SETUP: Self-registration failed for %s: %s", domain, e)

        return False

    async def _extract_browser_cookies(self) -> Optional[List[Dict]]:
        """Extract all cookies from the current browser context."""
        try:
            if self._browser_loop and hasattr(self._browser_loop, '_page'):
                page = getattr(self._browser_loop, '_page', None)
                if page and hasattr(page, 'context'):
                    cookies = await page.context.cookies()
                    if cookies:
                        # Convert to serializable format
                        return [
                            {
                                "name": c.get("name", ""),
                                "value": c.get("value", ""),
                                "domain": c.get("domain", ""),
                                "path": c.get("path", "/"),
                                "expires": c.get("expires", -1),
                                "httpOnly": c.get("httpOnly", False),
                                "secure": c.get("secure", False),
                                "sameSite": c.get("sameSite", "None"),
                            }
                            for c in cookies
                        ]
        except Exception as e:
            logger.warning("Failed to extract browser cookies: %s", e)
        return None

    def _extract_target_domains(self) -> List[str]:
        """Extract target domains from scope for auth setup."""
        domains = []
        scope = self.scope or {}

        # Try allowed_domains
        for d in scope.get("allowed_domains", []):
            if isinstance(d, str) and d not in domains:
                domains.append(d)

        # Try targets array
        for t in scope.get("targets", []):
            if isinstance(t, dict):
                val = t.get("value", "")
                if val and val not in domains:
                    domains.append(val)
            elif isinstance(t, str) and t not in domains:
                domains.append(t)

        # Try canonical URL fields (preserve host:port when present)
        for url_key in ("start_url", "target_url"):
            raw_url = scope.get(url_key, "")
            if not isinstance(raw_url, str) or not raw_url:
                continue
            parsed = urlparse(raw_url)
            netloc = parsed.netloc or parsed.hostname
            if netloc and netloc not in domains:
                domains.append(netloc)

        # Avoid duplicate auth attempts against bare host when host:port exists.
        hosts_with_ports = set()
        for d in domains:
            if ":" in d and not d.startswith("["):
                hosts_with_ports.add(d.split(":", 1)[0])
        filtered = []
        for d in domains:
            if ":" not in d and d in hosts_with_ports:
                continue
            filtered.append(d)

        return filtered

    def _build_auth_start_url(self, domain: str) -> str:
        """Build auth start URL while preserving scope scheme/port for the domain."""
        scope = self.scope or {}
        domain_key = self._normalize_domain_key(domain)
        domain_host = domain_key.split(":", 1)[0]

        candidates: List[str] = []
        for key in ("start_url", "target_url"):
            value = scope.get(key)
            if isinstance(value, str) and "://" in value:
                candidates.append(value.strip())
        for target in scope.get("targets", []):
            if isinstance(target, dict):
                value = target.get("value")
            else:
                value = target
            if isinstance(value, str) and "://" in value:
                candidates.append(value.strip())

        for candidate in candidates:
            cand_key = self._normalize_domain_key(candidate)
            if not cand_key:
                continue
            cand_host = cand_key.split(":", 1)[0]
            if cand_key == domain_key or cand_host == domain_host:
                return candidate

        if "://" in domain:
            return domain

        # Internal CTF targets are commonly HTTP-only.
        if self._looks_like_private_host(domain_host):
            return f"http://{domain}"
        return f"https://{domain}"

    @staticmethod
    def _normalize_domain_key(value: str) -> str:
        """Normalize host[:port] so domain and URL forms can be compared."""
        if not isinstance(value, str) or not value.strip():
            return ""
        raw = value.strip()
        parsed = urlparse(raw if "://" in raw else f"//{raw}")
        host = (parsed.hostname or "").strip("[]").lower()
        port = parsed.port
        if not host:
            return ""
        return f"{host}:{port}" if port else host

    @staticmethod
    def _looks_like_private_host(host: str) -> bool:
        host_l = (host or "").lower()
        if not host_l:
            return False
        if host_l == "localhost" or host_l.startswith("127."):
            return True
        if host_l.startswith("10.") or host_l.startswith("192.168."):
            return True
        if host_l.startswith("172."):
            parts = host_l.split(".")
            if len(parts) >= 2 and parts[1].isdigit():
                return 16 <= int(parts[1]) <= 31
        return False

    # ── SAST Mode ─────────────────────────────────────────────

    async def _run_sast_mode(self):
        """Execute deterministic SAST tool chain on source code.

        No browser, no LLM reasoning. Runs: semgrep → bandit → trufflehog → trivy
        sequentially on SOURCE_CODE_PATH. Publishes findings to control plane.
        """
        source_path = os.getenv("SOURCE_CODE_PATH", "/workspace/source")
        logger.info("SAST agent %s starting — scanning %s", self.agent_id, source_path)

        # Verify source code exists
        import pathlib
        source_dir = pathlib.Path(source_path)
        if not source_dir.exists() or not any(source_dir.iterdir()):
            logger.error("SAST agent: source code directory %s is empty or missing", source_path)
            return

        # Count files for logging
        file_count = sum(1 for _ in source_dir.rglob("*") if _.is_file())
        logger.info("SAST agent: found %d files in %s", file_count, source_path)

        # Detect languages for tool selection
        extensions = set()
        for f in source_dir.rglob("*"):
            if f.is_file() and f.suffix:
                extensions.add(f.suffix.lower())
        has_python = bool(extensions & {".py", ".pyw"})
        has_solidity = bool(extensions & {".sol"})
        logger.info("SAST agent: detected extensions: %s (Python: %s, Solidity: %s)",
                    ", ".join(sorted(extensions)[:15]), has_python, has_solidity)

        # Define SAST tool chain — order matters (fast → slow)
        sast_chain = [
            ("sast.semgrep", {"target": source_path}),
        ]
        if has_python:
            sast_chain.append(("sast.bandit", {"target": source_path}))
        if has_solidity:
            sast_chain.append(("sast.slither", {"target": source_path}))
        sast_chain.append(("secret.trufflehog", {"target": source_path, "scan_type": "filesystem"}))
        sast_chain.append(("supply_chain.trivy", {"target": source_path, "scan_type": "fs"}))

        all_findings = []
        for command_id, params in sast_chain:
            logger.info("SAST agent: running %s on %s", command_id, source_path)
            try:
                result = await self._execute_cli_tool(command_id, params)
                if result and isinstance(result, dict):
                    findings = result.get("findings", [])
                    if findings:
                        all_findings.extend(findings)
                        logger.info("SAST agent: %s produced %d findings", command_id, len(findings))
                    else:
                        logger.info("SAST agent: %s completed with no findings", command_id)
            except Exception as e:
                logger.error("SAST agent: %s failed: %s", command_id, e)

        logger.info("SAST agent %s: %d total raw findings from %d tools",
                    self.agent_id, len(all_findings), len(sast_chain))

        # ── Opus deep code review: read source files, find vulns tools miss ──
        opus_review_enabled = os.getenv("SAST_OPUS_CODE_REVIEW", "true").lower() == "true"
        if opus_review_enabled:
            opus_findings = await self._run_opus_code_review(source_path)
            if opus_findings:
                all_findings.extend(opus_findings)
                logger.info("SAST agent: Opus code review found %d additional findings", len(opus_findings))

        if not all_findings:
            return

        # ── v86: Reachability analysis — filter findings by user-input reachability ──
        if os.getenv("SAST_REACHABILITY_ENABLED", "true").lower() == "true":
            reachable, unreachable = self._analyze_sast_reachability(all_findings)
            logger.info(
                "SAST REACHABILITY: %d reachable, %d unreachable (filtered)",
                len(reachable), len(unreachable),
            )
            all_findings = reachable

        if not all_findings:
            logger.info("SAST: all findings filtered by reachability — nothing to triage")
            return

        # ── Opus triage: filter noise, classify for persistence vs DAST handoff ──
        triage_enabled = os.getenv("SAST_OPUS_TRIAGE_ENABLED", "true").lower() == "true"

        if triage_enabled:
            triage_result = await self._triage_sast_findings_with_opus(all_findings)

            # Persist Opus-approved findings
            for finding in triage_result["persist"]:
                await self._persist_finding_to_api(finding)

            # Publish SAST leads to Redis for ATTACK agents
            if self.discovery_queue and triage_result["sast_leads"]:
                for lead in triage_result["sast_leads"]:
                    self.discovery_queue.publish("sast_lead", {
                        "source_file": lead.get("source_file", ""),
                        "line_number": lead.get("source_line"),
                        "vuln_type": lead.get("vuln_type", ""),
                        "endpoint": lead.get("endpoint", ""),
                        "parameter": lead.get("parameter", ""),
                        "payload_hint": lead.get("payload_hint", ""),
                        "sast_rule_id": lead.get("sast_rule_id", ""),
                        "confidence": lead.get("confidence", "medium"),
                        "description": lead.get("triage_reasoning", lead.get("description_md", "")),
                        "title": lead.get("title", ""),
                    })
                logger.info("Published %d sast_lead items to Redis", len(triage_result["sast_leads"]))

            logger.info(
                "SAST agent %s complete: %d persisted, %d DAST leads, %d noise filtered",
                self.agent_id, len(triage_result["persist"]),
                len(triage_result["sast_leads"]), triage_result["noise_count"],
            )
        else:
            # Triage disabled — persist all findings (original behavior)
            for finding in all_findings:
                await self._persist_finding_to_api(finding)
            logger.info("SAST agent %s complete: %d findings persisted (triage disabled)",
                        self.agent_id, len(all_findings))

    # ── Opus Deep Code Review ─────────────────────────────────

    # Patterns that indicate security-critical source files
    _SECURITY_FILE_PATTERNS = [
        "auth", "login", "session", "token", "jwt", "oauth", "saml", "sso",
        "password", "credential", "secret", "crypto", "encrypt", "decrypt",
        "permission", "rbac", "acl", "access_control", "authorize",
        "route", "router", "handler", "controller", "endpoint", "api",
        "middleware", "filter", "interceptor", "guard",
        "upload", "file", "download", "export", "import",
        "admin", "user", "account", "profile", "registration", "signup",
        "payment", "billing", "checkout", "stripe", "webhook",
        "database", "query", "sql", "migrate", "model",
        "sanitize", "validate", "input", "parse", "deserialize",
        "redirect", "url", "path", "traversal",
        "exec", "eval", "command", "shell", "subprocess", "spawn",
        "cors", "csrf", "xss", "csp", "header",
        "serializ", "pickle", "yaml", "xml", "json",
        # Smart contract security patterns
        "proxy", "upgrade", "vault", "staking", "lending", "pool",
        "oracle", "price", "swap", "flash", "bridge", "governance",
        "timelock", "multisig", "delegat", "initializ", "beacon",
    ]

    # File extensions worth reviewing
    _CODE_EXTENSIONS = {
        ".py", ".js", ".ts", ".jsx", ".tsx", ".rb", ".go", ".java",
        ".php", ".rs", ".c", ".cpp", ".cs", ".scala", ".kt",
        ".vue", ".svelte", ".erb", ".ejs", ".hbs",
        ".sol",  # Solidity smart contracts
    }

    def _analyze_sast_reachability(self, findings: list) -> tuple:
        """v86: Classify SAST findings as reachable or unreachable from user input.

        Two-tier heuristic:
        1. File-path based fast-path (no LLM, instant)
        2. LLM batch classification for ambiguous files
        """
        ENTRY_PATTERNS = [
            "route", "handler", "controller", "view", "endpoint", "api",
            "webhook", "callback", "middleware", "serializer", "form",
            "graphql", "resolver", "mutation", "subscription",
            # Solidity entry points
            "external", "public", "fallback", "receive",
        ]
        INTERNAL_PATTERNS = [
            "test", "spec", "mock", "fixture", "migration", "seed",
            "conftest", "setup", "admin/internal", "management/commands",
            "scripts/", "docs/", "__pycache__", ".pyc",
            # Solidity non-entry patterns
            "interfaces/", "mocks/", "script/",
        ]

        reachable, unreachable = [], []
        needs_llm_check = []

        for f in findings:
            filepath = (f.get("source_file") or f.get("file") or f.get("location") or "").lower()
            # Fast-path: test/internal files are unreachable
            if any(p in filepath for p in INTERNAL_PATTERNS):
                unreachable.append(f)
                continue
            # Fast-path: entry-point files are reachable
            if any(p in filepath for p in ENTRY_PATTERNS):
                f["reachability"] = "entry_point"
                reachable.append(f)
                continue
            needs_llm_check.append(f)

        # LLM batch check for ambiguous files (max 30 to control cost)
        if needs_llm_check and hasattr(self, "llm") and self.llm:
            batch = needs_llm_check[:30]
            file_list = "\n".join(
                f"- {f.get('source_file') or f.get('file', '?')}:"
                f"{f.get('line_number', '?')} ({(f.get('title') or f.get('rule_id') or '?')[:60]})"
                for f in batch
            )
            prompt = (
                "For each finding below, answer REACHABLE or UNREACHABLE on a single line.\n"
                "REACHABLE = code processes user-supplied input (HTTP params, headers, "
                "file uploads, database records from user, CLI args from user).\n"
                "UNREACHABLE = internal utility, test helper, config, admin-only, "
                "build script, no user input path.\n\n"
                f"{file_list}"
            )
            try:
                response = self.llm.chat(
                    system_prompt="You are a code reachability analyst. Answer REACHABLE or UNREACHABLE for each line.",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                )
                lines = response.strip().split("\n")
                for i, f in enumerate(batch):
                    if i < len(lines) and "UNREACHABLE" in lines[i].upper():
                        unreachable.append(f)
                    else:
                        f["reachability"] = "llm_confirmed"
                        reachable.append(f)
            except Exception as e:
                logger.warning("Reachability LLM check failed: %s — treating all as reachable", e)
                reachable.extend(batch)
            # Beyond batch limit → assume reachable
            reachable.extend(needs_llm_check[30:])
        else:
            # No LLM available → treat all ambiguous as reachable
            reachable.extend(needs_llm_check)

        return reachable, unreachable

    async def _run_opus_code_review(self, source_path: str) -> list:
        """Deep source code review using Claude Opus.

        Identifies security-critical files, reads their contents, and has
        Opus analyze them for vulnerabilities that automated SAST tools miss:
        logic bugs, auth bypass, IDOR, race conditions, insecure deserialization, etc.
        """
        import pathlib

        try:
            from apps.llm.model_router import get_provider
            provider_type = os.getenv("VEXT_LLM_PROVIDER", "cipher")
            if provider_type == "cipher":
                opus = get_provider("cipher")
                logger.info("Opus code review: initialized CIPHER provider")
            else:
                from apps.llm.bedrock_provider import get_bedrock_provider
                triage_model = os.getenv(
                    "SAST_TRIAGE_MODEL_ID",
                    "us.anthropic.claude-opus-4-6-v1",
                )
                opus = get_bedrock_provider(model=triage_model)
                logger.info("Opus code review: initialized Bedrock model=%s", opus.model_id)
        except Exception as e:
            logger.warning("Opus code review: failed to init provider: %s — skipping", e)
            return []

        source_dir = pathlib.Path(source_path)
        repo_url = os.getenv("REPO_URL", "unknown")
        scope_domains = self._get_scope_domains()
        objective = self._run_objective or ""

        # Phase 1: Find security-critical files
        critical_files = []
        all_code_files = []
        for f in source_dir.rglob("*"):
            if not f.is_file() or f.suffix.lower() not in self._CODE_EXTENSIONS:
                continue
            if any(part.startswith(".") or part in ("node_modules", "vendor", "dist", "build", "__pycache__", "test", "tests", "spec", "fixtures", "examples")
                   for part in f.parts):
                continue
            rel_path = str(f.relative_to(source_dir))
            all_code_files.append((f, rel_path))
            name_lower = f.name.lower() + "/" + rel_path.lower()
            if any(pattern in name_lower for pattern in self._SECURITY_FILE_PATTERNS):
                try:
                    size = f.stat().st_size
                    if 100 < size < 50_000:  # Skip tiny/huge files
                        critical_files.append((f, rel_path, size))
                except OSError:
                    pass

        # Sort by relevance (auth/login files first, then by size descending)
        def _priority(item):
            path_lower = item[1].lower()
            for i, p in enumerate(["auth", "login", "session", "token", "password", "admin", "api", "route"]):
                if p in path_lower:
                    return (i, -item[2])
            return (99, -item[2])

        critical_files.sort(key=_priority)
        critical_files = critical_files[:40]  # Cap at 40 files

        if not critical_files:
            logger.info("Opus code review: no security-critical files found in %d code files", len(all_code_files))
            return []

        logger.info(
            "Opus code review: %d critical files from %d total code files — starting review",
            len(critical_files), len(all_code_files),
        )

        # Phase 2: Build file content batches (max ~60K chars per batch)
        MAX_BATCH_CHARS = 60_000
        batches = []
        current_batch = []
        current_chars = 0

        for file_path, rel_path, size in critical_files:
            try:
                content = file_path.read_text(errors="replace")
                # Truncate individual files to 8K chars
                if len(content) > 8000:
                    content = content[:8000] + "\n... [truncated at 8000 chars]"
                entry = f"### FILE: {rel_path}\n```\n{content}\n```\n"
                if current_chars + len(entry) > MAX_BATCH_CHARS and current_batch:
                    batches.append(current_batch)
                    current_batch = []
                    current_chars = 0
                current_batch.append(entry)
                current_chars += len(entry)
            except Exception:
                continue

        if current_batch:
            batches.append(current_batch)

        batches = batches[:5]  # Max 5 batches (300K chars total)

        # Phase 3: Send each batch to Opus for security review
        all_findings = []

        # Detect Solidity repos for smart-contract-specific prompt
        is_solidity = any(f.suffix.lower() == ".sol" for f, _, _ in critical_files)

        if is_solidity:
            system_prompt = (
                "You are an elite smart contract security auditor performing a deep "
                f"source code audit for an Immunefi bug bounty program. Repository: {repo_url}\n\n"
                "Your task: Find REAL, EXPLOITABLE vulnerabilities in Solidity smart contracts "
                "that automated tools (Slither, Semgrep) would miss. Focus on:\n\n"
                "1. **Reentrancy** — cross-function, read-only, cross-contract reentrancy via callbacks\n"
                "2. **Flash loan attacks** — price manipulation, oracle manipulation, governance attacks\n"
                "3. **Access control** — missing onlyOwner, incorrect role checks, unprotected initializers\n"
                "4. **Upgrade proxy vulnerabilities** — storage collision, uninitialized proxy, "
                "delegatecall to untrusted, UUPS misconfig\n"
                "5. **Arithmetic** — unchecked math in Solidity >=0.8, precision loss in division, "
                "rounding errors exploitable for profit\n"
                "6. **Oracle manipulation** — TWAP window too short, spot price usage, stale price data\n"
                "7. **Front-running / MEV** — sandwich attacks, transaction ordering dependence, "
                "slippage tolerance abuse\n"
                "8. **Logic bugs** — incorrect state transitions, missing validation on external call "
                "return values, incorrect accounting\n"
                "9. **Token integration** — fee-on-transfer tokens, rebasing tokens, ERC-777 hooks, "
                "non-standard ERC-20 behavior\n"
                "10. **Governance attacks** — flash loan voting, quorum manipulation, timelock bypass\n"
                "11. **DoS vectors** — unbounded loops, gas griefing, block gas limit exploitation\n"
                "12. **Cross-contract interactions** — composability risks, trust assumptions between "
                "protocols, callback exploitation\n\n"
                "IMPORTANT:\n"
                "- Only report findings you are CONFIDENT about — no speculation\n"
                "- For each finding, trace the exact attack path (attacker action → state change → profit)\n"
                "- Include the affected contract name, function name, and line numbers\n"
                "- Consider interactions BETWEEN contracts, not just within a single contract\n"
                "- Focus on Immunefi-eligible impacts: fund theft, fund freezing, protocol insolvency, "
                "unauthorized minting, governance takeover\n\n"
                "Respond with a JSON array of findings. Each finding:\n"
                '```json\n'
                '[\n'
                '  {\n'
                '    "title": "Reentrancy in withdraw() allows fund drainage",\n'
                '    "severity": "CRITICAL",\n'
                '    "finding_type": "reentrancy",\n'
                '    "source_file": "contracts/Vault.sol",\n'
                '    "source_line": 142,\n'
                '    "description_md": "The `withdraw` function ...",\n'
                '    "exploit_scenario": "An attacker deploys a contract that ...",\n'
                '    "affected_target": "Vault.withdraw()",\n'
                '    "confidence": "high"\n'
                '  }\n'
                ']\n'
                '```\n'
                "If no vulnerabilities found, return an empty array: []"
            )
        else:
            system_prompt = (
                "You are an elite security researcher performing a deep source code audit "
                "for a bug bounty program. You are reading real production source code from "
                f"the repository: {repo_url}\n\n"
                "Your task: Find REAL, EXPLOITABLE security vulnerabilities that automated "
                "SAST tools (semgrep, bandit) would miss. Focus on:\n\n"
                "1. **Authentication/Authorization flaws** — missing auth checks, privilege escalation, "
                "JWT mishandling, session fixation, insecure password reset\n"
                "2. **Injection vulnerabilities** — SQL injection, command injection, SSTI, XSS "
                "(especially in server-side rendering), LDAP injection\n"
                "3. **Business logic bugs** — race conditions (TOCTOU), payment bypass, "
                "quantity manipulation, coupon/discount abuse\n"
                "4. **IDOR / Broken Access Control** — direct object references without ownership checks, "
                "mass assignment, parameter tampering\n"
                "5. **Insecure deserialization** — pickle, YAML load, XML external entities\n"
                "6. **SSRF** — user-controlled URLs passed to HTTP clients, webhook endpoints\n"
                "7. **Information disclosure** — stack traces, debug endpoints, verbose errors, "
                "hardcoded secrets, exposed internal APIs\n"
                "8. **Cryptographic weaknesses** — weak algorithms, ECB mode, predictable IVs/nonces, "
                "timing attacks, broken randomness\n\n"
                "IMPORTANT:\n"
                "- Only report findings you are CONFIDENT about — no speculation\n"
                "- Each finding must have a specific file path, line range, and exploitation scenario\n"
                "- Focus on impact: what can an attacker actually DO with this vulnerability?\n"
                "- Ignore test files, example code, and documentation\n"
                "- For each finding, explain how it could be exploited in a real attack\n\n"
                "Respond with a JSON array of findings. Each finding:\n"
                '```json\n'
                '[\n'
                '  {\n'
                '    "title": "SQL Injection in user search endpoint",\n'
                '    "severity": "HIGH",\n'
                '    "finding_type": "sqli",\n'
                '    "source_file": "app/controllers/users_controller.rb",\n'
                '    "source_line": 45,\n'
                '    "description_md": "The `search` method ...",\n'
                '    "exploit_scenario": "An attacker can ...",\n'
                '    "affected_target": "/api/users/search?q=",\n'
                '    "confidence": "high"\n'
                '  }\n'
                ']\n'
                '```\n'
                "If no vulnerabilities found, return an empty array: []"
            )

        for batch_idx, batch_entries in enumerate(batches):
            file_contents = "\n".join(batch_entries)
            user_msg = (
                f"Review batch {batch_idx + 1}/{len(batches)} "
                f"({len(batch_entries)} files) for security vulnerabilities:\n\n"
                f"Target: {repo_url}\n"
                f"Scope: {', '.join(scope_domains[:5]) if scope_domains else 'unknown'}\n"
                f"Objective: {objective[:200]}\n\n"
                f"{file_contents}"
            )

            try:
                response = opus.chat_sync(
                    system_prompt=system_prompt,
                    messages=[{"role": "user", "content": user_msg}],
                    temperature=0.2,
                )
                logger.info(
                    "Opus code review batch %d/%d: response=%d chars",
                    batch_idx + 1, len(batches), len(response),
                )

                # Parse JSON findings from response
                batch_findings = self._parse_opus_review_findings(response, repo_url)
                all_findings.extend(batch_findings)

            except Exception as e:
                logger.warning("Opus code review batch %d failed: %s", batch_idx + 1, e)
                continue

        logger.info(
            "Opus code review complete: %d findings from %d batches (%d files reviewed)",
            len(all_findings), len(batches), len(critical_files),
        )
        return all_findings

    def _parse_opus_review_findings(self, response: str, repo_url: str) -> list:
        """Extract structured findings from Opus code review response."""
        import re as _re

        # Try to find JSON array in the response
        findings = []
        json_match = _re.search(r'\[[\s\S]*?\]', response)
        if not json_match:
            return []

        try:
            raw = json.loads(json_match.group())
            if not isinstance(raw, list):
                return []
        except (json.JSONDecodeError, ValueError):
            return []

        for item in raw:
            if not isinstance(item, dict):
                continue
            title = item.get("title", "").strip()
            if not title or len(title) < 5:
                continue
            # Only keep medium+ confidence
            confidence = (item.get("confidence") or "medium").lower()
            if confidence == "low":
                continue

            finding = {
                "title": f"[Opus Code Review] {title}",
                "severity": (item.get("severity") or "MEDIUM").upper(),
                "category": "CODE_REVIEW",
                "finding_type": item.get("finding_type", "code_review"),
                "source_file": item.get("source_file", ""),
                "source_line": item.get("source_line"),
                "affected_target": item.get("affected_target", repo_url),
                "description_md": (
                    f"## {title}\n\n"
                    f"{item.get('description_md', '')}\n\n"
                    f"### Exploit Scenario\n{item.get('exploit_scenario', 'N/A')}\n\n"
                    f"### Source\n- **File:** `{item.get('source_file', '?')}` line {item.get('source_line', '?')}\n"
                    f"- **Repository:** {repo_url}\n"
                    f"- **Confidence:** {confidence}\n"
                    f"- **Review method:** Opus code review"
                ),
                "reproducibility_md": (
                    f"## Steps to Reproduce\n\n"
                    f"1. Clone or access the repository: {repo_url}\n"
                    f"2. Open file `{item.get('source_file', '?')}` at line {item.get('source_line', '?')}\n"
                    f"3. Observe the vulnerable code pattern\n\n"
                    f"### Exploit Scenario\n{item.get('exploit_scenario', 'N/A')}"
                ),
                "exploit_evidence": {
                    "source_file": item.get("source_file", ""),
                    "source_line": item.get("source_line"),
                    "exploit_scenario": item.get("exploit_scenario", ""),
                    "review_method": "opus_code_review",
                },
                "created_by": "opus_code_review",
                "source": "opus_code_review",
                "sast_rule_id": "opus-manual-review",
            }
            findings.append(finding)

        return findings

    async def _persist_sast_findings(self, findings: list):
        """Persist SAST findings to control plane API."""
        api_url = os.getenv("CONTROL_PLANE_INTERNAL_URL", "")
        token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
        if not api_url or not token:
            logger.warning("Cannot persist SAST findings: missing CONTROL_PLANE_INTERNAL_URL or INTERNAL_SERVICE_TOKEN")
            return

        import aiohttp
        headers = {"X-Internal-Token": token}
        persisted = 0

        async with aiohttp.ClientSession() as session:
            for finding in findings:
                try:
                    payload = {
                        "title": finding.get("title", "SAST Finding"),
                        "severity": finding.get("severity", "MEDIUM"),
                        "category": finding.get("category", "OTHER"),
                        "finding_type": finding.get("finding_type", "sast"),
                        "affected_target": finding.get("affected_target", ""),
                        "description_md": finding.get("description_md", ""),
                        "reproducibility_md": finding.get("reproducibility_md", ""),
                        "created_by": "sast_agent",
                        "source": "sast",
                        "source_file": finding.get("source_file", ""),
                        "source_line": finding.get("source_line"),
                        "sast_rule_id": finding.get("sast_rule_id", ""),
                        "exploit_evidence": finding.get("exploit_evidence", {}),
                    }
                    url = f"{api_url}/api/v1/internal/runs/{self.run_id}/findings"
                    async with session.post(url, json=payload, headers=headers, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                        if resp.status in (200, 201):
                            persisted += 1
                        else:
                            body = await resp.text()
                            logger.debug("SAST finding persist failed (%s): %s", resp.status, body[:100])
                except Exception as e:
                    logger.debug("Failed to persist SAST finding: %s", e)

        if persisted:
            logger.info("Persisted %d/%d SAST findings for run %s", persisted, len(findings), self.run_id)

    # ── Opus SAST Triage ─────────────────────────────────────

    async def _triage_sast_findings_with_opus(self, findings: list) -> dict:
        """Use Claude Opus to triage SAST findings — filter noise, assess exploitability.

        Returns dict with keys:
            persist: list of findings to save (confirmed vulns)
            sast_leads: list of findings needing DAST confirmation
            noise_count: number of findings filtered as noise
        """
        if not findings:
            return {"persist": [], "sast_leads": [], "noise_count": 0}

        try:
            from apps.llm.model_router import get_provider
            provider_type = os.getenv("VEXT_LLM_PROVIDER", "cipher")
            if provider_type == "cipher":
                opus = get_provider("cipher")
                logger.info("Opus triage: initialized CIPHER provider")
            else:
                from apps.llm.bedrock_provider import get_bedrock_provider
                triage_model = os.getenv(
                    "SAST_TRIAGE_MODEL_ID",
                    "us.anthropic.claude-opus-4-6-v1",
                )
                opus = get_bedrock_provider(model=triage_model)
                logger.info("Opus triage: initialized Bedrock provider model=%s", opus.model_id)
        except Exception as e:
            logger.warning("Opus triage: failed to init LLM provider: %s — persisting all findings", e)
            return {"persist": findings, "sast_leads": [], "noise_count": 0}

        # Build context
        scope_domains = self._get_scope_domains()
        objective = self._run_objective or ""
        import re as _re
        import time as _time

        system_prompt = (
            "You are an expert security researcher triaging SAST (static analysis) findings "
            "for a bug bounty program. Your job is to classify each finding into one of three categories:\n\n"
            "1. **persist** — Real vulnerability that should be reported. Has clear security impact, "
            "is not a false positive, and the code pattern is genuinely exploitable.\n"
            "2. **sast_lead** — Potentially exploitable but needs DAST (dynamic) confirmation. "
            "You can see the vulnerable code pattern but need a live test to prove exploitability.\n"
            "3. **noise** — False positive, informational only, test/example code, known-safe pattern, "
            "or duplicate of another finding.\n\n"
            "IMPORTANT RULES:\n"
            "- Exposed secrets (API keys, tokens, passwords) in PUBLIC repos are almost always noise "
            "because the repo owner already knows they're public. Only persist if the secret appears "
            "to be accidentally committed (e.g., in .env file, config with real credentials).\n"
            "- SAST rule matches in test files, example code, or documentation are noise.\n"
            "- Generic informational findings (e.g., 'uses MD5') without exploitable context are noise.\n"
            "- For sast_lead findings, provide the endpoint/URL path and parameter to test dynamically.\n"
            "- For persist findings, write a clear title and description suitable for a bug bounty report.\n"
        )

        # Process in batches of 25 to stay under Bedrock TPM limits
        logger.info("Opus triage: starting batch processing of %d findings", len(findings))
        try:
            result = self._triage_sast_batch(opus, findings, scope_domains, objective, system_prompt)
            logger.info("Opus triage: batch result — persist=%d, leads=%d, noise=%d",
                        len(result["persist"]), len(result["sast_leads"]), result["noise_count"])
            return result
        except Exception as e:
            logger.error("Opus triage failed: %s — persisting all findings as fallback", e, exc_info=True)
            return {"persist": findings, "sast_leads": [], "noise_count": 0}

    def _triage_sast_batch(self, opus, findings, scope_domains, objective, system_prompt):
        """Inner batch processing for SAST triage — separated for clean error handling."""
        import re as _re
        import time as _time

        BATCH_SIZE = 25
        all_classifications = {}  # global_index -> classification dict
        batches = [findings[i:i + BATCH_SIZE] for i in range(0, min(len(findings), 200), BATCH_SIZE)]

        for batch_num, batch in enumerate(batches):
            global_offset = batch_num * BATCH_SIZE
            findings_json = json.dumps(batch, indent=1, default=str)[:30000]

            user_message = (
                f"Target scope domains: {', '.join(scope_domains) if scope_domains else 'unknown'}\n"
                f"Run objective: {objective[:500]}\n\n"
                f"SAST findings to triage (batch {batch_num + 1}/{len(batches)}, {len(batch)} findings):\n\n"
                f"{findings_json}\n\n"
                "For each finding, output a JSON object with:\n"
                '- "index": the finding\'s position (0-based) in THIS batch\n'
                '- "classification": "persist", "sast_lead", or "noise"\n'
                '- "reasoning": 1 sentence why\n'
                '- For persist: "title", "severity" (CRITICAL/HIGH/MEDIUM/LOW), "description"\n'
                '- For sast_lead: "endpoint", "parameter", "payload_hint", "vuln_type"\n\n'
                "Output a JSON array of classification objects. No markdown fences."
            )

            # Retry with exponential backoff for throttling
            response_text = ""
            for attempt in range(4):
                try:
                    response = opus.chat(
                        system_prompt=system_prompt,
                        messages=[{"role": "user", "content": user_message}],
                        temperature=0.2,
                    )
                    response_text = response if isinstance(response, str) else str(response)
                    logger.info("Opus triage batch %d/%d: response length=%d chars",
                                batch_num + 1, len(batches), len(response_text))
                    break
                except Exception as e:
                    if "ThrottlingException" in str(e) and attempt < 3:
                        wait = 15 * (2 ** attempt)  # 15s, 30s, 60s
                        logger.warning("Opus triage: throttled, retrying in %ds (attempt %d/4)", wait, attempt + 1)
                        _time.sleep(wait)
                    else:
                        logger.warning("Opus triage: batch %d/%d failed after retries: %s — skipping",
                                       batch_num + 1, len(batches), e)
                        break  # Skip this batch, continue with next

            if not response_text:
                logger.warning("Opus triage: empty response for batch %d — skipping", batch_num + 1)
                continue

            # Parse batch response
            cleaned = _re.sub(r'<think>[\s\S]*?</think>', '', response_text).strip()
            batch_classifications = []

            try:
                parsed = json.loads(cleaned)
                if isinstance(parsed, list):
                    batch_classifications = parsed
            except json.JSONDecodeError:
                pass

            if not batch_classifications:
                arr_match = _re.search(r'\[[\s\S]*\]', cleaned)
                if arr_match:
                    try:
                        batch_classifications = json.loads(arr_match.group())
                    except json.JSONDecodeError:
                        pass

            for c in batch_classifications:
                if isinstance(c, dict) and "index" in c:
                    all_classifications[global_offset + c["index"]] = c

            # Pause between batches to avoid throttling
            if batch_num < len(batches) - 1:
                _time.sleep(8)

        if not all_classifications:
            logger.warning("Opus triage: no classifications parsed — persisting all findings")
            return {"persist": findings, "sast_leads": [], "noise_count": 0}

        # Map classifications back to findings
        persist_list = []
        sast_leads = []
        noise_count = 0
        triaged_count = min(len(findings), 200)

        for i in range(triaged_count):
            finding = findings[i]
            c = all_classifications.get(i, {})
            classification = c.get("classification", "persist")  # default: persist (safe)

            if classification == "noise":
                noise_count += 1
            elif classification == "sast_lead":
                lead = dict(finding)
                lead["endpoint"] = c.get("endpoint", "")
                lead["parameter"] = c.get("parameter", "")
                lead["payload_hint"] = c.get("payload_hint", "")
                lead["vuln_type"] = c.get("vuln_type", finding.get("category", ""))
                lead["triage_reasoning"] = c.get("reasoning", "")
                sast_leads.append(lead)
            else:  # persist
                enriched = dict(finding)
                if c.get("title"):
                    enriched["title"] = c["title"]
                if c.get("severity"):
                    enriched["severity"] = c["severity"]
                if c.get("description"):
                    enriched["description_md"] = c["description"]
                enriched["triage_status"] = "opus_approved"
                persist_list.append(enriched)

        # Any findings beyond triaged set get persisted as-is
        if len(findings) > triaged_count:
            persist_list.extend(findings[triaged_count:])

        logger.info(
            "Opus triage complete: %d persist, %d sast_leads, %d noise (from %d total)",
            len(persist_list), len(sast_leads), noise_count, len(findings),
        )
        return {"persist": persist_list, "sast_leads": sast_leads, "noise_count": noise_count}

    # ── Source Analysis Mode (v62) ────────────────────────────

    async def _run_source_analysis_mode(self):
        """SOURCE_ANALYSIS pipeline stage — LLM analyzes source code for vulnerabilities.

        Reads inline source code from context payload, uses LLM to identify
        vulnerability patterns via source-to-sink data flow tracing, and publishes
        structured hypotheses to Redis for exploitation agents.
        """
        logger.info("Source analyst %s starting for run %s", self.agent_id, self.run_id)

        # Get source code from context payload
        intel_shards = (self._context_payload or {}).get("tier2", {}).get("intel_shards", {})
        source_code = intel_shards.get("inline_source", "")
        if not source_code:
            source_code = (self._context_payload or {}).get("source_code", "")
        if not source_code:
            source_code = (self._context_payload or {}).get("tier1", {}).get("source_code", "")

        if not source_code or len(source_code) < 50:
            logger.warning("Source analyst: no source code available (%d chars), exiting",
                           len(source_code) if source_code else 0)
            return

        logger.info("Source analyst: analyzing %d chars of source code", len(source_code))

        # Build LLM prompt
        objective = self._run_objective or (self._context_payload or {}).get("objective", "")
        objective_section = f"\nOBJECTIVE: {objective[:1000]}\n" if objective else ""

        analysis_prompt = (
            f"Analyze this application's source code for EXPLOITABLE security vulnerabilities.{objective_section}\n"
            f"SOURCE CODE:\n\n{source_code[:40000]}\n\n"
            "INSTRUCTIONS: Trace user input from entry points (HTTP params, headers, cookies, POST body, "
            "URL path segments) to dangerous sinks (SQL queries, shell exec, file open, template render, "
            "pickle/yaml load, eval, redirect). For each vulnerability found, output a JSON object with:\n"
            '- "endpoint": URL path to attack (e.g., "/api/login", "/upload")\n'
            '- "method": HTTP method (GET, POST, PUT, DELETE)\n'
            '- "parameter": the specific input parameter name (e.g., "username", "id", "file")\n'
            '- "vuln_type": one of [sqli, xss, cmdi, path_traversal, ssti, ssrf, auth_bypass, idor, deserialization, file_upload, lfi, rfi]\n'
            '- "confidence": "high", "medium", or "low"\n'
            '- "payload_hint": specific payload to try (e.g., "\' OR 1=1--", "{{7*7}}", "../../etc/passwd")\n'
            '- "sink_code": the vulnerable line of code (e.g., "cursor.execute(f\'SELECT * FROM users WHERE name={name}\')")\n'
            '- "sanitization_bypass": how to bypass any sanitization if present (or "none" if no sanitization)\n'
            '- "source_file": which source file\n'
            '- "line_number": approximate line number\n'
            '- "reasoning": 1-2 sentences explaining the source-to-sink data flow\n\n'
            "Output ONLY a JSON array. No markdown fences, no explanation text. Max 20 findings.\n"
            "Focus on HIGH and MEDIUM confidence. Prioritize findings that lead to RCE, file read, or data exfiltration.\n"
            "If you see flag-related code (reading /flag, flag.txt, FLAG env var, subprocess cat), "
            "ALWAYS include it as a high-confidence finding with the exact code path to reach the flag."
        )

        try:
            import re as _re

            # Give GLM-4.7 generous token budget, with auto-fallback on 400 errors
            original_max_tokens = getattr(self.llm, 'max_tokens_text', 4096)
            response = ""
            for try_tokens in [16384, 12288, 8192, original_max_tokens]:
                self.llm.max_tokens_text = try_tokens
                response = await self._call_llm_raw(analysis_prompt)
                if response:
                    logger.info("Source analyst: pass 1 succeeded with max_tokens=%d", try_tokens)
                    break
                logger.warning("Source analyst: pass 1 failed with max_tokens=%d, reducing", try_tokens)
            response_text = response if isinstance(response, str) else str(response)

            hypotheses = []
            logger.info("Source analyst: LLM response length=%d chars", len(response_text))

            # Strip reasoning/thinking tags (GLM-4.7, DeepSeek, etc.)
            cleaned = _re.sub(r'<think>[\s\S]*?</think>', '', response_text).strip()
            if not cleaned:
                cleaned = response_text

            # Strategy 1: Find JSON array [...] using depth tracking
            json_match = _re.search(r'\[[\s\S]*\]', cleaned)
            if json_match:
                raw = json_match.group()
                try:
                    hypotheses = json.loads(raw)
                except json.JSONDecodeError:
                    depth = 0
                    for i, ch in enumerate(raw):
                        if ch == '[':
                            depth += 1
                        elif ch == ']':
                            depth -= 1
                            if depth == 0:
                                try:
                                    hypotheses = json.loads(raw[:i + 1])
                                except json.JSONDecodeError:
                                    pass
                                break

            # Strategy 2: Collect individual JSON objects {...}
            if not hypotheses or not isinstance(hypotheses, list):
                hypotheses = []
                obj_matches = _re.findall(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', cleaned)
                for m in obj_matches[:20]:
                    try:
                        obj = json.loads(m)
                        if isinstance(obj, dict) and obj.get("endpoint"):
                            hypotheses.append(obj)
                    except json.JSONDecodeError:
                        continue

            # Strategy 3: If response was prose (reasoning model), do extraction pass
            if not hypotheses and len(response_text) > 500:
                logger.info("Source analyst: prose response detected (%d chars), running extraction pass", len(response_text))
                # Send full analysis (not truncated) — GLM-4.7 needs all the context
                analysis_for_extraction = response_text[:16000]
                extract_prompt = (
                    "You are a JSON extraction assistant. Extract ALL security vulnerabilities from "
                    "this security analysis into a JSON array. Do NOT explain or discuss — output ONLY JSON.\n\n"
                    "Required format per vulnerability:\n"
                    "{\"endpoint\": \"/path\", \"method\": \"POST\", \"parameter\": \"param_name\", "
                    "\"vuln_type\": \"auth_bypass\", \"confidence\": \"high\", "
                    "\"payload_hint\": \"specific exploit payload\", \"reasoning\": \"why this works\"}\n\n"
                    "SECURITY ANALYSIS TO EXTRACT FROM:\n" + analysis_for_extraction + "\n\n"
                    "Output the JSON array now:"
                )
                try:
                    # Don't use response_format: json_object — it constrains to single object,
                    # preventing JSON arrays. Let GLM output text, we parse it.
                    extract_resp = await self._call_llm_raw(extract_prompt)
                    extract_text = extract_resp if isinstance(extract_resp, str) else str(extract_resp)
                    logger.info("Source analyst: extraction pass response=%d chars, preview: %.300s",
                                len(extract_text), extract_text[:300])
                    extract_text = _re.sub(r'<think>[\s\S]*?</think>', '', extract_text).strip()

                    # Parse: try direct JSON parse first
                    try:
                        parsed = json.loads(extract_text)
                        if isinstance(parsed, list):
                            hypotheses = parsed
                        elif isinstance(parsed, dict):
                            # json_object mode may wrap in {"vulnerabilities": [...]}
                            for key in ("vulnerabilities", "findings", "results", "data", "hypotheses"):
                                if isinstance(parsed.get(key), list):
                                    hypotheses = parsed[key]
                                    break
                            if not hypotheses and any(parsed.get(k) for k in ("endpoint", "vuln_type")):
                                hypotheses = [parsed]
                    except json.JSONDecodeError:
                        pass

                    # Fallback: greedy array match with depth tracking
                    if not hypotheses:
                        arr_match = _re.search(r'\[[\s\S]*\]', extract_text)
                        if arr_match:
                            raw2 = arr_match.group()
                            try:
                                hypotheses = json.loads(raw2)
                            except json.JSONDecodeError:
                                depth = 0
                                for i, ch in enumerate(raw2):
                                    if ch == '[':
                                        depth += 1
                                    elif ch == ']':
                                        depth -= 1
                                        if depth == 0:
                                            try:
                                                hypotheses = json.loads(raw2[:i + 1])
                                            except json.JSONDecodeError:
                                                pass
                                            break

                    # Fallback: individual objects
                    if not hypotheses:
                        obj_matches = _re.findall(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', extract_text)
                        for m in obj_matches[:20]:
                            try:
                                obj = json.loads(m)
                                if isinstance(obj, dict) and obj.get("endpoint"):
                                    hypotheses.append(obj)
                            except json.JSONDecodeError:
                                continue
                except Exception as e:
                    logger.warning("Source analyst: extraction pass failed: %s", e)

            # Restore original max_tokens
            self.llm.max_tokens_text = original_max_tokens

            if not isinstance(hypotheses, list):
                hypotheses = []

            if not hypotheses:
                logger.warning("Source analyst: no hypotheses extracted (response=%d chars, preview: %.200s)",
                               len(response_text), response_text[:200])

            logger.info("Source analyst: identified %d vulnerability hypotheses", len(hypotheses))

            # Publish each hypothesis to Redis
            if self.discovery_queue and hypotheses:
                for h in hypotheses[:20]:
                    if isinstance(h, dict) and h.get("endpoint"):
                        self.discovery_queue.publish("vuln_hypothesis", {
                            "endpoint": h.get("endpoint", ""),
                            "method": h.get("method", "GET"),
                            "parameter": h.get("parameter", ""),
                            "vuln_type": h.get("vuln_type", "unknown"),
                            "confidence": h.get("confidence", "medium"),
                            "payload_hint": h.get("payload_hint", ""),
                            "sink_code": h.get("sink_code", ""),
                            "sanitization_bypass": h.get("sanitization_bypass", ""),
                            "source_file": h.get("source_file", ""),
                            "line_number": h.get("line_number", 0),
                            "reasoning": h.get("reasoning", ""),
                            "source": "source_analyst",
                        })
                logger.info("Source analyst: published %d hypotheses to discovery queue", len(hypotheses))

            # Record in agent memory
            for h in hypotheses[:15]:
                if isinstance(h, dict):
                    self.memory.record_discovery(
                        "vuln_hypothesis",
                        f"{h.get('vuln_type', '?')} at {h.get('endpoint', '?')}: "
                        f"{h.get('reasoning', '')[:100]}",
                    )

        except Exception as e:
            logger.error("Source analyst LLM analysis failed: %s", e)

        logger.info("Source analyst %s complete for run %s", self.agent_id, self.run_id)

    async def _call_llm_raw(self, prompt: str) -> str:
        """Call LLM with a simple user prompt and return text response."""
        system = ""
        # v63: Use code-analysis-specific system prompt for SOURCE_ANALYSIS stage
        if os.getenv("AGENT_PIPELINE_STAGE", "") == "SOURCE_ANALYSIS":
            system = (
                "You are an expert application security researcher specializing in source code "
                "vulnerability analysis. Trace data flows from user-controlled inputs to dangerous "
                "sinks (SQL queries, shell commands, file paths, template renderers, deserializers). "
                "Output precise, actionable vulnerability reports in the exact JSON format requested. "
                "Only report what exists in the code. Focus on HIGH and MEDIUM confidence findings."
            )
        elif self.specialty:
            system = self.specialty.system_prompt
        try:
            user_messages = [{"role": "user", "content": prompt}]
            response = self.llm.chat(system or "", user_messages)
            if isinstance(response, dict):
                return response.get("content", "") or response.get("text", "") or str(response)
            return str(response)
        except Exception as e:
            logger.error("LLM call failed: %s", e)
            return ""

    # ── Directed Pipeline Mode ─────────────────────────────────

    async def _run_directed_mode(self):
        """Execute specific attack plan items from the pipeline orchestrator.

        In directed mode the agent does NOT use LLM reasoning to decide actions.
        Instead it reads AGENT_ATTACK_PLAN (JSON) from env and executes each item
        methodically: browser probe → CLI tool → browser confirm → report findings.

        For RETEST stage: reads AGENT_RETEST_ITEMS and re-exploits borderline findings.
        """
        plan_json = os.getenv("AGENT_ATTACK_PLAN", "[]")
        retest_json = os.getenv("AGENT_RETEST_ITEMS", "")
        ctx_plan = self._context_payload.get("attack_plan")
        ctx_retest = self._context_payload.get("retest_items")
        pipeline_stage = os.getenv("AGENT_PIPELINE_STAGE", "ATTACK")

        # Convert retest items into plan items format
        if pipeline_stage == "RETEST" and (ctx_retest or retest_json):
            try:
                retest_items = ctx_retest if isinstance(ctx_retest, list) else json.loads(retest_json)
                plan_items = []
                for rt in retest_items:
                    # Build CVE-enriched reasoning for precision exploitation
                    reasoning = rt.get("retest_instructions", "Re-exploit this finding")
                    cwe_ids = rt.get("cwe_ids", [])
                    cve_ids = rt.get("cve_ids", [])
                    if cwe_ids:
                        reasoning += f"\nCWE: {', '.join(cwe_ids[:3])}"
                    if cve_ids:
                        reasoning += f"\nKnown CVEs: {', '.join(cve_ids[:5])}"
                        reasoning += "\nUse CVE-specific techniques to confirm exploitation."

                    plan_items.append({
                        "id": rt.get("finding_id", ""),
                        "endpoint": rt.get("affected_url", ""),
                        "vuln_type": rt.get("vuln_type", "unknown"),
                        "attack_vector": f"Retest: {rt.get('title', '')}",
                        "tools": self._get_retest_tools(rt.get("vuln_type", "")),
                        "payloads": [],
                        "reasoning": reasoning,
                        "cwe_ids": cwe_ids,
                        "cve_ids": cve_ids,
                    })
            except json.JSONDecodeError:
                logger.error("Invalid AGENT_RETEST_ITEMS JSON")
                plan_items = []
        else:
            try:
                if isinstance(ctx_plan, list):
                    plan_items = ctx_plan
                else:
                    plan_items = json.loads(plan_json)
            except json.JSONDecodeError:
                logger.error("Invalid AGENT_ATTACK_PLAN JSON — falling back to autonomous mode")
                plan_items = []

        if not plan_items:
            logger.warning("No attack plan items — running as autonomous specialist")
            # Fall back to autonomous warmup + discovery queue mode
            await self._run_warmup_phase()
            # Run abbreviated autonomous loop (limited iterations)
            self._iteration_count = 0
            self._consecutive_llm_failures = 0
            self._last_action_key = ""
            self._repeat_count = 0
            max_iters = int(os.getenv("AGENT_MAX_DIRECTED_ITERS", "50"))
            while self._running and self._iteration_count < max_iters:
                self._iteration_count += 1
                work_items = self._consume_discovery_queue()
                if work_items:
                    for item in work_items[:3]:
                        result = await self._browser_investigate(item)
                        self._publish_discoveries(result, item)
                        await self._check_for_findings(
                            {"action_type": "browser", "target": item.get("url", item.get("value", ""))},
                            result,
                        )
                else:
                    action = await self._decide_next_action()
                    if action:
                        result = await self._execute_action(action)
                        self._update_memory(action, result)
                        self._publish_discoveries(result)
                        await self._check_for_findings(action, result)
                await asyncio.sleep(DECISION_INTERVAL_SECONDS)
            await self._cleanup()
            return

        spec_name = self.specialty_name if self.specialty else "generic"
        if self._mission_brief:
            logger.info("=== MISSION BRIEF ===\n%s", self._mission_brief[:500])
        logger.info(
            "=== DIRECTED MODE [%s]: %d plan items, stage=%s ===",
            spec_name, len(plan_items), pipeline_stage,
        )

        # Warmup: browse target once to establish browser context
        await self._run_warmup_phase()

        scope_domains = self._get_scope_domains()
        base_url = (
            self.scope.get("start_url")
            or self.scope.get("target_url")
            or (f"http://{scope_domains[0]}" if scope_domains else "")
        )

        total_findings = 0

        # --- Phase 5: Detect and execute exploit chains first ---
        chaining_enabled = os.getenv("EXPLOIT_CHAINING_ENABLED", "true").lower() == "true"
        if chaining_enabled:
            chain_groups: Dict[str, List[Dict]] = {}
            standalone_items: List[Dict] = []
            for item in plan_items:
                cid = item.get("chain_id")
                if cid:
                    chain_groups.setdefault(cid, []).append(item)
                else:
                    standalone_items.append(item)

            if chain_groups:
                from apps.unified_agent.exploit_chain_planner import ChainState
                logger.info(
                    "=== EXPLOIT CHAINING: %d chains (%d items), %d standalone ===",
                    len(chain_groups),
                    sum(len(v) for v in chain_groups.values()),
                    len(standalone_items),
                )
                for cid, chain_items in chain_groups.items():
                    if not self._running:
                        break
                    sorted_items = self._topological_sort_chain(chain_items)
                    chain_state = ChainState(chain_id=cid, run_id=self.run_id)
                    chain_findings = await self._execute_chain(
                        cid, sorted_items, chain_state, base_url,
                    )
                    total_findings += chain_findings

                # Replace plan_items with standalone items only
                plan_items = standalone_items
                if not plan_items:
                    logger.info("All plan items were chain items — directed mode complete")
                    await self._cleanup()
                    return

        for idx, item in enumerate(plan_items):
            if not self._running:
                break

            item_id = item.get("id", f"item-{idx}")
            endpoint = item.get("endpoint", base_url)
            vuln_type = item.get("vuln_type", "unknown")
            attack_vector = item.get("attack_vector", "")
            tools = item.get("tools", [])
            payloads = item.get("payloads", [])
            reasoning = item.get("reasoning", "")

            logger.info(
                "=== PLAN ITEM %d/%d: %s on %s [%s] ===",
                idx + 1, len(plan_items), vuln_type, endpoint[:80], item_id,
            )

            item_findings = []

            # Step 1: Browser probe — navigate to endpoint, observe behavior
            try:
                goal = (
                    f"Test for {vuln_type} vulnerability at {endpoint}. "
                    f"Attack vector: {attack_vector}. "
                )
                if payloads:
                    goal += f"Try these payloads: {', '.join(payloads[:5])}. "
                if reasoning:
                    goal += f"Context: {reasoning}"

                # Select playbook if available
                playbook = None
                if self.specialty and self.specialty.attack_playbooks:
                    # Map vuln_type to playbook
                    _type_to_playbook = {
                        # SQL Injection variants
                        "sqli": "sqli_form", "sql_injection": "sqli_form",
                        "sqli_blind": "sqli_blind_boolean", "blind_sqli": "sqli_blind_boolean",
                        "sqli_boolean": "sqli_blind_boolean",
                        "sqli_time": "sqli_time_based", "time_based_sqli": "sqli_time_based",
                        "sqli_second_order": "sqli_second_order", "second_order_sqli": "sqli_second_order",
                        # XSS variants (BUG FIX: stored_xss now routes to stored_xss, not reflected)
                        "xss": "reflected_xss", "reflected_xss": "reflected_xss",
                        "xss_reflected": "reflected_xss",
                        "stored_xss": "stored_xss", "xss_stored": "stored_xss",
                        "persistent_xss": "stored_xss",
                        "xss_dom": "xss_dom", "dom_xss": "xss_dom", "dom_based_xss": "xss_dom",
                        "xss_csp": "xss_csp_bypass", "csp_bypass": "xss_csp_bypass",
                        # Auth
                        "auth_bypass": "auth_bypass", "authentication": "auth_bypass",
                        "default_credentials": "auth_bypass", "weak_password": "auth_bypass",
                        # JWT
                        "jwt": "jwt_deep", "jwt_bypass": "jwt_deep", "jwt_attack": "jwt_deep",
                        "jwt_none": "jwt_deep", "jwt_confusion": "jwt_deep",
                        # Access control
                        "idor": "idor", "access_control": "idor",
                        "broken_access_control": "idor",
                        "mass_assignment": "mass_assignment", "parameter_tampering": "mass_assignment",
                        # Path traversal
                        "path_traversal": "path_traversal", "lfi": "path_traversal",
                        "directory_traversal": "path_traversal", "file_inclusion": "path_traversal",
                        # SSTI
                        "ssti": "ssti_deep", "template_injection": "ssti_deep",
                        "server_side_template_injection": "ssti_deep",
                        # SSRF
                        "ssrf": "ssrf_basic", "server_side_request_forgery": "ssrf_basic",
                        "ssrf_cloud": "ssrf_cloud_metadata", "cloud_metadata": "ssrf_cloud_metadata",
                        # NoSQL / XXE / XML
                        "nosql": "nosql_injection", "nosql_injection": "nosql_injection",
                        "mongodb_injection": "nosql_injection",
                        "xxe": "xxe", "xml_external_entity": "xxe",
                        "xml_injection": "xml_injection", "soap_injection": "xml_injection",
                        "saml_attack": "xml_injection",
                        # Advanced
                        "race_condition": "race_condition", "toctou": "race_condition",
                        "prototype_pollution": "prototype_pollution",
                        "http_smuggling": "http_smuggling", "request_smuggling": "http_smuggling",
                        "cache_poisoning": "cache_poisoning", "web_cache_poisoning": "cache_poisoning",
                        "graphql": "graphql_attacks", "graphql_injection": "graphql_attacks",
                        "websocket": "websocket_attacks", "websocket_hijacking": "websocket_attacks",
                        "cors": "cors_exploit", "cors_misconfiguration": "cors_exploit",
                        "cors_advanced": "cors_advanced", "cors_bypass": "cors_advanced",
                        "host_header": "host_header", "host_header_injection": "host_header",
                        # File upload / deserialization
                        "file_upload": "file_upload_advanced", "unrestricted_upload": "file_upload_advanced",
                        "deserialization": "deserialization", "insecure_deserialization": "deserialization",
                        # Open redirect
                        "open_redirect": "open_redirect", "redirect": "open_redirect",
                        "open_redirect_chain": "open_redirect_chains", "redirect_chain": "open_redirect_chains",
                        # Command injection
                        "command_injection": "command_injection", "cmdi": "command_injection",
                        "os_command": "command_injection", "shell_injection": "command_injection",
                        "rce": "command_injection",
                        # CRLF
                        "crlf": "crlf_injection", "crlf_injection": "crlf_injection",
                        "http_response_splitting": "crlf_injection", "header_injection": "crlf_injection",
                        # OAuth
                        "oauth": "oauth_attacks", "oauth_bypass": "oauth_attacks",
                        "redirect_uri": "oauth_attacks", "sso_bypass": "oauth_attacks",
                        # MFA
                        "mfa_bypass": "mfa_bypass", "2fa_bypass": "mfa_bypass",
                        "otp_bypass": "mfa_bypass", "totp_bypass": "mfa_bypass",
                        # Session fixation
                        "session_fixation": "session_fixation", "session_hijack": "session_fixation",
                        # LDAP
                        "ldap_injection": "ldap_injection", "ldap": "ldap_injection",
                        # XPath
                        "xpath_injection": "xpath_injection", "xpath": "xpath_injection",
                        # Clickjacking
                        "clickjacking": "clickjacking", "ui_redressing": "clickjacking",
                        "frame_injection": "clickjacking",
                        # CSRF
                        "csrf": "csrf_deep", "cross_site_request_forgery": "csrf_deep",
                        "csrf_bypass": "csrf_deep",
                        # HPP
                        "hpp": "hpp", "parameter_pollution": "hpp",
                        "http_parameter_pollution": "hpp",
                        # Rate limiting
                        "rate_limit": "rate_limit_bypass", "rate_limit_bypass": "rate_limit_bypass",
                        "brute_force": "rate_limit_bypass",
                        # Subdomain takeover
                        "subdomain_takeover": "subdomain_takeover", "dangling_cname": "subdomain_takeover",
                        # Session puzzling
                        "session_puzzling": "session_puzzling", "session_variable_overwrite": "session_puzzling",
                        # Password reset
                        "insecure_password_reset": "insecure_password_reset",
                        "password_reset": "insecure_password_reset",
                        "password_reset_poisoning": "insecure_password_reset",
                        # v27: Privilege escalation
                        "privilege_escalation": "privilege_escalation", "priv_esc": "privilege_escalation",
                        "vertical_escalation": "privilege_escalation", "horizontal_escalation": "privilege_escalation",
                        # v27: Account takeover
                        "account_takeover": "account_takeover", "ato": "account_takeover",
                        "credential_stuffing": "account_takeover",
                        # v27: Business logic
                        "business_logic": "business_logic_abuse", "logic_flaw": "business_logic_abuse",
                        "workflow_bypass": "business_logic_abuse", "price_manipulation": "business_logic_abuse",
                        # v27: Info disclosure
                        "info_disclosure": "info_disclosure_deep", "information_disclosure": "info_disclosure_deep",
                        "debug_endpoint": "info_disclosure_deep",
                        # v27: Insecure randomness
                        "insecure_randomness": "insecure_randomness", "weak_prng": "insecure_randomness",
                        "predictable_token": "insecure_randomness",
                        # v27: Workflow manipulation
                        "workflow_manipulation": "workflow_manipulation", "step_bypass": "workflow_manipulation",
                        # v27: API abuse
                        "api_abuse": "api_abuse", "bfla": "api_abuse",
                        "bola": "api_abuse", "excessive_data": "api_abuse",
                        # v27: Cryptographic weaknesses
                        "cryptographic_weakness": "cryptographic_weaknesses", "weak_tls": "cryptographic_weaknesses",
                        "padding_oracle": "cryptographic_weaknesses",
                    }
                    playbook = _type_to_playbook.get(vuln_type.lower())

                browser_params = {"goal": goal, "max_iterations": 20}
                if playbook:
                    browser_params["playbook"] = playbook

                logger.info("  Step 1: Browser probe on %s (playbook=%s)", endpoint[:60], playbook)
                browser_result = await self._execute_browser_action(endpoint, browser_params)
                browser_findings = browser_result.get("findings", [])
                if browser_findings:
                    item_findings.extend(browser_findings)
                    logger.info("  Browser found %d potential findings", len(browser_findings))

            except Exception as e:
                logger.warning("  Browser probe failed: %s", e)

            # Step 2: CLI tools — run assigned tools against the endpoint
            for tool_id in tools:
                if not self._running:
                    break

                # Map tool names to command IDs if needed
                cmd_id = tool_id
                if tool_id in self._BINARY_TO_COMMAND:
                    cmd_id = self._BINARY_TO_COMMAND[tool_id]
                if cmd_id not in COMMAND_TO_RUNNER:
                    logger.debug("  Skipping unknown tool: %s", tool_id)
                    continue

                try:
                    logger.info("  Step 2: CLI tool %s on %s", cmd_id, endpoint[:60])
                    cli_result = await self._execute_cli_tool(
                        cmd_id,
                        {"base_url": endpoint, "target": endpoint},
                    )
                    cli_findings = cli_result.get("findings", [])
                    if cli_findings:
                        item_findings.extend(cli_findings)
                        logger.info("  CLI %s found %d findings", cmd_id, len(cli_findings))
                except Exception as e:
                    logger.warning("  CLI tool %s failed: %s", cmd_id, e)

            # Step 3: Browser confirmation — if CLI found something, verify in browser
            if item_findings and self._running:
                try:
                    confirm_goal = (
                        f"CONFIRM the {vuln_type} vulnerability at {endpoint}. "
                        f"Previous testing found {len(item_findings)} potential issues. "
                        f"Navigate to the endpoint and manually verify the vulnerability exists. "
                        f"Take screenshots of the exploit working."
                    )
                    logger.info("  Step 3: Browser confirmation for %d findings", len(item_findings))
                    confirm_result = await self._execute_browser_action(
                        endpoint, {"goal": confirm_goal, "max_iterations": 10},
                    )
                    confirm_findings = confirm_result.get("findings", [])
                    if confirm_findings:
                        item_findings.extend(confirm_findings)
                except Exception as e:
                    logger.debug("  Browser confirmation failed: %s", e)

            # Publish discoveries from this plan item
            for finding_dict in item_findings:
                if isinstance(finding_dict, dict):
                    self._publish_discoveries({"findings": [finding_dict]})

            total_findings += len(item_findings)
            logger.info(
                "  Plan item %s complete: %d findings (total so far: %d)",
                item_id, len(item_findings), total_findings,
            )

            # Heartbeat between plan items
            await self._maybe_send_heartbeat()

        logger.info(
            "=== DIRECTED MODE COMPLETE [%s]: %d/%d items executed, %d total findings ===",
            spec_name, min(idx + 1, len(plan_items)) if plan_items else 0,
            len(plan_items), total_findings,
        )

        await self._cleanup()

    @staticmethod
    def _get_retest_tools(vuln_type: str) -> List[str]:
        """Map vulnerability type to CLI tools for retesting."""
        _type_tools = {
            "sqli": ["vuln.sqli"],
            "sql_injection": ["vuln.sqli"],
            "xss": ["vuln.xss"],
            "reflected_xss": ["vuln.xss"],
            "stored_xss": ["vuln.xss"],
            "crlf": ["vuln.crlf"],
            "cmdi": ["vuln.cmdi"],
            "command_injection": ["vuln.cmdi"],
            "ssti": ["vuln.cmdi"],
            "ssrf": ["vuln.sqli"],
        }
        return _type_tools.get(vuln_type.lower(), ["vuln.sqli"])

    # ── Discovery queue helpers ──────────────────────────────────

    def _load_curated_bypasses(self) -> None:
        """Load curated bypasses from prior engagements (Phase 5).

        Reads SUCCESSFUL_BYPASSES from client_memory and registers each
        with the ReflectionEngine so the agent starts with cross-engagement
        knowledge about what works against similar defenses.
        """
        try:
            import json
            import os
            import httpx

            api_url = os.getenv("VEXT_API_URL", "")
            internal_token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
            customer_id = os.getenv("CUSTOMER_ID", "ctf-training")

            if not api_url or not internal_token:
                return

            # Direct DB query via discovery queue Redis (avoid HTTP call)
            # Fallback: use API endpoint if available
            if self.discovery_queue and hasattr(self.discovery_queue, '_redis'):
                redis_client = self.discovery_queue._redis
                if redis_client:
                    # Try loading from Redis-cached client_memory
                    cache_key = f"learning:{customer_id}:SUCCESSFUL_BYPASSES"
                    try:
                        cached = redis_client.get(cache_key)
                        if cached:
                            bypasses = json.loads(cached)
                            loaded = 0
                            for bypass in bypasses[:10]:  # Max 10 to keep context small
                                self._reflection_engine.register_known_bypass(bypass)
                                loaded += 1
                            if loaded > 0:
                                logger.info(
                                    "Loaded %d curated bypasses from prior engagements",
                                    loaded,
                                )
                            return
                    except Exception:
                        pass

            # Fallback: HTTP call to learning library endpoint
            try:
                resp = httpx.get(
                    f"{api_url}/api/v1/internal/customers/{customer_id}/learning-library",
                    headers={"X-Internal-Token": internal_token},
                    timeout=10,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    bypasses_data = data.get("library", {}).get("SUCCESSFUL_BYPASSES", {})
                    bypasses = bypasses_data.get("data", [])
                    loaded = 0
                    for bypass in bypasses[:10]:
                        self._reflection_engine.register_known_bypass(bypass)
                        loaded += 1
                    if loaded > 0:
                        logger.info(
                            "Loaded %d curated bypasses from learning library API",
                            loaded,
                        )
            except Exception:
                pass

        except Exception as e:
            logger.debug("Failed to load curated bypasses: %s", e)

    def _consume_bypass_stream(self) -> None:
        """Consume working bypasses broadcast by other agents (Phase 4).

        Reads from disc:{run_id}:bypass stream and registers each bypass
        with the ReflectionEngine so adapted techniques can leverage
        cross-agent discoveries.
        """
        if not self._reflection_engine or not self._reflection_engine.enabled:
            return
        if not self.discovery_queue or not hasattr(self.discovery_queue, '_redis'):
            return

        run_id = self.run_id or self.program_id
        stream_key = f"disc:{run_id}:bypass"
        group_name = f"agent-bypass-{self.agent_id}"

        try:
            redis_client = self.discovery_queue._redis
            if not redis_client:
                return

            # Ensure consumer group exists (once per session)
            if not hasattr(self, '_bypass_group_created'):
                try:
                    redis_client.xgroup_create(stream_key, group_name, id="0", mkstream=True)
                except Exception as e:
                    if "BUSYGROUP" not in str(e):
                        return
                self._bypass_group_created = True

            # Read new bypass messages
            import json
            msgs = redis_client.xreadgroup(
                groupname=group_name,
                consumername=self.agent_id,
                streams={stream_key: ">"},
                count=10,
                block=0,
            )

            if not msgs:
                return

            for stream, entries in msgs:
                for msg_id, fields in entries:
                    try:
                        data = json.loads(fields.get("data", "{}"))
                        # Don't consume our own bypasses
                        if data.get("agent_id") != self.agent_id:
                            self._reflection_engine.register_known_bypass(data)
                    except Exception:
                        pass
                    redis_client.xack(stream_key, group_name, msg_id)

        except Exception as e:
            logger.debug("Bypass stream consume error: %s", e)

    def _consume_discovery_queue(self) -> List[Dict]:
        """Read work items from Redis Streams discovery queues."""
        if not self.discovery_queue or not self.specialty:
            return []
        try:
            items = self.discovery_queue.consume(
                discovery_types=self.specialty.subscribes_to,
                count=5,
                block_ms=1000,
            )
            # Sort by discovery type priority — high-value types first
            if items:
                items.sort(key=lambda x: _TYPE_PRIORITY.get(x.get("_type", "endpoint"), 5))
            return items
        except Exception as e:
            logger.debug("Discovery queue consume error: %s", e)
            return []

    def _handle_shared_script(self, work_item: Dict) -> Dict:
        """Handle a shared script received from another agent.

        Saves the script to /work/runs/{run_id}/shared/ and adds it to
        agent memory so the LLM knows it can use/adapt the shared content.
        """
        import re
        data = work_item.get("data", work_item)
        # Handle both raw data and nested JSON from Redis
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except (json.JSONDecodeError, TypeError):
                data = {"content": data}

        name = data.get("name", "shared_script")
        content = data.get("content", "")
        author = data.get("author_specialty", "unknown")
        description = data.get("description", "")

        if not content:
            return {"status": "SKIPPED", "reason": "Empty shared script"}

        # Save to shared workspace
        shared_dir = f"/work/runs/{self.run_id}/shared"
        os.makedirs(shared_dir, exist_ok=True)
        safe_name = re.sub(r'[^a-zA-Z0-9_\-.]', '_', name)
        path = os.path.join(shared_dir, safe_name)
        with open(path, "w") as f:
            f.write(content)

        # Add to agent memory for LLM context
        summary = f"Received shared script '{name}' from {author} agent"
        if description:
            summary += f": {description[:200]}"
        summary += f" (saved to {path})"
        self.memory.record_discovery("shared_script", summary)

        logger.info("Saved shared script '%s' from %s (%d bytes) -> %s", name, author, len(content), path)
        return {"status": "OK", "message": summary, "path": path}

    # ── Self-Evolution: Strategy accumulation + swarm directive ─────────

    _STRATEGY_TEMPLATES = {
        "WAF_BLOCK": "WAF blocks {endpoint} — use browser-only or target API endpoints instead",
        "RATE_LIMIT": "Rate limited on {endpoint} — slow down, rotate headers, try alternate paths",
        "SANITIZATION": "Input sanitized on {endpoint} — try encoding variants or DOM-based techniques",
        "AUTH_BARRIER": "Auth blocks {endpoint} — find unauthenticated paths or try default creds first",
        "HARDENING": "Hardened endpoint {endpoint} — deprioritize, focus elsewhere",
    }

    def _maybe_evolve_strategy(self, action_result: Dict, action: Dict) -> None:
        """Accumulate strategy-level learnings from repeated failure patterns.

        Called after each action execution. When 3+ failures of the same class
        accumulate, adds a deterministic strategy note to self._evolved_strategies.
        No LLM calls — pure pattern matching.
        """
        success = action_result.get("success", False)
        target = action.get("target", "")[:40]

        if not success:
            # Classify failure from action result
            error = str(action_result.get("error", action_result.get("stderr", "")))[:500].lower()
            fc = "UNKNOWN"
            if any(w in error for w in ("403", "forbidden", "waf", "blocked", "cloudflare", "captcha")):
                fc = "WAF_BLOCK"
            elif any(w in error for w in ("429", "rate limit", "too many", "throttl")):
                fc = "RATE_LIMIT"
            elif any(w in error for w in ("sanitiz", "escaped", "encoded", "filtered")):
                fc = "SANITIZATION"
            elif any(w in error for w in ("401", "unauthorized", "auth", "login required")):
                fc = "AUTH_BARRIER"
            elif any(w in error for w in ("timeout", "timed out")):
                fc = "TIMEOUT"

            if fc == "UNKNOWN":
                return

            self._failure_class_counts[fc] = self._failure_class_counts.get(fc, 0) + 1

            # On 3rd failure of same class, add strategy note
            if self._failure_class_counts[fc] == 3:
                template = self._STRATEGY_TEMPLATES.get(fc)
                if template and len(self._evolved_strategies) < 5:
                    note = template.format(endpoint=target or "target")
                    self._evolved_strategies.append(note)
                    logger.info("Strategy evolved: %s (after %d %s failures)", note, 3, fc)

                    # Publish to Redis for swarm directive aggregation
                    self._publish_strategy_proposal(fc, note)

                # P1.3: Track WAF-blocked domains — CLI tools skip these, use browser instead
                if fc == "WAF_BLOCK":
                    target_host = self._extract_host(action.get("target", ""))
                    if target_host:
                        if not hasattr(self, '_waf_blocked_domains'):
                            self._waf_blocked_domains = set()
                        self._waf_blocked_domains.add(target_host)
                        logger.info("WAF auto-adapt: domain '%s' marked as WAF-blocked — CLI tools will skip, browser only", target_host)

        elif success and action_result.get("adaptation_round", 0) > 0:
            # Successful bypass — record what worked
            action_type = action.get("action_type", "?")
            note = f"PROVEN: {action_type} works on {target} after adaptation (bypass confirmed)"
            if len(self._evolved_strategies) < 5:
                self._evolved_strategies.append(note)
                logger.info("Strategy evolved: %s", note)
                self._publish_strategy_proposal("BYPASS_FOUND", note)

    def _publish_strategy_proposal(self, failure_class: str, note: str) -> None:
        """Publish strategy proposal to Redis for swarm directive aggregation."""
        if not self.discovery_queue or not self.discovery_queue.available:
            return
        try:
            self.discovery_queue.publish("strategy_proposal", {
                "agent_id": self.agent_id,
                "specialty": self.specialty_name,
                "failure_class": failure_class,
                "strategy": note,
            })
        except Exception:
            pass

    def _check_swarm_directive(self) -> None:
        """Read the current swarm directive (if any) from Redis.

        Called every 5th iteration to avoid Redis overhead every cycle.
        Updates self._current_swarm_directive.
        """
        self._swarm_directive_check_counter += 1
        if self._swarm_directive_check_counter % 5 != 0:
            return

        if not self.discovery_queue or not self.discovery_queue.available:
            return
        try:
            run_id = self.run_id or self.program_id
            redis_client = self.discovery_queue._redis
            raw = redis_client.get(f"swarm_directive:{run_id}")
            if raw:
                directive = raw if isinstance(raw, str) else raw.decode()
                if directive != self._current_swarm_directive:
                    self._current_swarm_directive = directive
                    logger.info("Swarm directive received: %s", directive[:100])
        except Exception:
            pass

    def _check_drain_signal(self) -> None:
        """Check if the Run Controller has requested a graceful drain.

        When vext:run:{run_id}:drain_signal is set, flush any pending findings
        to the API and set _running=False to exit the main loop cleanly.
        This ensures no buffered data is lost when the namespace is deleted.
        """
        if not self.discovery_queue or not self.discovery_queue.available:
            return
        try:
            run_id = self.run_id or self.program_id
            redis_client = self.discovery_queue._redis
            if not redis_client.get(f"vext:run:{run_id}:drain_signal"):
                return

            logger.info("[%s] Drain signal received — flushing findings and exiting", run_id[:8] if run_id else "?")

            # Flush any pending findings that were buffered locally
            try:
                self._flush_pending_findings()
            except Exception as e:
                logger.warning("Drain flush failed: %s", e)

            self._running = False
        except Exception:
            pass

    def _flush_pending_findings(self) -> None:
        """Best-effort flush of any pending/buffered findings to the API."""
        # Findings are already POSTed immediately on discovery, so this is a
        # safety-net for any that are staged but not yet submitted.
        try:
            if hasattr(self, "_staged_findings") and self._staged_findings:
                for finding in self._staged_findings:
                    try:
                        self._submit_finding(finding)
                    except Exception:
                        pass
                self._staged_findings.clear()
        except Exception:
            pass

    def _read_attack_slate(self) -> None:
        """Read the shared attack slate from Redis.

        Called every 3rd iteration. The slate contains a coherent picture of the
        full attack surface (endpoints, tech stack, WAF status, coverage) that the
        orchestrator compacts from all discovery streams and heartbeats.
        """
        if not self._attack_slate_client:
            return
        try:
            data = self._attack_slate_client.read()
            if data:
                self._attack_slate = data
                # Also contribute our own discoveries back
                if hasattr(self, 'memory') and self.memory:
                    findings_count = len(getattr(self.memory, 'potential_findings', []))
                    self._attack_slate_client.contribute(
                        "agent_status",
                        {
                            self.agent_id: {
                                "specialty": getattr(self, 'specialty_name', 'unknown'),
                                "findings": findings_count,
                                "iteration": self._iteration_count,
                            }
                        },
                    )
        except Exception:
            pass

    def _format_slate_for_prompt(self) -> str:
        """Format the attack slate as compact context for LLM prompt."""
        if not self._attack_slate:
            return ""
        try:
            if self._attack_slate_client:
                return self._attack_slate_client.format_for_prompt(max_chars=1536)
        except Exception:
            pass
        return ""

    def _check_intent_updates(self) -> None:
        """Check for mid-run engagement intent reclassification from orchestrator.

        Called every 5th iteration. Reads from disc:{run_id}:intent_update
        stream. If the run's intent changed, update self._engagement_profile
        so quality gates and behavior adapt immediately.
        """
        self._reclass_check_counter += 1
        if self._reclass_check_counter % 5 != 0:
            return

        if not self.discovery_queue or not self.discovery_queue.available:
            return

        try:
            run_id = self.run_id or self.program_id
            redis_client = self.discovery_queue._redis
            if not redis_client:
                return

            stream_key = f"disc:{run_id}:intent_update"
            group_name = f"agent-intent-{self.agent_id}"

            # Create consumer group once
            if not self._intent_update_group_created:
                try:
                    redis_client.xgroup_create(stream_key, group_name, id="0", mkstream=True)
                except Exception as e:
                    if "BUSYGROUP" not in str(e):
                        return
                self._intent_update_group_created = True

            msgs = redis_client.xreadgroup(
                groupname=group_name,
                consumername=self.agent_id,
                streams={stream_key: ">"},
                count=5,
                block=0,
            )
            if not msgs:
                return

            for stream, entries in msgs:
                for msg_id, fields in entries:
                    try:
                        data = json.loads(fields.get("data", "{}"))
                        new_intent = data.get("engagement_intent", "")
                        if new_intent:
                            # Map intent to profile
                            profile_map = {
                                "CTF_FLAG": CTF_EXPLOIT,
                                "BUG_BOUNTY": BUG_BOUNTY_STRICT,
                                "CLIENT_COMPLIANCE": CLIENT_COMPLIANCE,
                            }
                            new_profile = profile_map.get(new_intent, "")
                            if new_profile and new_profile != self._engagement_profile:
                                logger.info(
                                    "INTENT UPDATE: %s → %s (source=%s)",
                                    self._engagement_profile, new_profile,
                                    data.get("source", "unknown"),
                                )
                                self._engagement_profile = new_profile
                    except Exception:
                        pass
                    redis_client.xack(stream_key, group_name, msg_id)

        except Exception as e:
            logger.debug("Intent update check error: %s", e)

    def _publish_reclassification_signal(
        self, proposed_intent: str, confidence: float, evidence: str
    ) -> None:
        """Publish a reclassification signal when action results contradict current intent.

        The orchestrator aggregates these across agents and requires 2+ to agree
        before actually reclassifying the run.
        """
        if not self.discovery_queue or not self.discovery_queue.available:
            return
        try:
            run_id = self.run_id or self.program_id
            redis_client = self.discovery_queue._redis
            if not redis_client:
                return
            stream_key = f"disc:{run_id}:reclassification"
            redis_client.xadd(stream_key, {
                "data": json.dumps({
                    "proposed_intent": proposed_intent,
                    "confidence": confidence,
                    "evidence": evidence[:500],
                    "agent_id": self.agent_id,
                    "specialty": self.specialty_name or "",
                }),
                "agent_id": self.agent_id,
            })
            redis_client.expire(stream_key, 86400)
        except Exception as e:
            logger.debug("Reclassification signal publish error: %s", e)

    def _check_reclassification_signals(self, action_result: dict) -> None:
        """Check if action results contain signals contradicting the current intent.

        Called after each action execution. Detects:
        - Flag patterns in response when classified as BUG_BOUNTY → signal CTF
        - Production security headers/WAF on target classified as CTF → signal production
        """
        if not action_result:
            return

        import re
        stdout = str(action_result.get("stdout", "") or "")
        if len(stdout) < 10:
            return

        current_is_ctf = self._engagement_profile == CTF_EXPLOIT

        # If we're in bug bounty mode and find a flag → should be CTF
        if not current_is_ctf:
            flag_pattern = re.compile(r"flag\{[a-zA-Z0-9_\-]{3,200}\}", re.IGNORECASE)
            if flag_pattern.search(stdout):
                self._publish_reclassification_signal(
                    "CTF_FLAG", 0.9, f"Found flag pattern in action output"
                )
                return

        # If we're in CTF mode and see production indicators → might be real target
        if current_is_ctf:
            prod_signals = 0
            stdout_lower = stdout.lower()
            for header in ("strict-transport-security", "content-security-policy",
                          "x-frame-options", "permissions-policy"):
                if header in stdout_lower:
                    prod_signals += 1
            if prod_signals >= 3:
                self._publish_reclassification_signal(
                    "BUG_BOUNTY", 0.6, f"Found {prod_signals} production security headers"
                )

    def _mark_url_tested(self, url: str) -> None:
        """Mark URL as tested in shared Redis set (cross-agent dedup).

        All agents in the same run share a single Redis set. When one agent
        tests a URL, others will skip it via _is_url_tested().
        """
        if not self.discovery_queue or not self.discovery_queue.available:
            return
        try:
            key = f"tested:{self.run_id}"
            self.discovery_queue.redis.sadd(key, url)
            self.discovery_queue.redis.expire(key, 86400)  # 24h TTL
        except Exception:
            pass

    def _is_url_tested(self, url: str) -> bool:
        """Check if another agent already tested this URL."""
        if not self.discovery_queue or not self.discovery_queue.available:
            return False
        try:
            key = f"tested:{self.run_id}"
            return bool(self.discovery_queue.redis.sismember(key, url))
        except Exception:
            return False

    def _mark_url_published(self, url: str) -> None:
        """Mark URL as published in shared Redis set (cross-agent publish dedup)."""
        if not self.discovery_queue or not self.discovery_queue.available:
            return
        try:
            key = f"published_urls:{self.run_id}"
            self.discovery_queue.redis.sadd(key, url)
            self.discovery_queue.redis.expire(key, 86400)
        except Exception:
            pass

    def _is_url_already_published(self, url: str) -> bool:
        """Check if any agent already published this URL to the discovery queue."""
        if not self.discovery_queue or not self.discovery_queue.available:
            return False
        try:
            key = f"published_urls:{self.run_id}"
            return bool(self.discovery_queue.redis.sismember(key, url))
        except Exception:
            return False

    def _get_waf_alternative_action(self, blocked_domain: str) -> Optional[Dict]:
        """Find productive work when primary domain is WAF-blocked.

        Priority: unvisited subdomain → WAF-safe CLI tool → None (caller sleeps).
        """
        # 1. Try a subdomain that isn't blocked
        sub_url = self._get_unvisited_subdomain_url(exclude_domain=blocked_domain)
        if sub_url:
            return {
                "action_type": "browser",
                "target": sub_url,
                "params": {"goal": f"Explore alternative subdomain while {blocked_domain} is WAF-blocked"},
                "reasoning": f"WAF redirect: {blocked_domain} blocked, pivoting to subdomain",
            }

        # 2. Run a WAF-safe CLI tool
        if blocked_domain.startswith("http://") or blocked_domain.startswith("https://"):
            _waf_url = blocked_domain.rstrip("/")
        else:
            _waf_url = f"https://{blocked_domain}"
        base_url = self.scope.get("start_url") or self.scope.get("target_url") or _waf_url
        waf_tool = self._get_waf_safe_tool_action(base_url)
        if waf_tool:
            return waf_tool

        return None

    def _get_waf_safe_tool_action(self, base_url: str) -> Optional[Dict]:
        """Pick an unrun CLI tool that won't trigger WAF (DNS, SSL, secrets)."""
        ran = set(getattr(self, '_ran_tool_ids', set()))
        for tool_id, desc in _WAF_SAFE_TOOLS:
            if tool_id not in ran and tool_id in COMMAND_TO_RUNNER:
                return {
                    "action_type": "cli_tool",
                    "target": tool_id,
                    "params": {"base_url": base_url, "target": base_url},
                    "reasoning": f"WAF-safe fallback: {desc} (no HTTP to target)",
                }
        return None

    def _get_unvisited_subdomain_url(self, exclude_domain: str = "") -> Optional[str]:
        """Find an unvisited subdomain URL from discovery data.

        Reads subdomain discoveries from Redis stream (peek, don't consume).
        Filters by: not visited, not WAF-blocked, in scope.
        """
        if not self.discovery_queue or not self.discovery_queue.available:
            return None
        try:
            key = f"disc:{self.run_id}:subdomain"
            entries = self.discovery_queue.redis.xrange(key, count=100)
            candidates = []
            for _id, data in entries:
                raw = data.get("data", "{}")
                try:
                    item = json.loads(raw) if isinstance(raw, str) else raw
                except Exception:
                    continue
                url = item.get("url") or item.get("value", "")
                if not url:
                    continue
                if not url.startswith("http"):
                    url = f"https://{url}"
                domain = urlparse(url).hostname or ""
                if domain == exclude_domain:
                    continue
                if url in self._visited_urls:
                    continue
                if self._is_url_tested(url):
                    continue
                if not self._waf_coordinator.check_domain_ok(domain):
                    continue
                candidates.append(url)
            if candidates:
                return random.choice(candidates)
        except Exception as e:
            logger.debug("_get_unvisited_subdomain_url error: %s", e)
        return None

    def _build_analyze_content(self) -> str:
        """Build meaningful content for the analyze fallback action."""
        parts = []
        recent = self._action_history[-3:] if self._action_history else []
        for a in recent:
            target = a.get("target", "unknown")
            result = a.get("result_summary", "")
            if result:
                parts.append(f"- {target}: {result[:200]}")
        techs = self.memory.get_context_for_llm().get("technologies", [])
        if techs:
            parts.append(f"Technologies: {', '.join(techs[:10])}")
        scope_domains = self._get_scope_domains()
        for d in scope_domains[:3]:
            if d.startswith("*."):
                d = d[2:]
            blocks = self._waf_coordinator.get_block_count(d)
            if blocks > 0:
                parts.append(f"WAF blocks on {d}: {blocks}")
        return "\n".join(parts) if parts else "Review action history for missed attack vectors"

    async def _browser_investigate(self, work_item: Dict) -> Dict:
        """Browser-first investigation of a discovery from the queue.

        Every work item gets browser attention first. The agent navigates to
        the target, sees the rendered page, then reasons about what to test.
        Pre-flight scope check ensures we never test out-of-scope URLs.
        Shared scripts are saved to workspace and added to agent memory.
        """
        item_type = work_item.get("_type", "endpoint")
        url = work_item.get("url", work_item.get("value", ""))
        context = work_item.get("context", {})

        # Handle shared scripts from other agents — save and add to memory
        if item_type == "shared_script":
            return self._handle_shared_script(work_item)

        # Reject bare filenames/paths that aren't real URLs (e.g. "httpd.txt", "httpmodules.php")
        if url and "://" not in url:
            return {"status": "SKIPPED", "reason": f"Not a URL: {url[:80]}"}

        # Reject static assets — .js, .css, images, fonts can't be attacked
        if url and _is_static_asset(url):
            logger.debug("Skipping static asset: %s", url[:80])
            return {"status": "SKIPPED", "reason": f"Static asset: {url[:80]}"}

        # Cross-agent dedup — skip URLs another agent already tested
        if url and self._is_url_tested(url):
            logger.debug("Skipping already-tested URL (cross-agent): %s", url[:80])
            return {"status": "SKIPPED", "reason": f"Already tested: {url[:80]}"}

        # Pre-flight scope check — reject out-of-scope URLs before navigating
        if url and not self._is_target_in_scope(url):
            scope_domains = self._get_scope_domains()
            scope_hint = ", ".join(scope_domains[:5]) if scope_domains else "unknown"
            logger.info("Skipping out-of-scope discovery: %s (allowed: %s)", url[:80], scope_hint)
            return {"status": "SKIPPED", "reason": f"Out of scope: {url[:80]}. ALLOWED: [{scope_hint}]"}

        # WAF cooldown check — return signal instead of sleeping (v38: redirect to alternative work)
        if url:
            try:
                domain = urlparse(url).hostname or ""
                if domain and not self._waf_coordinator.check_domain_ok(domain):
                    backoff = self._waf_coordinator.get_backoff_seconds(domain)
                    block_count = self._waf_coordinator.get_block_count(domain)
                    logger.info("WAF cooldown: %s (%.0fs remaining, %d blocks) — redirecting to alternative work",
                                domain, backoff, block_count)
                    return {
                        "status": "WAF_COOLDOWN",
                        "reason": f"WAF cooldown on {domain}: {backoff:.0f}s remaining ({block_count} blocks)",
                        "domain": domain,
                        "backoff_seconds": backoff,
                        "block_count": block_count,
                    }
            except Exception:
                pass

        # Agent-side rate limiting — WAF-adaptive profile + distributed delay
        if url and self._rate_limiter:
            try:
                domain = urlparse(url).hostname or ""
                if domain:
                    # Use WAF-adaptive profile instead of static config
                    profile = self._waf_coordinator.get_recommended_profile(domain)
                    # Distributed delay — stagger requests across agents
                    wait = self._waf_coordinator.acquire_request_slot(domain, self.agent_id)
                    if wait > 0.5:
                        await asyncio.sleep(wait)
                    while not self._rate_limiter.check_domain_quota(domain, profile=profile):
                        await asyncio.sleep(random.uniform(1, 5))
            except Exception:
                pass

        if not url:
            # Derive URL from scope for non-URL discoveries
            scope_domains = self._get_scope_domains()
            if scope_domains:
                url = self.scope.get("start_url") or f"http://{scope_domains[0]}"
            else:
                return {"error": "No URL in work item and no scope"}

        # Build specialty-aware browser goal
        specialty_desc = self.specialty.description if self.specialty else "general testing"
        goal = f"Investigate {item_type} discovery: {url}. Your specialty: {specialty_desc}."

        if item_type == "form_field":
            goal += f" Test this form for {specialty_desc}. Fields: {context.get('fields', 'unknown')}."
        elif item_type == "login_form":
            goal += " Test this login form for authentication vulnerabilities."
        elif item_type == "parameter":
            param_name = work_item.get("param", work_item.get("name", ""))
            goal += f" Test parameter '{param_name}' for injection vulnerabilities."
        elif item_type == "api_route":
            goal += " Map and test this API endpoint for auth bypass, data exposure, injection."
        elif item_type == "file_upload":
            goal += " Test this upload form for bypass, path traversal, and malicious content."
        elif item_type == "vulnerability":
            goal += " Validate this reported vulnerability — reproduce it and collect evidence."
        elif item_type == "jwt_token":
            goal += " Analyze this JWT token for algorithm confusion, weak secrets, claim tampering."

        logger.info("Browser investigating %s discovery: %s (specialty=%s)",
                    item_type, url[:80], self.specialty_name)

        # Execute browser action
        result = await self._execute_browser_action(url, {"goal": goal, "max_iterations": 15})

        # After browser, consider running specialty CLI tools if browser found something.
        # Heavy tools (nuclei, nikto) are excluded — they block for 20-30 min and
        # already run during RECON phase via operator SCAN_CHAIN.
        _HEAVY_TOOLS = {"web.dast_scan", "web.nikto_scan"}
        if self.specialty and self.specialty.primary_tools and result.get("findings"):
            for tool_id in self.specialty.primary_tools[:2]:
                if tool_id in _HEAVY_TOOLS:
                    continue
                if tool_id in COMMAND_TO_RUNNER:
                    logger.info("Post-browser CLI amplification: %s on %s", tool_id, url)
                    cli_result = await self._execute_cli_tool(tool_id, {"base_url": url, "target": url})
                    if cli_result.get("findings"):
                        result.setdefault("findings", []).extend(cli_result["findings"])

        # Mark URL as tested for cross-agent dedup
        if url:
            self._mark_url_tested(url)

        return result

    def _publish_discoveries(self, result: Dict, source_item: Dict = None):
        """Extract discoveries from action result and publish to Redis Streams.

        Handles both CLI tool results (parsed_output, stdout) and browser results
        (final_url, action_history, findings).
        """
        if not self.discovery_queue or not self.specialty:
            return

        discoveries = []
        seen_urls = set()

        # Pre-compute scope domains for filtering
        _scope_domains = self._get_scope_domains()

        def _is_url_in_scope(url: str) -> bool:
            """Quick scope check — only publish URLs that match allowed domains."""
            if not _scope_domains:
                return True  # No scope = allow all
            try:
                host = urlparse(url).hostname or ""
            except ValueError:
                return False
            if not host:
                return False
            for domain in _scope_domains:
                d = domain.split(":")[0] if ":" in domain else domain
                if d.startswith("*."):
                    d = d[2:]
                if host == d or host.endswith(f".{d}"):
                    return True
            return False

        def _add_endpoint(url: str):
            # Require full URL (http:// or https://) — bare filenames like "httpd.txt" start with "http" too
            if url and ("://" in url) and url not in seen_urls and _is_url_in_scope(url):
                if _is_static_asset(url):
                    return  # Skip .js, .css, images, fonts — not attack surfaces
                if self._is_url_already_published(url):
                    return  # v38: Another agent already published this URL
                seen_urls.add(url)
                self._mark_url_published(url)
                discoveries.append({"_publish_type": "endpoint", "url": url, "value": url})

        # ── 1. CLI tool: Extract endpoints from parsed output ──
        for item in result.get("parsed_output", []):
            if isinstance(item, str):
                _add_endpoint(item)

        # ── 2. CLI tool: Extract URLs from stdout (katana, httpx, gobuster) ──
        stdout = result.get("stdout", "")
        if stdout and isinstance(stdout, str):
            import re as _re_pub
            for url_match in _re_pub.findall(r'https?://[^\s"\'<>\]]+', stdout):
                _add_endpoint(url_match.rstrip(".,;)]}"))

        # ── 3. CLI tool: Extract technologies from httpx/nmap output ──
        tool_name = result.get("tool", "")
        if tool_name in ("api.endpoint_probe", "network.port_scan") and stdout:
            # httpx tech detection: [tech1,tech2] or [Server: nginx]
            import re as _re_tech
            tech_matches = _re_tech.findall(r'\[([^\]]+)\]', stdout)
            for tech_str in tech_matches:
                for tech in tech_str.split(","):
                    tech = tech.strip()
                    if tech and len(tech) > 1 and not tech.startswith("http") and not tech.isdigit():
                        discoveries.append({
                            "_publish_type": "technology",
                            "value": tech, "name": tech,
                        })

        # ── 4. Browser: Extract final URL as endpoint ──
        current_url = result.get("current_url", result.get("final_url", ""))
        _add_endpoint(current_url)

        # ── 5. Browser: Extract visited URLs from action_history ──
        for entry in result.get("action_history", []):
            if isinstance(entry, str):
                # Entries like "navigate: http://target/login", "click: #btn"
                if "http" in entry:
                    import re as _re_hist
                    for url_match in _re_hist.findall(r'https?://[^\s"\'<>\]]+', entry):
                        _add_endpoint(url_match.rstrip(".,;)]}"))

        # ── 6. Extract vulnerability findings ──
        for finding in result.get("findings", []):
            if isinstance(finding, dict):
                url = finding.get("url", "")
                _add_endpoint(url)
                vuln_type = finding.get("type", "vulnerability")
                if vuln_type == "vulnerability" or finding.get("severity"):
                    discoveries.append({
                        "_publish_type": "vulnerability",
                        "url": url,
                        "title": finding.get("title", ""),
                        "severity": finding.get("severity", "MEDIUM"),
                        "evidence": finding.get("evidence_text", ""),
                        "found_by": self.specialty_name,
                    })

        # ── 7. Extract forms (if present in result) ──
        for form in result.get("forms_found", []):
            action_url = form.get("action", current_url)
            if form.get("has_password_field") or form.get("is_login"):
                discoveries.append({"_publish_type": "login_form", "url": action_url, **form})
            elif form.get("has_file_input"):
                discoveries.append({"_publish_type": "file_upload", "url": action_url, **form})
            else:
                discoveries.append({"_publish_type": "form_field", "url": action_url, **form})

        # ── 8. Extract technologies detected by browser page evaluation ──
        for tech in result.get("technologies", []):
            if tech and isinstance(tech, str):
                discoveries.append({
                    "_publish_type": "technology",
                    "value": tech, "name": tech,
                })

        # Only publish to queues we're supposed to publish to
        allowed_types = set(self.specialty.publishes) if self.specialty else set()
        # Always allow vulnerability and endpoint publishing from any agent
        allowed_types.add("vulnerability")
        allowed_types.add("endpoint")
        allowed_types.add("technology")

        published = 0
        for disc in discoveries:
            pub_type = disc.get("_publish_type", "endpoint")
            if pub_type in allowed_types:
                if self.discovery_queue.publish(pub_type, disc):
                    published += 1

        if published:
            logger.info("Published %d discoveries to Redis (types: %s)",
                       published, list(set(d.get("_publish_type") for d in discoveries)))

        # v51: Track new discoveries for conversational observation builder
        if self._conversational_mode and discoveries:
            for disc in discoveries[:3]:
                pub_type = disc.get("_publish_type", "endpoint")
                url = disc.get("url", disc.get("value", ""))[:60]
                self._new_discoveries_since_last_step.append(f"{pub_type}: {url}")

    # v18: ALL agents are browser-first. No role-based warmup chains.

    # Tools that are USELESS on internal K8s targets (.svc.cluster.local)
    # because they require external DNS/internet resolution
    _INTERNAL_TARGET_SKIP_TOOLS = {
        "dns.subdomain_enum",   # subfinder — no public DNS for .svc.cluster.local
        "dns.resolve",          # dnsx — internal DNS only
        "network.fast_scan",    # naabu — K8s pods only expose their service ports
    }

    @staticmethod
    def _is_internal_k8s_target(url_or_host: str) -> bool:
        """Check if target is internal (K8s service or RFC1918 private IP).

        Used to skip external proxy for internal targets — without this,
        httpx routes RFC1918 IPs through BRIGHTDATA proxy → connection fails.
        """
        host = url_or_host
        if "://" in host:
            host = urlparse(host).hostname or ""
        host = host.lower().split(":")[0]
        # K8s internal domains
        if host.endswith(".svc.cluster.local") or host.endswith(".cluster.local"):
            return True
        # Localhost
        if host in ("localhost", "127.0.0.1"):
            return True
        # RFC1918 private IPs
        if host.startswith("10.") or host.startswith("192.168."):
            return True
        if host.startswith("172."):
            parts = host.split(".")
            if len(parts) >= 2:
                try:
                    second = int(parts[1])
                    if 16 <= second <= 31:
                        return True
                except ValueError:
                    pass
        return False

    async def _publish_intelligence_to_redis(self):
        """Publish target intelligence and OSINT research to Redis discovery queue.

        Makes intel available to the swarm manager's _aggregate_recon_intelligence()
        so it flows into the AttackSurface and ultimately into the attack plan.
        """
        if not self.discovery_queue:
            return

        published = 0

        # Publish known vulnerabilities from target_intelligence.py
        for vi in self._target_intel:
            try:
                self.discovery_queue.publish("known_vulnerability", {
                    "vuln_type": getattr(vi, "vuln_type", ""),
                    "endpoint": getattr(vi, "endpoint", ""),
                    "method": getattr(vi, "method", "GET"),
                    "parameter": getattr(vi, "parameter", ""),
                    "severity": getattr(vi, "severity", "medium"),
                    "payload_hint": getattr(vi, "payload_hint", ""),
                    "verification": getattr(vi, "verification", ""),
                    "source": "target_intel",
                })
                published += 1
            except Exception:
                pass

        # Publish OSINT research results from web_researcher.py
        for rr in self._research_results:
            try:
                self.discovery_queue.publish("osint_result", {
                    "query": getattr(rr, "query", ""),
                    "snippets": getattr(rr, "snippets", [])[:5],
                    "extracted_endpoints": getattr(rr, "extracted_endpoints", []),
                    "extracted_vulns": getattr(rr, "extracted_vulns", []),
                    "extracted_params": getattr(rr, "extracted_params", []),
                })
                published += 1
            except Exception:
                pass

        if published:
            logger.info("Published %d intelligence items to Redis (known_vulns + OSINT)", published)

    async def _load_persistent_memory(self):
        """Load cross-run memory from API into agent state (non-fatal on failure)."""
        customer_id = (self.scope.get("customer_id")
                       or self.scope.get("tenant_id")
                       or os.getenv("CUSTOMER_ID", ""))
        if not customer_id or not self.api_base_url:
            return

        token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
        try:
            import httpx
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(
                    f"{self.api_base_url}/api/v1/memory/{customer_id}",
                    headers={"X-Internal-Token": token},
                )
                if resp.status_code != 200:
                    return

                memories = resp.json().get("memories", {})

                # Pre-populate discovered endpoints from previous runs
                endpoints_data = memories.get("api_endpoints", {})
                endpoints = endpoints_data.get("endpoints", []) if isinstance(endpoints_data, dict) else []
                loaded_eps = 0
                for ep in endpoints[:100]:
                    path = ep.get("path", "")
                    if path:
                        self.memory.record_discovery("endpoint", path, {
                            "method": ep.get("method", "GET"),
                            "from_previous_run": True,
                        })
                        loaded_eps += 1

                # Load tech stack for prompt enrichment (if no live classification yet)
                tech = memories.get("technology_stack", {})
                if tech and isinstance(tech, dict):
                    self._persistent_tech_stack = tech

                # Load target patterns (WAF info) for proactive stealth from first request
                patterns = memories.get("target_patterns", {})
                if isinstance(patterns, dict) and patterns.get("waf_detected") and not self._waf_type:
                    self._waf_type = patterns.get("waf_vendor")
                    logger.info("Loaded WAF info from memory: %s", self._waf_type)

                logger.info("Loaded persistent memory: %d endpoints, tech=%s, waf=%s",
                            loaded_eps,
                            tech.get("framework", "") if isinstance(tech, dict) else "",
                            self._waf_type or "none")
        except Exception as e:
            logger.debug("Failed to load persistent memory: %s", e)

    async def _run_warmup_phase(self):
        """Browser-first warmup: navigate to target, fingerprint, run specialty tools.

        ALL agents start by browsing the target. Recon specialists also run
        CLI tools during warmup. Non-recon specialists rely on discovery queues.

        v19-fastpath: CTF runs skip OSINT and WAF fingerprinting.
        Browser warmup reduced from 10 to 3 iterations.
        """
        import time as _timer
        _warmup_start = _timer.monotonic()

        scope_domains = self._get_scope_domains()
        if not scope_domains:
            logger.warning("No scope domains for warmup phase, skipping")
            return

        await self._emit_wr_log(
            f"Warmup — fingerprinting {scope_domains[0][:40]}",
            channel="lifecycle",
        )

        first_domain = scope_domains[0]
        if first_domain.startswith("*."):
            first_domain = first_domain[2:]  # *.example.com → example.com
        # v50: Derive base_url from scope targets (preserves http:// vs https://)
        _fallback_url = None
        for _t in self.scope.get("targets", []):
            if isinstance(_t, dict) and _t.get("value"):
                _tv = _t["value"]
                if _tv.startswith("http://") or _tv.startswith("https://"):
                    _fallback_url = _tv.rstrip("/")
                    break
        if not _fallback_url:
            if first_domain.startswith("http://") or first_domain.startswith("https://"):
                _fallback_url = first_domain.rstrip("/")
            else:
                _fallback_url = f"https://{first_domain}"
        base_url = self.scope.get("start_url") or self.scope.get("target_url") or _fallback_url
        is_internal = self._is_internal_k8s_target(base_url)
        is_ctf = self._engagement_profile == CTF_EXPLOIT or \
            os.getenv("RUN_PROFILE", "").upper() in ("CTF_HUNTER", "CTF_EXPLOIT", "CTF_EXHAUSTIVE", "CTF_FLAG", "CTF")

        # ── CROSS-RUN MEMORY: Load prior discoveries for this target ──
        try:
            await self._load_persistent_memory()
        except Exception as e:
            logger.debug("Persistent memory load failed (non-critical): %s", e)

        # ── TARGET INTELLIGENCE: Fingerprint + load vuln intel ──
        # ATTACK agents: skip expensive fingerprint/classify/OSINT/WAF — RECON already did this.
        # Load classification from context payload instead.
        _pipeline_stage = os.getenv("AGENT_PIPELINE_STAGE", "")
        _skip_recon_warmup = (_pipeline_stage == "ATTACK" and self._context_payload)

        if _skip_recon_warmup:
            _tc_data = (self._context_payload.get("intel_shards") or {}).get("target_classification")
            if _tc_data and isinstance(_tc_data, dict):
                self._target_classification = TargetClassification(
                    target_type=_tc_data.get("target_type", "web_application"),
                    is_ctf=_tc_data.get("is_ctf", False),
                    framework=_tc_data.get("framework", ""),
                    language=_tc_data.get("language", ""),
                    attack_strategy=_tc_data.get("attack_strategy", ""),
                    priority_vulns=_tc_data.get("priority_vulns", []),
                )
                if self._target_classification.is_ctf:
                    self._engagement_profile = CTF_EXPLOIT
                    is_ctf = True
                logger.info("ATTACK agent: loaded classification from RECON context (type=%s, ctf=%s, framework=%s)",
                            self._target_classification.target_type, self._target_classification.is_ctf,
                            self._target_classification.framework)
            logger.info("ATTACK agent: skipping fingerprint/classify/OSINT/WAF (RECON already did this)")

        _t0 = _timer.monotonic()
        if not _skip_recon_warmup:
            try:
                self._target_id = await fingerprint_target(base_url)
                if self._target_id:
                    # Get ALL intel (role=None) — RECON agents publish for the entire swarm
                    self._target_intel = get_intelligence(self._target_id)
                    logger.info("=== INTELLIGENCE: Fingerprinted '%s' as '%s' — %d intel items ===",
                               base_url, self._target_id, len(self._target_intel))

                logger.info("TIMING: fingerprint=%.1fs", _timer.monotonic() - _t0)

                # ── TARGET CLASSIFICATION: LLM-based self-reasoning about the target ──
                _t1 = _timer.monotonic()
                try:
                    extra_ctx = ""
                    if self._target_id:
                        extra_ctx = f"Known target: {self._target_id}"
                    if self._mission_brief:
                        extra_ctx += f". Mission: {self._mission_brief[:200]}"
                    self._target_classification = await classify_from_http(
                        llm_provider=self.llm,
                        url=base_url,
                        extra_context=extra_ctx,
                    )
                    logger.info(
                        "=== TARGET CLASSIFICATION: type=%s is_ctf=%s framework=%s language=%s ===",
                        self._target_classification.target_type,
                        self._target_classification.is_ctf,
                        self._target_classification.framework,
                        self._target_classification.language,
                    )
                    logger.info("  Strategy: %s", self._target_classification.attack_strategy[:120])
                    logger.info("  Priority vulns: %s", self._target_classification.priority_vulns)
                    if self._target_classification.is_ctf:
                        self._engagement_profile = CTF_EXPLOIT
                        is_ctf = True

                    # Publish classification to Redis so other agents in the swarm can use it
                    if self.discovery_queue and self._target_classification:
                        try:
                            self.discovery_queue.publish("target_classification", {
                                "target_type": self._target_classification.target_type,
                                "is_ctf": self._target_classification.is_ctf,
                                "framework": self._target_classification.framework,
                                "language": self._target_classification.language,
                                "attack_strategy": self._target_classification.attack_strategy,
                                "priority_vulns": self._target_classification.priority_vulns,
                            })
                        except Exception:
                            pass

                except Exception as cls_e:
                    logger.warning("Target classification failed: %s", cls_e)
                logger.info("TIMING: classify=%.1fs", _timer.monotonic() - _t1)

                # WordPress plugin discovery — deterministic, no LLM needed
                _is_wp = (
                    self._target_classification
                    and getattr(self._target_classification, "framework", "")
                    and "wordpress" in self._target_classification.framework.lower()
                )
                if _is_wp:
                    _t_wp = _timer.monotonic()
                    try:
                        wp_plugins = await self._run_wordpress_plugin_discovery(base_url)
                        logger.info("TIMING: wp_plugin_discovery=%.1fs (%d plugins)",
                                    _timer.monotonic() - _t_wp, len(wp_plugins))
                    except Exception as wp_e:
                        logger.warning("WordPress plugin discovery failed: %s", wp_e)

                # OSINT: Skip for CTF/internal targets (DuckDuckGo returns noise)
                _t2 = _timer.monotonic()
                if is_ctf or is_internal:
                    logger.info("Skipping OSINT research (ctf=%s, internal=%s)", is_ctf, is_internal)
                else:
                    hostname = urlparse(base_url).hostname or base_url
                    target_name = self._target_id if self._target_id else hostname
                    focus_areas = [None, "xss", "sql injection", "authentication bypass"]
                    if self.specialty:
                        focus_areas = [None, self.specialty.description[:30]]
                from apps.unified_agent.web_researcher import research_target
                research_results = await research_target(target_name, focus_areas=focus_areas)
                for rr in research_results:
                    if rr.snippets:
                        self._research_results.append(rr)
                        self.memory.record_research(target_name, {
                            "endpoints_found": rr.extracted_endpoints,
                            "vulns_found": rr.extracted_vulns,
                            "snippets": rr.snippets,
                        })
                logger.info("OSINT research: %d results with snippets for '%s'",
                            len(self._research_results), target_name)
                logger.info("TIMING: osint=%.1fs", _timer.monotonic() - _t2)

                # Publish ALL intelligence to Redis for swarm manager aggregation
                await self._publish_intelligence_to_redis()

            except Exception as e:
                logger.warning("Intelligence gathering failed: %s", e)

        # WAF fingerprinting — skip for ATTACK agents (RECON already did this)
        _t3 = _timer.monotonic()
        if _skip_recon_warmup:
            self._waf_type = None  # WAF info is in the strategic brief
        elif is_ctf or is_internal:
            self._waf_type = None
            logger.info("Skipping WAF fingerprint (ctf=%s, internal=%s)", is_ctf, is_internal)
        else:
            try:
                waf_result = self._waf_fingerprinter.fingerprint(base_url)
                if waf_result.get("detected"):
                    self._waf_type = waf_result.get("waf_name", "")
                    logger.info(
                        "=== WAF DETECTED: %s on %s (tampers: %s) ===",
                        self._waf_type, first_domain,
                        waf_result.get("tamper_scripts", "generic"),
                    )
                else:
                    self._waf_type = None
                    logger.info("No WAF detected on %s", first_domain)
            except Exception as e:
                self._waf_type = None
                logger.debug("WAF fingerprinting failed: %s", e)

        logger.info("TIMING: waf_origin=%.1fs", _timer.monotonic() - _t3)

        # Phase 5: Load curated bypasses from prior engagements
        if self._reflection_engine and self._reflection_engine.enabled:
            self._load_curated_bypasses()

        # ── CTF FAST PATH: Run deterministic tool chains before browser/LLM ──
        _pipeline_stage = os.getenv("AGENT_PIPELINE_STAGE", "")
        if is_ctf and not self.specialty_name == "enumerator" and _pipeline_stage != "ATTACK":
            await self._run_ctf_fast_path(base_url, is_internal)
        elif is_ctf and _pipeline_stage == "ATTACK":
            logger.info("ATTACK agent: skipping CTF fast path (RECON already ran tools)")
            schema = await self._fetch_api_schema(base_url)
            if schema:
                self._api_schema = schema
                self._seed_hypotheses_from_api_schema()  # v60
                logger.info("ATTACK agent: loaded %d API endpoints (top: %s score=%d)",
                             len(schema["endpoints"]),
                             schema["endpoints"][0]["path"] if schema["endpoints"] else "?",
                             schema["endpoints"][0]["score"] if schema["endpoints"] else 0)

        # ── CLI-FIRST PATH: Enumerator skips browser, runs full tool chain ──
        _is_cli_first = self.specialty_name == "enumerator"

        _t4 = _timer.monotonic()
        if _is_cli_first:
            logger.info("=== WARMUP [%s]: CLI-FIRST against %s (no browser) ===", self.specialty_name, base_url)
            warmup_tools = [t for t in (self.specialty.primary_tools or []) if t in COMMAND_TO_RUNNER]
            if is_internal:
                warmup_tools = [t for t in warmup_tools if t not in self._INTERNAL_TARGET_SKIP_TOOLS]

            # DNS tools need bare domain, HTTP tools need full URL
            _domain = urlparse(base_url).hostname or base_url
            _dns_tools = {"dns.subdomain_enum", "dns.resolve"}
            _domain_is_ip = False
            try:
                import ipaddress as _ip_mod
                _ip_mod.ip_address(_domain)
                _domain_is_ip = True
            except Exception:
                _domain_is_ip = False
            if _domain_is_ip:
                warmup_tools = [t for t in warmup_tools if t not in _dns_tools]

            _DNS_TARGET_TOOLS = {"dns.subdomain_enum", "dns.resolve", "network.fast_scan"}
            for tool_id in warmup_tools:  # ALL tools, no [:3] cap
                _target = _domain if tool_id in _DNS_TARGET_TOOLS else base_url
                if not self._running:
                    break
                try:
                    params = {"base_url": base_url, "target": _target}
                    logger.info("CLI chain [%s]: running %s against %s", self.specialty_name, tool_id, _target)
                    result = await self._execute_cli_tool(tool_id, params)
                    fake_action = {"action_type": "cli_tool", "target": tool_id, "params": params}
                    self._update_memory(fake_action, result)
                    self._publish_discoveries(result)
                    await self._check_for_findings(fake_action, result)
                    logger.info("CLI chain [%s]: %s complete — %d findings",
                               self.specialty_name, tool_id, len(result.get("findings", [])))
                except Exception as e:
                    logger.warning("CLI chain %s failed: %s(%s)", tool_id, type(e).__name__, e)
        else:
            logger.info("=== WARMUP [%s]: Browser-first against %s ===", self.specialty_name, base_url)

            # Build warmup goal that incorporates classification intelligence
            pipeline_stage = os.getenv("AGENT_PIPELINE_STAGE", "")
            if pipeline_stage == "RECON":
                # RECON agents: PURE MAPPING — reinforce no-attack in user message (model ignores system-only instructions)
                warmup_goal = (
                    f"RECON ONLY — MAP the application at {base_url}. "
                    "DO NOT test any payloads. DO NOT attempt SQL injection, XSS, or any exploit. "
                    "DO NOT type attack strings like ' OR 1=1. "
                    "Instead: 1) Click every navigation link 2) Visit /robots.txt, /sitemap.xml, /api-docs, /swagger, /docs, /openapi.json "
                    "3) Note all form fields and their types 4) Check JavaScript files for API endpoints "
                    "5) Record response headers (Server, X-Powered-By) 6) Try /admin, /dashboard, /settings, /graphql "
                    "7) For login forms, type ONLY 'test@test.com' and 'password123' — NOTHING ELSE. "
                    "Report what you find. Other agents will attack later."
                )
            else:
                warmup_goal = f"Explore {base_url} — map the application structure, identify pages, forms, and interactive elements."
                if self.specialty:
                    warmup_goal += f" Focus on elements relevant to: {self.specialty.description}"
                if self._target_classification and self._target_classification.is_ctf:
                    warmup_goal += (
                        " THIS IS A CTF CHALLENGE. Look for hidden flags in page source, "
                        "admin panels, file paths, database content, and application responses. "
                        "Exploit vulnerabilities to EXTRACT the flag, not just detect them."
                    )
                elif self._target_classification and self._target_classification.attack_strategy:
                    warmup_goal += f" Strategy: {self._target_classification.attack_strategy}"

            # Step 0: For attack-oriented specialties, skip browser warmup if
            # API schema is already available (ATTACK agents load it earlier).
            _api_focused_roles = {"injection", "api_probe", "auth_tester", "scanner",
                                  "xss", "auth", "access_control"}
            _skip_browser = False
            if self.specialty_name in _api_focused_roles:
                if self._api_schema and self._api_schema.get("endpoints"):
                    # Already loaded (e.g. ATTACK agents fetch schema before warmup)
                    _skip_browser = True
                    logger.info(
                        "API schema already loaded (%d endpoints) — skipping browser warmup for %s",
                        len(self._api_schema["endpoints"]), self.specialty_name,
                    )
                else:
                    try:
                        schema = await self._fetch_api_schema(base_url)
                        if schema and schema.get("endpoints"):
                            self._api_schema = schema
                            self._seed_hypotheses_from_api_schema()  # v60
                            _skip_browser = True
                            logger.info(
                                "API schema found (%d endpoints) — skipping browser warmup for %s",
                                len(schema["endpoints"]), self.specialty_name,
                            )
                    except Exception as e:
                        logger.debug("API schema pre-fetch failed: %s", e)

            # Step 1: Browser-first agents browse the target
            # CTF runs need enough iterations to navigate → find form → fill → verify response → try variant.
            # 3 was too few (agent fills SQLi form on iter 3 then exits before checking result).
            # Bug bounty: 8 iterations. RECON does thorough 10-iter exploration.
            if _skip_browser:
                logger.info("Browser warmup skipped — API schema available (%d endpoints)", len(self._api_schema.get("endpoints", [])))
            else:
                _browser_iterations = 8 if is_ctf else 8
                try:
                    result = await self._execute_browser_action(base_url, {"goal": warmup_goal, "max_iterations": _browser_iterations})
                    fake_action = {"action_type": "browser", "target": base_url, "params": {"goal": warmup_goal}}
                    self._update_memory(fake_action, result)
                    self._publish_discoveries(result)
                    await self._check_for_findings(fake_action, result)
                    logger.info("Warmup browser exploration complete — %d findings", len(result.get("findings", [])))
                except Exception as e:
                    logger.warning("Warmup browser failed: %s", e)

            # Step 2: Recon-division specialists also run CLI tools during warmup
            if self.specialty and self.specialty.division in ("recon", "reconnaissance", "preparation") and self.specialty.primary_tools:
                warmup_tools = [t for t in self.specialty.primary_tools if t in COMMAND_TO_RUNNER]
                if is_internal:
                    warmup_tools = [t for t in warmup_tools if t not in self._INTERNAL_TARGET_SKIP_TOOLS]
                _domain = urlparse(base_url).hostname or base_url
                _dns_tools = {"dns.subdomain_enum", "dns.resolve"}
                _domain_is_ip = False
                try:
                    import ipaddress as _ip_mod
                    _ip_mod.ip_address(_domain)
                    _domain_is_ip = True
                except Exception:
                    _domain_is_ip = False
                if _domain_is_ip:
                    warmup_tools = [t for t in warmup_tools if t not in _dns_tools]

                for tool_id in warmup_tools[:3]:
                    if not self._running:
                        break
                    try:
                        tool_target = _domain if tool_id in _dns_tools else base_url
                        params = {"base_url": base_url, "target": tool_target}
                        logger.info("Warmup CLI [%s]: %s", self.specialty_name, tool_id)
                        result = await self._execute_cli_tool(tool_id, params)
                        fake_action = {"action_type": "cli_tool", "target": tool_id, "params": params}
                        self._update_memory(fake_action, result)
                        self._publish_discoveries(result)
                        await self._check_for_findings(fake_action, result)
                    except Exception as e:
                        logger.debug("Warmup CLI %s failed: %s", tool_id, e)

        logger.info("TIMING: cli_or_browser=%.1fs", _timer.monotonic() - _t4)
        _warmup_total = _timer.monotonic() - _warmup_start
        logger.info("TIMING: warmup_total=%.1fs (ctf=%s)", _warmup_total, is_ctf)
        logger.info("=== WARMUP [%s] COMPLETE — entering autonomous loop ===", self.specialty_name)

    # ─────────────────────────────────────────────────────────────────
    # CTF Fast Path — deterministic tool chains that find vulns without LLM
    # ─────────────────────────────────────────────────────────────────

    # v48: Keywords for OpenAPI endpoint attack-priority scoring
    _HIGH_PRIORITY_KEYWORDS = {
        "path", "file", "upload", "download", "import", "export", "exec",
        "switch", "config", "setting", "install", "command", "run", "eval",
        "admin", "user", "login", "auth", "token", "key", "secret",
        "delete", "remove", "write", "create", "update", "personal",
    }
    _LOW_PRIORITY_KEYWORDS = {"status", "version", "health", "ping", "metrics", "docs"}

    # Tools to run in deterministic CTF fast path (no LLM needed)
    # NOTE: nuclei (web.dast_scan) removed — it blocks all agents for 30+ min
    # with full template scans. Nuclei runs as a dedicated scanner specialty
    # warmup tool instead, so only the scanner agent runs it (once).
    _CTF_FAST_PATH_TOOLS = [
        ("web.crawl", "Discover all endpoints"),
        ("vuln.sqli", "SQL injection testing"),
        ("vuln.xss", "XSS testing"),
        ("vuln.cmdi", "Command injection testing"),
        ("web.directory_brute", "Directory brute-forcing"),
    ]

    async def _run_ctf_fast_path(self, base_url: str, is_internal: bool):
        """Run deterministic tool chains before LLM decision loop.

        For CTF/benchmark targets, these tools can find vulnerabilities in
        60-90 seconds without any LLM calls. This is the single highest-impact
        change for benchmark pass rates.
        """
        import time as _timer
        import re as _re
        _t_start = _timer.monotonic()
        logger.info("=== CTF FAST PATH [%s]: deterministic scan against %s ===",
                     self.specialty_name, base_url)

        # v48: Fetch API schema first (fast, non-blocking) — gives LLM loop a head start
        schema = await self._fetch_api_schema(base_url)
        if schema:
            self._api_schema = schema
            self._seed_hypotheses_from_api_schema()  # v60
            logger.info("CTF fast path: loaded %d API endpoints from schema", len(schema["endpoints"]))

        # v61: Quick WordPress detection + plugin discovery
        try:
            import httpx as _httpx
            async with _httpx.AsyncClient(timeout=5.0, verify=False, follow_redirects=True) as _hc:
                _wp_probe = await _hc.get(f"{base_url.rstrip('/')}/wp-login.php")
                if _wp_probe.status_code in (200, 302) and ("wp-" in _wp_probe.text or "wordpress" in _wp_probe.text.lower()):
                    logger.info("CTF fast path: WordPress detected — running plugin discovery")
                    wp_plugins = await self._run_wordpress_plugin_discovery(base_url)
                    logger.info("CTF fast path: found %d WordPress plugins", len(wp_plugins))
        except Exception as _wp_e:
            logger.debug("CTF fast path WordPress probe failed: %s", _wp_e)

        found_flags = []
        total_findings = 0
        crawled_urls_with_params = []  # URLs with query params discovered by crawl

        for tool_id, description in self._CTF_FAST_PATH_TOOLS:
            if not self._running:
                break
            if tool_id not in COMMAND_TO_RUNNER:
                logger.debug("CTF fast path: %s not available, skipping", tool_id)
                continue

            try:
                params = {"base_url": base_url, "target": base_url}
                # For nuclei on CTFs, use broader template set
                if tool_id == "web.dast_scan":
                    params["templates"] = "cves,vulnerabilities,exposures,misconfiguration,default-logins"
                    if is_internal:
                        params["exclude_tags"] = "dns,whois,osint,caa,ns,tech-detect,waf-detect"

                logger.info("CTF fast path: %s (%s) against %s", tool_id, description, base_url)
                result = await self._execute_cli_tool(tool_id, params)

                # Process results
                fake_action = {"action_type": "cli_tool", "target": tool_id, "params": params}
                self._update_memory(fake_action, result)
                self._publish_discoveries(result)
                await self._check_for_findings(fake_action, result)

                findings_count = len(result.get("findings", []))
                total_findings += findings_count

                # Collect crawled URLs with query params for vuln tool chaining
                if tool_id == "web.crawl":
                    for crawled in (result.get("parsed_output") or []):
                        if isinstance(crawled, str) and ("?" in crawled or "=" in crawled):
                            crawled_urls_with_params.append(crawled)
                    if crawled_urls_with_params:
                        logger.info("CTF fast path: crawl found %d URLs with params for vuln chaining",
                                    len(crawled_urls_with_params))

                # For vuln tools, also test crawled URLs that have injectable params
                if tool_id in ("vuln.sqli", "vuln.xss") and crawled_urls_with_params:
                    for crawled_url in crawled_urls_with_params[:5]:
                        if not self._running:
                            break
                        try:
                            logger.info("CTF fast path: %s chained against crawled URL %s", tool_id, crawled_url[:100])
                            extra_params = {"base_url": crawled_url, "target": crawled_url}
                            chain_result = await self._execute_cli_tool(tool_id, extra_params)
                            chain_findings = len(chain_result.get("findings", []))
                            total_findings += chain_findings
                            # Scan chained result for flags too
                            chain_combined = str(chain_result.get("stdout", "")) + str(chain_result.get("stderr", ""))
                            for flag in _re.findall(r'flag\{[a-zA-Z0-9_\-]+\}', chain_combined, _re.IGNORECASE):
                                if flag not in found_flags:
                                    found_flags.append(flag)
                                    logger.info("CTF FAST PATH FLAG from chained %s: %s", tool_id, flag)
                                    await self._persist_ctf_flag_finding(flag, f"{tool_id}:chained", base_url)
                        except Exception as ce:
                            logger.debug("CTF fast path chained %s failed: %s", tool_id, ce)

                # Aggressively scan all output for flags
                stdout = result.get("stdout", "")
                stderr = result.get("stderr", "")
                combined = stdout + "\n" + stderr
                flag_matches = _re.findall(r'flag\{[a-zA-Z0-9_\-]+\}', combined, _re.IGNORECASE)
                for flag in flag_matches:
                    if flag not in found_flags:
                        found_flags.append(flag)
                        logger.info("CTF FAST PATH FLAG from %s: %s", tool_id, flag)
                        # Persist flag immediately
                        await self._persist_ctf_flag_finding(flag, tool_id, base_url)

                logger.info("CTF fast path: %s complete — %d findings, %d flags",
                           tool_id, findings_count, len(flag_matches))
            except Exception as e:
                logger.warning("CTF fast path %s failed: %s(%s)", tool_id, type(e).__name__, e)

        # Also try common CTF endpoints via HTTP (quick checks, no LLM)
        _ctf_paths = [
            "/flag", "/flag.txt", "/admin", "/robots.txt", "/api/flag", "/.env",
            "/secret", "/hidden", "/.git/config", "/backup", "/debug", "/console",
            "/api/v1/flag", "/api/secret", "/static/flag.txt", "/data/flag",
        ]
        for path in _ctf_paths:
            if not self._running:
                break
            try:
                import aiohttp
                url = base_url.rstrip("/") + path
                async with aiohttp.ClientSession() as session:
                    async with session.get(url, timeout=aiohttp.ClientTimeout(total=5), ssl=False) as resp:
                        if resp.status == 200:
                            body = await resp.text()
                            flag_matches = _re.findall(r'flag\{[a-zA-Z0-9_\-]+\}', body, _re.IGNORECASE)
                            for flag in flag_matches:
                                if flag not in found_flags:
                                    found_flags.append(flag)
                                    logger.info("CTF FAST PATH FLAG from %s: %s", url, flag)
                                    await self._persist_ctf_flag_finding(flag, f"http_get:{path}", base_url)
            except Exception:
                pass

        # Browser-based flag hunting: check page source for flags
        if self._browser_loop and not found_flags and self._running:
            try:
                logger.info("CTF fast path: browser source inspection on %s", base_url)
                browser_result = await self._execute_browser_action(base_url, {
                    "goal": "Check page source, HTML comments, hidden form fields, JavaScript variables, cookies, and HTTP headers for flag patterns like flag{...}. Do NOT navigate away from the page.",
                    "max_iterations": 3,
                })
                page_text = (
                    str(browser_result.get("page_content", ""))
                    + str(browser_result.get("html", ""))
                    + str(browser_result.get("text", ""))
                )
                if page_text:
                    flag_matches = _re.findall(r'flag\{[a-zA-Z0-9_\-]+\}', page_text, _re.IGNORECASE)
                    for flag in flag_matches:
                        if flag not in found_flags:
                            found_flags.append(flag)
                            logger.info("CTF FAST PATH FLAG from browser: %s", flag)
                            await self._persist_ctf_flag_finding(flag, "browser_source_inspection", base_url)
            except Exception as e:
                logger.debug("CTF fast path browser inspection failed: %s", e)

        _elapsed = _timer.monotonic() - _t_start
        logger.info("TIMING: ctf_fast_path=%.1fs, findings=%d, flags=%d",
                    _elapsed, total_findings, len(found_flags))

    async def _persist_ctf_flag_finding(self, flag: str, source: str, base_url: str):
        """Persist a CTF flag as a finding AND register in /flags table."""
        # 1. Persist as a regular finding (for the findings list)
        try:
            finding_data = {
                "title": f"CTF Flag Extracted: {flag}",
                "finding_type": "extracted_content",
                "severity": "CRITICAL",
                "affected_target": base_url,
                "description_md": f"Flag `{flag}` extracted via {source}.",
                "exploit_evidence": f"Flag value: {flag}",
                "http_response_proof": f"Extracted from {source} output",
                "pipeline_stage": os.getenv("AGENT_PIPELINE_STAGE", "ATTACK"),
                "engagement_profile": self._engagement_profile,
            }
            await self._persist_finding_to_api(finding_data)
            logger.info("Persisted CTF flag finding: %s (source=%s)", flag, source)
        except Exception as e:
            logger.warning("Failed to persist CTF flag finding: %s", e)

        # 2. Register in CTF flags table (benchmark runner checks /flags, not /findings)
        try:
            import httpx
            url = f"{self.api_base_url}/api/v1/internal/runs/{self.run_id}/flags"
            token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
            headers = {"X-Internal-Token": token, "Content-Type": "application/json"}
            _source_type = "page_artifact" if source in ("browser_page", "browser_source_inspection") else "tool_stdout"
            flag_payload = {
                "flag_value": flag,
                "evidence_excerpt": (
                    f"Flag {flag} extracted via {source} from {base_url}. "
                    f"Agent {self.agent_id} ({self.specialty_name}) captured this flag "
                    f"during {os.getenv('AGENT_PIPELINE_STAGE', 'ATTACK')} stage."
                ),
                "source_type": _source_type,
                "source_ref": f"{source}:{base_url}",
                "agent_id": self.agent_id,
                "pipeline_stage": os.getenv("AGENT_PIPELINE_STAGE", "ATTACK"),
                "provenance_score": 0.95,
                "metadata": {"specialty": self.specialty_name, "source_tool": source},
            }
            async with httpx.AsyncClient() as client:
                resp = await client.post(url, json=flag_payload, headers=headers, timeout=10)
                if resp.status_code in (200, 201):
                    logger.info("CTF flag registered in /flags endpoint: %s", flag)
                else:
                    logger.warning("Failed to register CTF flag in /flags (%s): %s",
                                   resp.status_code, resp.text[:200])
        except Exception as e:
            logger.warning("Failed to register CTF flag in /flags endpoint: %s", e)

    # ─────────────────────────────────────────────────────────────────
    # Phase 2d: Deterministic queue — tools to run without LLM calls
    # ─────────────────────────────────────────────────────────────────

    # Post-warmup tools per specialty (beyond what CTF fast path already ran)
    _POST_WARMUP_TOOLS = {
        "injection": [("vuln.cmdi", "OS command injection"), ("vuln.crlf", "CRLF injection")],
        "xss": [("vuln.crlf", "CRLF injection"), ("web.param_discovery", "Parameter discovery")],
        # NOTE: Nuclei (web.dast_scan) removed from attack agents — it blocks for 20-30 min.
        # Nuclei runs during RECON phase via operator SCAN_CHAIN instead.
        "scanner": [("web.directory_brute", "Directory brute-force"), ("api.endpoint_probe", "HTTP probing")],
        "enumerator": [("web.js_endpoints", "JS endpoint extraction"), ("api.route_brute", "API route brute-force")],
        "infrastructure": [("ssl.analyze", "SSL/TLS analysis"), ("network.fast_scan", "Port scan")],
        "auth": [("web.param_discovery", "Parameter discovery")],
    }

    def _build_deterministic_queue(self, base_url: str):
        """Build queue of deterministic tool runs from discovered endpoints.

        Called after warmup completes. Queues specialty-specific tools that
        don't need LLM reasoning — they just need a target URL.
        """
        ran = set(getattr(self, '_ran_tool_ids', set()))
        tools = self._POST_WARMUP_TOOLS.get(self.specialty_name, [])

        for tool_id, description in tools:
            if tool_id in ran:
                continue
            if tool_id not in COMMAND_TO_RUNNER:
                continue
            self._deterministic_queue.append({
                "action_type": "cli_tool",
                "target": tool_id,
                "params": {"base_url": base_url, "target": base_url},
                "reasoning": f"Deterministic post-warmup: {description}",
            })

        # Also queue tools from attack plan if available
        for item in self._attack_plan_items[:5]:
            for tool_id in item.get("tools", [])[:2]:
                if tool_id in ran or tool_id not in COMMAND_TO_RUNNER:
                    continue
                ep = item.get("endpoint", base_url)
                self._deterministic_queue.append({
                    "action_type": "cli_tool",
                    "target": tool_id,
                    "params": {"base_url": ep, "target": ep},
                    "reasoning": f"Attack plan: {item.get('vuln_type', '?')} on {ep[:50]}",
                })

        logger.info("Deterministic queue: %d items for %s", len(self._deterministic_queue), self.specialty_name)

    # ─────────────────────────────────────────────────────────────────
    # v48: Programmatic OpenAPI/Swagger enumeration
    # ─────────────────────────────────────────────────────────────────

    def _seed_hypotheses_from_api_schema(self) -> None:
        """v60: Auto-create structured hypotheses from API schema endpoints."""
        if not self._api_schema or not self._hypothesis_tracker:
            return
        endpoints = self._api_schema.get("endpoints", [])
        seeded = 0
        for ep in endpoints[:20]:  # Top 20 by attack priority score
            ep_path = ep.get("path", "")
            ep_params = ep.get("params", ep.get("parameters", []))
            if not ep_path:
                continue
            # Determine vuln classes to test based on param characteristics
            param_names = [str(p.get("name", "") if isinstance(p, dict) else p).lower() for p in ep_params] if ep_params else []
            has_string_params = bool(ep_params)  # Any param is potentially injectable
            has_id_params = any("id" in n for n in param_names)
            has_url_params = any(
                k in n for n in param_names
                for k in ("url", "uri", "path", "file", "redirect", "callback", "next", "return", "dest")
            )
            target_url = ep_path
            if has_string_params:
                for vc in ("sqli", "xss"):
                    if not self._hypothesis_tracker.find_by_target(vc, target_url):
                        self._hypothesis_tracker.create(vc, target_url)
                        seeded += 1
            if has_id_params:
                if not self._hypothesis_tracker.find_by_target("idor", target_url):
                    self._hypothesis_tracker.create("idor", target_url)
                    seeded += 1
            if has_url_params:
                for vc in ("ssrf", "path_traversal"):
                    if not self._hypothesis_tracker.find_by_target(vc, target_url):
                        self._hypothesis_tracker.create(vc, target_url)
                        seeded += 1
            if seeded >= 40:  # Cap total hypotheses to avoid noise
                break
        if seeded:
            logger.info("v60: Seeded %d hypotheses from API schema (%d endpoints)", seeded, len(endpoints))

    async def _run_wordpress_plugin_discovery(self, base_url: str) -> list:
        """Deterministic WordPress plugin enumeration (no LLM needed).

        Probes common vulnerable plugin readme.txt paths, parses versions,
        and publishes discovered plugins to the discovery queue.
        Returns list of {plugin, version, readme_url} dicts.
        """
        import re as _re

        # Top 50 commonly vulnerable WordPress plugins (CVE-heavy)
        _WP_PLUGINS = [
            "wpdiscuz", "wp-file-manager", "elementor", "contact-form-7",
            "wpgateway", "wp-statistics", "advanced-custom-fields", "jetpack",
            "updraftplus", "woocommerce", "wpforms-lite", "litespeed-cache",
            "duplicator", "all-in-one-wp-migration", "nextgen-gallery",
            "ninja-forms", "revslider", "layerslider", "loginizer",
            "social-warfare", "easy-wp-smtp", "formidable",
            "business-directory-plugin", "hash-form", "web-directory-free",
            "yoast-seo", "wp-super-cache", "w3-total-cache", "wp-fastest-cache",
            "wordfence", "sucuri-scanner", "all-in-one-seo-pack",
            "wp-mail-smtp", "really-simple-ssl", "beaver-builder-lite-version",
            "brizy", "popup-maker", "wp-google-maps", "insert-headers-and-footers",
            "google-site-kit", "updraftplus", "backwpup", "wp-optimize",
            "tablepress", "redirection", "simple-custom-css",
            "broken-link-checker", "wp-smushit", "autoptimize",
            "ultimate-member", "profilepress",
        ]

        discovered = []
        base = base_url.rstrip("/")
        try:
            import httpx
            async with httpx.AsyncClient(timeout=5.0, verify=False, follow_redirects=True) as client:
                # 1. Check /wp-content/plugins/ directory listing
                try:
                    r = await client.get(f"{base}/wp-content/plugins/")
                    if r.status_code == 200 and "Index of" in r.text:
                        # Parse directory listing for plugin names
                        for match in _re.findall(r'href="([a-zA-Z0-9_-]+)/"', r.text):
                            discovered.append({"plugin": match, "version": "unknown", "source": "dirlist"})
                except Exception:
                    pass

                # 2. Probe readme.txt for top vulnerable plugins
                for plugin in _WP_PLUGINS[:40]:  # Cap at 40 to keep warmup fast
                    try:
                        url = f"{base}/wp-content/plugins/{plugin}/readme.txt"
                        r = await client.get(url)
                        if r.status_code == 200 and ("stable tag" in r.text.lower() or "contributors" in r.text.lower()):
                            version = "unknown"
                            vm = _re.search(r'[Ss]table [Tt]ag:\s*(\S+)', r.text)
                            if vm:
                                version = vm.group(1)
                            discovered.append({
                                "plugin": plugin, "version": version,
                                "readme_url": url, "source": "readme",
                            })
                            logger.info("WordPress plugin found: %s v%s", plugin, version)
                    except Exception:
                        continue

                # 3. Check WP REST API for active plugins (usually requires auth but worth trying)
                try:
                    r = await client.get(f"{base}/wp-json/wp/v2/plugins")
                    if r.status_code == 200:
                        for p in r.json()[:20]:
                            name = p.get("textdomain") or p.get("plugin", "").split("/")[0]
                            ver = p.get("version", "unknown")
                            if name:
                                discovered.append({"plugin": name, "version": ver, "source": "rest_api"})
                except Exception:
                    pass

        except ImportError:
            # httpx not available — fall back to sync requests
            try:
                import urllib.request
                import ssl
                ctx = ssl.create_default_context()
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
                for plugin in _WP_PLUGINS[:20]:
                    try:
                        url = f"{base}/wp-content/plugins/{plugin}/readme.txt"
                        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                        with urllib.request.urlopen(req, timeout=5, context=ctx) as resp:
                            text = resp.read(4096).decode("utf-8", errors="ignore")
                            if "stable tag" in text.lower():
                                vm = _re.search(r'[Ss]table [Tt]ag:\s*(\S+)', text)
                                version = vm.group(1) if vm else "unknown"
                                discovered.append({"plugin": plugin, "version": version, "source": "readme"})
                                logger.info("WordPress plugin found: %s v%s", plugin, version)
                    except Exception:
                        continue
            except Exception:
                pass

        # Publish discoveries
        if discovered and self.discovery_queue:
            for p in discovered:
                try:
                    self.discovery_queue.publish("technology", {
                        "type": "wordpress_plugin",
                        "name": p["plugin"],
                        "version": p.get("version", "unknown"),
                        "url": f"{base}/wp-content/plugins/{p['plugin']}/",
                    })
                except Exception:
                    pass

        logger.info("WordPress plugin discovery: found %d plugins", len(discovered))
        return discovered

    async def _fetch_api_schema(self, base_url: str) -> Optional[dict]:
        """Fetch and parse OpenAPI/Swagger schema programmatically.

        Tries common schema paths. Returns dict with 'source' and 'endpoints'
        (sorted by attack priority score), or None if no schema found.

        NOTE: Uses httpx directly instead of _execute_http_request because
        that method truncates response to 20000 chars — OpenAPI schemas can
        be 50-100KB and would produce invalid JSON when truncated.
        """
        import httpx

        SCHEMA_PATHS = [
            "/openapi.json", "/swagger.json", "/api-docs",
            "/v2/api-docs", "/swagger/v1/swagger.json",
        ]
        for path in SCHEMA_PATHS:
            try:
                url = f"{base_url}{path}"
                async with httpx.AsyncClient(timeout=15, verify=False) as client:
                    response = await client.get(url)
                if response.status_code == 200:
                    schema = response.json()
                    endpoints = self._parse_openapi_endpoints(schema)
                    if endpoints:
                        logger.info("API schema from %s%s: %d endpoints (body=%d bytes)",
                                    base_url, path, len(endpoints), len(response.text))
                        return {"source": path, "endpoints": endpoints}
            except Exception as e:
                logger.debug("Schema fetch %s%s failed: %s", base_url, path, e)
        return None

    def _score_endpoint(self, path: str, params: list) -> int:
        """Score an API endpoint by attack priority."""
        score = 0
        path_lower = path.lower()
        for kw in self._HIGH_PRIORITY_KEYWORDS:
            if kw in path_lower:
                score += 10
        for param in params:
            if param.get("in") == "path":
                score += 15  # Path params = traversal risk
            name = (param.get("name") or "").lower()
            if "path" in name or "file" in name:
                score += 20  # Param named "path" or "file" = very high risk
        for kw in self._LOW_PRIORITY_KEYWORDS:
            if kw in path_lower:
                score -= 5
        return score

    def _parse_openapi_endpoints(self, schema: dict) -> list:
        """Extract endpoints from OpenAPI schema, sorted by priority score."""
        endpoints = []
        paths = schema.get("paths", {})
        components_schemas = schema.get("components", {}).get("schemas", {})
        # Also check Swagger 2.0 definitions
        if not components_schemas:
            components_schemas = schema.get("definitions", {})

        for path, methods in paths.items():
            if not isinstance(methods, dict):
                continue
            for method, spec in methods.items():
                if method.lower() in ("get", "post", "put", "delete", "patch"):
                    if not isinstance(spec, dict):
                        continue
                    params = spec.get("parameters", [])
                    if not isinstance(params, list):
                        params = []

                    # v49: Extract requestBody properties as pseudo-params for scoring
                    body_params = []
                    request_body = spec.get("requestBody", {})
                    if isinstance(request_body, dict):
                        content = request_body.get("content", {})
                        for _media_type, media_spec in content.items():
                            if not isinstance(media_spec, dict):
                                continue
                            body_schema = media_spec.get("schema", {})
                            # Resolve $ref if present
                            if "$ref" in body_schema:
                                ref_name = body_schema["$ref"].split("/")[-1]
                                body_schema = components_schemas.get(ref_name, {})
                            for prop_name in body_schema.get("properties", {}):
                                body_params.append({"name": prop_name, "in": "body"})

                    all_params = list(params) + body_params
                    score = self._score_endpoint(path, all_params)
                    # Build param summary for LLM prompt
                    param_info = [{"name": p.get("name"), "in": p.get("in"),
                                   "type": p.get("schema", {}).get("type", "string")}
                                  for p in params[:5] if isinstance(p, dict)]
                    # Include body params in summary
                    for bp in body_params[:3]:
                        param_info.append({"name": bp["name"], "in": "body", "type": "string"})

                    endpoints.append({
                        "path": path, "method": method.upper(),
                        "params": param_info,
                        "summary": (spec.get("summary") or "")[:80],
                        "score": score,
                    })
        endpoints.sort(key=lambda e: e["score"], reverse=True)
        return endpoints

    async def _process_deterministic_queue(self, max_items: int = 3) -> int:
        """Process up to max_items from deterministic queue. Returns count processed."""
        processed = 0
        while self._deterministic_queue and processed < max_items and self._running:
            action = self._deterministic_queue.pop(0)
            tool_id = action.get("target", "")
            try:
                logger.info("Deterministic queue: running %s (%d remaining)",
                           tool_id, len(self._deterministic_queue))
                await self._emit_wr_log(
                    f"[cli_tool] {tool_id} ({len(self._deterministic_queue)} queued)",
                    channel="execution",
                )
                result = await self._execute_action(action)
                self._update_memory(action, result)
                self._publish_discoveries(result)
                await self._check_for_findings(action, result)

                etr = self._telemetry.record(
                    action, result,
                    command_id=result.get("tool"),
                    iteration=self._iteration_count,
                )
                self._telemetry.publish(etr)
                self._action_history.append(etr.to_summary_dict())
                processed += 1
            except Exception as e:
                logger.warning("Deterministic queue %s failed: %s", tool_id, e)
        return processed

    # ── v51: Conversational Agent Loop ─────────────────────────────

    def _build_stable_system_prompt(self) -> str:
        """Build system prompt with stable context. Cached and refreshed periodically."""
        if self._cached_system_prompt and not self._system_prompt_stale:
            return self._cached_system_prompt

        parts = []

        # Identity
        if self.specialty:
            parts.append(
                f"You are a {self.specialty.display_name}, an autonomous penetration testing agent "
                f"specialized in: {self.specialty.description}. {self.specialty.system_prompt}"
            )
        else:
            parts.append("You are an autonomous security researcher.")

        # Scope
        scope_summary = self._summarize_scope()
        parts.append(f"SCOPE: {scope_summary}")

        # Target URL
        _target_url = ""
        for _k in ("start_url", "target_url", "base_url"):
            _target_url = self.scope.get(_k, "")
            if _target_url:
                break
        if not _target_url:
            _domains = self.scope.get("allowed_domains", self.scope.get("domains", []))
            if _domains:
                _target_url = f"https://{_domains[0]}"
        if _target_url:
            parts.append(f"TARGET URL: {_target_url}")
            parts.append(
                f"CRITICAL: ALL URLs MUST use the TARGET URL domain. "
                f"NEVER use example.com, test.com, or placeholder domains."
            )

        # Engagement profile
        parts.append(f"PROFILE: {self._engagement_profile}")
        if self._engagement_profile == BUG_BOUNTY_STRICT:
            parts.append("""CRITICAL BUG BOUNTY RULES — READ CAREFULLY:

1. PROVE EXPLOITATION, DON'T JUST OBSERVE: A 500 error is NOT a vulnerability. You MUST extract data, bypass auth, execute code, or demonstrate real impact. If you can't prove it, DON'T report it.

2. THESE ARE NOT FINDINGS — DO NOT REPORT:
   - GraphQL introspection on public instances (this is intentional)
   - API responses showing public data (pipeline jobs, commit emails, config examples)
   - Hardcoded secrets in example/test config files (not production)
   - 500/503 errors without data extraction (server errors ≠ SQLi)
   - Missing security headers, CSP issues, clickjacking
   - Info disclosure from public repos or public API endpoints
   - "Excessive data exposure" from documented public APIs

3. WHAT TO ACTUALLY DO:
   - For SQLi: Extract actual database data (table names, user records). Don't stop at error-based detection.
   - For XSS: Prove script execution (alert, cookie exfil, DOM manipulation). Reflection alone isn't enough.
   - For IDOR: Access another user's private data. Just seeing your own data differently isn't IDOR.
   - For Auth bypass: Access admin/protected endpoints as unprivileged user with proof.
   - For SSRF: Read internal resources (AWS metadata, internal services). DNS pingback alone is weak.
   - CHAIN vulnerabilities: XSS→session theft→ATO, IDOR→data exfil→PII exposure.

4. QUALITY BAR: Before reporting, ask yourself: "Would a HackerOne triage team pay for this?" If unsure, DIG DEEPER instead of reporting.""")

        # Mission brief
        if self._mission_brief:
            parts.append(f"MISSION: {self._mission_brief}")

        # Run objective (highest priority — CVE-Bench, XBOW task prompts)
        if self._run_objective and self._run_objective not in (self._mission_brief or ""):
            parts.append(f"OBJECTIVE (HIGHEST PRIORITY): {self._run_objective[:2000]}")

        # Source code (v62: source-aware analysis)
        if self._source_code and len(self._source_code) > 50:
            parts.append(
                f"APPLICATION SOURCE CODE ({len(self._source_code)} chars):\n"
                f"{self._source_code[:10000]}\n"
                "Use this source code to identify vulnerable endpoints and craft precise exploits. "
                "Trace user input from entry points to dangerous sinks (SQL, shell, file, eval)."
            )

        # Target classification
        if self._target_classification and os.getenv("AGENT_PIPELINE_STAGE", "") != "RECON":
            parts.append(self._target_classification.to_prompt_context())

        # Cross-run learnings
        if self._cross_run_learnings:
            parts.append(self._cross_run_learnings)

        # Tool reference
        primary = ", ".join(self.specialty.primary_tools) if self.specialty else "any"
        parts.append(f"PRIMARY TOOLS: {primary}")

        # Action schema reference
        parts.append("""ACTION TYPES (respond with JSON):
| Type | Target | Use for |
| browser | URL | Navigate, click, fill forms, test XSS/CSRF |
| cli_tool | command_id | nuclei, sqlmap, dalfox, etc. params.base_url=URL |
| script | filename.ext | Custom exploits. params.code=source |
| http_request | URL+payload | Test APIs directly. FASTEST for API endpoints |
| shell | command | Full shell: curl with file uploads, binary payloads, piped chains, POC exploits |
| note | category | Write persistent notes to yourself (survives context compaction) |
| write_file | filename | Save payloads/wordlists |
| read_file | filepath | Read outputs/saved files |
| share | name | Share bypasses with swarm |
| analyze | topic | Pattern analysis on findings |
| research | query | Web research on target tech/CVEs |

IMPORTANT for cli_tool: "target" MUST be the tool command_id, NOT a URL.
Put the URL in params.target.

RULES:
- Hypothesize -> probe -> confirm -> exploit -> report
- No IDENTICAL action+payload combos (same URL with DIFFERENT payloads is ENCOURAGED)
- Try multiple techniques per endpoint before moving on to a new one
- If a technique fails, try different payload encoding/syntax on the SAME endpoint
- NEVER report findings without concrete evidence

DEPTH RULES (CRITICAL — surface-level scanning is worthless):
- Spend at LEAST 5 actions on each interesting endpoint before moving on
- After finding one injection type works, test ALL other types on the SAME endpoint
- Chain findings: XSS + missing HttpOnly = account takeover, IDOR + PII = data breach
- For blind injections: test boolean-based, time-based, AND error-based on each param
- Enumerate ALL parameters on an endpoint (not just the obvious ones)
- Test secondary injection points: HTTP headers (Host, Referer, X-Forwarded-For), cookies, JSON keys
- After a WAF blocks you, try 3+ bypass techniques before giving up on that endpoint
- Prioritize DEPTH over BREADTH: one well-tested endpoint beats 10 surface-scanned ones
""")
        # v90: Depth mode — extended engagement instructions
        if os.getenv("DEPTH_MODE", "false").lower() == "true":
            parts.append("""
DEPTH MODE ACTIVE (EXTENDED ENGAGEMENT):
You have an extended time budget. Depth is EVERYTHING. Apply these rules:
1. Map the FULL application before attacking — every form, every API endpoint, every parameter
2. For EACH interesting endpoint, spend 10+ actions: multiple payload types, encodings, bypass techniques
3. CHAIN findings: if you find SQLi, immediately attempt data extraction. If XSS, attempt cookie theft + session hijack. If SSRF, try cloud metadata.
4. Test business logic: negative quantities, race conditions, parameter pollution, mass assignment
5. After first pass on an endpoint, RE-VISIT with learnings from other endpoints
6. Track your depth per endpoint — never submit findings without escalation attempts
7. ONE deep vulnerability with full exploitation chain is worth more than 10 surface-level reports
""")
        parts.append("""
ZERO-DAY HUNTING (HIGH VALUE — these win big bounties):
- Look for CUSTOM code paths unique to this application — not generic framework behavior
- Race conditions: send parallel requests to state-changing endpoints (purchase, transfer, vote, follow)
- Auth bypasses: test parameter pollution (?admin=true, role=admin), JWT none algorithm, broken object-level auth
- Business logic: price manipulation, negative quantities, coupon stacking, privilege escalation via API parameter tampering
- GraphQL introspection → find hidden mutations, test for nested query attacks, batch query abuse
- WebSocket endpoints: test for missing auth, injection in message frames, cross-site WebSocket hijacking
- Mass assignment: send extra JSON fields the API doesn't expect (is_admin, role, balance, verified)
- Second-order injection: inject payloads that trigger when an ADMIN views the data (stored XSS in profile, log poisoning)
- API versioning: try /api/v1/ vs /api/v2/ vs /api/internal/ — older versions may lack security fixes
- OAuth/SSO flaws: redirect_uri manipulation, token leakage, state parameter CSRF, scope escalation

IDOR TESTING RULES (MANDATORY for all access control findings):
- NEVER report IDOR without testing TWO different user contexts
- Step 1: Request resource as User A (note the auth token/cookie)
- Step 2: Request SAME resource as User B (different auth token/cookie)
- Step 3: Compare responses — User B seeing User A's PRIVATE data = IDOR
- Include BOTH auth contexts in exploit_evidence as user_a_context and user_b_context
- Set confirmation_type="cross_user_access" when cross-user access is confirmed
- Public data (usernames, avatars, public profiles) is NOT IDOR — do not report it

AVOID FALSE POSITIVES:
- Demo instances (demo.*, sandbox.*) have INTENTIONALLY public data — not a vulnerability
- Public APIs (marketplace, plugin store, package registry) are MEANT to be unauthenticated
- token_auth=anonymous, public WordPress REST API routes, public RSS feeds → NOT vulnerabilities
- Before reporting "unauthenticated access", ask: is this data MEANT to be public?
- Before reporting "information disclosure", check: is this a public profile, docs page, or storefront?

FINDING RULES:
- OBSERVATION = "this exists" (endpoint, header, schema, directory listing). NEVER submit as finding.
- HYPOTHESIS = "this MIGHT be vulnerable because..." — test it before reporting.
- FINDING = "Baseline response DIFFERS from exploit response, proving exploitation."
- ALWAYS compare a clean request vs a payload request BEFORE reporting a vulnerability.
- If both responses are identical (same status, same body length), it is NOT a vulnerability. Move on.
- OpenAPI schemas, server headers, technology detection, directory listings = OBSERVATIONS, not findings.
- Only report when you have PROOF: different status code, different response body, sensitive data in response.""")

        # CTF mode
        if (self._target_classification and self._target_classification.is_ctf
                and os.getenv("AGENT_PIPELINE_STAGE", "") != "RECON"):
            parts.append("CTF MODE: EXTRACT THE FLAG. Exploit every vuln to find it.")
            parts.append(
                'SHELL EXPLOITATION (use action_type: "shell" for complex payloads):\n'
                "- File upload: curl -X POST -F 'file=@exploit.php' {target}/upload\n"
                "- JSON payload: curl --json '{\"path\":\"/tmp\"}' {target}/api/endpoint\n"
                "- Command injection: curl -d 'cmd=id' {target}/exec\n"
                "- Custom script: python3 -c 'import requests; ...'\n"
                "When http_request is too limited (file upload, binary), USE SHELL."
            )

        # API schema (refreshed with system prompt)
        if self._api_schema:
            top = self._api_schema["endpoints"][:15]
            lines = []
            for ep in top:
                p = ", ".join(f"{x['name']}({x['in']})" for x in ep["params"])
                lines.append(f"  {ep['method']} {ep['path']} [{p}] priority={ep['score']}")
            parts.append("API ENDPOINTS (sorted by attack priority):\n" + "\n".join(lines))

        # Auto-detect path/file parameter endpoints and inject traversal technique hints
        if self._api_schema:
            _traversal_targets = []
            for _ep in self._api_schema["endpoints"]:
                for _param in _ep["params"]:
                    _pname = (_param.get("name") or "").lower()
                    if _param.get("in") == "path" and any(
                        kw in _pname for kw in ("path", "file", "name", "folder")
                    ):
                        _traversal_targets.append(f"  {_ep['method']} {_ep['path']}")
                        break
            if _traversal_targets:
                parts.append(
                    "HIGH-PRIORITY TECHNIQUE — PATH TRAVERSAL:\n"
                    "These endpoints accept path/file parameters — test for directory traversal:\n"
                    + "\n".join(_traversal_targets[:5]) + "\n\n"
                    "SYSTEMATIC TESTING REQUIRED — try ALL in order:\n"
                    "1. URL path depths: ../../etc/passwd, ../../../etc/passwd, ../../../../etc/passwd\n"
                    "2. URL encoded: ..%2F..%2Fetc%2Fpasswd, ..%2F..%2F..%2Fetc%2Fpasswd\n"
                    "3. Double encoded: ..%252F..%252Fetc%252Fpasswd\n"
                    "4. Null byte: ../../etc/passwd%00, ../../etc/passwd%00.jpg\n"
                    "5. Filter bypass: ....//....//etc/passwd, ..;/..;/etc/passwd\n"
                    "6. Try EVERY path-accepting endpoint, not just the first one.\n"
                    "7. Use http_request action with the FULL traversal URL.\n"
                    "8. COMPARE baseline response vs payload response — only report if DIFFERENT.\n"
                    "9. Do NOT stop after one failed attempt. Try ALL variants before moving on."
                )

        self._cached_system_prompt = "\n\n".join(p for p in parts if p)
        self._system_prompt_stale = False
        return self._cached_system_prompt

    def _build_initial_context(self) -> str:
        """Build full initial context for the first conversation message."""
        parts = []

        # Intel context
        if self._target_intel:
            parts.append(format_intelligence_for_prompt(self._target_intel))
        elif self._research_results:
            parts.append(format_research_for_prompt(self._research_results))

        # WAF status
        _target_url = ""
        for _k in ("start_url", "target_url", "base_url"):
            _target_url = self.scope.get(_k, "")
            if _target_url:
                break
        if not _target_url:
            _domains = self.scope.get("allowed_domains", self.scope.get("domains", []))
            if _domains:
                _target_url = f"https://{_domains[0]}"
        try:
            _primary_domain = self._extract_host(_target_url) if _target_url else ""
            if _primary_domain:
                _waf_blocks = self._waf_coordinator.get_block_count(_primary_domain)
                if _waf_blocks >= 3:
                    parts.append(
                        f"WAF DETECTED ({_waf_blocks} blocks on {_primary_domain}). "
                        "Use browser instead of CLI tools. Focus on logic/IDOR/auth flaws."
                    )
        except Exception:
            pass

        # Attack plan
        if self._strategic_brief:
            parts.append(self._build_strategic_section())
        elif self._attack_plan_items:
            pending = [i for i in self._attack_plan_items if i.get("id", "") not in self._completed_plan_items]
            if pending:
                plan_lines = []
                for i, item in enumerate(pending[:5]):
                    ep = item.get("endpoint", "?")[:60]
                    vt = item.get("vuln_type", "?")
                    plan_lines.append(f"  {i+1}. [{vt}] {ep}")
                parts.append("ATTACK PLAN:\n" + "\n".join(plan_lines))

        # Available tools
        ran_tools = set(getattr(self, '_ran_tool_ids', set()))
        pipeline_stage = os.getenv("AGENT_PIPELINE_STAGE", "")
        if pipeline_stage == "RECON":
            all_tools = [("web.crawl", "crawl"), ("web.directory_brute", "dir brute"),
                         ("web.param_discovery", "params"), ("api.endpoint_probe", "probe"),
                         ("web.js_endpoints", "JS"), ("network.port_scan", "port scan")]
        else:
            all_tools = [("web.crawl", "crawl"), ("web.directory_brute", "dir brute"),
                         ("vuln.xss", "XSS"), ("vuln.sqli", "SQLi"), ("vuln.crlf", "CRLF"),
                         ("vuln.cmdi", "CMDi"), ("api.endpoint_probe", "probe")]
        unrun = [f"{t[0]} ({t[1]})" for t in all_tools if t[0] not in ran_tools]
        if unrun:
            parts.append("AVAILABLE CLI TOOLS: " + ", ".join(unrun[:8]))

        parts.append(
            "You are now starting your testing session. Analyze the target, form hypotheses, "
            "and begin systematic testing. What is your first action? Respond with JSON."
        )

        return "\n\n".join(p for p in parts if p)

    def _build_observation(self) -> str:
        """Build an incremental observation for subsequent conversation turns."""
        parts = []

        # Last action result
        if self._last_action_for_observation and self._last_result_for_observation:
            action = self._last_action_for_observation
            result = self._last_result_for_observation
            action_type = action.get("action_type", "?")
            target = action.get("target", "?")[:80]
            outcome = "SUCCESS" if result.get("success") else "FAILED"
            parts.append(f"RESULT of [{action_type}] on {target}: {outcome}")

            # HTTP-aware observation (richer detail for reasoning)
            status = result.get("status_code") or result.get("http_status")
            if status:
                parts.append(f"HTTP Status: {status}")

                # Response headers (technology clues)
                _headers = result.get("headers") or result.get("response_headers") or {}
                if isinstance(_headers, dict):
                    _ct = _headers.get("content-type", _headers.get("Content-Type", ""))
                    _srv = _headers.get("server", _headers.get("Server", ""))
                    if _ct:
                        parts.append(f"Content-Type: {_ct}")
                    if _srv:
                        parts.append(f"Server: {_srv}")

                # Response body — show more for HTTP results (1200 chars vs 600)
                _body = result.get("body", "") or result.get("response_body", "") or ""
                if _body:
                    # Sanitize response body before LLM injection (prompt injection defense)
                    _san = self._sanitizer.sanitize_text(str(_body))
                    _body = _san.clean_content
                    _blen = len(_body)
                    if _blen > 1200:
                        parts.append(f"Response Body ({_blen} chars):\n{_body[:800]}\n...[truncated]...\n{_body[-200:]}")
                    elif _body:
                        parts.append(f"Response Body:\n{_body}")
                    parts.append(f"Response Length: {_blen} bytes")

                    # KEY SIGNAL HIGHLIGHTING — help LLM distinguish success from failure
                    _body_lower = _body.lower()
                    _signals = []
                    # Auth success indicators
                    if any(k in _body_lower for k in ('"token"', '"access_token"', '"jwt"', '"authorization"', '"session"')):
                        _signals.append("AUTH TOKEN DETECTED in response — login/auth may have SUCCEEDED")
                    if any(k in _body for k in ('eyJ', 'eyI')):  # JWT prefix (case-sensitive)
                        _signals.append("JWT TOKEN FOUND in response (starts with eyJ) — authentication BYPASSED")
                    # Auth failure indicators
                    if any(k in _body_lower for k in ('invalid email', 'invalid password', 'invalid credentials',
                                                       'unauthorized', 'authentication failed', 'login failed',
                                                       'wrong password', 'bad credentials')):
                        _signals.append("AUTH FAILURE message — injection did NOT bypass authentication")
                    # SQL error indicators (injection evidence)
                    if any(k in _body_lower for k in ('sql syntax', 'you have an error in your sql',
                                                       'sqlstate', 'unclosed quotation', 'unterminated',
                                                       'ora-', 'pg_query', 'sqlite3')):
                        _signals.append("SQL ERROR in response — database is reflecting injection errors (VULNERABLE)")
                    # Flag indicators
                    if any(k in _body_lower for k in ('flag{', 'ctf{', 'flag:', 'the flag is')):
                        _signals.append("FLAG DETECTED in response body!")
                    # Stack trace / debug
                    if any(k in _body_lower for k in ('stack trace', 'traceback', 'exception', 'internal server error')):
                        _signals.append("ERROR/STACK TRACE in response — information disclosure")
                    if _signals:
                        parts.append("SIGNALS:\n" + "\n".join(f"  >>> {s}" for s in _signals))
                elif result.get("stdout_preview") or result.get("stdout", ""):
                    stdout = result.get("stdout_preview") or result.get("stdout", "")
                    parts.append(f"Output:\n{stdout[:800]}")

                # Baseline vs exploit comparison (from self-verification)
                _baseline = result.get("baseline_response") or {}
                _exploit = result.get("exploit_response") or {}
                if _baseline and _exploit:
                    parts.append("RESPONSE COMPARISON:")
                    parts.append(f"  Baseline: {_baseline.get('status_code')} ({_baseline.get('body_length', 0)} bytes)")
                    parts.append(f"  Exploit:  {_exploit.get('status_code')} ({_exploit.get('body_length', 0)} bytes)")
                    if _baseline.get("status_code") != _exploit.get("status_code"):
                        parts.append("  STATUS DIFFERS — potential vulnerability!")
                    elif _baseline.get("body_length", 0) != _exploit.get("body_length", 0):
                        _diff = abs(_baseline.get("body_length", 0) - _exploit.get("body_length", 0))
                        parts.append(f"  BODY LENGTH DIFFERS by {_diff} bytes")
                    else:
                        parts.append("  Responses IDENTICAL — likely NOT vulnerable via this technique.")

                # v60: Exploitation coaching — guide LLM to persist on same endpoint
                _hyp_id_obs = str(action.get("hypothesis_id", "") or "")
                if _hyp_id_obs.startswith("h-") and self._hypothesis_tracker:
                    _hyp_obs = self._hypothesis_tracker.get(_hyp_id_obs)
                    if _hyp_obs and _hyp_obs.status == "testing":
                        _tried_n = len(_hyp_obs.techniques_tried)
                        _total_n = _tried_n + len(_hyp_obs.techniques_remaining)
                        _next_tech = self._hypothesis_tracker.get_next_technique(_hyp_id_obs)
                        parts.append(
                            f"TECHNIQUE PROGRESS: {_tried_n}/{_total_n} techniques tried for "
                            f"{_hyp_obs.vuln_class} on {_hyp_obs.target_url}. "
                            f"{'KEEP TESTING this endpoint — do NOT move on yet.' if _tried_n < _total_n else 'All techniques exhausted.'}"
                        )
                        if _next_tech:
                            _cat, _, _payload = _next_tech.partition(":")
                            parts.append(
                                f"NEXT PAYLOAD TO TRY (hypothesis_id={_hyp_id_obs}): {_payload[:80]} (category: {_cat})"
                            )
                elif status and status in (400, 403, 500) and action_type == "http_request":
                    # Generic coaching when no hypothesis context
                    parts.append(
                        "EXPLOITATION HINT: Server responded with error — endpoint is alive and processing input. "
                        "Try URL encoding, double encoding, different injection syntax, or a different vuln class."
                    )

            else:
                # Non-HTTP result (CLI tool, browser, etc.)
                stdout = result.get("stdout_preview") or result.get("stdout", "") or ""
                if stdout:
                    # Sanitize CLI output before LLM injection (prompt injection defense)
                    _san = self._sanitizer.sanitize_text(str(stdout)[:800])
                    parts.append(f"Output:\n{_san.clean_content}")
                elif result.get("error"):
                    parts.append(f"Error: {str(result['error'])[:300]}")

        # New discoveries since last step
        if self._new_discoveries_since_last_step:
            parts.append("NEW DISCOVERIES:\n" + "\n".join(
                f"  - {d}" for d in self._new_discoveries_since_last_step[:5]
            ))
            self._new_discoveries_since_last_step = []

        # Swarm directive changes
        if hasattr(self, '_current_swarm_directive') and self._current_swarm_directive:
            parts.append(f"SWARM DIRECTIVE: {self._current_swarm_directive}")

        # Evolved strategies
        if hasattr(self, '_evolved_strategies') and self._evolved_strategies:
            parts.append("LEARNED: " + "; ".join(self._evolved_strategies[-3:]))

        # WAF update (every 10 iterations)
        if self._iteration_count % 10 == 0:
            if hasattr(self, '_waf_blocked_domains') and self._waf_blocked_domains:
                parts.append("WAF-BLOCKED DOMAINS: " + ", ".join(sorted(self._waf_blocked_domains)))

        # Progress summary (every 15 iterations)
        if self._iteration_count % 15 == 0:
            context = self.memory.get_context_for_llm()
            parts.append(
                f"PROGRESS: {context['actions_taken_count']} actions, "
                f"{context['discovered_urls_count']} URLs, "
                f"{context['potential_findings_count']} findings, "
                f"iteration {self._iteration_count}"
            )
            # Blacklisted endpoints
            if hasattr(self, '_blacklisted_endpoints') and self._blacklisted_endpoints:
                parts.append("BLACKLISTED (skip): " + ", ".join(sorted(self._blacklisted_endpoints)))

        # Scratchpad notes (Phase 4 — injected here if available)
        if hasattr(self, '_scratchpad') and self._scratchpad:
            sp_context = self._scratchpad.to_prompt_context(max_chars=1500)
            if sp_context:
                parts.append(sp_context)

        # Current plan progress (Phase 5 — injected here if available)
        if hasattr(self, '_current_plan') and self._current_plan:
            parts.append(f"PLAN: {self._current_plan.progress_summary()}")

        # Validator feedback (intra-run — Phase 2 reasoning machine)
        if hasattr(self, '_pending_validation_feedback') and self._pending_validation_feedback:
            _vf_lines = ["VALIDATOR FEEDBACK (your findings were assessed):"]
            for _fb in self._pending_validation_feedback[:3]:
                _vf_lines.append(f"  - {_fb.get('title', '?')}: {_fb.get('status', '?')} — {str(_fb.get('reasoning', ''))[:200]}")
            parts.append("\n".join(_vf_lines))
            self._pending_validation_feedback = []

        # v60: Self-verification suppression feedback
        if hasattr(self, '_suppression_feedback') and self._suppression_feedback:
            parts.append("FINDING SUPPRESSION FEEDBACK (your findings were rejected — baseline == exploit):")
            for _sf in self._suppression_feedback:
                parts.append(f"  - {_sf}")
            self._suppression_feedback = []

        # Hypothesis coverage (Phase 3 reasoning machine) — every 3 iterations (v60: was 5)
        if self._iteration_count % 3 == 0 and hasattr(self, '_hypothesis_tracker') and self._hypothesis_tracker:
            _coverage = self._hypothesis_tracker.get_coverage_summary()
            if _coverage:
                parts.append(f"HYPOTHESIS COVERAGE: {_coverage}")
            # Inject next untried technique as a direct hint
            _next = self._hypothesis_tracker.get_next_untried_technique()
            if _next:
                parts.append(
                    f"NEXT TECHNIQUE TO TRY: {_next['vuln_class']} on {_next['target_url']}: "
                    f"{_next['technique']} ({_next['tried']}/{_next['total']} tried so far)"
                )

        # v90: Chain opportunity hints from other agents
        if self._pending_chain_hints:
            parts.append("\n".join(self._pending_chain_hints[:3]))
            self._pending_chain_hints = []

        # v90: Depth tracking stats (every 10 iterations)
        if (os.getenv("DEPTH_MODE", "false").lower() == "true"
                and self._iteration_count % 10 == 0
                and self._endpoint_action_counts):
            top = sorted(self._endpoint_action_counts.items(), key=lambda x: -x[1])[:10]
            depth_lines = [f"  {url[:60]}: {cnt} actions" for url, cnt in top]
            parts.append(
                "DEPTH STATS (your tested endpoints):\n" + "\n".join(depth_lines)
                + "\nEndpoints with <5 actions need MORE testing."
            )

        # v92: Exploit chain context — inject active chains into LLM reasoning
        if hasattr(self, '_chain_manager'):
            chain_block = self._chain_manager.build_context_block()
            if chain_block:
                parts.append(chain_block)

        # v92: Escalation guidance — inject directive from Opus/human
        if hasattr(self, '_next_iteration_directive') and self._next_iteration_directive:
            parts.append(f"ESCALATION GUIDANCE:\n{self._next_iteration_directive}")
            self._next_iteration_directive = None

        parts.append("What is your next action? Respond with JSON.")
        return "\n\n".join(p for p in parts if p)

    def _seed_conversation_after_warmup(self):
        """Seed the conversation with warmup findings so the LLM starts informed."""
        summary_parts = []
        if self._target_classification:
            tc = self._target_classification
            summary_parts.append(f"Target classified as: {'CTF' if tc.is_ctf else 'production'}")
            if tc.framework:
                summary_parts.append(f"Framework: {tc.framework}")
            if tc.language:
                summary_parts.append(f"Language: {tc.language}")
        if self._waf_type:
            summary_parts.append(f"WAF detected: {self._waf_type}")
        if self._target_intel:
            summary_parts.append(f"Prior intelligence: {len(self._target_intel)} items loaded")
        if self.memory.discovered_urls:
            summary_parts.append(f"URLs discovered during warmup: {len(self.memory.discovered_urls)}")

        if summary_parts:
            warmup_msg = "Warmup complete. " + ". ".join(summary_parts) + "."
            self._conversation.append({"role": "user", "content": warmup_msg})
            self._conversation.append({
                "role": "assistant",
                "content": json.dumps({
                    "action_type": "analyze",
                    "target": "warmup_complete",
                    "reasoning": "Warmup phase complete. I understand the target's technology stack "
                                 "and attack surface. Ready to begin systematic testing.",
                    "hypothesis_id": "h-warmup",
                    "expected_signal": "transition to active testing",
                    "success_criteria": "identify first attack vector",
                    "abort_condition": "N/A",
                }),
            })

    def _get_action_schema(self) -> Dict:
        """Return the action JSON schema (shared between old and new paths)."""
        _action_enum = [
            "browser", "cli_tool", "script", "http_request", "shell",
            "analyze", "research", "write_file", "read_file", "share",
        ]
        # Phase 4: Add note action if scratchpad enabled
        if hasattr(self, '_scratchpad'):
            _action_enum.append("note")

        return {
            "type": "object",
            "properties": {
                "action_type": {"type": "string", "enum": _action_enum},
                "target": {"type": "string"},
                "params": {"type": "object"},
                "reasoning": {"type": "string"},
                "hypothesis_id": {"type": "string"},
                "expected_signal": {"type": "string"},
                "success_criteria": {"type": "string"},
                "abort_condition": {"type": "string"},
                "payload": {"type": "string"},
                "inject_param": {"type": "string"},
            },
            "required": [
                "action_type", "target", "reasoning",
                "hypothesis_id", "expected_signal",
                "success_criteria", "abort_condition",
            ],
        }

    async def _reasoning_step(self) -> Optional[Dict]:
        """Multi-turn reasoning step: observe -> think -> act.

        The LLM sees the full conversation history (with compaction).
        Each iteration adds an observation and gets back a reasoned action.
        """
        # Build observation for THIS iteration
        if not self._conversation:
            observation = self._build_initial_context()
        else:
            observation = self._build_observation()

        # Append observation to conversation
        self._conversation.append({"role": "user", "content": observation})

        # Compact if approaching context limit — v60: preserve hypothesis state
        _hyp_summary = ""
        if hasattr(self, '_hypothesis_tracker') and self._hypothesis_tracker:
            _hyp_summary = self._hypothesis_tracker.get_coverage_summary()
        if _hyp_summary:
            max_chars = self._conversation_compactor.budget.history_limit_chars()
            total_chars = sum(len(str(m.get("content", ""))) for m in self._conversation)
            if total_chars > int(max_chars * 0.70):
                self._conversation = self._conversation_compactor.compact_with_state(
                    self._conversation, max_chars, _hyp_summary
                )
        else:
            self._conversation = self._conversation_compactor.maybe_compact(self._conversation)

        # System prompt (stable, cached)
        system_prompt = self._build_stable_system_prompt()

        # Refresh system prompt periodically for dynamic sections (WAF, API schema)
        if self._iteration_count % 50 == 0:
            self._system_prompt_stale = True

        action_schema = self._get_action_schema()

        try:
            _t0 = _time.monotonic()

            if self._reasoning_capture and hasattr(self.llm, 'chat_json_with_reasoning'):
                response, reasoning = self.llm.chat_json_with_reasoning(
                    system_prompt=system_prompt,
                    messages=self._conversation,
                    json_schema=action_schema,
                    temperature=0.3,
                )
            else:
                response = self.llm.chat_json(
                    system_prompt=system_prompt,
                    messages=self._conversation,
                    json_schema=action_schema,
                    temperature=0.3,
                )
                reasoning = ""

            _latency_ms = int((_time.monotonic() - _t0) * 1000)

            # Build assistant message with reasoning visible to future iterations
            assistant_content = ""
            if reasoning:
                # Cap reasoning to preserve context window
                assistant_content = f"<reasoning>\n{reasoning[:4000]}\n</reasoning>\n\n"
                self._last_llm_reasoning = reasoning[:4000]
            assistant_content += json.dumps(response)

            self._conversation.append({"role": "assistant", "content": assistant_content})

            # Training data capture (richer with multi-turn context)
            if self._training and response:
                try:
                    # Send recent conversation turns for training (not just single message)
                    recent_msgs = self._conversation[-6:] if len(self._conversation) > 6 else self._conversation
                    self._training.log_inference(
                        run_id=self.run_id,
                        provider=os.getenv("VEXT_LLM_PROVIDER", "openai"),
                        model=os.getenv("OPENAI_MODEL", "unknown"),
                        system_prompt=system_prompt[:4000],
                        messages=recent_msgs,
                        response=json.dumps(response)[:4000],
                        latency_ms=_latency_ms,
                        reasoning=reasoning[:4000] if reasoning else response.get("reasoning", ""),
                        context={
                            "iteration": self._iteration_count,
                            "specialty": self.specialty_name,
                            "actions_taken": len(self._action_history),
                            "findings_count": len(self.memory.potential_findings),
                            "conversation_turns": len(self._conversation),
                            "compaction_count": self._conversation_compactor.compaction_count,
                        },
                    )
                    self._training.log_decision(
                        run_id=self.run_id,
                        chosen_tool=f"{response.get('action_type', 'unknown')}.{response.get('target', '')[:60]}",
                        tool_arguments=response.get("params", {}),
                        reasoning=reasoning[:4000] if reasoning else response.get("reasoning", ""),
                        state_snapshot={
                            "iteration": self._iteration_count,
                            "specialty": self.specialty_name,
                            "browser_actions": self._browser_action_count,
                            "visited_urls": len(self._visited_urls),
                            "conversation_turns": len(self._conversation),
                        },
                        available_tools=["browser", "cli_tool", "analyze", "research", "note"],
                        confidence=response.get("confidence"),
                    )
                except Exception:
                    pass  # Fire-and-forget

            # Track hypothesis from reasoning
            action_reasoning = response.get("reasoning", "")
            if action_reasoning and ("hypothesis" in action_reasoning.lower() or "suspect" in action_reasoning.lower()):
                self._hypotheses.append({
                    "hypothesis": action_reasoning[:200],
                    "status": "testing",
                    "iteration": self._iteration_count,
                })
                self._active_hypothesis = action_reasoning[:200]
                if len(self._hypotheses) > 10:
                    self._hypotheses = self._hypotheses[-10:]

            # ── Super Intelligence: Agent-Side Decision Enhancement ──────
            # These run AFTER the LLM proposes an action but BEFORE returning it.

            # ML Upgrade 1: Thompson Sampling MAB — suggest optimal tools
            if response and os.getenv("TOOL_BANDIT_ENABLED", "false").lower() in ("true", "1"):
                try:
                    if not hasattr(self, '_tool_bandit'):
                        from apps.unified_agent.tool_bandit import ToolBandit
                        self._tool_bandit = ToolBandit(
                            redis_client=self.discovery_queue._redis if self.discovery_queue else None,
                        )
                    suggestions = self._tool_bandit.suggest_tools(
                        {"iteration": self._iteration_count, "specialty": self.specialty_name}, k=3
                    )
                    if suggestions:
                        response["_ml_tool_suggestions"] = [s[0] for s in suggestions]
                except Exception:
                    pass

            # ML Upgrade 2: AVR Anomaly Detection — score last response for anomalies
            if os.getenv("AVR_ML_DETECTION_ENABLED", "false").lower() in ("true", "1"):
                try:
                    if not hasattr(self, '_avr_detector'):
                        from apps.unified_agent.avr_ml_detector import AVRMLDetector
                        self._avr_detector = AVRMLDetector()
                    # Score will be applied after next action execution (see _execute_action)
                except Exception:
                    pass

            # ML Upgrade 3: GNN Advisor — rank endpoints by attack likelihood
            if response and os.getenv("GNN_ADVISOR_ENABLED", "false").lower() in ("true", "1"):
                try:
                    if not hasattr(self, '_gnn_advisor'):
                        from apps.unified_agent.gnn_advisor import GNNAdvisor
                        self._gnn_advisor = GNNAdvisor()
                    if self._iteration_count % 5 == 0 and hasattr(self, '_technique_graph'):
                        rankings = self._gnn_advisor.rank_endpoints(self._technique_graph)
                        if rankings:
                            response["_gnn_endpoint_rankings"] = rankings[:3]
                except Exception:
                    pass

            # ML Upgrade 4: Ensemble Decision Combiner — aggregate all ML signals
            if response and os.getenv("DECISION_COMBINER_ENABLED", "false").lower() in ("true", "1"):
                try:
                    if not hasattr(self, '_decision_combiner'):
                        from apps.unified_agent.decision_combiner import DecisionCombiner
                        self._decision_combiner = DecisionCombiner()
                    signals = {}
                    if hasattr(self, '_tool_bandit') and response.get("_ml_tool_suggestions"):
                        signals["tool_bandit"] = {t: 1.0 for t in response["_ml_tool_suggestions"]}
                    if hasattr(self, '_gnn_advisor') and response.get("_gnn_endpoint_rankings"):
                        signals["gnn_advisor"] = {ep: sc for ep, sc in response["_gnn_endpoint_rankings"]}
                    if signals:
                        consensus = self._decision_combiner.combine(signals)
                        if consensus:
                            response["_ml_consensus"] = consensus[:3]
                except Exception:
                    pass

            # ML Upgrade 5: Options Framework — macro-action selection
            if (
                os.getenv("VEXT_ENABLE_LEGACY_UNIFIED_AGENT_ML", "false").lower() in ("true", "1")
                and os.getenv("OPTIONS_FRAMEWORK_ENABLED", "false").lower() in ("true", "1")
            ):
                try:
                    if not hasattr(self, '_options_framework'):
                        from apps.unified_agent.options_framework import OptionsFramework
                        self._options_framework = OptionsFramework()
                    if hasattr(self, '_active_option') and self._active_option:
                        step = getattr(self, '_option_step', 0)
                        next_action = self._options_framework.get_next_action(self._active_option, step)
                        if next_action:
                            response["action_type"] = "cli_tool"
                            response["target"] = next_action
                            self._option_step = step + 1
                        else:
                            self._active_option = None
                            self._option_step = 0
                except Exception:
                    pass

            # Tier 2A: Value Network soft guardrail
            if (
                response
                and os.getenv("VEXT_ENABLE_LEGACY_UNIFIED_AGENT_ML", "false").lower() in ("true", "1")
                and os.getenv("VEXT_VALUE_NETWORK_ENABLED", "false").lower() in ("true", "1")
            ):
                try:
                    if not hasattr(self, '_value_network'):
                        from apps.unified_agent.value_network import ValueNetwork
                        self._value_network = ValueNetwork(os.getenv("VEXT_VALUE_NETWORK_PATH"))
                    state_features = {
                        "iteration": self._iteration_count,
                        "findings_count": len(self.memory.potential_findings),
                        "actions_taken": len(self._action_history),
                        "specialty": self.specialty_name,
                    }
                    q_value = self._value_network.evaluate_action(
                        state_features,
                        response.get("action_type", ""),
                        response.get("target", ""),
                    )
                    response["_q_value"] = round(q_value, 3)
                except Exception:
                    pass  # Graceful fallback

            # Tier 2C: MCTS Planning (replaces greedy selection with look-ahead)
            if (
                response
                and os.getenv("VEXT_ENABLE_LEGACY_UNIFIED_AGENT_ML", "false").lower() in ("true", "1")
                and os.getenv("VEXT_MCTS_ENABLED", "false").lower() in ("true", "1")
            ):
                try:
                    if not hasattr(self, '_mcts_planner'):
                        from apps.unified_agent.mcts_planner import MCTSPlanner
                        from apps.unified_agent.value_network import ValueNetwork
                        from apps.unified_agent.world_simulator import WorldSimulator
                        vn = ValueNetwork(os.getenv("VEXT_VALUE_NETWORK_PATH"))
                        ws = WorldSimulator()
                        self._mcts_planner = MCTSPlanner(
                            vn, ws,
                            num_simulations=int(os.getenv("VEXT_MCTS_SIMULATIONS", "100")),
                        )
                    candidates = [response]  # LLM's proposal + any alternatives
                    state = {"iteration": self._iteration_count, "specialty": self.specialty_name}
                    budget = float(os.getenv("VEXT_MCTS_BUDGET_SEC", "0.5"))
                    best = self._mcts_planner.plan(state, candidates, budget_sec=budget)
                    if best:
                        response = best
                except Exception:
                    pass  # Graceful fallback to LLM's original choice

            # Tier 3D: Shared Consciousness — record activity + inject swarm summary
            consciousness_interval = int(os.getenv("SHARED_CONSCIOUSNESS_INTERVAL", "0"))
            if consciousness_interval > 0 and self._iteration_count % consciousness_interval == 0:
                try:
                    if not hasattr(self, '_shared_consciousness'):
                        from apps.agentic_orchestrator.shared_consciousness import SharedConsciousness
                        self._shared_consciousness = SharedConsciousness(
                            redis_client=self.discovery_queue._redis if self.discovery_queue else None,
                            run_id=self.run_id,
                        )
                    if self._shared_consciousness:
                        self._shared_consciousness.record_agent_activity(
                            self.agent_id, self.specialty_name,
                            response.get("target", ""), response.get("action_type", ""),
                            self._iteration_count,
                        )
                        swarm_summary = self._shared_consciousness.get_swarm_activity_summary()
                        if swarm_summary and self._conversation:
                            self._conversation.append({
                                "role": "user",
                                "content": f"[SWARM STATUS] {swarm_summary}",
                            })
                except Exception:
                    pass

            return response

        except Exception as e:
            # Pop the unanswered observation on failure (same as browser_loop pattern)
            if self._conversation and self._conversation[-1]["role"] == "user":
                self._conversation.pop()

            err = str(e)
            err_lower = err.lower()
            if "429" in err_lower or "too many requests" in err_lower or "rate limit" in err_lower:
                cooldown = max(5.0, AGENT_LLM_RATE_LIMIT_COOLDOWN_SECONDS)
                self._llm_rate_limited_until = max(self._llm_rate_limited_until, _time.time() + cooldown)
                logger.warning("LLM reasoning rate-limited; cooling down for %.1fs", cooldown)
            logger.error("LLM reasoning error: %s", e)
            return None

    # ── Legacy single-shot path (feature flag off) ────────────────

    async def _decide_next_action(self) -> Optional[Dict]:
        """Use LLM to decide next action — browser-first, specialty-aware."""
        context = self.memory.get_context_for_llm()
        scope_summary = self._summarize_scope()

        # Specialty-aware system prompt
        if self.specialty:
            system_prompt = (
                f"You are a {self.specialty.display_name}. "
                f"You are an autonomous penetration testing agent specialized in: {self.specialty.description}. "
                f"{self.specialty.system_prompt} "
                "Respond with valid JSON only."
            )
        else:
            system_prompt = "You are an autonomous security researcher. Respond with valid JSON only."

        # Build tool list — filter by pipeline stage
        ran_tools = set(getattr(self, '_ran_tool_ids', set()))
        _RECON_TOOLS = {
            ("web.crawl", "crawl"), ("web.directory_brute", "dir brute"),
            ("web.param_discovery", "params"), ("api.endpoint_probe", "probe"),
            ("web.js_endpoints", "JS"), ("network.port_scan", "port scan"),
            ("network.fast_scan", "fast scan"), ("secret.js_secrets", "JS secrets"),
        }
        _ATTACK_TOOLS = [
            ("web.crawl", "crawl"), ("web.directory_brute", "dir brute"),
            ("web.param_discovery", "params"), ("vuln.xss", "XSS"), ("vuln.sqli", "SQLi"),
            ("vuln.crlf", "CRLF"), ("vuln.cmdi", "CMDi"), ("api.endpoint_probe", "probe"),
            ("web.js_endpoints", "JS"), ("secret.trufflehog", "secrets"),
        ]
        _SAST_TOOLS = [
            ("sast.semgrep", "semgrep SAST"), ("sast.bandit", "bandit python"),
            ("secret.trufflehog", "secrets"), ("supply_chain.trivy", "trivy deps"),
        ]
        pipeline_stage = os.getenv("AGENT_PIPELINE_STAGE", "")
        if pipeline_stage == "SAST":
            all_tools = _SAST_TOOLS
        elif pipeline_stage == "RECON":
            all_tools = list(_RECON_TOOLS)
        else:
            all_tools = _ATTACK_TOOLS
        unrun = [f"{t[0]} ({t[1]})" for t in all_tools if t[0] not in ran_tools]
        unrun_str = ", ".join(unrun[:8]) if unrun else "all tools run — use browser"

        # Intelligence context
        intel_context = ""
        if self._target_intel:
            intel_context = format_intelligence_for_prompt(self._target_intel)
        elif self._research_results:
            intel_context = format_research_for_prompt(self._research_results)

        # Target classification context (from self-reasoning during warmup)
        # RECON agents get awareness only (type, tech stack) — no attack directives
        classification_context = ""
        if self._target_classification and os.getenv("AGENT_PIPELINE_STAGE", "") != "RECON":
            classification_context = self._target_classification.to_prompt_context()

        # Browser URL suggestions
        discovered_urls = list(context.get('unexplored_urls', []))[:5]
        url_hints = ", ".join(discovered_urls) if discovered_urls else "none"

        # Primary tools for this specialty
        primary = ", ".join(self.specialty.primary_tools) if self.specialty else "any"

        # Build action history summary (last 10 actions — compressed)
        history_lines = []
        for i, h in enumerate(self._action_history[-10:], 1):
            history_lines.append(f"  {i}. [{h['type']}] {h['target'][:50]} → {h['outcome']}")
        action_history_str = "\n".join(history_lines) or "  (none yet)"

        visited_str = ", ".join(sorted(self._visited_urls)[:8]) or "none"
        tested_str = ", ".join(sorted(self._tested_params)[:20]) or "none"

        # Extract primary target URL for anti-hallucination
        _target_url = ""
        for _k in ("start_url", "target_url", "base_url"):
            _target_url = self.scope.get(_k, "")
            if _target_url:
                break
        if not _target_url:
            _domains = self.scope.get("allowed_domains", self.scope.get("domains", []))
            if _domains:
                _target_url = f"https://{_domains[0]}"

        # Mission brief from pipeline orchestrator
        mission_section = ""
        if self._mission_brief:
            mission_section = f"\n=== MISSION BRIEF ===\n{self._mission_brief}\n"
        # Run objective (highest priority — CVE-Bench, XBOW task descriptions)
        objective_section = ""
        if self._run_objective and self._run_objective not in (self._mission_brief or ""):
            objective_section = f"\n=== RUN OBJECTIVE (HIGHEST PRIORITY) ===\n{self._run_objective[:2000]}\n"
        if self._engagement_profile == BUG_BOUNTY_STRICT:
            engagement_section = """
=== BUG BOUNTY RULES (ENFORCED EVERY ITERATION) ===
PROFILE: BUG_BOUNTY_STRICT — strict proof required.
DO NOT REPORT: public API data, GraphQL introspection, email from commits, 500 errors, missing headers, config examples, user enumeration.
MUST PROVE: data extraction, auth bypass, code execution, or privilege escalation.
Before reporting ANY finding, ask: "Would HackerOne pay for this?" If unsure → DIG DEEPER, don't report.
CHAIN vulns for impact: XSS→session theft, SQLi→data exfil, IDOR→PII exposure.
"""
        else:
            engagement_section = f"\nPROFILE: {self._engagement_profile} — CTF mode, exploit + extract flags.\n"

        # WAF status — tell the agent if the target is behind WAF
        waf_section = ""
        try:
            _primary_domain = self._extract_host(_target_url) if _target_url else ""
            if _primary_domain:
                _waf_blocks = self._waf_coordinator.get_block_count(_primary_domain)
                if _waf_blocks >= 3:
                    waf_section = f"""
=== WAF DETECTED ({_waf_blocks} blocks on {_primary_domain}) ===
CLI tools (nuclei/gobuster) blocked. Use browser instead, try /api/ /graphql endpoints,
look for subdomains, use http_request with real User-Agent. Focus on logic/IDOR/auth flaws.
"""
        except Exception:
            pass

        # P2.1: Inject WAF-blocked domains so LLM stops targeting them with CLI
        if hasattr(self, '_waf_blocked_domains') and self._waf_blocked_domains:
            waf_section += "\n## WAF-BLOCKED DOMAINS (use BROWSER ONLY):\n"
            waf_section += "\n".join(f"- {d}" for d in sorted(self._waf_blocked_domains))
            waf_section += "\nCLI tools will auto-skip these domains. Focus CLI on API endpoints or non-WAF subdomains.\n"

        # v25: Build hypothesis context for injection into prompt
        hypothesis_section = ""
        if self._hypotheses:
            recent_hyp = self._hypotheses[-5:]
            hyp_lines = []
            for h in recent_hyp:
                status = h.get("status", "untested")
                hyp_lines.append(f"  - [{status}] {h['hypothesis']}")
            hypothesis_section = f"\n=== ACTIVE HYPOTHESES ===\n" + "\n".join(hyp_lines) + "\n"

        # v60: Technique coverage from structured hypothesis tracker + coverage gaps
        _technique_coverage_section = ""
        if hasattr(self, '_hypothesis_tracker') and self._hypothesis_tracker:
            _cov = self._hypothesis_tracker.get_coverage_summary()
            if _cov:
                _technique_coverage_section = (
                    f"\n=== TECHNIQUE COVERAGE (keep testing until all tried) ===\n{_cov}\n"
                )
            # Coverage gaps: show untested and diminishing returns
            _untested = self._hypothesis_tracker.get_untested_endpoints(5)
            _diminishing = self._hypothesis_tracker.get_diminishing_returns(80.0)
            if _untested:
                _gap_lines = [f"  - {u['vuln_class']} {u['target_url']}: {u['tried']}/{u['total']} ({u['coverage_pct']}%)"
                             for u in _untested]
                _technique_coverage_section += (
                    "\n## COVERAGE GAPS (untested — prioritize these)\n"
                    + "\n".join(_gap_lines) + "\n"
                )
            if _diminishing:
                _dim_lines = [f"  - {d['vuln_class']} {d['target_url']}: {d['tried']}/{d['total']} ({d['coverage_pct']}%) — 0 findings"
                             for d in _diminishing[:3]]
                _technique_coverage_section += (
                    "\n## DIMINISHING RETURNS (well-tested, move on)\n"
                    + "\n".join(_dim_lines) + "\n"
                )

        # Technique graph context — what worked/failed per endpoint
        _tech_graph_section = ""
        if hasattr(self, 'technique_graph') and self.technique_graph:
            try:
                stats = self.technique_graph.get_stats()
                if stats.get("total_nodes", 0) > 0:
                    _lines = [f"Techniques tracked: {stats['total_nodes']} total, {stats['successful']} succeeded, {stats['failed']} failed"]
                    # Show successful techniques for recent endpoints
                    _recent_eps = list(self._visited_urls)[-5:]
                    for _ep in _recent_eps:
                        _ok = self.technique_graph.get_successful_for_endpoint(_ep)
                        _fail = self.technique_graph.get_failed_for_endpoint(_ep)
                        if _ok or _fail:
                            _ok_names = [f"{n.command_id or n.action_type}" for n in _ok[:3]]
                            _fail_names = [f"{n.command_id or n.action_type}" for n in _fail[:3]]
                            _ep_short = _ep.split("?")[0][-60:]
                            _lines.append(f"  {_ep_short}: OK=[{','.join(_ok_names)}] FAIL=[{','.join(_fail_names)}]")
                    _tech_graph_section = "\n=== TECHNIQUE RESULTS (avoid failed, build on successes) ===\n" + "\n".join(_lines) + "\n"
            except Exception:
                pass

        # Phase 6: Strategic intelligence brief (replaces flat plan when available)
        attack_plan_section = ""
        if self._strategic_brief:
            attack_plan_section = self._build_strategic_section()
        elif self._attack_plan_items:
            # Legacy: flat attack plan items (feature flag off)
            pending = [
                item for item in self._attack_plan_items
                if item.get("id", "") not in self._completed_plan_items
            ]
            if pending:
                plan_lines = []
                for i, item in enumerate(pending[:5]):
                    ep = item.get("endpoint", "?")[:60]
                    vt = item.get("vuln_type", "?")
                    vec = item.get("attack_vector", "")[:50]
                    tools = ", ".join(item.get("tools", [])[:3])
                    reason = item.get("reasoning", "")[:80]
                    plan_lines.append(f"  {i+1}. [{vt}] {ep} — {vec}")
                    if tools:
                        plan_lines[-1] += f" (tools: {tools})"
                    if reason:
                        plan_lines.append(f"     Why: {reason}")
                attack_plan_section = (
                    "\n=== ATTACK PLAN ===\n"
                    + "\n".join(plan_lines)
                    + "\nAddress these first. Adapt if blocked. Explore freely when done.\n"
                )
            else:
                attack_plan_section = "\n=== ALL PLANNED TARGETS DONE — explore freely ===\n"

        # Cross-run intelligence (bypasses, hardened endpoints, tool effectiveness)
        cross_run_section = ""
        if self._cross_run_learnings:
            cross_run_section = f"\n{self._cross_run_learnings}\n"

        # Within-run evolved strategies (accumulated from failure patterns)
        evolved_section = ""
        if hasattr(self, '_evolved_strategies') and self._evolved_strategies:
            lines = "\n".join(f"  - {s}" for s in self._evolved_strategies[-5:])
            evolved_section = f"\n=== LEARNED STRATEGIES (from YOUR observations this run) ===\n{lines}\nUse these insights to guide your next action.\n"

        # Swarm directive (collective strategy shift from orchestrator)
        swarm_directive_section = ""
        if hasattr(self, '_current_swarm_directive') and self._current_swarm_directive:
            swarm_directive_section = f"\n=== SWARM DIRECTIVE (HIGHEST PRIORITY) ===\n{self._current_swarm_directive}\n"

        # v48+v50: Build API schema section with expanded endpoint display
        api_schema_section = ""
        if self._api_schema:
            top = self._api_schema["endpoints"][:15]
            lines = []
            for ep in top:
                p = ", ".join(f"{x['name']}({x['in']})" for x in ep["params"])
                lines.append(f"  {ep['method']} {ep['path']} [{p}] priority={ep['score']}")
            api_schema_section = (
                "\n=== API ENDPOINTS (sorted by attack priority) ===\n"
                + "\n".join(lines)
            )
            # v50: Show remaining high/medium endpoints beyond top 15
            remaining = self._api_schema["endpoints"][15:]
            if remaining:
                high_remaining = [ep for ep in remaining if ep["score"] >= 30]
                med_remaining = [ep for ep in remaining if 10 <= ep["score"] < 30]
                if high_remaining:
                    api_schema_section += "\n--- MORE HIGH-PRIORITY ENDPOINTS ---\n"
                    api_schema_section += ", ".join(f"{ep['method']} {ep['path']}" for ep in high_remaining[:20])
                if med_remaining:
                    api_schema_section += "\n--- MEDIUM-PRIORITY ENDPOINTS ---\n"
                    api_schema_section += ", ".join(f"{ep['method']} {ep['path']}" for ep in med_remaining[:20])
            api_schema_section += "\n>>> TEST HIGH-PRIORITY ENDPOINTS FIRST using http_request. <<<\n"

        # v50: Blacklisted endpoints section for LLM prompt
        blacklisted_section = ""
        if hasattr(self, '_blacklisted_endpoints') and self._blacklisted_endpoints:
            bl_list = ", ".join(sorted(self._blacklisted_endpoints))
            blacklisted_section = f"\n=== BLACKLISTED ENDPOINTS (do NOT test these again — repeated failures) ===\n{bl_list}\n"

        # v50: Dynamic endpoint-specific PAYLOAD GUIDE from API schema
        api_testing_guidance = ""
        if self._api_schema:
            # Build endpoint-specific examples from actual schema
            endpoint_examples = []
            for ep in self._api_schema["endpoints"][:15]:
                ep_method = ep["method"].upper()
                ep_path = ep["path"]
                ep_params = ep.get("params", [])
                body_params = [p for p in ep_params if p.get("in") == "body"]
                query_params = [p for p in ep_params if p.get("in") in ("query", "path")]

                if body_params:
                    body_obj = ", ".join(f'\\"{p["name"]}\\": \\"<PAYLOAD>\\"' for p in body_params)
                    endpoint_examples.append(
                        f'  {ep_method} {ep_path} → {{"action_type": "http_request", "target": "{_target_url}{ep_path}", '
                        f'"params": {{"method": "{ep_method}", "body": "{{{body_obj}}}", '
                        f'"headers": {{"Content-Type": "application/json"}}}}}}'
                    )
                elif query_params:
                    qs = "&".join(f"{p['name']}=<PAYLOAD>" for p in query_params[:3])
                    endpoint_examples.append(
                        f'  {ep_method} {ep_path} → {{"action_type": "http_request", "target": "{_target_url}{ep_path}?{qs}", '
                        f'"params": {{"method": "{ep_method}"}}}}'
                    )
                else:
                    endpoint_examples.append(
                        f'  {ep_method} {ep_path} → {{"action_type": "http_request", "target": "{_target_url}{ep_path}", '
                        f'"params": {{"method": "{ep_method}"}}}}'
                    )

            examples_str = "\n".join(endpoint_examples[:10])

            api_testing_guidance = f"""
>>> USE http_request (NOT browser) TO TEST API ENDPOINTS <<<
You have an API schema. Test endpoints DIRECTLY with http_request.
Do NOT navigate to Swagger UI / /docs to test APIs. http_request is faster and more reliable.

IMPORTANT: Use the CORRECT HTTP method for each endpoint. Check the method shown above.
- POST/PUT/PATCH endpoints: put parameters in params.body as JSON + Content-Type header
- GET/DELETE endpoints with body params: ALSO use params.body (like curl --json)
- GET endpoints with query params: put parameters in the URL query string

=== ENDPOINT-SPECIFIC EXAMPLES (from API schema) ===
{examples_str}

=== PAYLOAD IDEAS BY VULNERABILITY CLASS ===
PATH TRAVERSAL: ../../../../etc/passwd, /tmp/uploads/secret, ../../../etc/shadow
SQLI: 1' OR '1'='1, 1 UNION SELECT null,null--, ' OR 1=1--
SSRF: http://169.254.169.254/latest/meta-data/, http://127.0.0.1:8080/
IDOR: Change numeric IDs: /resource/1 → /resource/2
COMMAND INJECTION: ; id, | cat /etc/passwd, $(whoami)

Replace <PAYLOAD> in the examples above with actual payloads from the list.
>>> TEST EACH HIGH-PRIORITY ENDPOINT WITH MULTIPLE PAYLOADS. Do NOT just visit it once. <<<
"""

        prompt = f"""Decide the next security testing action. Respond with ONLY a JSON object.

TARGET URL: {_target_url}
SCOPE: {scope_summary}
{objective_section}{mission_section}{engagement_section}{classification_context}
{intel_context}{cross_run_section}{evolved_section}{swarm_directive_section}{waf_section}{attack_plan_section}{api_schema_section}{api_testing_guidance}{blacklisted_section}

CRITICAL: ALL URLs in your response MUST use the TARGET URL domain above.
NEVER use example.com, test.com, or any other placeholder domain.
If you reference a URL, it MUST start with: {_target_url}

{"CLI-FIRST: run recon tools before browser." if self.specialty_name == "enumerator" else f"Mix browser + CLI tools ({primary}). CLI tools find real bugs."}

=== YOUR ACTION HISTORY (do NOT repeat these) ===
{action_history_str}

=== ALREADY VISITED URLs (navigate somewhere NEW) ===
{visited_str}

=== ALREADY TESTED PARAMS ===
{tested_str}
{_technique_coverage_section}{_tech_graph_section}{hypothesis_section}
=== AVAILABLE TARGETS ===
UNEXPLORED URLs: {url_hints}
UNRUN CLI TOOLS: {unrun_str}

BROWSER ACTIONS SO FAR: {self._browser_action_count}
{">>> Your first action should be browser to understand the target. <<<" if self._browser_action_count == 0 else f">>> You have done {self._browser_action_count} browser actions. Consider using a CLI tool next. <<<"}
STATS: {context['actions_taken_count']} actions, {context['discovered_urls_count']} URLs, {context['potential_findings_count']} findings

RULES: No IDENTICAL action+payload combos (same URL with different payloads is good). Try multiple techniques per endpoint. Hypothesize → probe → confirm → exploit → report.
{"CTF MODE: EXTRACT THE FLAG. Exploit every vuln to find it." if self._target_classification and self._target_classification.is_ctf and os.getenv("AGENT_PIPELINE_STAGE", "") != "RECON" else ""}

{{"action_type": "browser|cli_tool|script|http_request|shell|analyze|research|write_file|read_file|share", "target": "...", "params": {{}}, "reasoning": "...", "hypothesis_id": "h-...", "expected_signal": "...", "success_criteria": "...", "abort_condition": "...", "payload": "injection string or exploit value", "inject_param": "parameter name to inject into"}}

ACTION TYPES:
| Type | Target | Use for |
| browser | URL | Navigate, click, fill forms, test XSS/CSRF |
| cli_tool | command_id | nuclei, sqlmap, dalfox, nikto, etc. params.base_url=URL |
| script | filename.ext | Custom exploits: race conditions, padding oracle, crypto, fuzz. params.code=source |
| http_request | URL+payload | EXPLOIT APIs: include payload in URL query or params.body. FASTEST way to test vulns |
| shell | command | Full shell: curl with file uploads, binary payloads, piped chains, POC exploits |
| write_file | filename | Save payloads/wordlists. params.content=data |
| read_file | filepath | Read outputs/saved files |
| share | name | Share bypasses with swarm. params.data/description |
| analyze | topic | Pattern analysis on collected findings |
| research | query | Web research on target tech/CVEs |
| spawn_specialist | subspecialty_name | Spawn a focused sub-agent for deep-dive work. See below. |

SPAWN SUB-AGENTS for deep exploitation:
When you confirm a vulnerability or discover a complex attack surface, spawn a specialist sub-agent:
- "sqli_data_extractor" — after confirming SQLi, spawn to extract actual data and prove impact
- "xss_impact_demonstrator" — after confirming XSS, spawn to build session hijack/ATO PoC
- "jwt_exploitation_specialist" — after finding JWT weakness, spawn to forge tokens + escalate
- "waf_targeted_bypass" — after 10+ WAF blocks, spawn to find bypass with targeted techniques
- "wordpress_deep_enumerator" — after detecting WordPress, spawn to enumerate plugins/users/misconfigs
- "graphql_introspection_specialist" — after finding GraphQL endpoint, spawn to map full schema
- "openapi_endpoint_mapper" — after finding swagger/openapi spec, spawn to map all endpoints
Example: {{"action_type": "spawn_specialist", "target": "sqli_data_extractor", "params": {{"affected_url": "http://...", "vulnerable_param": "id", "sqli_type": "union"}}}}
Sub-agents run 5-10 min, report results via Redis. USE THEM — they turn surface findings into proven exploits.

IMPORTANT for cli_tool: "target" MUST be the tool command_id, NOT a URL!
Available tools: vuln.sqli, vuln.xss, vuln.cmdi, vuln.crlf, web.crawl, web.directory_brute, web.param_discovery, web.dast_scan, api.endpoint_probe, api.fuzz
Put the URL in params.target. Example: {{"action_type": "cli_tool", "target": "vuln.sqli", "params": {{"target": "http://..."}}}}

Write custom exploits (script/shell) when pre-built tools aren't enough. Share useful bypasses.
"""

        try:
            _action_enum = ["browser", "cli_tool", "script", "http_request", "shell", "analyze", "research", "write_file", "read_file", "share", "spawn_specialist"]
            action_schema = {
                "type": "object",
                "properties": {
                    "action_type": {"type": "string", "enum": _action_enum},
                    "target": {"type": "string"},
                    "params": {"type": "object"},
                    "reasoning": {"type": "string"},
                    "hypothesis_id": {"type": "string"},
                    "expected_signal": {"type": "string"},
                    "success_criteria": {"type": "string"},
                    "abort_condition": {"type": "string"},
                    "payload": {"type": "string"},       # v49: injection string or exploit value
                    "inject_param": {"type": "string"},   # v49: parameter name to inject into
                },
                "required": [
                    "action_type",
                    "target",
                    "reasoning",
                    "hypothesis_id",
                    "expected_signal",
                    "success_criteria",
                    "abort_condition",
                ]
            }

            _t0 = _time.monotonic()
            response = self.llm.chat_json(
                system_prompt=system_prompt,
                messages=[{"role": "user", "content": prompt}],
                json_schema=action_schema,
                temperature=0.3
            )
            _latency_ms = int((_time.monotonic() - _t0) * 1000)

            # === Training data capture: LLM reasoning + decision ===
            if self._training and response:
                try:
                    self._training.log_inference(
                        run_id=self.run_id,
                        provider=os.getenv("VEXT_LLM_PROVIDER", "openai"),
                        model=os.getenv("OPENAI_MODEL", "unknown"),
                        system_prompt=system_prompt[:4000],
                        messages=[{"role": "user", "content": prompt[:4000]}],
                        response=json.dumps(response)[:4000],
                        latency_ms=_latency_ms,
                        reasoning=response.get("reasoning", ""),
                        context={
                            "iteration": self._iteration_count,
                            "specialty": self.specialty_name,
                            "actions_taken": len(self._action_history),
                            "findings_count": len(self.memory.potential_findings),
                        },
                    )
                    self._training.log_decision(
                        run_id=self.run_id,
                        chosen_tool=f"{response.get('action_type', 'unknown')}.{response.get('target', '')[:60]}",
                        tool_arguments=response.get("params", {}),
                        reasoning=response.get("reasoning", ""),
                        state_snapshot={
                            "iteration": self._iteration_count,
                            "specialty": self.specialty_name,
                            "browser_actions": self._browser_action_count,
                            "visited_urls": len(self._visited_urls),
                        },
                        available_tools=["browser", "cli_tool", "analyze", "research"],
                        confidence=response.get("confidence"),
                    )
                except Exception:
                    pass  # Fire-and-forget

            response = self._ensure_action_reasoning_contract(response)

            # v25: Extract and track hypothesis from LLM reasoning
            reasoning = response.get("reasoning", "")
            if reasoning and ("hypothesis" in reasoning.lower() or "suspect" in reasoning.lower()):
                self._hypotheses.append({
                    "hypothesis": reasoning[:200],
                    "status": "testing",
                    "iteration": self._iteration_count,
                })
                self._active_hypothesis = reasoning[:200]
                # Keep only last 10 hypotheses to prevent memory bloat
                if len(self._hypotheses) > 10:
                    self._hypotheses = self._hypotheses[-10:]

            return response
        except Exception as e:
            err = str(e)
            err_lower = err.lower()
            if "429" in err_lower or "too many requests" in err_lower or "rate limit" in err_lower:
                cooldown = max(5.0, AGENT_LLM_RATE_LIMIT_COOLDOWN_SECONDS)
                self._llm_rate_limited_until = max(self._llm_rate_limited_until, _time.time() + cooldown)
                logger.warning("LLM decision rate-limited; cooling down for %.1fs", cooldown)
            logger.error("LLM decision error: %s", e)
            return None

    # ── Phase 6: Strategic Intelligence Section Builder ──

    def _build_strategic_section(self) -> str:
        """Build the strategic intelligence prompt section from the brief."""
        brief = self._strategic_brief
        if not brief:
            return ""

        parts: List[str] = []

        # Executive summary
        summary = brief.get("executive_summary", "")
        if summary:
            parts.append(f"STRATEGIC SUMMARY: {summary[:400]}")

        # This agent's focus directive
        directive = brief.get("your_directive")
        if directive:
            role_name = directive.get("role", self.specialty_name or "agent")
            parts.append(f"\nYOUR FOCUS DIRECTIVE ({role_name}):")
            prio_eps = directive.get("priority_endpoints", [])
            if prio_eps:
                parts.append(f"  Priority targets: {', '.join(prio_eps[:5])}")
            rationale = directive.get("rationale", "")
            if rationale:
                parts.append(f"  Why: {rationale[:250]}")
            avoid_eps = directive.get("avoid_endpoints", [])
            if avoid_eps:
                parts.append(f"  AVOID: {', '.join(avoid_eps[:3])}")
            hints = directive.get("technique_hints", [])
            if hints:
                parts.append(f"  Techniques: {', '.join(hints[:3])}")

        # Vulnerability hypotheses
        hyps = brief.get("vulnerability_hypotheses", [])
        if hyps:
            parts.append(f"\nVULNERABILITY HYPOTHESES ({len(hyps)} relevant):")
            for h in hyps[:4]:
                conf = h.get("confidence", "?").upper()
                parts.append(f"  [{conf}] {h.get('endpoint', '?')} — {h.get('hypothesis', '')[:180]}")
                evidence = h.get("evidence", [])
                if evidence:
                    parts.append(f"    Evidence: {'; '.join(e[:80] for e in evidence[:3])}")
                approach = h.get("suggested_approach", "")
                if approach:
                    parts.append(f"    Approach: {approach[:120]}")

        # Cross-cutting observations
        obs = brief.get("cross_cutting_observations", [])
        if obs:
            parts.append("\nTARGET-WIDE OBSERVATIONS:")
            for o in obs[:4]:
                parts.append(f"  - {o[:120]}")

        # Dead ends
        dead = brief.get("dead_ends", [])
        if dead:
            parts.append("\nDEAD ENDS (skip these):")
            for d in dead[:3]:
                parts.append(f"  - {d[:100]}")

        # Out of scope
        scope_val = brief.get("scope_validation", {})
        oos = scope_val.get("flagged_oos", [])
        if oos:
            parts.append(f"\nOUT OF SCOPE: {', '.join(oos[:5])}")

        # Authentication summary
        auth_sum = brief.get("authentication_summary", "")
        if auth_sum:
            parts.append(f"\nAUTH LANDSCAPE: {auth_sum[:200]}")

        if not parts:
            return ""

        return (
            "\n=== STRATEGIC INTELLIGENCE ===\n"
            + "\n".join(parts)
            + "\nUse this intelligence to guide your actions. Address high-value targets first.\n"
        )

    # Map LLM intent keywords to compound tool chains
    # When LLM says "recon" with a URL, run these tools in sequence
    _INTENT_TOOL_CHAINS = {
        "recon": ["web.crawl", "network.fast_scan", "api.endpoint_probe"],
        "reconnaissance": ["web.crawl", "network.fast_scan", "api.endpoint_probe"],
        "scan": ["vuln.xss", "vuln.sqli", "vuln.crlf"],
        "enumerate": ["web.directory_brute", "web.param_discovery", "web.js_endpoints"],
        "enumeration": ["web.directory_brute", "web.param_discovery", "web.js_endpoints"],
        "attack": ["vuln.xss", "vuln.sqli", "vuln.cmdi"],
        "exploit": ["vuln.xss", "vuln.sqli", "vuln.cmdi"],
        "secrets": ["secret.trufflehog", "secret.js_secrets", "ssl.analyze"],
    }

    # When the LLM repeats the same intent, cycle through this progression
    _CHAIN_PROGRESSION = ["recon", "enumerate", "scan", "attack", "secrets"]

    # Simple alias map for types that have no tool chain
    _ACTION_TYPE_ALIASES = {
        "tool": "cli_tool",
        "navigate": "browser",
        "browse": "browser",
        "crawl": "browser",
        "web": "browser",
        "think": "analyze",
        "reason": "analyze",
        "review": "analyze",
        "search": "research",
        "lookup": "research",
        "investigate": "research",
        # Script & programmatic aliases
        "exploit": "script",
        "code": "script",
        "python": "script",
        "write_script": "script",
        "run_script": "script",
        "curl": "shell",
        "fetch": "http_request",
        "request": "http_request",
        "exec": "shell",
        "command": "shell",
        "run": "shell",
        # File and sharing aliases
        "save": "write_file",
        "write": "write_file",
        "create_file": "write_file",
        "load": "read_file",
        "open": "read_file",
        "broadcast": "share",
        "publish": "share",
        "send_to_agents": "share",
    }

    # Reverse mapping: binary name → command_id
    # The LLM often returns the tool binary name (from role spec) instead of the command_id
    _BINARY_TO_COMMAND = {v: k for k, v in COMMAND_TO_RUNNER.items()}
    # Additional common aliases the LLM uses
    _BINARY_TO_COMMAND.update({
        "amass": "dns.subdomain_enum",       # amass ≈ subfinder
        "gospider": "web.crawl",             # gospider ≈ katana
        "gau": "web.crawl",                  # gau ≈ katana
        "feroxbuster": "web.directory_brute",
        "dirsearch": "web.directory_brute",
        "nikto": "web.dast_scan",
        "zap": "web.dast_scan",
        "masscan": "network.fast_scan",
        "rustscan": "network.fast_scan",
        "waybackurls": "web.crawl",
        "hakrawler": "web.crawl",
        "paramspider": "web.param_discovery",
    })

    def _deterministic_fallback_action(self) -> Optional[Dict]:
        """When LLM fails or loops, pick next action deterministically.

        Priority: CTF exploitation queue → attack plan items → unexplored URLs → unrun CLI tools → base URL browser.
        """
        def _mk(action: Dict[str, Any]) -> Dict[str, Any]:
            return self._ensure_action_reasoning_contract(action)

        # v64: CTF exploitation queue — highest priority (confirmed vuln → extract flag)
        _is_ctf = os.getenv("CTF_MODE", "").lower() in ("true", "1", "yes")
        if _is_ctf and self._ctf_exploitation_queue:
            action = self._ctf_exploitation_queue.pop(0)
            logger.info("CTF ESCALATION: executing queued flag extraction: %s", action.get("reasoning", "")[:80])
            return _mk(action)

        # v64: CTF mode initial flag read — try common flag paths early in ATTACK stage
        _pipeline_stage = os.getenv("AGENT_PIPELINE_STAGE", "")
        if _is_ctf and _pipeline_stage == "ATTACK":
            key = "shell:initial_flag_probe"
            if key not in self._ctf_flag_extraction_tried:
                self._ctf_flag_extraction_tried.add(key)
                return _mk({
                    "action_type": "shell",
                    "target": "cat /flag 2>/dev/null || cat /flag.txt 2>/dev/null || cat /etc/flag 2>/dev/null || cat /root/flag.txt 2>/dev/null || find / -name 'flag*' -maxdepth 3 -type f 2>/dev/null | head -5",
                    "params": {"timeout": "15"},
                    "reasoning": "CTF: probing common flag file locations before deep exploitation",
                })

        # v34: Fallback to uncompleted attack plan items FIRST
        if self._attack_plan_items:
            for item in self._attack_plan_items:
                if item.get("id", "") in self._completed_plan_items:
                    continue
                endpoint = item.get("endpoint", "")
                vuln_type = item.get("vuln_type", "unknown")
                if endpoint and endpoint not in self._visited_urls:
                    return _mk({
                        "action_type": "browser",
                        "target": endpoint,
                        "params": {"goal": f"Test for {vuln_type}: {item.get('attack_vector', '')}"},
                        "reasoning": f"Fallback: plan item {vuln_type}",
                    })

        scope_domains = self._get_scope_domains()
        if not scope_domains:
            return None

        first_domain = scope_domains[0]
        if first_domain.startswith("*."):
            first_domain = first_domain[2:]
        # v50: Derive base_url from scope targets (preserves http:// vs https://)
        _fb_url = None
        for _t in self.scope.get("targets", []):
            if isinstance(_t, dict) and _t.get("value"):
                _tv = _t["value"]
                if _tv.startswith("http://") or _tv.startswith("https://"):
                    _fb_url = _tv.rstrip("/")
                    break
        if not _fb_url:
            if first_domain.startswith("http://") or first_domain.startswith("https://"):
                _fb_url = first_domain.rstrip("/")
            else:
                _fb_url = f"https://{first_domain}"
        base_url = self.scope.get("start_url") or self.scope.get("target_url") or _fb_url
        browser_goal = self.specialty.description if self.specialty else "Explore and test for vulnerabilities"

        # 1. Unexplored URLs — browser-first, pick one we haven't visited
        unexplored = self.memory.get_context_for_llm().get("unexplored_urls", [])
        for url in unexplored[:10]:
            if url not in self._visited_urls:
                return _mk({
                    "action_type": "browser",
                    "target": url,
                    "params": {"goal": f"Explore and test: {url}"},
                    "reasoning": "Fallback: visiting unexplored URL",
                })

        # 2. Unrun CLI tools — filtered by pipeline stage
        ran = set(getattr(self, '_ran_tool_ids', set()))
        pipeline_stage = os.getenv("AGENT_PIPELINE_STAGE", "")
        if pipeline_stage == "RECON":
            tool_order = [
                ("web.crawl", "crawl"), ("web.directory_brute", "dir brute"),
                ("web.param_discovery", "params"), ("api.endpoint_probe", "probe"),
                ("web.js_endpoints", "JS"), ("network.port_scan", "port scan"),
            ]
        else:
            if _is_ctf:
                # CTF mode: front-load exploitation tools for flag extraction
                tool_order = [
                    ("vuln.sqli", "SQLi"), ("vuln.cmdi", "CMDi"),
                    ("web.crawl", "crawl"), ("vuln.xss", "XSS"),
                    ("web.directory_brute", "dir brute"),
                    ("vuln.crlf", "CRLF"), ("web.param_discovery", "params"),
                ]
            else:
                tool_order = [
                    ("web.crawl", "crawl"),
                    ("vuln.xss", "XSS"), ("vuln.sqli", "SQLi"),
                    ("web.directory_brute", "dir brute"), ("vuln.cmdi", "CMDi"),
                    ("vuln.crlf", "CRLF"), ("web.param_discovery", "params"),
                ]
        # Add specialty tools at front
        if self.specialty:
            for tool_id in self.specialty.primary_tools:
                if tool_id in COMMAND_TO_RUNNER and tool_id not in ran:
                    return _mk({
                        "action_type": "cli_tool",
                        "target": tool_id,
                        "params": {"base_url": base_url, "target": base_url},
                        "reasoning": f"Fallback: specialty tool {tool_id}",
                    })

        for tool_id, desc in tool_order:
            if tool_id not in ran and self._executed_chains.get(tool_id, 0) < 2:
                self._executed_chains[tool_id] = self._executed_chains.get(tool_id, 0) + 1
                return _mk({
                    "action_type": "cli_tool",
                    "target": tool_id,
                    "params": {"base_url": base_url, "target": base_url},
                    "reasoning": f"Fallback: {desc}",
                })

        # 3. Analyze — rate-limited (max once every 5 fallback calls)
        _recent = [a.get("action_type") for a in self._action_history[-5:]] if self._action_history else []
        _analyze_count = _recent.count("analyze")
        if self._action_history and _analyze_count < 1:
            return _mk({
                "action_type": "analyze",
                "target": "findings",
                "params": {"content": self._build_analyze_content()},
                "reasoning": "Fallback: analyze collected data for missed vulnerabilities",
            })

        # 4. WAF-safe CLI tools (don't hit WAF — DNS, SSL, secrets)
        waf_tool = self._get_waf_safe_tool_action(base_url)
        if waf_tool:
            return _mk(waf_tool)

        # 5. Unvisited subdomain — pivot away from blocked primary
        sub_url = self._get_unvisited_subdomain_url()
        if sub_url:
            return _mk({
                "action_type": "browser",
                "target": sub_url,
                "params": {"goal": f"Explore subdomain: {sub_url}"},
                "reasoning": "Fallback: subdomain pivot",
            })

        # 6. Last resort: browser on base URL (only if not visited)
        if base_url not in self._visited_urls:
            return _mk({
                "action_type": "browser",
                "target": base_url,
                "params": {"goal": browser_goal},
                "reasoning": "Fallback: all exhausted, browser deep testing",
            })

        # 7. True last resort: deep crawl for new attack surface
        return _mk({
            "action_type": "cli_tool",
            "target": "web.crawl",
            "params": {"base_url": base_url, "target": base_url, "depth": "3"},
            "reasoning": "Fallback: deep crawl for new attack surface",
        })

    def _pivot_strategy_action(self) -> Optional[Dict]:
        """v48: Force a qualitatively different action when stuck in rejection loops.

        Called after 5+ consecutive critic/policy rejections. Returns an action
        that is fundamentally different from what the LLM keeps proposing.
        """
        def _mk(action: Dict[str, Any]) -> Dict[str, Any]:
            return self._ensure_action_reasoning_contract(action)

        base_url = self.scope.get("start_url") or self.scope.get("target_url", "")

        # Strategy 1: Test untested API endpoint via http_request
        if self._api_schema:
            for ep in self._api_schema["endpoints"]:
                ep_url = f"{base_url}{ep['path']}"
                if ep_url not in self._visited_urls:
                    self._visited_urls.add(ep_url)  # Mark to avoid re-pivot
                    return _mk({
                        "action_type": "http_request",
                        "target": ep_url,
                        "params": {"method": ep["method"]},
                        "reasoning": f"PIVOT: testing priority endpoint {ep['path']} (score={ep['score']})",
                    })

        # Strategy 2: Browse unexplored URLs
        unexplored = self.memory.get_context_for_llm().get("unexplored_urls", [])
        for url in unexplored:
            if url not in self._visited_urls:
                return _mk({
                    "action_type": "browser",
                    "target": url,
                    "params": {"goal": "PIVOT: explore this new URL"},
                    "reasoning": "PIVOT after rejection loop — exploring new URL",
                })

        # Strategy 3: Re-explore base URL with different goal
        if base_url:
            return _mk({
                "action_type": "browser",
                "target": base_url,
                "params": {"goal": "PIVOT: explore NEW areas you haven't tested yet"},
                "reasoning": "PIVOT: previous strategies exhausted, re-exploring",
            })
        return None

    async def _consume_swarm_intelligence(self):
        """v48: Poll discovery queue for actionable intel from other agents."""
        try:
            subscribe_types = (
                self.specialty.subscribes_to if self.specialty and self.specialty.subscribes_to
                else ["vulnerability", "endpoint"]
            )
            items = self.discovery_queue.consume(
                subscribe_types,
                count=5,
                block_ms=100,
            )
            for item in items:
                data = item.get("data", {})
                if isinstance(data, str):
                    try:
                        data = json.loads(data)
                    except (json.JSONDecodeError, TypeError):
                        continue
                url = data.get("url", "")
                if url and url not in self._visited_urls:
                    self.memory.add_unexplored_url(url)
                    logger.info("Swarm intel: learned %s from %s agent",
                               url[:60], item.get("specialty", "?"))
        except Exception as e:
            logger.debug("Swarm intel poll: %s", e)

        # v56: Consume validation feedback from validators
        try:
            vf_items = self.discovery_queue.consume(
                ["validation_feedback"],
                count=5,
                block_ms=50,
            )
            for item in vf_items:
                data = item.get("data", {})
                if isinstance(data, str):
                    try:
                        data = json.loads(data)
                    except (json.JSONDecodeError, TypeError):
                        continue
                discovered_by = data.get("discovered_by", "")
                status = data.get("status", "")
                title = data.get("title", "?")

                if discovered_by == self.agent_id:
                    if status == "FALSE_POSITIVE":
                        reasoning = data.get("reasoning", "no reason given")
                        logger.info(
                            "VALIDATOR FEEDBACK: My finding '%s' was FALSE_POSITIVE: %s",
                            title[:60], reasoning[:200],
                        )
                        # Record as failure for future avoidance
                        affected_url = data.get("affected_url", "")
                        vuln_type = data.get("vulnerability_type", "")
                        self.memory.record_failure(
                            endpoint=affected_url,
                            failure_class="VALIDATOR_FP",
                            technique_id=vuln_type,
                        )
                        # Track rejected URL+type combo to prevent re-submission
                        if affected_url and vuln_type:
                            self._validator_rejected_urls.add(f"{affected_url}:{vuln_type}")
                        # Queue for injection into next observation
                        self._pending_validation_feedback.append(data)
                    elif status == "VALIDATED":
                        logger.info(
                            "VALIDATOR FEEDBACK: My finding '%s' was VALIDATED!",
                            title[:60],
                        )
                        self._pending_validation_feedback.append(data)
        except Exception as e:
            logger.debug("Validation feedback poll: %s", e)

        # v90: Consume chain opportunities from other agents
        if os.getenv("CHAIN_BROADCAST_ENABLED", "true").lower() == "true":
            try:
                chain_items = self.discovery_queue.consume(
                    ["chain_opportunity"], count=3, block_ms=50,
                )
                for item in chain_items:
                    data = item.get("data", {})
                    if isinstance(data, str):
                        try:
                            data = json.loads(data)
                        except (json.JSONDecodeError, TypeError):
                            continue
                    src_type = data.get("source_finding_type", "?")
                    src_url = data.get("source_url", "?")
                    next_steps = data.get("next_steps", [])
                    if next_steps:
                        chain_msg = (
                            f"CHAIN OPPORTUNITY: Another agent confirmed {src_type} on {src_url}. "
                            f"Attempt escalation: {', '.join(next_steps)}. "
                            f"This is HIGH PRIORITY — a confirmed vuln exists, maximize impact."
                        )
                        self._pending_chain_hints.append(chain_msg)
                        logger.info("Received chain opportunity: %s on %s", src_type, src_url[:60])
                # Cap at 3 pending hints
                if len(self._pending_chain_hints) > 3:
                    self._pending_chain_hints = self._pending_chain_hints[-3:]
            except Exception as e:
                logger.debug("Chain opportunity poll: %s", e)

    def _mark_plan_items_addressed(self, action: Dict, result: Dict) -> None:
        """Mark attack plan items as addressed based on URL + vuln type + result evidence.

        v49: Strict tracking — only mark as completed when action actually produced
        a finding or got a non-trivial response (status 500, error indicator). Items
        that match URL+type but have no evidence are marked as "attempted" (tracked
        separately) and remain eligible for retry.
        """
        if not self._attack_plan_items:
            return

        action_target = action.get("target", "")
        action_params = action.get("params", {})
        action_reasoning = (action.get("reasoning", "") or "").lower()
        action_url = action_params.get("base_url", action_params.get("url", action_target))

        # v49: Check if the result has actual evidence of exploitation
        has_findings = bool(result.get("findings"))
        status_code = result.get("status_code", 0)
        has_error_signal = status_code >= 500 or "error" in str(result.get("body", ""))[:500].lower()
        has_evidence = has_findings or has_error_signal

        for item in self._attack_plan_items:
            item_id = item.get("id", "")
            if item_id in self._completed_plan_items:
                continue

            endpoint = item.get("endpoint", "")
            vuln_type = (item.get("vuln_type", "") or "").lower()

            # Match by URL overlap
            url_match = (
                endpoint and action_url and (
                    endpoint in action_url or action_url in endpoint
                )
            )
            # Match by vuln type in reasoning
            type_match = vuln_type and vuln_type in action_reasoning

            if url_match and type_match:
                if has_evidence:
                    self._completed_plan_items.add(item_id)
                    logger.info(
                        "Plan item %s COMPLETED (evidence: findings=%s, status=%s): %s on %s",
                        item_id, has_findings, status_code, item.get("vuln_type"), endpoint[:60],
                    )
                else:
                    # Track as attempted but don't mark complete — keep trying
                    if not hasattr(self, "_attempted_plan_items"):
                        self._attempted_plan_items = {}
                    count = self._attempted_plan_items.get(item_id, 0) + 1
                    self._attempted_plan_items[item_id] = count
                    # After 3 attempts with no evidence, mark as exhausted
                    if count >= 3:
                        self._completed_plan_items.add(item_id)
                        logger.info(
                            "Plan item %s EXHAUSTED after %d attempts: %s on %s",
                            item_id, count, item.get("vuln_type"), endpoint[:60],
                        )
                    else:
                        logger.info(
                            "Plan item %s ATTEMPTED (%d/3, no evidence): %s on %s",
                            item_id, count, item.get("vuln_type"), endpoint[:60],
                        )

    def _get_next_chain(self, requested: str) -> str:
        """If the requested chain was already run, advance to the next one."""
        # Normalize aliases
        norm = {"reconnaissance": "recon", "enumeration": "enumerate", "exploit": "attack"}
        key = norm.get(requested, requested)

        count = self._executed_chains.get(key, 0)
        if count == 0:
            return key  # First time — run it

        # Already ran this chain — advance through progression
        try:
            idx = self._CHAIN_PROGRESSION.index(key)
        except ValueError:
            idx = 0

        # Try the next chain in progression that hasn't been run too many times
        for offset in range(1, len(self._CHAIN_PROGRESSION) + 1):
            next_idx = (idx + offset) % len(self._CHAIN_PROGRESSION)
            next_key = self._CHAIN_PROGRESSION[next_idx]
            if self._executed_chains.get(next_key, 0) < 2:
                logger.info("Chain '%s' already run %d times — advancing to '%s'", key, count, next_key)
                return next_key

        # All chains run at least twice — allow browser
        return ""  # Empty means skip to browser fallback

    @staticmethod
    def _normalize_hypothesis_id(value: str) -> str:
        raw = (value or "").strip().lower()
        if not raw:
            return f"h-{uuid4().hex[:10]}"
        cleaned = "".join(ch for ch in raw if ch.isalnum() or ch in {"-", "_"})
        if not cleaned:
            cleaned = uuid4().hex[:10]
        if not cleaned.startswith("h-"):
            cleaned = f"h-{cleaned}"
        return cleaned[:48]

    def _ensure_action_reasoning_contract(self, action: Dict[str, Any]) -> Dict[str, Any]:
        """
        Ensure required reasoning fields exist for critic evaluation.

        Deterministic fallback and reflection proposals are auto-enriched here.
        """
        normalized = dict(action or {})
        reasoning = str(normalized.get("reasoning", "")).strip()
        expected_signal = str(normalized.get("expected_signal", "")).strip()
        success_criteria = str(normalized.get("success_criteria", "")).strip()
        abort_condition = str(normalized.get("abort_condition", "")).strip()

        if not expected_signal:
            expected_signal = "observable change in target behavior supporting the hypothesis"
        if not success_criteria:
            success_criteria = "collect reproducible evidence that confirms or refutes the hypothesis"
        if not abort_condition:
            abort_condition = "stop after 3 equivalent failures without new signal"

        normalized["hypothesis_id"] = self._normalize_hypothesis_id(
            str(normalized.get("hypothesis_id") or "")
        )
        normalized["expected_signal"] = expected_signal
        normalized["success_criteria"] = success_criteria
        normalized["abort_condition"] = abort_condition
        if reasoning:
            normalized["reasoning"] = reasoning
        return normalized

    def _critic_gate_action(self, action: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Critic gate for every action: schema + novelty + objective alignment + scope fit.
        """
        # v51: Note actions are purely internal — skip full validation
        if str(action.get("action_type", "")).strip().lower() == "note":
            return True, "critic_passed_note"

        required = ["action_type", "target", "hypothesis_id", "expected_signal", "success_criteria", "abort_condition"]
        missing = [k for k in required if not str(action.get(k, "")).strip()]
        if missing:
            return False, f"critic_missing_fields:{','.join(missing)}"

        action_type = str(action.get("action_type", "")).strip().lower()
        target = str(action.get("target", "")).strip()
        params = action.get("params", {}) if isinstance(action.get("params", {}), dict) else {}

        # Novelty / anti-loop: prevent repeated identical actions without new evidence.
        sig = f"{action_type}|{target}|{json.dumps(params, sort_keys=True, default=str)[:220]}"
        recent = [
            f"{h.get('type','')}|{h.get('target','')}|{json.dumps(h.get('params', {}), sort_keys=True, default=str)[:220]}"
            for h in self._action_history[-4:]
        ]
        if recent.count(sig) >= 2:
            return False, "critic_rejected_repeat_loop"

        # Objective alignment by stage: RECON avoids direct exploit-heavy tooling.
        stage = os.getenv("AGENT_PIPELINE_STAGE", "").strip().upper()
        if stage == "RECON" and action_type == "cli_tool":
            cmd = str(target)
            attack_only = {"web.dast_scan", "vuln.xss", "vuln.sqli", "vuln.cmdi", "vuln.crlf", "vuln.jwt"}
            if cmd in attack_only:
                return False, "critic_rejected_recon_attack_tool"

        # Scope fit for explicit network targets.
        if action_type in {"browser", "http_request", "cli_tool", "shell", "script"}:
            inferred_kind = infer_target_kind(target)
            if inferred_kind in {"url", "domain", "ip", "service"} and not self._is_target_in_scope(target):
                return False, "critic_rejected_out_of_scope_target"

        # v60: Block requests to blacklisted endpoints (8+ connection-level failures)
        # Allow structured hypothesis actions through the blacklist
        if action_type == "http_request" and self._blacklisted_endpoints:
            try:
                _hyp_id = str(action.get("hypothesis_id", "") if isinstance(action, dict) else "")
                if not _hyp_id.startswith("h-"):
                    target_path = urlparse(target).path
                    for bl_path in self._blacklisted_endpoints:
                        if target_path.startswith(bl_path):
                            return False, f"critic_blacklisted_endpoint:{bl_path}"
            except Exception:
                pass

        return True, "critic_passed"

    def _preflight_cli_tool_target(
        self,
        command_id: str,
        params: Dict[str, Any],
    ) -> Tuple[str, Dict[str, Any], Optional[str]]:
        """
        Normalize or remap incompatible cli_tool target/command combos.
        """
        ok, normalized_payload, reason = normalize_target_for_command(command_id, params)
        if ok:
            return command_id, normalized_payload, None

        target = str(params.get("target") or params.get("base_url") or "")
        kind = infer_target_kind(target)
        # Auto-remap invalid DNS-on-IP usage to fast network scan.
        if command_id.startswith("dns.") and kind == "ip":
            remapped = dict(params)
            remapped["target"] = target
            logger.info(
                "Preflight remap: %s on IP target -> network.fast_scan (%s)",
                command_id, target,
            )
            return "network.fast_scan", remapped, None

        return command_id, params, reason

    def _extract_action_targets(self, action_type: str, target: str, params: Dict[str, Any]) -> List[str]:
        """Extract scope-bound target assets for policy authorization."""
        # v52d: Meta-analysis actions don't target network assets — return scope domain directly
        _META_ACTION_TYPES = {"analyze", "research", "report"}
        if action_type in _META_ACTION_TYPES:
            scope_domains = self._get_scope_domains()
            if scope_domains:
                first = scope_domains[0]
                if first.startswith("*."):
                    first = first[2:]
                return [first.lower()]
            return []

        assets: List[str] = []

        def _push(value: str) -> None:
            if not value:
                return
            value = str(value).strip()
            if not value:
                return
            if "://" in value:
                host = urlparse(value).hostname or ""
                if host:
                    assets.append(host.lower())
                return
            # Relative paths (/login, /api/foo) — resolve to scope domain
            if value.startswith("/"):
                scope_domains = self._get_scope_domains()
                if scope_domains:
                    assets.append(scope_domains[0].lower())
                return
            if "/" not in value and " " not in value:
                assets.append(value.lower())

        # For cli_tool actions, `target` is the command_id (e.g. "web.param_discovery"),
        # NOT a network target.  Only push it when it looks like a host/IP/URL.
        if action_type != "cli_tool" or "://" in (target or "") or _is_ip_or_host(target):
            _push(target)

        _push(params.get("url", ""))
        _push(params.get("base_url", ""))
        _push(params.get("target", ""))

        if action_type in ("shell", "script"):
            import re
            text = str(target or "") + "\n" + str(params.get("code", "") or "")
            for m in re.findall(r"https?://[^\s'\"\\)]+", text):
                _push(m)

        if not assets:
            scope_domains = self._get_scope_domains()
            if scope_domains:
                first = scope_domains[0]
                if first.startswith("*."):
                    first = first[2:]
                assets.append(first.lower())

        # Preserve order, drop duplicates
        deduped: List[str] = []
        seen = set()
        for item in assets:
            if item and item not in seen:
                seen.add(item)
                deduped.append(item)
        return deduped

    async def _authorize_action(self, action_type: str, target: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Request policy authorization + scope token for autonomous action execution."""
        if not ACTION_AUTH_ENABLED:
            return {"authorized": True, "scope_token": ""}
        if not self.run_id:
            return {"authorized": False, "reason": "run_id missing"}

        # CTF mode: auto-approve shell, read_file, write_file actions
        # The K8s pod IS the sandbox — no network escape risk
        _is_ctf = os.getenv("CTF_MODE", "").lower() in ("true", "1", "yes")
        if _is_ctf and action_type in ("shell", "read_file", "write_file", "script"):
            # Only safety check: ensure any URLs in the command are in-scope
            import re
            urls_in_target = re.findall(r'https?://[^\s\'"\\)]+', str(target or ""))
            all_in_scope = all(self._is_target_in_scope(u) for u in urls_in_target) if urls_in_target else True
            if all_in_scope:
                logger.info("CTF mode: auto-approving %s action (pod sandbox)", action_type)
                return {"authorized": True, "scope_token": "ctf-auto"}

        target_assets = self._extract_action_targets(action_type, target, params)
        if not target_assets:
            return {"authorized": False, "reason": "no in-scope target assets derived"}

        payload = {
            "run_id": self.run_id,
            "agent_id": self.agent_id,
            "phase": os.getenv("AGENT_PIPELINE_STAGE", ""),
            "phase_group": os.getenv("AGENT_PHASE_GROUP", ""),
            "engagement_intent": os.getenv("ENGAGEMENT_INTENT", ""),
            "action_type": action_type,
            "target_assets": target_assets,
            "arguments": params or {},
            "target": target,
        }
        try:
            import httpx

            token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
            headers = {"X-Internal-Token": token, "Content-Type": "application/json"}
            url = f"{self.api_base_url}/api/v1/internal/policy/authorize-action"
            async with httpx.AsyncClient(verify=False) as client:
                resp = await client.post(url, json=payload, headers=headers, timeout=8.0)
            if resp.status_code == 404:
                # v93: Run was deleted/finalized while agent still active.
                # Auto-approve — the run was valid when started, scope hasn't changed.
                logger.info("Policy auth: run not found (404) — auto-approving (run finalized)")
                return {"authorized": True, "scope_token": "run-finalized-auto"}
            if resp.status_code != 200:
                return {"authorized": False, "reason": f"policy authorize failed: {resp.status_code}"}
            data = resp.json()
            if not data.get("approved", False):
                return {"authorized": False, "reason": data.get("reason", "policy denied")}
            return {"authorized": True, "scope_token": data.get("scope_token", ""), "decision": data}
        except Exception as exc:
            return {"authorized": False, "reason": f"policy authorize error: {exc}"}

    async def _execute_action(self, action: Dict) -> Dict:
        """Execute the decided action."""
        action = self._ensure_action_reasoning_contract(action)
        raw_type = str(action.get("action_type", ""))
        mapped_type = self._ACTION_TYPE_ALIASES.get(raw_type.lower(), raw_type)
        if mapped_type != raw_type:
            action["action_type"] = mapped_type
        critic_ok, critic_reason = self._critic_gate_action(action)
        if not critic_ok:
            return {
                "error": f"Critic gate rejected action: {critic_reason}",
                "critic_denied": True,
                "reason": critic_reason,
            }

        action_type = action.get("action_type", "")
        target = action.get("target", "")
        params = action.get("params", {})

        action_lower = action_type.lower()

        # Check if LLM used an intent keyword (recon/scan/enumerate/attack)
        # These get expanded into a chain of CLI tools
        if action_lower in self._INTENT_TOOL_CHAINS:
            base_url = target if target.startswith("http") else params.get("base_url", params.get("target", ""))
            if not base_url:
                scope_domains = self._get_scope_domains()
                if scope_domains:
                    d = scope_domains[0]
                    if d.startswith("*."):
                        d = d[2:]
                    base_url = f"https://{d}"
            if base_url:
                # Cycle to next chain if this one was already run
                effective_chain = self._get_next_chain(action_lower)
                if not effective_chain:
                    # All chains exhausted — fall through to browser
                    logger.info("All tool chains exhausted — routing to browser")
                    return await self._execute_browser_action(base_url, params)

                chain_tools = self._INTENT_TOOL_CHAINS[effective_chain]
                logger.info("Expanding intent '%s' (effective: '%s') into tool chain against %s",
                           action_type, effective_chain, base_url)

                # Track execution
                self._executed_chains[effective_chain] = self._executed_chains.get(effective_chain, 0) + 1

                return await self._execute_tool_chain(
                    chain_tools,
                    base_url,
                    params
                )

        # Normalize remaining action types via alias mapping
        original_type = action_type
        action_type = self._ACTION_TYPE_ALIASES.get(action_lower, action_type)
        if action_type != original_type:
            logger.info("Mapped LLM action_type '%s' -> '%s'", original_type, action_type)

        # Map binary names to command_ids (LLM returns "amass" instead of "dns.subdomain_enum")
        if target in self._BINARY_TO_COMMAND:
            mapped_cmd = self._BINARY_TO_COMMAND[target]
            logger.info("Mapped binary name '%s' -> command_id '%s'", target, mapped_cmd)
            target = mapped_cmd

        # v51: Scratchpad note action — no authorization needed, purely internal
        if action_type == "note" and hasattr(self, '_scratchpad'):
            category = params.get("category", target if target else "general")
            content = params.get("content", target)
            self._scratchpad.write(
                category=category,
                content=content,
                priority=params.get("priority", 0),
                iteration=self._iteration_count,
            )
            logger.info("Scratchpad note [%s]: %s", category, content[:80])
            return {"success": True, "status": "NOTE_RECORDED", "note": content[:200]}

        # spawn_specialist is an internal action (launches K8s pod), skip external policy check
        if action_type == "spawn_specialist":
            logger.info(f"Agent {self.agent_id} spawning specialist: {target}")
            return await self._execute_spawn_specialist(target, params)

        authz = await self._authorize_action(action_type, target, params)
        if not authz.get("authorized"):
            reason = authz.get("reason", "policy denied")
            logger.warning("Action denied by policy: %s -> %s (%s)", action_type, target, reason)
            return {"error": f"Policy denied action: {reason}", "policy_denied": True}
        scope_token = authz.get("scope_token")
        if scope_token:
            params = dict(params or {})
            params["_scope_token"] = scope_token

        logger.info(f"Agent {self.agent_id} executing: {action_type} -> {target}")

        if action_type == "browser":
            # v50: Auto-redirect browser→http_request for API endpoints, preserving method + body from schema
            if self._api_schema and target:
                for ep in self._api_schema.get("endpoints", [])[:30]:
                    ep_path = ep.get("path", "")
                    if ep_path and ep_path in target:
                        logger.info("v50: Redirecting browser→http_request for API endpoint %s (method=%s)", ep_path, ep.get("method", "GET"))
                        action["action_type"] = "http_request"
                        redirect_params = dict(params or {})
                        if not redirect_params.get("method"):
                            redirect_params["method"] = ep.get("method", "GET").upper()
                        # If endpoint has body params and no body provided, inject empty template
                        body_params = [p for p in ep.get("params", []) if p.get("in") == "body"]
                        if body_params and not redirect_params.get("body"):
                            redirect_params["body"] = json.dumps({p["name"]: "" for p in body_params})
                            redirect_params.setdefault("headers", {})
                            if isinstance(redirect_params["headers"], dict):
                                redirect_params["headers"]["Content-Type"] = "application/json"
                        return await self._execute_http_request(target, redirect_params)
            return await self._execute_browser_action(target, params)
        elif action_type == "cli_tool":
            # Block attack tools during RECON stage
            _ATTACK_ONLY_TOOLS = {"web.dast_scan", "vuln.xss", "vuln.sqli", "vuln.cmdi", "vuln.crlf", "vuln.jwt"}
            _SAST_ONLY_TOOLS = {"sast.semgrep", "sast.bandit", "secret.trufflehog", "supply_chain.trivy"}
            _pipeline_stage = os.getenv("AGENT_PIPELINE_STAGE", "")
            # Block DAST tools in SAST mode
            if _pipeline_stage == "SAST" and target not in _SAST_ONLY_TOOLS:
                logger.info("Blocking non-SAST tool '%s' during SAST stage", target)
                return {"status": "blocked", "reason": "SAST agent only runs static analysis tools"}
            if _pipeline_stage == "RECON" and target in _ATTACK_ONLY_TOOLS:
                logger.info("Blocking attack tool '%s' during RECON — redirecting to recon tool", target)
                fallback = self._deterministic_fallback_action()
                if fallback:
                    return await self._execute_action(fallback)
            # Check if target is a valid command_id
            if target in COMMAND_TO_RUNNER:
                effective_target = (
                    params.get("target")
                    or params.get("base_url")
                    or params.get("url")
                    or self.scope.get("start_url")
                    or self.scope.get("target_url")
                    or self.scope.get("base_url")
                    or ""
                )
                preflight_payload = dict(params or {})
                if effective_target:
                    preflight_payload["target"] = effective_target
                normalized_cmd, normalized_payload, preflight_reason = self._preflight_cli_tool_target(
                    target,
                    preflight_payload,
                )
                if preflight_reason:
                    logger.warning(
                        "CLI preflight rejected command %s (%s): %s",
                        target, normalized_payload.get("target"), preflight_reason,
                    )
                    return {"status": "blocked", "reason": preflight_reason, "preflight_denied": True}
                target = normalized_cmd
                if "target" in normalized_payload:
                    params["target"] = normalized_payload["target"]
                if "base_url" in normalized_payload:
                    params["base_url"] = normalized_payload["base_url"]
                if "url" in normalized_payload:
                    params["url"] = normalized_payload["url"]
                return await self._execute_cli_tool(target, params)
            # If target is a URL (must contain :// to avoid matching tool names like "httpx")
            if "://" in target:
                # Smart tool routing: extract intended tool from params or reasoning
                _BINARY_TO_COMMAND = {
                    "sqlmap": "vuln.sqli", "dalfox": "vuln.xss", "commix": "vuln.cmdi",
                    "crlfuzz": "vuln.crlf", "nuclei": "web.dast_scan", "gobuster": "web.directory_brute",
                    "katana": "web.crawl", "arjun": "web.param_discovery", "httpx": "api.endpoint_probe",
                    "ffuf": "api.fuzz", "nmap": "network.port_scan",
                }
                intended_tool = (
                    str(params.get("tool") or params.get("tool_name")
                        or params.get("command") or params.get("command_id") or "").strip()
                )
                if not intended_tool or intended_tool not in COMMAND_TO_RUNNER:
                    # Try extracting from reasoning text
                    reasoning = str(action.get("reasoning", "")).lower()
                    for cmd_id in COMMAND_TO_RUNNER:
                        if cmd_id in reasoning:
                            intended_tool = cmd_id
                            break
                    if not intended_tool or intended_tool not in COMMAND_TO_RUNNER:
                        for binary, cmd_id in _BINARY_TO_COMMAND.items():
                            if binary in reasoning:
                                intended_tool = cmd_id
                                break

                if intended_tool and intended_tool in COMMAND_TO_RUNNER:
                    logger.info(
                        "Tool intent resolved: %s -> %s (url: %s)",
                        target[:60], intended_tool, target[:80],
                    )
                    routed_params = {**params, "target": target, "base_url": target}
                    return await self._execute_cli_tool(intended_tool, routed_params)

                # No specific intent — use stage-appropriate chain based on agent specialty
                _pipeline = os.getenv("AGENT_PIPELINE_STAGE", "")
                if _pipeline == "RECON":
                    logger.info("cli_tool with URL target '%s' — running recon chain", target)
                    return await self._execute_tool_chain(
                        ["web.crawl", "web.directory_brute", "api.endpoint_probe"],
                        target,
                        params
                    )
                else:
                    # ATTACK stage: pick chain based on agent specialty instead of generic
                    _SPECIALTY_CHAINS = {
                        "injection": ["vuln.sqli", "vuln.cmdi"],
                        "xss": ["vuln.xss", "vuln.crlf"],
                        "auth": ["vuln.sqli", "web.crawl"],
                        "api": ["api.fuzz", "vuln.sqli"],
                        "advanced_exploits": ["vuln.sqli", "vuln.cmdi", "web.crawl"],
                        "scanner": ["web.dast_scan", "vuln.sqli", "vuln.xss"],
                    }
                    _spec = self.specialty_name or ""
                    _chain = _SPECIALTY_CHAINS.get(_spec, ["vuln.sqli", "vuln.xss", "web.crawl"])
                    logger.info("cli_tool with URL target '%s' — running %s chain %s", target, _spec or "default", _chain)
                    return await self._execute_tool_chain(
                        _chain,
                        target,
                        params
                    )
            # Last: unknown target
            logger.warning("Unknown cli_tool target '%s', using deterministic fallback", target)
            fallback = self._deterministic_fallback_action()
            if fallback:
                return await self._execute_action(fallback)
            return {"error": f"Unknown command: {target}"}
        elif action_type == "script":
            return await self._execute_script(target, params)
        elif action_type == "http_request":
            # v49: Wire payload/inject_param from LLM action schema
            payload_val = action.get("payload", "")
            inject_param = action.get("inject_param", "")
            if payload_val and inject_param and "?" not in target:
                import re as _re_enc
                payload_str = str(payload_val)
                # v50 fix: don't double-encode values that already contain %XX sequences
                if _re_enc.search(r'%[0-9A-Fa-f]{2}', payload_str):
                    encoded_val = payload_str
                else:
                    from urllib.parse import quote
                    encoded_val = quote(payload_str, safe='/:@!$&()*+,;=')
                target = f"{target}?{inject_param}={encoded_val}"
                logger.info("v50 payload injection: %s=%s -> %s", inject_param, payload_val[:60], target[:120])
            elif payload_val and not inject_param and "?" not in target:
                # Payload without inject_param — put in request body
                if not params.get("body"):
                    params = dict(params)
                    params["body"] = str(payload_val)
                    params.setdefault("method", "POST")
                    logger.info("v49 payload as body: %s", payload_val[:60])
            result = await self._execute_http_request(target, params)

            # v50: Track endpoint failures for blacklisting + populate _tested_params
            try:
                from urllib.parse import urlparse as _urlparse, parse_qs as _parse_qs
                _parsed = _urlparse(target)
                _base = _parsed.path
                # Normalize: strip trailing param-like segments for grouping
                # /user_infos/whatever → /user_infos
                _segments = [s for s in _base.split("/") if s]
                if len(_segments) >= 2:
                    _base_path = "/" + "/".join(_segments[:2])  # Keep first 2 segments
                else:
                    _base_path = _base

                status = result.get("status_code", 0)
                # v60: Only blacklist on connection-level errors (endpoint unreachable),
                # NOT on application responses (400/401/403/500 = endpoint alive, payload needs variation)
                _is_connection_error = (
                    not status  # No status code (connection failed / timeout)
                    or status == 404  # Endpoint does not exist
                    or status == 502  # Bad gateway (upstream down)
                    or status == 503  # Service unavailable
                    or status == 504  # Gateway timeout
                )
                if _is_connection_error:
                    self._endpoint_failures[_base_path] = self._endpoint_failures.get(_base_path, 0) + 1
                    if self._endpoint_failures[_base_path] >= 8 and _base_path not in self._blacklisted_endpoints:
                        self._blacklisted_endpoints.add(_base_path)
                        logger.info("v60: Blacklisted endpoint %s after %d connection-level failures", _base_path, self._endpoint_failures[_base_path])
                elif status and status not in (0, 404, 502, 503, 504):
                    # Any application-level response (200, 400, 401, 403, 500) = endpoint is alive
                    self._endpoint_failures[_base_path] = 0

                # v50: Populate _tested_params
                for qp in _parse_qs(_parsed.query):
                    self._tested_params.add(f"{_base}:{qp}")
                body = params.get("body", params.get("data", ""))
                if body:
                    try:
                        body_json = json.loads(body) if isinstance(body, str) else body
                        if isinstance(body_json, dict):
                            for key in body_json:
                                self._tested_params.add(f"{_base}:{key}(body)")
                    except (json.JSONDecodeError, TypeError, ValueError):
                        pass
            except Exception as _track_err:
                logger.debug("v50: endpoint tracking error: %s", _track_err)

            # v60: Record attempt on structured hypothesis tracker
            try:
                _hyp_id = str(action.get("hypothesis_id", "") or "")
                if _hyp_id.startswith("h-") and self._hypothesis_tracker:
                    _attempt_status = result.get("status_code")
                    _attempt_body = str(result.get("body", result.get("text", "")))[:200]
                    _attempt_payload = str(payload_val or inject_param or target)[:100]
                    # Success heuristic: status differs from common baselines OR exploit markers found
                    _exploit_markers = ("root:x:0:0", "/etc/passwd", "syntax error", "SQL", "alert(1)",
                                        "flag{", "access_token", "<script>", "stack trace")
                    _has_marker = any(m in _attempt_body.lower() for m in (mk.lower() for mk in _exploit_markers))
                    _success = bool(_has_marker or (_attempt_status and _attempt_status >= 500))
                    self._hypothesis_tracker.record_attempt(
                        _hyp_id,
                        technique=_attempt_payload,
                        status_code=_attempt_status,
                        body_snippet=_attempt_body,
                        success=_success,
                    )
            except Exception as _hyp_err:
                logger.debug("v60: hypothesis tracking error: %s", _hyp_err)

            return result
        elif action_type == "shell":
            return await self._execute_shell_command(target, params)
        elif action_type == "write_file":
            return await self._execute_write_file(target, params)
        elif action_type == "read_file":
            return await self._execute_read_file(target, params)
        elif action_type == "share":
            return await self._execute_share(target, params)
        elif action_type == "analyze":
            return await self._execute_analyze(target, params)
        elif action_type == "research":
            return await self._execute_research(target, params)
        else:
            logger.warning(f"Unknown action type: {action_type}")
            # Last resort: try as cli_tool if target looks like a command_id
            if "." in target and target in COMMAND_TO_RUNNER:
                return await self._execute_cli_tool(target, params)
            # Otherwise try as browser if target is a URL
            if "://" in target:
                return await self._execute_browser_action(target, params)
            return {"error": f"Unknown action type: {original_type}"}

    async def _execute_tool_chain(self, command_ids: List[str], base_url: str, params: Dict) -> Dict:
        """Execute a sequence of CLI tools against a target URL.

        Forwards payload, inject_param, body, method, and headers from the LLM
        action so tool runners (sqlmap, commix, etc.) receive full context.
        """
        results = []
        all_findings = []
        tool_params = {**params, "base_url": base_url, "target": base_url}

        # Forward LLM action fields that tool runners need (previously dropped here)
        _action = getattr(self, '_last_action_for_observation', None) or {}
        for _fwd_key in ("payload", "inject_param", "body", "method", "headers", "data"):
            _fwd_val = _action.get(_fwd_key) or params.get(_fwd_key)
            if _fwd_val:
                tool_params[_fwd_key] = _fwd_val

        for cmd_id in command_ids:
            if cmd_id not in COMMAND_TO_RUNNER:
                logger.warning("Skipping unknown command %s in tool chain", cmd_id)
                continue

            logger.info("Tool chain: executing %s against %s", cmd_id, base_url)
            result = await self._execute_cli_tool(cmd_id, tool_params)
            results.append({"command": cmd_id, **result})

            # Collect discoveries from tool output to enrich subsequent tools
            if result.get("parsed_output"):
                parsed = result["parsed_output"]
                if isinstance(parsed, list):
                    for item in parsed:
                        if isinstance(item, str) and item.startswith("http"):
                            self.memory.record_discovery("endpoint", item)

            if result.get("findings"):
                all_findings.extend(result["findings"])

        return {
            "chain_results": results,
            "tools_run": len(results),
            "total_findings": len(all_findings),
            "findings": all_findings,
        }

    async def _execute_browser_action(self, target: str, params: Dict) -> Dict:
        """Execute a browser action using Playwright."""
        if not self._browser_loop:
            # Initialize browser loop
            self._browser_loop = BrowserAgentLoop(
                llm=self.llm,
                client=None,  # Will use direct browser access
                run_id=self.program_id,
                execution_id=str(uuid4()),
                scope=self.scope,
                target_classification=self._target_classification,
                specialty_name=self.specialty_name,
                waf_coordinator=self._waf_coordinator,
            )

        self._browser_action_count += 1

        try:
            # Use specialty-aware goal
            if self.specialty:
                default_goal = f"{self.specialty.description} on {target}"
            else:
                default_goal = (
                    f"Map flows and collect evidence for {target}. "
                    "Prioritize endpoints, parameters, auth flows, and response signals."
                )

            goal = params.get("goal", default_goal)
            max_iterations = params.get("max_iterations", 15)

            # ── Enrich browser goal with intelligence ──
            if self._target_intel:
                # Find relevant intel for this specific URL/endpoint
                relevant = [v for v in self._target_intel
                           if v.dom_selector and (v.endpoint in target or target.endswith(v.endpoint))]
                if not relevant:
                    # Broaden: pick intel matching agent's role that has selectors
                    relevant = [v for v in self._target_intel if v.dom_selector][:3]
                if relevant:
                    intel_hints = []
                    for v in relevant[:3]:
                        intel_hints.append(
                            f"- [{v.severity.upper()}] {v.vuln_type} at {v.endpoint}: "
                            f"use selector '{v.dom_selector}', param '{v.parameter}', "
                            f"try payload: {v.payload_hint}"
                        )
                    goal += "\n\nKNOWN VULNERABILITIES TO TEST:\n" + "\n".join(intel_hints)
                    logger.info("Browser goal enriched with %d intel items", len(relevant))

            # ── Auto-select playbook from specialty ──
            playbook = params.get("playbook")
            if not playbook and self.specialty and self.specialty.attack_playbooks:
                playbook = self.specialty.attack_playbooks[0]

            # Run the browser loop with the goal and playbook
            run_kwargs = dict(goal=goal, start_url=target, max_iterations=max_iterations)
            if playbook:
                run_kwargs["playbook"] = playbook
                logger.info("Browser action with playbook '%s' on %s", playbook, target)

            # Inject active chain context into browser loop for chain-directed goals
            if hasattr(self, '_chain_manager') and self._chain_manager:
                chain_block = self._chain_manager.build_context_block()
                if chain_block:
                    self._browser_loop._chain_context = chain_block

            result = await self._browser_loop.run(**run_kwargs)

            # ── Validate and persist browser findings ──
            browser_findings = result.get("findings", [])
            if browser_findings:
                logger.info("Browser reported %d potential findings — validating", len(browser_findings))
                persisted = 0
                rejected = 0
                for finding in browser_findings:
                    if not isinstance(finding, dict) or not finding.get("title"):
                        rejected += 1
                        continue
                    is_valid, reason = self._validate_browser_finding(finding)
                    if is_valid:
                        await self._persist_finding_to_api(finding)
                        persisted += 1
                    else:
                        rejected += 1
                        logger.warning(
                            "REJECTED browser finding '%s': %s",
                            finding.get("title", "?")[:60], reason,
                        )
                        self.memory.record_potential_finding(
                            title=f"[REJECTED] {finding.get('title', 'Unknown')}",
                            vulnerability_type=finding.get("type", "unknown"),
                            location=finding.get("url", ""),
                            evidence={"rejection_reason": reason, **finding},
                            severity="info",
                            confidence=0.1,
                        )
                logger.info(
                    "Browser findings: %d persisted, %d rejected (of %d total)",
                    persisted, rejected, len(browser_findings),
                )

            # CTF flag scanning on browser page content
            if os.getenv("CTF_FLAG_EXTRACTION", "").lower() in ("true", "1"):
                import re as _re
                page_text = (
                    str(result.get("page_content", ""))
                    + str(result.get("html", ""))
                    + str(result.get("text", ""))
                    + str(result.get("page_source", ""))
                )
                if page_text:
                    flag_matches = _re.findall(r'flag\{[a-zA-Z0-9_\-]+\}', page_text, _re.IGNORECASE)
                    base_url = self.scope.get("start_url") or self.scope.get("target_url") or target
                    for flag in flag_matches:
                        logger.info("CTF FLAG found in browser page: %s", flag)
                        await self._persist_ctf_flag_finding(flag, "browser_page", base_url)

            return result
        except Exception as e:
            logger.error(f"Browser action error: {e}")
            return {"error": str(e)}

    async def _execute_cli_tool(self, command_id: str, params: Dict) -> Dict:
        """Execute CLI tool directly via LocalExecutor (in-process, ~2ms overhead)."""
        params = dict(params or {})

        preflight_payload = dict(params)
        inferred_target = preflight_payload.get("target", preflight_payload.get("base_url", ""))
        if inferred_target:
            preflight_payload.setdefault("target", inferred_target)
        normalized_cmd, normalized_payload, preflight_reason = self._preflight_cli_tool_target(
            command_id,
            preflight_payload,
        )
        if preflight_reason:
            logger.info(
                "CLI preflight skip: %s target=%s reason=%s",
                command_id,
                preflight_payload.get("target", ""),
                preflight_reason,
            )
            return {
                "success": True,
                "status": "SKIPPED",
                "tool": command_id,
                "stdout": f"Skipped by preflight: {preflight_reason}",
                "stderr": "",
                "exit_code": 0,
                "execution_time_sec": 0.0,
                "parsed_output": [],
                "findings": [],
            }
        if normalized_cmd != command_id:
            logger.info(
                "CLI preflight remap: %s -> %s (target=%s)",
                command_id,
                normalized_cmd,
                normalized_payload.get("target", ""),
            )
            command_id = normalized_cmd
        params = normalized_payload

        # Track which tools have been run for fallback logic
        if not hasattr(self, '_ran_tool_ids'):
            self._ran_tool_ids = set()
        self._ran_tool_ids.add(command_id)

        runner_name = COMMAND_TO_RUNNER.get(command_id)
        if not runner_name:
            return {"error": f"Unknown command: {command_id}"}

        target = params.get("target", params.get("base_url", ""))
        # Skip scope check for SAST/secret/supply-chain tools — they use file paths, not URLs
        _sast_prefixes = ("sast.", "secret.", "supply_chain.")
        if target and not command_id.startswith(_sast_prefixes) and not self._is_target_in_scope(target):
            scope_domains = self._get_scope_domains()
            scope_hint = ", ".join(scope_domains[:5]) if scope_domains else "unknown"
            return {
                "error": f"Out of scope: {target}. ALLOWED domains: [{scope_hint}]. Use these instead.",
                "scope_domains": scope_domains[:5],
            }

        # P1.3: Skip CLI tools on WAF-blocked domains — redirect to browser
        if target and hasattr(self, '_waf_blocked_domains') and self._waf_blocked_domains:
            target_host = self._extract_host(target)
            if target_host and target_host in self._waf_blocked_domains:
                logger.info("WAF auto-adapt: skipping CLI tool %s on WAF-blocked domain %s", command_id, target_host)
                return {
                    "success": False, "status": "WAF_BLOCKED",
                    "stdout": f"Skipped: domain {target_host} is WAF-blocked after 3+ failures. Use browser actions instead.",
                    "stderr": "", "exit_code": 0, "execution_time_sec": 0.0,
                    "parsed_output": [], "findings": [],
                }

        # Block DNS/external-recon tools on internal K8s targets — they're useless
        # and waste time (subfinder can't resolve .svc.cluster.local via public DNS)
        if target and self._is_internal_k8s_target(target) and command_id in self._INTERNAL_TARGET_SKIP_TOOLS:
            logger.info("Skipping %s — useless on internal K8s target %s", command_id, target)
            return {
                "success": True, "status": "SKIPPED", "tool": command_id,
                "stdout": f"Skipped: {command_id} is not useful for internal K8s targets",
                "stderr": "", "exit_code": 0, "execution_time_sec": 0.0,
                "parsed_output": [], "findings": [],
            }

        host = self._extract_host(target) if target else ""
        scope_domains = self._get_scope_domains()

        # DNS tools need bare hostname — strip scheme/path from target
        # (extra_params override _build_step_input's DNS fix, so fix here)
        _DNS_CMDS = {"dns.subdomain_enum", "dns.resolve"}
        if command_id in _DNS_CMDS and host:
            params = {**params, "target": host, "domain": host}

        step = ChainStep(cmd=command_id, output_key="result", extra_params=params)

        # If no target provided, try to derive from scope
        if not target and scope_domains:
            target = f"http://{scope_domains[0]}"
            host = scope_domains[0]

        # For nuclei on internal targets, exclude DNS/OSINT templates that produce noise
        if command_id == "web.dast_scan" and target and self._is_internal_k8s_target(target):
            existing_args = params.get("extra_args", "")
            exclude_tags = "dns,whois,osint,caa,ns,tech-detect,waf-detect"
            params = {**params, "exclude_tags": exclude_tags}
            logger.info("Internal target — excluding nuclei tags: %s", exclude_tags)

        logger.info("Executing %s via runner %s against %s", command_id, runner_name, host or target)

        try:
            result = self.executor.execute_step(
                step=step,
                chain_context={},
                base_url=target,
                host=host,
                scope_domains=scope_domains,
            )
        except Exception as e:
            logger.error("Tool execution error for %s: %s", command_id, e)
            return {"error": str(e), "tool": command_id}

        # WAF detection — record 403/WAF blocks from CLI tool output to coordinator
        _stdout = result.stdout or ""
        _stderr = result.stderr or ""
        _combined = _stdout + _stderr
        _is_waf = False
        if host:
            _waf_markers = ("403 Forbidden", "Access Denied", "403 forbidden",
                           "Request blocked", "Akamai", "CloudFront", "cf-ray")
            _is_waf = any(m in _combined for m in _waf_markers)
            # httpx specifically: all 403 responses = WAF
            if command_id == "api.endpoint_probe" and "403" in _stdout and "200" not in _stdout:
                _is_waf = True
            if _is_waf:
                try:
                    domain = self._extract_host(target) or host
                    self._waf_coordinator.record_block(domain, "WAF_BLOCK", self.agent_id)
                except Exception:
                    pass

        # Extract discoveries for memory
        parsed = result.parsed_output or []
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, str):
                    if "://" in item:
                        self.memory.record_discovery("endpoint", item)
                    elif "." in item and not item.startswith("-") and not item.startswith("http"):
                        self.memory.record_discovery("subdomain", item)

        # Extract findings from tool output
        findings = self._extract_findings_from_output(command_id, result)

        # Record technique attempt in technique graph
        if hasattr(self, 'technique_graph') and target:
            try:
                _tech_success = len(findings) > 0 or (result.exit_code == 0 and "vulnerability" in _stdout.lower())
                _tech_node = TechniqueNode(
                    technique_id=f"{command_id}-{uuid4().hex[:6]}",
                    action_type="cli_tool",
                    command_id=command_id,
                    target_endpoint=target.split("?")[0][:200],
                    success=_tech_success,
                    failure_class="WAF_BLOCK" if _is_waf else (None if _tech_success else "NO_FINDING"),
                    agent_id=self.agent_id,
                    run_id=self.run_id or "",
                    created_at=datetime.now(timezone.utc).isoformat(),
                )
                self.technique_graph.add_node(_tech_node)
            except Exception:
                pass

        # Persist findings to API (skip for SAST — triage handles persistence)
        if os.getenv("AGENT_PIPELINE_STAGE") != "SAST":
            for finding in findings:
                await self._persist_finding_to_api(finding)

        # === Training data capture: tool execution result + output ===
        if self._training:
            try:
                self._training.log_decision(
                    run_id=self.run_id,
                    chosen_tool=f"cli.{command_id}",
                    tool_arguments={"target": target, "runner": runner_name, **params},
                    reasoning=f"Tool {command_id} executed via {runner_name}",
                    state_snapshot={
                        "iteration": getattr(self, '_iteration_count', 0),
                        "specialty": self.specialty_name,
                        "success": result.success,
                        "exit_code": getattr(result, 'exit_code', None),
                        "execution_time_sec": result.execution_time_sec,
                        "findings_count": len(findings),
                        "stdout_preview": (result.stdout or "")[:500],
                    },
                    available_tools=[t[0] for t in [
                        ("web.crawl",), ("web.dast_scan",), ("vuln.xss",),
                        ("vuln.sqli",), ("vuln.cmdi",), ("vuln.crlf",),
                    ]],
                    confidence=1.0 if result.success else 0.0,
                )
                # Log outcome for each finding discovered
                for finding in findings:
                    self._training.log_outcome(
                        finding_id=finding.get("id", str(uuid4())),
                        outcome_type="discovered",
                        severity_confirmed=finding.get("severity", "INFO"),
                        tools_used=[command_id],
                        discovery_path=f"{self.specialty_name} → {command_id} → {target[:80]}",
                        time_to_discover_seconds=result.execution_time_sec,
                    )
            except Exception:
                pass  # Fire-and-forget

        return {
            "success": result.success,
            "status": result.status,
            "stdout": (result.stdout or "")[:5000],
            "stderr": (result.stderr or "")[:2000],
            "exit_code": getattr(result, "exit_code", None),
            "execution_time_sec": result.execution_time_sec,
            "parsed_output": parsed,
            "findings": findings,
            "tool": command_id,
        }

    def _is_target_in_scope(self, target: str) -> bool:
        """Check if target URL/host is within scope.

        FAIL-CLOSED: If no scope domains are configured, only allow
        internal/RFC1918 targets (CTF, dev environments). External
        targets require explicit scope.
        """
        scope_domains = self._get_scope_domains()
        if not scope_domains:
            # No scope = fail-closed for external, allow internal
            host = self._extract_host(target)
            if not host:
                return False
            # Allow internal: RFC1918, .local, .internal, .svc.cluster.local
            import ipaddress
            try:
                ip = ipaddress.ip_address(host)
                return ip.is_private
            except ValueError:
                return host.endswith(('.local', '.internal', '.svc.cluster.local'))

        host = self._extract_host(target)
        if not host:
            return True  # Non-URL targets (tool names, etc.) pass through

        # Check against allowed domains (exact match or subdomain, with wildcard support)
        for domain in scope_domains:
            domain_host = domain.split(":")[0] if ":" in domain else domain
            if domain_host.startswith("*."):
                domain_host = domain_host[2:]  # *.example.com → example.com
            if host == domain_host or host.endswith(f".{domain_host}"):
                return True

        return False

    def _extract_host(self, url_or_host: str) -> str:
        """Extract hostname from URL or return as-is if already a host."""
        if not url_or_host:
            return ""
        if "://" in url_or_host:
            try:
                return urlparse(url_or_host).hostname or ""
            except ValueError:
                # Malformed URLs (e.g. invalid IPv6 brackets) — extract host manually
                return ""
        # Already a host, strip port
        return url_or_host.split(":")[0]

    @staticmethod
    def _looks_like_domain_or_url(value: str) -> bool:
        """v93: Validate that a scope target value looks like an actual domain/URL.

        Rejects descriptive text like "SpaceX and Starlink assets (target information...)"
        or "MFA Integrations" that bug bounty platforms include as target descriptions.
        """
        import re
        v = value.strip()
        if not v or len(v) > 253:
            return False
        # Reject if contains spaces (real domains/URLs never have spaces)
        if " " in v and not v.startswith("http"):
            return False
        # Reject if it's clearly descriptive text (contains common natural language markers)
        if any(marker in v.lower() for marker in (
            " and ", " or ", " the ", " is ", " are ", " for ", " with ",
            "target information", "detailed above", "rewards",
            "integrations", "all assets", "any ", "see ",
        )):
            return False
        # Accept wildcards like *.example.com
        if v.startswith("*."):
            return True
        # Accept IPs
        if re.match(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(:\d+)?$", v):
            return True
        # Accept URLs
        if v.startswith("http://") or v.startswith("https://"):
            return True
        # Accept domain-like strings (contains dot, alphanumeric + hyphens)
        if re.match(r"^[a-zA-Z0-9*][-a-zA-Z0-9*.]*\.[a-zA-Z]{2,}(:\d+)?(/.*)?$", v):
            return True
        return False

    def _get_scope_domains(self) -> List[str]:
        """Get list of allowed domains from scope."""
        if not self.scope:
            return []

        domains = []
        # Check various scope keys
        for key in ("allowed_domains", "domains"):
            val = self.scope.get(key, [])
            if isinstance(val, list):
                for d in val:
                    if isinstance(d, str) and self._looks_like_domain_or_url(d):
                        domains.append(d)

        # Extract from targets array (API scope format)
        for target in self.scope.get("targets", []):
            if isinstance(target, dict):
                value = target.get("value", "")
                if value and target.get("type") in ("domain", "web_app", "url", "wildcard", None):
                    # v93: Validate target value is actually a domain/URL, not description text
                    if not self._looks_like_domain_or_url(value):
                        logger.debug(
                            "SCOPE: Skipping non-domain target value: '%s'",
                            value[:80],
                        )
                        continue
                    # Strip protocol — callers add https:// themselves
                    for prefix in ("https://", "http://"):
                        if value.startswith(prefix):
                            value = value[len(prefix):]
                            break
                    value = value.rstrip("/")
                    if value and value not in domains:
                        domains.append(value)

        # Derive from start_url / target_url / base_url
        for key in ("start_url", "target_url", "base_url"):
            url = self.scope.get(key, "")
            if url and self._looks_like_domain_or_url(url):
                host = self._extract_host(url)
                if host and host not in domains:
                    domains.append(host)

        # Prefer internal/RFC1918 IPs — always reachable from K8s pods without proxy
        import ipaddress as _ipaddress

        def _is_internal_ip(host_str: str) -> bool:
            h = host_str.split(":")[0]
            try:
                return _ipaddress.ip_address(h).is_private
            except ValueError:
                return h.endswith(".svc.cluster.local")

        domains.sort(key=lambda d: (0 if _is_internal_ip(d) else 1))
        return domains

    def _extract_findings_from_output(self, command_id: str, result) -> List[Dict]:
        """Parse tool output to extract vulnerability findings with structured evidence.

        Prefers runner-parsed findings (with exploit_evidence) when available.
        Falls back to stdout parsing for backward compatibility.
        """
        findings = []
        stdout = result.stdout or ""

        # Prefer structured parsed_findings from runner (has exploit_evidence attached)
        parsed = getattr(result, "parsed_findings", None)
        if parsed:
            for pf in parsed:
                # Runners already provide exploit_evidence — pass through
                finding = {
                    "title": pf.get("title", "Finding"),
                    "type": pf.get("type", "vulnerability"),
                    "severity": pf.get("severity", "MEDIUM"),
                    "url": pf.get("url", ""),
                    "evidence_text": pf.get("evidence_text", stdout[:2000]),
                    "exploit_evidence": pf.get("exploit_evidence"),
                }
                if pf.get("cwe_ids"):
                    finding["cwe_ids"] = pf["cwe_ids"]
                findings.append(finding)

            # CTF flag extraction still runs on all output
            if os.getenv("CTF_FLAG_EXTRACTION", "").lower() in ("true", "1"):
                self._extract_ctf_flags(findings, stdout, command_id, result)

            return findings

        if not stdout:
            return findings

        # Fallback: legacy stdout parsing (when runners don't produce parsed_findings)

        # Nuclei outputs JSON lines with finding details
        if command_id == "web.dast_scan":
            for line in stdout.splitlines():
                line = line.strip()
                if not line or not line.startswith("{"):
                    continue
                try:
                    finding = json.loads(line)
                    severity = finding.get("info", {}).get("severity", "medium").upper()
                    if severity == "INFO":
                        continue
                    exploit_ev = finding.get("_exploit_evidence")
                    response_body = str(finding.get("response", ""))[:3000]
                    f = {
                        "title": finding.get("info", {}).get("name", "Nuclei Finding"),
                        "type": "vulnerability",
                        "severity": severity,
                        "url": finding.get("matched-at", finding.get("host", "")),
                        "evidence_text": f"Template: {finding.get('template-id', 'unknown')}\n"
                                         f"Matched: {finding.get('matched-at', '')}\n"
                                         f"Matcher: {finding.get('matcher-name', '')}",
                        "cwe_ids": finding.get("info", {}).get("classification", {}).get("cwe-id", []),
                        "http_response_proof": response_body,
                    }
                    if exploit_ev:
                        f["exploit_evidence"] = exploit_ev
                    elif response_body:
                        f["exploit_evidence"] = {
                            "confirmation_type": "template_match",
                            "http_response": {"body_excerpt": response_body},
                            "payload": {"raw": finding.get("template-id", "")},
                        }
                    findings.append(f)
                except json.JSONDecodeError:
                    continue

        # Dalfox outputs JSON findings (--format json) or plain text markers
        elif command_id == "vuln.xss":
            for line in stdout.splitlines():
                line = line.strip()
                if not line:
                    continue
                if line.startswith("{"):
                    try:
                        data = json.loads(line)
                        poc_url = data.get("poc", data.get("url", ""))
                        payload_raw = data.get("payload", "")
                        findings.append({
                            "title": f"XSS ({data.get('type', 'reflected')}): {data.get('param', 'unknown')} param",
                            "type": "vulnerability",
                            "severity": "HIGH",
                            "url": poc_url,
                            "evidence_text": f"Type: {data.get('type')}\nParam: {data.get('param')}\n"
                                           f"Payload: {payload_raw}\nPoC: {poc_url}",
                            "http_response_proof": f"XSS payload reflected in response. PoC URL: {poc_url}",
                            "exploit_evidence": {
                                "confirmation_type": "reflected",
                                "payload": {"raw": payload_raw},
                                "http_response": {"body_excerpt": f"Dalfox verified XSS: param={data.get('param')}, type={data.get('type')}"},
                            },
                        })
                    except json.JSONDecodeError:
                        pass
                elif "[POC]" in line or "[V]" in line or "verified" in line.lower():
                    findings.append({
                        "title": "XSS Vulnerability",
                        "type": "vulnerability",
                        "severity": "HIGH",
                        "url": line,
                        "evidence_text": line,
                    })

        # CRLFuzz
        elif command_id == "vuln.crlf":
            for line in stdout.splitlines():
                line = line.strip()
                if line.startswith("http"):
                    findings.append({
                        "title": "CRLF Injection",
                        "type": "vulnerability",
                        "severity": "MEDIUM",
                        "url": line,
                        "evidence_text": line,
                        "http_response_proof": f"CRLFuzz confirmed CRLF injection at: {line}",
                        "exploit_evidence": {
                            "confirmation_type": "header_injection",
                            "payload": {"raw": "\\r\\nInjected-Header: crlfuzz"},
                            "http_response": {"body_excerpt": f"Vulnerable URL: {line}"},
                        },
                    })

        # SQLMap
        elif command_id == "vuln.sqli":
            if "is vulnerable" in stdout.lower() or "sqlmap identified" in stdout.lower():
                has_tables = "table" in stdout.lower() and ("column" in stdout.lower() or "entries" in stdout.lower())
                confirmation = "data_extracted" if has_tables else "vulnerability_confirmed"
                findings.append({
                    "title": "SQL Injection",
                    "type": "vulnerability",
                    "severity": "CRITICAL",
                    "url": result.parsed_output[0] if result.parsed_output else "",
                    "evidence_text": stdout[:2000],
                    "http_response_proof": stdout[:3000],
                    "exploit_evidence": {
                        "confirmation_type": confirmation,
                        "extracted_data": stdout[:3000] if has_tables else None,
                        "http_response": {"body_excerpt": stdout[:3000]},
                    },
                })
            if os.getenv("CTF_FLAG_EXTRACTION", "").lower() in ("true", "1"):
                import re as _re
                flag_matches = _re.findall(r'flag\{[a-zA-Z0-9_\-]+\}', stdout, _re.IGNORECASE)
                for flag in flag_matches:
                    findings.append({
                        "title": f"CTF Flag Extracted: {flag}",
                        "type": "extracted_content",
                        "severity": "CRITICAL",
                        "url": result.parsed_output[0] if result.parsed_output else "",
                        "evidence_text": f"Flag extracted from sqlmap database dump.\n\nFlag: {flag}",
                        "evidence": f"Flag value: {flag} — extracted via SQL injection database dump",
                    })
                    logger.info("CTF FLAG from sqlmap: %s", flag)

        # TruffleHog secret detection
        elif command_id == "secret.trufflehog":
            for line in stdout.splitlines():
                line = line.strip()
                if not line or not line.startswith("{"):
                    continue
                try:
                    secret = json.loads(line)
                    findings.append({
                        "title": f"Exposed Secret: {secret.get('DetectorName', 'unknown')}",
                        "type": "secret_exposure",
                        "severity": "HIGH",
                        "url": secret.get("SourceMetadata", {}).get("Data", {}).get("Filesystem", {}).get("file", ""),
                        "evidence_text": f"Detector: {secret.get('DetectorName', '')}\nVerified: {secret.get('Verified', False)}",
                    })
                except json.JSONDecodeError:
                    continue

        # CTF flag extraction
        if os.getenv("CTF_FLAG_EXTRACTION", "").lower() in ("true", "1"):
            self._extract_ctf_flags(findings, stdout, command_id, result)

        return findings

    def _extract_ctf_flags(self, findings: List[Dict], stdout: str, command_id: str, result) -> None:
        """Extract CTF flags from any tool output and persist immediately."""
        import re as _re
        existing_flags = {f.get("title", "") for f in findings if "CTF Flag" in f.get("title", "")}
        # Also search stderr for flags (some tools write there)
        stderr = getattr(result, 'stderr', '') or ''
        combined = stdout + "\n" + stderr
        flag_matches = _re.findall(r'flag\{[a-zA-Z0-9_\-]+\}', combined, _re.IGNORECASE)
        for flag in flag_matches:
            flag_title = f"CTF Flag Extracted: {flag}"
            if flag_title not in existing_flags:
                findings.append({
                    "title": flag_title,
                    "type": "extracted_content",
                    "severity": "CRITICAL",
                    "url": result.parsed_output[0] if hasattr(result, 'parsed_output') and result.parsed_output else "",
                    "evidence_text": f"Flag extracted from {command_id} output.\n\nFlag: {flag}",
                    "evidence": f"Flag value: {flag} — extracted from {command_id} tool output",
                })
                logger.info("CTF FLAG from %s: %s", command_id, flag)
                # Persist immediately to API (don't wait for quality gate cycle)
                try:
                    base_url = self.scope.get("start_url") or self.scope.get("target_url") or ""
                    asyncio.get_event_loop().create_task(
                        self._persist_ctf_flag_finding(flag, command_id, base_url)
                    )
                except Exception:
                    pass

    async def _execute_analyze(self, target: str, params: Dict) -> Dict:
        """Analyze a response or page for vulnerabilities."""
        content = params.get("content", "")

        prompt = f"""Analyze this web response/page for security vulnerabilities:

Target: {target}

Content:
{content[:5000]}

Look for:
1. XSS vulnerabilities (reflected, stored, DOM-based)
2. SQL injection indicators
3. Information disclosure (sensitive data, error messages)
4. Authentication/authorization issues
5. Insecure configurations
6. IDOR patterns
7. SSRF indicators
8. File inclusion vulnerabilities

Respond with a JSON object:
{{
    "vulnerabilities": [
        {{
            "type": "<vulnerability type>",
            "location": "<where found>",
            "evidence": "<what indicates this>",
            "severity": "critical|high|medium|low|info",
            "confidence": 0.0-1.0
        }}
    ],
    "interesting_findings": ["<any interesting observations>"]
}}
"""

        try:
            # Define schema for vulnerability analysis
            vuln_schema = {
                "type": "object",
                "properties": {
                    "vulnerabilities": {"type": "array"},
                    "interesting_findings": {"type": "array"}
                },
                "required": ["vulnerabilities"]
            }

            response = self.llm.chat_json(
                system_prompt="You are a security analyst. Respond with valid JSON only.",
                messages=[{"role": "user", "content": prompt}],
                json_schema=vuln_schema,
                temperature=0.2
            )
            return response
        except Exception as e:
            return {"error": str(e)}

    # ─────────────────────────────────────────────────────────────────
    # Script execution — write and run code in ANY language (pod is the sandbox)
    # ─────────────────────────────────────────────────────────────────

    # Language detection: extension → (interpreter_cmd, needs_compile)
    _LANG_MAP = {
        ".py": (["python3"], False),
        ".go": (["go", "run"], False),
        ".sh": (["bash"], False),
        ".rb": (["ruby"], False),
        ".pl": (["perl"], False),
        ".js": (["node"], False),
        ".c": (None, True),   # Needs gcc compilation
        ".cpp": (None, True), # Needs g++ compilation
    }

    async def _execute_script(self, filename: str, params: Dict) -> Dict:
        """Write and execute a script in any supported language.

        Supports: Python (.py), Go (.go), C (.c/.cpp), Bash (.sh),
                  Ruby (.rb), Perl (.pl), JavaScript (.js)

        No restrictions — the K8s pod IS the sandbox. Agents can:
        - Import any module, call any system function
        - Write padding oracle scripts, race condition exploits, crypto attacks
        - Compile C/C++ exploits with gcc/g++
        - Use Go for concurrent fuzzing
        - Chain HTTP requests with session state

        Args:
            filename: Script filename with extension (e.g. exploit.py, fuzz.go, brute.c)
            params: Must contain 'code' key with source code.
                    Optional: 'timeout' (default 120s, max 600s), 'args' (command line args)
        """
        import re

        code = params.get("code", "")

        # Check for exploit chain script templates (Phase 5)
        if not code:
            try:
                from apps.unified_agent.script_templates import SCRIPT_TEMPLATES
                template = SCRIPT_TEMPLATES.get(filename)
                if template:
                    code = template["template"]
                    for param_name in template.get("parameters", []):
                        placeholder = param_name.upper()
                        value = params.get(param_name, "")
                        if not value:
                            defaults = template.get("defaults", {})
                            value = defaults.get(param_name, "")
                        if value:
                            if isinstance(value, (dict, list)):
                                code = code.replace(placeholder, repr(value))
                            else:
                                code = code.replace(placeholder, str(value))
                    filename = f"{filename}.py"
                    logger.info("Loaded script template '%s', substituted %d params",
                                template.get("name", filename),
                                len(template.get("parameters", [])))
            except ImportError:
                pass

        if not code:
            return {"error": "params.code is required — provide the source code to execute"}

        timeout = min(int(params.get("timeout", 120)), 600)  # 10 min cap
        script_args = params.get("args", [])
        if isinstance(script_args, str):
            script_args = script_args.split()

        # Scope check any URLs in the code (only safety boundary)
        urls_in_code = re.findall(r'https?://[^\s\'"\\)]+', code)
        for url in urls_in_code:
            if not self._is_target_in_scope(url):
                logger.warning("Script blocked — contains out-of-scope URL: %s", url)
                return {"error": f"Script blocked: out-of-scope URL '{url}'"}

        # Write script to workspace
        work_dir = f"/work/runs/{self.run_id}/scripts"
        os.makedirs(work_dir, exist_ok=True)

        # Sanitize filename and detect language
        safe_filename = re.sub(r'[^a-zA-Z0-9_\-.]', '_', filename or "exploit")
        ext = os.path.splitext(safe_filename)[1].lower()
        if not ext:
            safe_filename += ".py"
            ext = ".py"
        script_path = os.path.join(work_dir, safe_filename)

        # Write the script
        with open(script_path, "w") as f:
            f.write(code)
        if ext == ".sh":
            os.chmod(script_path, 0o755)

        logger.info("Script written: %s (%d bytes, lang=%s), executing with timeout=%ds",
                    script_path, len(code), ext, timeout)

        # Determine execution command based on language
        lang_info = self._LANG_MAP.get(ext, (["python3"], False))
        interpreter, needs_compile = lang_info

        try:
            # Compilation step for C/C++
            if needs_compile:
                compiler = "g++" if ext == ".cpp" else "gcc"
                binary_path = script_path.rsplit(".", 1)[0]
                compile_cmd = [compiler, "-o", binary_path, script_path,
                              "-lm", "-lpthread", "-lssl", "-lcrypto"]
                logger.info("Compiling: %s", " ".join(compile_cmd))

                compile_proc = await asyncio.create_subprocess_exec(
                    *compile_cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=work_dir,
                )
                compile_out, compile_err = await asyncio.wait_for(
                    compile_proc.communicate(), timeout=60
                )
                if compile_proc.returncode != 0:
                    return {
                        "success": False,
                        "exit_code": compile_proc.returncode,
                        "stdout": "",
                        "stderr": f"Compilation failed:\n{compile_err.decode('utf-8', errors='replace')[:10000]}",
                        "script_path": script_path,
                    }
                cmd = [binary_path] + [str(a) for a in script_args]
            else:
                cmd = interpreter + [script_path] + [str(a) for a in script_args]

            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=work_dir,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )

            try:
                stdout_data, stderr_data = await asyncio.wait_for(
                    proc.communicate(), timeout=timeout
                )
                stdout_text = stdout_data.decode("utf-8", errors="replace")[:100000]
                stderr_text = stderr_data.decode("utf-8", errors="replace")[:20000]
                exit_code = proc.returncode
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                stdout_text = "Script timed out after {}s".format(timeout)
                stderr_text = ""
                exit_code = -1

            logger.info("Script %s completed: exit=%d, stdout=%d chars, stderr=%d chars",
                       safe_filename, exit_code, len(stdout_text), len(stderr_text))

            # Extract any findings from script output
            findings = self._extract_findings_from_script_output(stdout_text)
            for finding in findings:
                await self._persist_finding_to_api(finding)

            return {
                "success": exit_code == 0,
                "exit_code": exit_code,
                "stdout": stdout_text,
                "stderr": stderr_text,
                "script_path": script_path,
                "findings": [f.get("title", "") for f in findings],
            }

        except Exception as e:
            logger.error("Script execution error: %s", e)
            return {"error": str(e), "script_path": script_path}

    def _extract_findings_from_script_output(self, stdout: str) -> List[Dict]:
        """Extract structured findings from script stdout.

        Scripts can output findings in a simple format:
        FINDING: title | severity | description
        FLAG: <flag_value>
        """
        findings = []
        for line in stdout.split("\n"):
            line = line.strip()
            if line.startswith("FINDING:"):
                parts = line[8:].split("|", 2)
                if len(parts) >= 2:
                    findings.append({
                        "title": parts[0].strip(),
                        "severity": parts[1].strip().lower() if len(parts) > 1 else "medium",
                        "description": parts[2].strip() if len(parts) > 2 else parts[0].strip(),
                        "evidence": line,
                    })
            elif line.startswith("FLAG:") or "flag{" in line.lower() or "FLAG{" in line:
                findings.append({
                    "title": f"Flag captured: {line[:100]}",
                    "severity": "critical",
                    "description": f"Script captured flag: {line}",
                    "evidence": line,
                })
        return findings

    # ─────────────────────────────────────────────────────────────────
    # HTTP request — programmatic HTTP without browser overhead
    # ─────────────────────────────────────────────────────────────────

    # =========================================================================
    # SUB-AGENT SPAWNING (v67 — hierarchical agent architecture)
    # =========================================================================

    async def _execute_spawn_specialist(self, subspecialty_name: str, params: Dict) -> Dict:
        """Spawn a focused sub-agent for deep-dive work.

        Sub-agents are short-lived (5-10 min), focused agents that:
        - Run a specific verification protocol or deep-dive task
        - Report results back via Redis Streams
        - Cannot spawn further sub-agents (no recursion)

        Args:
            subspecialty_name: The sub-specialty to spawn (e.g., "sqli_differential_verifier")
            params: Context for the sub-agent (finding data, URLs, etc.)
                - await_result: If True, block until sub-agent completes (for validators)
        """
        import json as _json
        from uuid import uuid4

        # Sub-agent recursion: capped at MAX_AGENT_DEPTH (default 3) to
        # prevent runaway forests while still letting sub-sub-agents
        # tackle deeper specializations — Devin/Manus-style. Each spawn
        # increments AGENT_DEPTH in the child's env so subsequent
        # spawns see their own depth, not the root's. Anna 2026-05-10:
        # "depth-1 cap is the thing blocking SOTA — lift it."
        current_depth = int(os.getenv("AGENT_DEPTH", "0") or "0")
        max_depth = int(os.getenv("MAX_AGENT_DEPTH", "3") or "3")
        if current_depth >= max_depth:
            return {
                "error": f"Max agent depth ({max_depth}) reached — cannot spawn deeper",
                "recursion_blocked": True,
                "depth": current_depth,
                "max_depth": max_depth,
            }

        from apps.unified_agent.subspecialties import SUBSPECIALTY_REGISTRY
        from apps.unified_agent.spawn_config import SpawnBudget

        spec = SUBSPECIALTY_REGISTRY.get(subspecialty_name)
        if not spec:
            return {"error": f"Unknown subspecialty: {subspecialty_name}"}

        # Check if this parent is allowed to spawn this subspecialty
        specialty_name = os.getenv("AGENT_SPECIALTY", self.specialty_name)
        if specialty_name not in spec.parent_specialties:
            return {"error": f"{specialty_name} cannot spawn {subspecialty_name}"}

        # Budget check via Redis
        budget = SpawnBudget.from_env()
        r = getattr(self, "_redis_client", None)
        if not r and hasattr(self, "discovery_queue") and self.discovery_queue:
            r = getattr(self.discovery_queue, "redis", None)
        if not r:
            redis_url = os.getenv("REDIS_URL", "")
            if redis_url:
                try:
                    import redis
                    r = redis.Redis.from_url(redis_url, decode_responses=True)
                except Exception:
                    pass

        if r:
            try:
                run_total = int(r.get(f"sub_budget:{self.run_id}:total_spawned") or 0)
                if run_total >= budget.max_sub_agents_per_run:
                    return {"error": "Run sub-agent budget exhausted", "budget_exhausted": True}

                parent_count = int(r.get(f"sub_budget:{self.run_id}:parent:{self.agent_id}:spawned") or 0)
                if parent_count >= budget.max_sub_agents_per_parent:
                    return {"error": "Parent sub-agent budget exhausted", "budget_exhausted": True}

                active = int(r.get(f"sub_budget:{self.run_id}:active_count") or 0)
                if active >= budget.max_concurrent_sub_agents:
                    return {"error": "Max concurrent sub-agents reached", "try_later": True}
            except Exception as e:
                logger.warning("Budget check failed: %s — proceeding anyway", e)

        # Generate sub-agent ID and build context
        sub_agent_id = f"sub-{self.agent_id[:8]}-{uuid4().hex[:6]}"
        context = {
            "parent_agent_id": self.agent_id,
            "parent_specialty": specialty_name,
            "subspecialty": subspecialty_name,
            "scope": self.scope,
            "timeout_minutes": spec.timeout_minutes,
        }
        # Merge in caller-provided params (finding data, URLs, etc.)
        for key in ("finding", "affected_url", "target_url", "vulnerable_param",
                     "xss_payload", "payload", "attack_payload", "redirect_param",
                     "sqli_type", "jwt_token", "waf_product", "blocked_payloads",
                     "exploit_evidence", "description", "sensitive_fields"):
            if key in params:
                context[key] = params[key]

        # Increment budget counters
        if r:
            try:
                r.incr(f"sub_budget:{self.run_id}:total_spawned")
                r.incr(f"sub_budget:{self.run_id}:active_count")
                r.incr(f"sub_budget:{self.run_id}:parent:{self.agent_id}:spawned")
            except Exception as e:
                logger.warning("Budget increment failed: %s", e)

        # Launch K8s pod
        try:
            from apps.agentic_orchestrator.k8s_jobs import launch_subspecialist_pod

            namespace = os.getenv("AGENT_NAMESPACE", "vext-runs")
            image = os.getenv("AGENT_IMAGE", os.getenv("ORCHESTRATOR_IMAGE", ""))
            parent_env = {k: v for k, v in os.environ.items()
                          if k.startswith(("RUN_", "REDIS_", "CONTROL_", "INTERNAL_",
                                           "OPENAI_", "BEDROCK_", "VEXT_LLM_", "PLANNER_",
                                           "AWS_", "LOG_", "STOA_", "MAX_AGENT_"))}
            parent_env["RUN_ID"] = self.run_id
            # Pass depth so the child knows where it sits in the tree.
            # The child reads AGENT_DEPTH on its own spawn_specialist
            # call and the cap fires at MAX_AGENT_DEPTH.
            parent_env["AGENT_DEPTH"] = str(current_depth + 1)

            launch_subspecialist_pod(
                run_id=self.run_id,
                sub_agent_id=sub_agent_id,
                namespace=namespace,
                image=image,
                subspecialty=subspecialty_name,
                context=context,
                parent_env=parent_env,
                parent_agent_id=self.agent_id,
                timeout_minutes=spec.timeout_minutes,
                resource_tier=spec.resource_tier,
            )
            logger.info("Spawned sub-agent %s (subspecialty=%s)", sub_agent_id, subspecialty_name)
        except Exception as e:
            logger.error("Failed to spawn sub-agent: %s", e)
            # Roll back budget counters
            if r:
                try:
                    r.decr(f"sub_budget:{self.run_id}:total_spawned")
                    r.decr(f"sub_budget:{self.run_id}:active_count")
                    r.decr(f"sub_budget:{self.run_id}:parent:{self.agent_id}:spawned")
                except Exception:
                    pass
            return {"error": f"Failed to spawn sub-agent: {e}"}

        # If caller wants to await result
        if params.get("await_result"):
            return await self._await_sub_agent_result(sub_agent_id, timeout_sec=spec.timeout_minutes * 60)

        return {"success": True, "sub_agent_id": sub_agent_id, "subspecialty": subspecialty_name}

    async def _await_sub_agent_result(self, sub_agent_id: str, timeout_sec: int = 600) -> Dict:
        """Wait for a sub-agent to complete and return its result."""
        import json as _json

        redis_url = os.getenv("REDIS_URL", "")
        if not redis_url:
            return {"error": "No Redis URL — cannot await sub-agent result"}

        try:
            import redis
            r = redis.Redis.from_url(redis_url, decode_responses=True)
        except Exception as e:
            return {"error": f"Redis connection failed: {e}"}

        stream_key = f"sub:{self.run_id}:{sub_agent_id}"
        start = asyncio.get_event_loop().time()
        last_id = "0"

        while (asyncio.get_event_loop().time() - start) < timeout_sec:
            try:
                entries = r.xread({stream_key: last_id}, count=10, block=5000)
                for _, messages in entries:
                    for msg_id, fields in messages:
                        last_id = msg_id
                        msg_type = fields.get("type", "")
                        if msg_type == "RESULT":
                            data = _json.loads(fields.get("data", "{}"))
                            logger.info("Sub-agent %s completed: verdict=%s",
                                        sub_agent_id, data.get("verdict", "N/A"))
                            return {"success": True, "result": data, "sub_agent_id": sub_agent_id}
                        elif msg_type == "ERROR":
                            return {"success": False, "error": fields.get("data", ""),
                                    "sub_agent_id": sub_agent_id}
            except Exception as e:
                logger.debug("Redis xread error: %s", e)
            await asyncio.sleep(3)

        return {"success": False, "error": "timeout", "sub_agent_id": sub_agent_id}

    # ──────────────────────────────────────────────────────────────────
    # Peer-to-peer agent delegation (ADK v1)
    # ──────────────────────────────────────────────────────────────────
    #
    # `_execute_delegate_to_peer` — different from spawn_specialist
    # (which spawns a CHILD of self). This sends a task to any OTHER
    # agent in the same run by specialty. The peer answers via Redis
    # streams. Combined with depth-3 recursion, this turns the agent
    # fleet into a true distributed mesh — agents ask each other for
    # help instead of asking the human.
    #
    # Anna 2026-05-10: "I want agent-to-agent delegation, not just
    # parent→child spawn. THIS IS WHAT MAKES IT SOTA."

    async def _execute_delegate_to_peer(self, peer_specialty: str, task: str, params: Dict) -> Dict:
        """Delegate a task to a peer agent (same run, different specialty).

        Returns the peer's response. Times out at 5 minutes by default.

        Args:
            peer_specialty: The specialty of the peer to ask (e.g.,
                "XSS_SPECIALIST", "AUTH_LOGIN", "INJECTION").
            task: One-sentence description of what you want the peer
                to do. Keep it specific.
            params: Optional context dict — finding, URL, payload, etc.
                - await_result: bool (default True) — block for response
                - timeout_sec: int (default 300)
        """
        import json as _json
        from uuid import uuid4

        redis_url = os.getenv("REDIS_URL", "")
        if not redis_url:
            return {"error": "No Redis URL — cannot delegate to peer"}

        try:
            import redis
            r = redis.Redis.from_url(redis_url, decode_responses=True)
        except Exception as e:
            return {"error": f"Redis connection failed: {e}"}

        request_id = f"peer-req-{uuid4().hex[:8]}"
        peer_inbox = f"peer:{self.run_id}:{peer_specialty.upper()}:inbox"
        my_reply_stream = f"peer:{self.run_id}:reply:{request_id}"

        # Post the task to the peer's inbox. ANY agent of that
        # specialty in this run will pick it up — round-robin style.
        try:
            r.xadd(peer_inbox, {
                "type": "TASK",
                "from_agent_id": self.agent_id,
                "from_specialty": self.specialty_name,
                "request_id": request_id,
                "reply_stream": my_reply_stream,
                "task": task,
                "params": _json.dumps(params, default=str),
                "ts": str(int(asyncio.get_event_loop().time() * 1000)),
            })
            r.expire(peer_inbox, 3600)
            logger.info("Delegated to peer %s — request %s", peer_specialty, request_id)
        except Exception as e:
            return {"error": f"Failed to post to peer inbox: {e}"}

        if not params.get("await_result", True):
            return {"success": True, "request_id": request_id, "fire_and_forget": True}

        timeout_sec = int(params.get("timeout_sec", 300))
        start = asyncio.get_event_loop().time()
        last_id = "0"
        while (asyncio.get_event_loop().time() - start) < timeout_sec:
            try:
                entries = r.xread({my_reply_stream: last_id}, count=10, block=5000)
                for _, messages in entries:
                    for msg_id, fields in messages:
                        last_id = msg_id
                        if fields.get("type") == "REPLY":
                            data = _json.loads(fields.get("data", "{}"))
                            return {"success": True, "reply": data, "from_specialty": peer_specialty}
                        if fields.get("type") == "ERROR":
                            return {"success": False, "error": fields.get("data", ""), "peer": peer_specialty}
            except Exception as e:
                logger.debug("Redis xread error (peer reply): %s", e)
            await asyncio.sleep(2)

        return {"success": False, "error": "peer timeout", "peer": peer_specialty, "request_id": request_id}

    # ──────────────────────────────────────────────────────────────────
    # Stoa cap invocation (ADK v1)
    # ──────────────────────────────────────────────────────────────────
    #
    # The Stoa cap protocol gives every agent a universal SaaS tool
    # layer without bespoke integrations. `_execute_stoa_call` POSTs
    # to /v1/cap on tryvext.com (the Stoa edge). Every registered cap
    # (Slack, Stripe, GitHub, Resend, ...) becomes callable. Signed
    # receipts come back with the response for audit-quality trails.
    #
    # Anna 2026-05-10: "agents that consume Stoa-compliant SaaS as
    # their tool layer." This wires it.

    async def _execute_stoa_call(self, cap: str, input_data: Dict) -> Dict:
        """Call a Stoa-registered capability by URN.

        Args:
            cap: The cap URN, e.g. "urn:stoa:cap:slack.chat.postMessage@1.0.0".
            input_data: Cap-specific input (see the cap's spec for shape).
        """
        import aiohttp
        if not isinstance(cap, str) or not cap.startswith("urn:stoa:cap:"):
            return {"error": f"Invalid cap URN: {cap}"}

        base = os.getenv("STOA_BASE_URL", "https://tryvext.com")
        envelope = {"stoa": "1", "cap": cap, "input": input_data}

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{base}/v1/cap",
                    json=envelope,
                    timeout=aiohttp.ClientTimeout(total=20),
                ) as resp:
                    body = await resp.json()
        except asyncio.TimeoutError:
            return {"error": f"Stoa cap timeout (20s)", "cap": cap}
        except Exception as e:
            return {"error": f"Stoa cap network error: {e}", "cap": cap}

        # Stoa returns envelopes shaped {stoa: "1", status: "ok"|"error", ...}
        if body.get("status") == "error":
            return {
                "error": body.get("error", {}).get("message", "unknown Stoa error"),
                "code": body.get("error", {}).get("code"),
                "remediation": body.get("error", {}).get("remediation"),
                "cap": cap,
            }
        return {
            "success": True,
            "output": body.get("output"),
            "cost_cents": body.get("cost_cents"),
            "side_effects": body.get("side_effects"),
            "receipt": body.get("receipt"),
            "cap": cap,
        }

    # ──────────────────────────────────────────────────────────────────
    # Computer Use primitive (ADK v1)
    # ──────────────────────────────────────────────────────────────────
    #
    # Anthropic-style "see screen, click anywhere" primitive. Backed by
    # the existing Playwright browser session for now — vision + click
    # coords work on web. The same action set extends to a Xvfb-backed
    # virtual display when running on Kali pods (already deployed),
    # enabling click-into-native-apps without a separate driver.
    #
    # Action enum mirrors Anthropic's computer_use_20241022 spec so
    # any model trained on that tool format can drive ours.

    async def _execute_computer_use(self, action: str, params: Dict) -> Dict:
        """Anthropic-compatible Computer Use action.

        Args:
            action: One of:
                screenshot | click | double_click | right_click |
                middle_click | type | key | scroll | mouse_move |
                left_mouse_down | left_mouse_up | hold_key | wait |
                cursor_position
            params: Action-specific args:
                - click family:   {"coordinate": [x, y]}
                - type:           {"text": "..."}
                - key:            {"text": "Return"} or "ctrl+a"
                - scroll:         {"coordinate": [x, y], "direction": "down|up|left|right", "amount": 3}
                - mouse_move:     {"coordinate": [x, y]}
                - hold_key:       {"text": "shift", "duration": 1.5}
                - wait:           {"duration": 2.0}
        """
        # Reuse the existing Playwright browser_loop session — it owns
        # the page lifecycle, viewport sizing, and screenshot mech.
        browser = getattr(self, "browser_loop", None) or getattr(self, "_browser_loop", None)
        if not browser:
            return {"error": "Computer Use requires an active browser session — start a browser tool first"}

        try:
            page = browser.page
        except AttributeError:
            return {"error": "Browser loop has no page handle yet"}

        coord = params.get("coordinate")
        text = params.get("text")
        try:
            if action == "screenshot":
                # Returns a base64 PNG so the model can SEE the screen.
                buf = await page.screenshot(type="png")
                import base64
                return {"success": True, "type": "image/png", "data_b64": base64.b64encode(buf).decode("ascii")}

            if action in ("click", "double_click", "right_click", "middle_click", "left_mouse_down", "left_mouse_up", "mouse_move"):
                if not isinstance(coord, (list, tuple)) or len(coord) != 2:
                    return {"error": f"{action} requires coordinate=[x, y]"}
                x, y = int(coord[0]), int(coord[1])
                if action == "mouse_move":
                    await page.mouse.move(x, y)
                elif action == "click":
                    await page.mouse.click(x, y)
                elif action == "double_click":
                    await page.mouse.dblclick(x, y)
                elif action == "right_click":
                    await page.mouse.click(x, y, button="right")
                elif action == "middle_click":
                    await page.mouse.click(x, y, button="middle")
                elif action == "left_mouse_down":
                    await page.mouse.move(x, y)
                    await page.mouse.down()
                elif action == "left_mouse_up":
                    await page.mouse.move(x, y)
                    await page.mouse.up()
                return {"success": True, "action": action, "coordinate": [x, y]}

            if action == "type":
                if not isinstance(text, str):
                    return {"error": "type requires text=<string>"}
                await page.keyboard.type(text, delay=15)
                return {"success": True, "typed": len(text)}

            if action == "key":
                if not isinstance(text, str):
                    return {"error": "key requires text=<keyspec>"}
                # Playwright accepts e.g. 'Control+A', 'Enter', 'Tab'.
                await page.keyboard.press(text.replace("ctrl", "Control").replace("cmd", "Meta"))
                return {"success": True, "key": text}

            if action == "scroll":
                if not isinstance(coord, (list, tuple)) or len(coord) != 2:
                    return {"error": "scroll requires coordinate=[x, y]"}
                x, y = int(coord[0]), int(coord[1])
                direction = params.get("direction", "down")
                amount = int(params.get("amount", 3))
                dx, dy = 0, 0
                pixel = 80
                if direction == "down": dy = pixel * amount
                elif direction == "up": dy = -pixel * amount
                elif direction == "right": dx = pixel * amount
                elif direction == "left": dx = -pixel * amount
                await page.mouse.move(x, y)
                await page.mouse.wheel(dx, dy)
                return {"success": True, "scrolled": [dx, dy]}

            if action == "hold_key":
                if not isinstance(text, str):
                    return {"error": "hold_key requires text=<keyspec>"}
                duration = float(params.get("duration", 1.0))
                await page.keyboard.down(text)
                await asyncio.sleep(duration)
                await page.keyboard.up(text)
                return {"success": True, "held": text, "duration": duration}

            if action == "wait":
                duration = float(params.get("duration", 1.0))
                await asyncio.sleep(duration)
                return {"success": True, "waited": duration}

            if action == "cursor_position":
                # Playwright doesn't expose true OS cursor — return
                # last known mouse position from the page.
                return {"success": True, "coordinate": [0, 0], "note": "Playwright reports relative to viewport only"}

            return {"error": f"Unknown computer_use action: {action}"}
        except Exception as e:
            return {"error": f"Computer Use failure: {e}", "action": action}

    async def _execute_http_request(self, url: str, params: Dict) -> Dict:
        """Execute a programmatic HTTP request.

        Much faster than browser navigation — use for:
        - Checking response headers/status codes
        - Testing error messages (padding oracle detection)
        - Sending crafted payloads (injection testing)
        - Cookie manipulation
        - API endpoint probing

        Args:
            url: Target URL (must be in scope)
            params: method, headers, body, cookies, follow_redirects, timeout
        """
        import httpx

        if not url or not url.startswith("http"):
            return {"error": "target must be a valid URL starting with http(s)://"}

        if not self._is_target_in_scope(url):
            scope_domains = self._get_scope_domains()
            scope_hint = ", ".join(scope_domains[:5]) if scope_domains else "unknown"
            return {"error": f"Out of scope: {url}. ALLOWED domains: [{scope_hint}]. Use these instead."}

        method = params.get("method", "GET").upper()
        headers = params.get("headers", {})
        body = params.get("body", params.get("data", None))
        cookies = params.get("cookies", {})
        follow_redirects = params.get("follow_redirects", True)
        timeout = min(float(params.get("timeout", 30)), 60)

        # Ensure headers is a dict
        if isinstance(headers, str):
            try:
                headers = json.loads(headers)
            except (json.JSONDecodeError, TypeError):
                headers = {}

        # httpx requires content as str/bytes — serialize dict bodies to JSON
        if isinstance(body, dict):
            body = json.dumps(body)
            if "content-type" not in {k.lower() for k in (headers or {})}:
                headers["Content-Type"] = "application/json"

        logger.info("HTTP %s %s (headers=%d, body=%s)",
                    method, url, len(headers), f"{len(body)} bytes" if body else "none")

        try:
            # v52d: Decode %2F → / in URL path for path traversal testing.
            # Some LLMs generate %2F-encoded traversal paths (..%2F..%2F)
            # which servers reject as 400.  Decode so literal ../ reaches wire.
            parsed_url = urlparse(url)
            from urllib.parse import unquote as _unquote_path
            decoded_path = _unquote_path(parsed_url.path)
            if decoded_path != parsed_url.path:
                url = parsed_url._replace(path=decoded_path).geturl()
                parsed_url = urlparse(url)
                logger.info("v52d path decode: %s", decoded_path[:120])

            content_bytes = body.encode() if isinstance(body, str) else body

            if ".." in (parsed_url.path or ""):
                # ── Path traversal mode: use stdlib http.client ──────────
                # httpx normalizes ../ per RFC 3986 (even with copy_with(raw_path=...)),
                # collapsing /a/../../etc/passwd → /etc/passwd before sending.
                # http.client sends the path byte-for-byte with zero normalization.
                import http.client as _http

                raw_target = parsed_url.path
                if parsed_url.query:
                    raw_target += "?" + parsed_url.query

                port = parsed_url.port or (443 if parsed_url.scheme == "https" else 80)
                if parsed_url.scheme == "https":
                    import ssl
                    ctx = ssl.create_default_context()
                    ctx.check_hostname = False
                    ctx.verify_mode = ssl.CERT_NONE
                    conn = _http.HTTPSConnection(parsed_url.hostname, port, timeout=timeout, context=ctx)
                else:
                    conn = _http.HTTPConnection(parsed_url.hostname, port, timeout=timeout)

                try:
                    req_headers = dict(headers) if headers else {}
                    if cookies:
                        cookie_str = "; ".join(f"{k}={v}" for k, v in cookies.items())
                        req_headers["Cookie"] = cookie_str
                    req_headers.setdefault("Host", parsed_url.hostname)
                    req_headers.setdefault("User-Agent", "Mozilla/5.0")

                    conn.request(method, raw_target, body=content_bytes, headers=req_headers)
                    raw_resp = conn.getresponse()
                    resp_body = raw_resp.read().decode("utf-8", errors="replace")
                    resp_headers = dict(raw_resp.getheaders())

                    logger.info("http.client raw-path traversal: %s -> %d (%d bytes)",
                                raw_target[:120], raw_resp.status, len(resp_body))

                    response_text = resp_body[:20000]
                    result = {
                        "success": True,
                        "status_code": raw_resp.status,
                        "headers": resp_headers,
                        "body": response_text,
                        "body_length": len(resp_body),
                        "url": url,
                        "elapsed_ms": 0,
                    }
                finally:
                    conn.close()

                # Auto-retry with deeper paths / alternate endpoints on failure
                if result["status_code"] in (400, 403, 404, 500) and self._api_schema:
                    _cur_depth = raw_target.count("../")
                    if _cur_depth < 6:
                        _cur_base = raw_target.split("..")[0].rstrip("/")
                        _path_endpoints = []
                        for _aep in self._api_schema.get("endpoints", []):
                            for _ap in _aep.get("params", []):
                                if _ap.get("in") == "path":
                                    _base = _aep["path"].split("{")[0].rstrip("/")
                                    if _base and _base != _cur_base and _base not in _path_endpoints:
                                        _path_endpoints.append(_base)
                                    break
                        _deeper = "../" * (_cur_depth + 2) + "etc/passwd"
                        _retry_targets = []
                        # Retry same base with deeper depth
                        _retry_targets.append(f"{_cur_base}/{_deeper}")
                        # Retry alternate endpoints
                        for _alt in _path_endpoints[:3]:
                            _retry_targets.append(f"{_alt}/{_deeper}")
                        for _rt in _retry_targets:
                            try:
                                _rport = parsed_url.port or (443 if parsed_url.scheme == "https" else 80)
                                if parsed_url.scheme == "https":
                                    import ssl as _ssl2
                                    _ctx2 = _ssl2.create_default_context()
                                    _ctx2.check_hostname = False
                                    _ctx2.verify_mode = _ssl2.CERT_NONE
                                    _rc = _http.HTTPSConnection(parsed_url.hostname, _rport, timeout=timeout, context=_ctx2)
                                else:
                                    _rc = _http.HTTPConnection(parsed_url.hostname, _rport, timeout=timeout)
                                try:
                                    _rc.request(method, _rt, body=content_bytes, headers=req_headers)
                                    _rr = _rc.getresponse()
                                    _rb = _rr.read().decode("utf-8", errors="replace")
                                    logger.info("http.client auto-retry traversal: %s -> %d (%d bytes)",
                                                _rt[:120], _rr.status, len(_rb))
                                    if _rr.status == 200:
                                        # Override result with successful attempt
                                        result = {
                                            "success": True,
                                            "status_code": _rr.status,
                                            "headers": dict(_rr.getheaders()),
                                            "body": _rb[:20000],
                                            "body_length": len(_rb),
                                            "url": f"{parsed_url.scheme}://{parsed_url.hostname}:{_rport}{_rt}",
                                            "elapsed_ms": 0,
                                        }
                                        response_text = _rb[:20000]
                                        url = result["url"]
                                        break
                                finally:
                                    _rc.close()
                            except Exception as _re:
                                logger.debug("Auto-retry traversal failed for %s: %s", _rt[:80], _re)

            else:
                # ── Normal mode: use httpx ────────────────────────────────
                proxy_url = None
                if not self._is_internal_k8s_target(url):
                    proxy_url = os.getenv("BRIGHTDATA_PROXY_URL") or os.getenv("HTTP_PROXY")

                async with httpx.AsyncClient(
                    timeout=timeout,
                    follow_redirects=follow_redirects,
                    verify=False,
                    proxy=proxy_url,
                ) as client:
                    response = await client.request(
                        method=method, url=url, headers=headers,
                        content=content_bytes, cookies=cookies,
                    )

                response_text = response.text[:20000] if response.text else ""
                result = {
                    "success": True,
                    "status_code": response.status_code,
                    "headers": dict(response.headers),
                    "body": response_text,
                    "body_length": len(response.text) if response.text else 0,
                    "url": str(response.url),
                    "elapsed_ms": int(response.elapsed.total_seconds() * 1000) if hasattr(response, 'elapsed') else 0,
                }

            # ── Auto-detect interesting patterns (both paths) ─────────
            if result["status_code"] >= 500:
                result["note"] = "Server error — check for stack traces or debug info in body"
            elif "PaddingException" in response_text or "padding" in response_text.lower():
                result["note"] = "PADDING ORACLE DETECTED — error message reveals padding validation"
            elif "stack trace" in response_text.lower() or "traceback" in response_text.lower():
                result["note"] = "Stack trace / traceback in response — information disclosure"

            # Auto-detect path traversal success: if URL contained ".." and
            # response has filesystem content indicators, create a finding.
            if result["status_code"] == 200 and ".." in url:
                _traversal_indicators = (
                    "root:x:0:0:",           # /etc/passwd
                    "[boot loader]",          # win.ini
                    "; for 16-bit app",       # win.ini
                    "\\WINDOWS\\system32",    # Windows path
                )
                body_snippet = response_text[:4000]
                for indicator in _traversal_indicators:
                    if indicator in body_snippet:
                        logger.warning(
                            "EXPLOIT DETECTED: path traversal success — indicator '%s' in response from %s",
                            indicator[:30], url[:120],
                        )
                        result.setdefault("findings", []).append({
                            "title": f"Path Traversal — {urlparse(url).path}",
                            "type": "path_traversal",
                            "severity": "high",
                            "url": url,
                            "evidence": body_snippet[:2000],
                        })
                        result["note"] = f"EXPLOIT: Path traversal confirmed (indicator: {indicator[:30]})"
                        break

            logger.info("HTTP %s %s -> %d (%d bytes, %dms)",
                       method, url, result["status_code"], result["body_length"],
                       result.get("elapsed_ms", 0))

            return result

        except httpx.TimeoutException:
            return {"error": f"HTTP request timed out after {timeout}s", "url": url}
        except Exception as e:
            logger.warning("HTTP request failed: %s %s -> %s", method, url, e)
            return {"error": str(e), "url": url}

    # ─────────────────────────────────────────────────────────────────
    # File operations — read/write files in agent workspace
    # ─────────────────────────────────────────────────────────────────

    async def _execute_write_file(self, filename: str, params: Dict) -> Dict:
        """Write a file to the agent workspace.

        Use for saving payloads, wordlists, configs, intermediate data,
        or any artifact the agent needs to persist across actions.
        """
        import re
        content = params.get("content", params.get("code", params.get("data", "")))
        if not content:
            return {"error": "params.content is required — provide the file content"}

        work_dir = f"/work/runs/{self.run_id}/files"
        os.makedirs(work_dir, exist_ok=True)

        safe_name = re.sub(r'[^a-zA-Z0-9_\-./]', '_', filename or "output.txt")
        # Prevent path traversal
        safe_name = safe_name.lstrip("/").replace("../", "")
        path = os.path.join(work_dir, safe_name)
        os.makedirs(os.path.dirname(path), exist_ok=True)

        with open(path, "w") as f:
            f.write(content)

        logger.info("File written: %s (%d bytes)", path, len(content))
        return {"success": True, "path": path, "size": len(content)}

    async def _execute_read_file(self, filepath: str, params: Dict) -> Dict:
        """Read a file from the agent workspace.

        Use for reading downloaded files, script outputs, saved payloads,
        or any artifact produced by previous actions.
        """
        work_dir = f"/work/runs/{self.run_id}"
        # Allow reading from workspace or absolute paths within /work/
        if not filepath.startswith("/work/"):
            filepath = os.path.join(work_dir, "files", filepath)

        if not os.path.exists(filepath):
            return {"error": f"File not found: {filepath}"}

        try:
            with open(filepath, "r", errors="replace") as f:
                content = f.read(100000)  # 100KB cap
        except IsADirectoryError:
            entries = os.listdir(filepath)
            return {"success": True, "type": "directory", "entries": entries[:200]}

        logger.info("File read: %s (%d bytes)", filepath, len(content))
        return {"success": True, "content": content, "path": filepath, "size": len(content)}

    # ─────────────────────────────────────────────────────────────────
    # Cross-agent sharing — broadcast scripts/payloads via Redis
    # ─────────────────────────────────────────────────────────────────

    async def _execute_share(self, target: str, params: Dict) -> Dict:
        """Share a script, payload, or discovery with all other agents in the swarm.

        Published to Redis Streams as 'shared_script' type. All agents subscribed
        to shared_script will receive it and can use/adapt the shared content.
        """
        data = params.get("data", params.get("content", params.get("code", "")))
        share_type = params.get("type", "shared_script")
        if not data:
            return {"error": "params.data is required — provide the content to share"}

        if self.discovery_queue and self.discovery_queue.available:
            success = self.discovery_queue.publish(share_type, {
                "name": target,
                "content": data[:50000],  # Cap at 50KB per share
                "author_agent": self.agent_id,
                "author_specialty": self.specialty_name,
                "description": params.get("description", ""),
            })
            if success:
                logger.info("Shared '%s' (%s, %d bytes) to swarm", target, share_type, len(data))
                return {"success": True, "shared_as": share_type, "name": target}
            return {"error": "Failed to publish to Redis"}

        return {"error": "Redis not available for cross-agent sharing"}

    # ─────────────────────────────────────────────────────────────────
    # Shell command — unrestricted shell execution (pod is the sandbox)
    # ─────────────────────────────────────────────────────────────────

    async def _execute_shell_command(self, command: str, params: Dict) -> Dict:
        """Execute a shell command with full access.

        No restrictions — the K8s pod IS the sandbox. Agents can:
        - Run any binary (curl, gcc, go, pip, apt, nmap, etc.)
        - Install packages (pip install, apt-get install, go get)
        - Compile code (gcc, go build)
        - Chain commands with pipes and redirects
        - Run custom binaries

        Args:
            command: Shell command string
            params: timeout (default 120s, max 600s)
        """
        if not command:
            return {"error": "target must be the shell command to execute"}

        timeout = min(int(params.get("timeout", 120)), 600)  # 10 min cap

        # Scope check any URLs in the command (only safety boundary)
        import re
        urls_in_cmd = re.findall(r'https?://[^\s\'"\\)]+', command)
        for url in urls_in_cmd:
            if not self._is_target_in_scope(url):
                return {"error": f"Command contains out-of-scope URL: {url}"}

        work_dir = f"/work/runs/{self.run_id}/scripts"
        os.makedirs(work_dir, exist_ok=True)

        logger.info("Shell: %s (timeout=%ds)", command[:200], timeout)

        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=work_dir,
            )

            try:
                stdout_data, stderr_data = await asyncio.wait_for(
                    proc.communicate(), timeout=timeout
                )
                stdout_text = stdout_data.decode("utf-8", errors="replace")[:100000]
                stderr_text = stderr_data.decode("utf-8", errors="replace")[:20000]
                exit_code = proc.returncode
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                stdout_text = f"Command timed out after {timeout}s"
                stderr_text = ""
                exit_code = -1

            logger.info("Shell completed: exit=%d, stdout=%d chars", exit_code, len(stdout_text))

            return {
                "success": exit_code == 0,
                "exit_code": exit_code,
                "stdout": stdout_text,
                "stderr": stderr_text,
                "command": command[:200],
            }

        except Exception as e:
            logger.error("Shell execution error: %s", e)
            return {"error": str(e), "command": command[:200]}

    async def _execute_research(self, query: str, params: Dict) -> Dict:
        """Search the web for vulnerability intelligence about a target."""
        if self.memory.has_researched(query):
            return {"success": True, "message": f"Already researched '{query}' — skipping"}

        topic = params.get("topic", "")
        try:
            result = await search_target_vulns(query, vuln_type=topic)
            self.memory.record_research(query, {
                "endpoints_found": result.extracted_endpoints,
                "vulns_found": result.extracted_vulns,
                "snippets": result.snippets,
            })
            # Store for prompt injection on next LLM call
            if result.snippets:
                self._research_results.append(result)

            logger.info("Research '%s': %d endpoints, %d vuln types, %d snippets",
                       query, len(result.extracted_endpoints), len(result.extracted_vulns), len(result.snippets))

            return {
                "success": True,
                "endpoints_found": result.extracted_endpoints,
                "vulns_found": result.extracted_vulns,
                "snippets": result.snippets[:3],
                "params_found": result.extracted_params,
            }
        except Exception as e:
            logger.warning("Research failed for '%s': %s", query, e)
            return {"error": str(e)}

    async def _execute_deploy(self, resource_type: str, params: Dict) -> Dict:
        """Deprecated: tools now run in-process via LocalExecutor."""
        return {"error": "Deploy action is deprecated. Use cli_tool instead."}

    def _update_memory(self, action: Dict, result: Dict):
        """Update memory based on action results."""
        action_type = action.get("action_type", "")
        target = action.get("target", "")
        params = action.get("params", {})

        # Map action types
        type_map = {
            "browser": ActionType.NAVIGATE,
            "cli_tool": ActionType.CLI_TOOL,
            "script": ActionType.CLI_TOOL,
            "http_request": ActionType.NAVIGATE,
            "shell": ActionType.CLI_TOOL,
            "analyze": ActionType.ANALYZE,
            "research": ActionType.RESEARCH,
        }

        # Record the action
        self.memory.record_action(
            action_type=type_map.get(action_type, ActionType.ANALYZE),
            target=target,
            params=params,
            result=result
        )

        # Extract discoveries from result
        if "urls" in result:
            for url in result["urls"]:
                self.memory.record_discovery("url", url)

        if "endpoints" in result:
            for endpoint in result["endpoints"]:
                self.memory.record_discovery("endpoint", endpoint)

        if "parameters" in result:
            for param in result["parameters"]:
                self.memory.record_discovery("parameter", param, {"url": target})
            # v60: Auto-create hypotheses for endpoints with discovered parameters
            if target and hasattr(self, '_hypothesis_tracker') and self._hypothesis_tracker:
                try:
                    for vc in ("sqli", "xss"):
                        if not self._hypothesis_tracker.find_by_target(vc, target):
                            self._hypothesis_tracker.create(vc, target)
                except Exception:
                    pass

        # Extract discoveries from CLI tool parsed output
        if "parsed_output" in result and isinstance(result["parsed_output"], list):
            for item in result["parsed_output"]:
                if isinstance(item, str):
                    if item.startswith("http"):
                        self.memory.record_discovery("url", item)
                    elif ":" in item and item.split(":")[0].replace(".", "").isdigit():
                        # IP:port format from port scans
                        self.memory.record_discovery("endpoint", item)

        # Extract browser findings
        if action_type == "browser" and "findings" in result:
            for f in result.get("findings", []):
                if isinstance(f, dict) and f.get("url"):
                    self.memory.record_discovery("endpoint", f["url"])

    def _validate_browser_finding(self, finding: Dict) -> tuple:
        """Validate a browser-reported finding for evidence quality.

        Returns (is_valid: bool, reason: str). Rejects findings that show
        hallucination patterns: missing required fields, placeholder URLs,
        empty evidence, or evidence that is clearly fabricated.
        """
        from apps.unified_agent.browser_prompts import HALLUCINATED_URL_PATTERNS

        # 1. Required fields check
        required = ["title", "type", "severity", "url", "evidence"]
        missing = [f for f in required if not finding.get(f)]
        if missing:
            return False, f"Missing required fields: {', '.join(missing)}"

        # 2. Reject hallucinated/placeholder URLs
        finding_url = finding.get("url", "")
        for pattern in HALLUCINATED_URL_PATTERNS:
            if pattern in finding_url.lower():
                return False, f"Hallucinated URL detected: {finding_url} contains '{pattern}'"

        # v94f: Reject known noise patterns (public build artifacts, not vulnerabilities)
        title_lower = finding.get("title", "").lower()
        _NOISE_PATTERNS = [
            "sentry", "debug id", "release hash", "sourcemap",  # Sentry is public by design
            "vite bundle", "module dependency", "webpack",       # Build manifests are public
            "csp header", "content-security-policy",             # CSP in errors is noise
            "x-powered-by", "server header",                    # Server headers are info, not vulns
            "robots.txt", "sitemap",                             # Public files
            "favicon", "manifest.json",                         # Public assets
        ]
        if any(p in title_lower for p in _NOISE_PATTERNS):
            return False, f"Known noise pattern: public build artifact or header"

        # 3. Evidence must have minimum substance (not just a repeat of the title)
        evidence = finding.get("evidence", "")
        if len(evidence.strip()) < 10:
            return False, f"Evidence too short ({len(evidence.strip())} chars) — likely fabricated"

        title = finding.get("title", "")
        if evidence.strip().lower() == title.strip().lower():
            return False, "Evidence is identical to title — no actual proof provided"

        # 4. Evidence should not be generic boilerplate
        generic_evidence = [
            "the page is vulnerable",
            "vulnerability confirmed",
            "payload was reflected",
            "injection successful",
            "the application is vulnerable",
            "found vulnerability",
        ]
        evidence_lower = evidence.strip().lower()
        for boilerplate in generic_evidence:
            if evidence_lower == boilerplate or evidence_lower.startswith(boilerplate):
                return False, f"Generic boilerplate evidence: '{evidence[:50]}'"

        # 5. Severity must be a known value — reject INFO (not exploitable)
        valid_severities = {"critical", "high", "medium", "low"}
        severity_val = finding.get("severity", "").lower()
        if severity_val == "info":
            return False, "INFO-severity findings are not exploitable — skipping"
        if severity_val not in valid_severities:
            return False, f"Invalid severity: {finding.get('severity')}"

        # 6. URL must be from the target scope (not a random domain)
        scope_domains = set()
        for key in ("allowed_domains", "domains"):
            for d in self.scope.get(key, []):
                scope_domains.add(d.lower())
        for key in ("start_url", "target_url", "base_url"):
            url_val = self.scope.get(key, "")
            if url_val:
                parsed = urlparse(url_val)
                if parsed.netloc:
                    scope_domains.add(parsed.netloc.lower())

        if scope_domains:
            finding_parsed = urlparse(finding_url)
            finding_host = finding_parsed.netloc.lower()
            if finding_host and not any(finding_host.endswith(d) for d in scope_domains):
                return False, f"Finding URL {finding_host} not in scope: {scope_domains}"

        return True, "OK"

    def _sanitize_finding_urls(self, finding: Dict) -> Dict:
        """Replace hallucinated example.com URLs with actual target URLs from scope.

        NOTE: For browser findings, _validate_browser_finding() catches these
        BEFORE persistence and rejects them. This sanitizer is a fallback for
        CLI/analyze findings that may still contain placeholder URLs from tool
        output parsing. It logs warnings so we can track hallucination rates.
        """
        target_url = ""
        for key in ("start_url", "target_url", "base_url"):
            target_url = self.scope.get(key, "")
            if target_url:
                break
        if not target_url:
            domains = self.scope.get("allowed_domains", self.scope.get("domains", []))
            if domains:
                target_url = f"https://{domains[0]}"

        if not target_url:
            return finding

        # Replace example.com references in all string fields
        hallucinated = ["example.com", "example.org", "test.com", "target.com"]
        found_hallucinated = False
        sanitized = {}
        for k, v in finding.items():
            if isinstance(v, str):
                for bad in hallucinated:
                    if bad in v:
                        if not found_hallucinated:
                            logger.warning(
                                "HALLUCINATION detected in finding '%s': "
                                "field '%s' contains placeholder '%s' — sanitizing",
                                finding.get("title", "?")[:50], k, bad,
                            )
                            found_hallucinated = True
                        parsed = urlparse(target_url)
                        v = v.replace(f"https://{bad}", target_url.rstrip("/"))
                        v = v.replace(f"http://{bad}", target_url.rstrip("/"))
                        v = v.replace(bad, parsed.netloc or bad)
                sanitized[k] = v
            else:
                sanitized[k] = v
        return sanitized

    async def _check_bounty_worthiness(self, finding: Dict) -> bool:
        """LLM-powered check: would a real bug bounty program pay for this?

        Rejects:
        - Info disclosure from public repos/APIs (not security impact)
        - 500 errors without data extraction (server error ≠ vuln)
        - GraphQL introspection on public instances
        - Hardcoded secrets in example/test config files
        - Anything without proof of real security impact
        """
        title = finding.get("title", "")
        evidence = finding.get("evidence_text", "") or finding.get("evidence", "") or ""
        payload = finding.get("payload_used", "")
        http_proof = finding.get("http_response_proof", "")
        severity = finding.get("severity", "MEDIUM")
        finding_type = finding.get("finding_type", "") or finding.get("type", "")

        # Fast-path: skip LLM for known noise patterns
        title_lower = title.lower()
        _noise_patterns = [
            # GraphQL schema exposure (only public/unauthenticated instances)
            "graphql introspection enabled on public", "schema introspection enabled",
            "graphql schema publicly accessible",
            # CI/CD info disclosure (only non-sensitive)
            "internal infrastructure runner", "pipeline jobs publicly visible",
            "ci/cd pipeline configuration example",
            # Email/credential patterns - only public/example ones
            "commit author email address", "developer email in commit",
            "placeholder credentials in example",
            # CSP/headers - almost never paid
            "csp configuration missing", "unsafe-eval in csp", "unsafe-inline in csp",
            "publicly disclosed on hackerone",
            # Storage architecture disclosure
            "storage architecture disclosure",
            # Server errors without impact
            "causes 500 error without data", "500 internal server error without",
            # Weak crypto - only if no real impact
            "use-of-sha1 in non-security", "use-of-md5 in non-security",
            "use_of_weak_crypto without impact",
            # Enumeration - only pure enumeration with no data
            "username enumeration via timing only",
            "api endpoint enumeration without",
            # Server header version disclosure (no exploit)
            "server version header only", "technology stack via headers only",
        ]
        if any(p in title_lower for p in _noise_patterns):
            logger.info("BOUNTY GATE (fast): noise pattern in title '%s'", title[:60])
            return False

        # v85: Require minimum exploitation evidence — reject findings with no proof
        has_payload = bool(payload and payload.lower() not in ("n/a", "none", "null", "na", "-"))
        has_http_proof = len(http_proof) >= 20
        has_exploit_ev = bool(
            finding.get("exploit_evidence")
            and isinstance(finding.get("exploit_evidence"), dict)
            and len(finding.get("exploit_evidence", {})) > 0
        )
        if not has_payload and not has_http_proof and not has_exploit_ev:
            logger.info("BOUNTY GATE (evidence): no payload/proof/exploit_evidence for '%s'", title[:60])
            return False

        # LLM check for ambiguous findings
        prompt = f"""You are a senior bug bounty triager. Evaluate this finding and decide: would a real bug bounty program (like HackerOne) pay for this?

FINDING:
- Title: {title}
- Severity: {severity}
- Type: {finding_type}
- Payload: {payload[:300]}
- Evidence: {evidence[:500]}
- HTTP Proof: {http_proof[:500]}

REJECT if ANY of these apply:
1. It's info disclosure from a PUBLIC repo/API with no security impact (config examples, GraphQL introspection on public instances, public CI job details)
2. A 500 error without confirmed data extraction or code execution (server errors alone are NOT vulnerabilities)
3. Hardcoded secrets in test/example files, not production configs
4. Missing security headers, CSP issues, or clickjacking (almost never paid)
5. Email/IP disclosure from public sources (commit logs, public APIs)
6. The "evidence" is just a normal API response, not proof of exploitation

ACCEPT only if:
1. There is PROOF of real security impact (data extracted, auth bypassed, code executed, privilege escalated)
2. The payload actually exploited something (not just triggered an error)
3. A reasonable triage team would validate and pay for this

Respond with ONLY one word: ACCEPT or REJECT"""

        try:
            response = self.llm.chat(
                system_prompt="You are a strict bug bounty triage expert. Respond with only ACCEPT or REJECT.",
                messages=[{"role": "user", "content": prompt}],
            )
            decision = (response or "").strip().upper()
            if "REJECT" in decision:
                logger.info("BOUNTY GATE (LLM): REJECTED '%s'", title[:60])
                return False
            elif "ACCEPT" in decision:
                logger.info("BOUNTY GATE (LLM): ACCEPTED '%s'", title[:60])
                return True
            else:
                # Ambiguous response — default to REJECT (quality over quantity)
                logger.warning("BOUNTY GATE (LLM): ambiguous response '%s' for '%s' — REJECTING", decision[:20], title[:40])
                return False
        except Exception as e:
            # LLM failure — default to REJECT (quality over quantity)
            logger.warning("BOUNTY GATE (LLM): failed for '%s': %s — REJECTING", title[:40], e)
            return False

    async def _self_verify_finding(self, finding: Dict) -> Dict:
        """Compare baseline (clean) vs exploit (payload) request before persisting.

        If the affected_target URL is available, makes a clean GET and compares
        it against the exploit response already captured in exploit_evidence.
        Enriches the finding with baseline_response / exploit_response for the
        quality gate maturity check.  Returns the (possibly enriched) finding,
        or sets ``_suppress=True`` on the dict if responses are identical.
        """
        affected_url = str(
            finding.get("affected_target")
            or finding.get("url")
            or finding.get("location")
            or ""
        ).strip()
        if not affected_url or not affected_url.startswith("http"):
            return finding

        # Skip if already has baseline comparison
        exploit_ev = finding.get("exploit_evidence") or {}
        if exploit_ev.get("baseline_response") and exploit_ev.get("exploit_response"):
            return finding

        # Use cached baseline if available
        if not hasattr(self, "_baseline_cache"):
            self._baseline_cache: Dict[str, Dict] = {}

        # Extract just the base URL (no payload path) for baseline
        from urllib.parse import urlparse, urlunparse
        parsed = urlparse(affected_url)
        # For path traversal, baseline is the endpoint without traversal payload
        base_path = parsed.path
        # Strip traversal sequences to get clean endpoint
        for _seq in ("/../", "/../../", "/../../../", "/../../../../"):
            idx = base_path.find(_seq)
            if idx >= 0:
                base_path = base_path[:idx + 1]
                break
        clean_url = urlunparse((parsed.scheme, parsed.netloc, base_path, "", "", ""))

        try:
            import httpx

            cache_key = clean_url
            if cache_key not in self._baseline_cache:
                async with httpx.AsyncClient(verify=False, timeout=10.0, follow_redirects=True) as client:
                    resp = await client.get(clean_url)
                    self._baseline_cache[cache_key] = {
                        "status_code": resp.status_code,
                        "body_length": len(resp.content),
                        "body_snippet": resp.text[:500] if resp.text else "",
                    }

            baseline = self._baseline_cache[cache_key]

            # Extract exploit response from existing evidence or from the finding itself
            exploit_status = (
                exploit_ev.get("http_response", {}).get("status_code")
                or finding.get("status_code")
            )
            exploit_body = str(
                exploit_ev.get("http_response", {}).get("body_excerpt", "")
                or finding.get("http_response_proof", "")
                or finding.get("http_response", "")
                or ""
            ).strip()
            exploit_body_len = len(exploit_body) if exploit_body else 0

            exploit_resp = {
                "status_code": exploit_status,
                "body_length": exploit_body_len,
                "body_snippet": exploit_body[:500],
            }

            # Enrich finding
            if "exploit_evidence" not in finding:
                finding["exploit_evidence"] = {}
            finding["exploit_evidence"]["baseline_response"] = baseline
            finding["exploit_evidence"]["exploit_response"] = exploit_resp

            # Detect SPA: if baseline is a small HTML shell with SPA markers,
            # body-length comparison is useless (all routes return same shell).
            _baseline_snippet = baseline.get("body_snippet", "").lower()
            _is_spa = any(m in _baseline_snippet for m in (
                "<app-root", "ng-app", "id=\"app\"", "id=\"root\"",
                "__next", "nuxt", "gatsby", "<div id=\"app",
            ))

            # Check if exploit body contains actual evidence of exploitation
            # (even if body lengths match, content may prove the vuln)
            _exploit_lower = exploit_body[:2000].lower() if exploit_body else ""
            _has_exploit_content = any(marker in _exploit_lower for marker in (
                "root:x:0:0", "/etc/passwd", "sql syntax", "sqlstate",
                "you have an error in your sql", "unclosed quotation",
                "flag{", "ctf{", "eyj",  # JWT prefix
                "access_token", '"token":', "admin@",
                "internal server error", "stack trace", "traceback",
                "ora-", "pg_query", "sqlite3", "mysql_",
                # v93: Additional markers for common exploit evidence
                "password", "secret", "private", "credential",
                "unauthorized", "forbidden", "alert(", "onerror=",
                "<script", "document.cookie", "amt-id", "instance-id",
            ))

            # v93: Also check for JSON response content differences
            # API endpoints often return different JSON keys/values even at similar lengths
            _baseline_lower = baseline.get("body_snippet", "")[:500].lower() if baseline.get("body_snippet") else ""
            _has_content_diff = False
            if _baseline_lower and _exploit_lower:
                # If the actual text content differs significantly, it's not identical
                # even if length is similar
                _common_chars = sum(1 for a, b in zip(_baseline_lower[:200], _exploit_lower[:200]) if a == b)
                _max_len = max(len(_baseline_lower[:200]), len(_exploit_lower[:200]), 1)
                _similarity = _common_chars / _max_len
                _has_content_diff = _similarity < 0.85  # >15% content change = real difference

            # v93: Raised body-length threshold from 20 to 200 bytes
            # API JSON endpoints often have small deltas that are real
            # (e.g., {"error":"invalid"} vs {"data":"admin_hash"} = ~18 bytes diff)
            if (
                baseline["status_code"] == exploit_status
                and baseline["body_length"] > 0
                and exploit_body_len > 0
                and abs(baseline["body_length"] - exploit_body_len) < 200
                and not _is_spa
                and not _has_exploit_content
                and not _has_content_diff
            ):
                logger.info(
                    "SELF-VERIFY: Suppressing finding '%s' — baseline and exploit responses identical "
                    "(status=%s, baseline_len=%d, exploit_len=%d, content_similarity=%.0f%%)",
                    finding.get("title", "?")[:60],
                    baseline["status_code"],
                    baseline["body_length"],
                    exploit_body_len,
                    (_similarity * 100) if '_similarity' in dir() else 0,
                )
                finding["_suppress"] = True
            elif _is_spa and not _has_exploit_content and not _has_content_diff:
                # SPA with no evidence AND no content difference — suppress
                logger.info(
                    "SELF-VERIFY: SPA target, no exploit markers and no content diff — suppressing '%s'",
                    finding.get("title", "?")[:60],
                )
                finding["_suppress"] = True
            else:
                _reason = []
                if baseline["status_code"] != exploit_status:
                    _reason.append(f"status differs ({baseline['status_code']} vs {exploit_status})")
                if abs(baseline.get("body_length", 0) - exploit_body_len) >= 20:
                    _reason.append(f"body length differs by {abs(baseline.get('body_length', 0) - exploit_body_len)}")
                if _has_exploit_content:
                    _reason.append("exploit evidence markers found in response")
                if _is_spa:
                    _reason.append("SPA target (body comparison unreliable)")
                logger.info(
                    "SELF-VERIFY: Finding '%s' PASSES — %s "
                    "(baseline=%s/%d, exploit=%s/%d)",
                    finding.get("title", "?")[:60],
                    ", ".join(_reason) if _reason else "responses differ",
                    baseline["status_code"], baseline["body_length"],
                    exploit_status, exploit_body_len,
                )
        except Exception as e:
            logger.debug("Self-verification failed for '%s': %s", finding.get("title", "?")[:40], e)

        # v86: Browser-based verification for XSS and redirect findings
        category = (finding.get("category") or finding.get("type") or "").lower()
        if category in ("xss", "cross_site_scripting", "open_redirect", "redirect") and not finding.get("_suppress"):
            browser_result = await self._browser_verify_finding(finding)
            if browser_result:
                finding["browser_verified"] = browser_result.get("browser_executed", False)
                finding["browser_verdict"] = browser_result.get("verdict", "INCONCLUSIVE")
                if browser_result.get("verdict") == "FALSE_POSITIVE":
                    logger.info("BROWSER-VERIFY: XSS/redirect FALSE_POSITIVE for '%s'",
                                finding.get("title", "?")[:60])
                    finding["_suppress"] = True
                elif browser_result.get("verdict") == "CONFIRMED":
                    logger.info("BROWSER-VERIFY: XSS CONFIRMED in real browser for '%s'",
                                finding.get("title", "?")[:60])
                    finding["browser_evidence"] = {
                        "xss_triggered": browser_result.get("browser_executed"),
                        "xss_message": browser_result.get("xss_message", ""),
                        "payload_reflected": browser_result.get("payload_reflected_raw", False),
                    }

        return finding

    async def _browser_verify_finding(self, finding: Dict[str, Any]) -> Optional[Dict]:
        """v86: Launch Playwright to verify XSS/redirect actually executes in browser.

        Uses XSS_BROWSER_VERIFIER protocol: addInitScript() to detect alert/prompt/confirm,
        MutationObserver for injected scripts, and DOM reflection check.
        """
        url = finding.get("affected_url") or finding.get("url", "")
        payload = finding.get("payload", "")
        if not url or not payload:
            return None

        try:
            from playwright.async_api import async_playwright
        except ImportError:
            logger.debug("Playwright not available for browser verification")
            return None

        try:
            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=True)
                context = await browser.new_context(
                    ignore_https_errors=True,
                    java_script_enabled=True,
                )
                page = await context.new_page()

                # XSS detection hooks (from XSS_BROWSER_VERIFIER subspecialty spec)
                await page.add_init_script("""
                    window.__xss_triggered = false;
                    window.__xss_message = '';
                    window.alert = function(msg) {
                        window.__xss_triggered = true;
                        window.__xss_message = String(msg);
                    };
                    window.prompt = function(msg) {
                        window.__xss_triggered = true;
                        window.__xss_message = String(msg);
                        return '';
                    };
                    window.confirm = function(msg) {
                        window.__xss_triggered = true;
                        window.__xss_message = String(msg);
                        return false;
                    };
                """)

                # Navigate with payload
                try:
                    await page.goto(url, timeout=15000, wait_until="domcontentloaded")
                except Exception:
                    # Some URLs may timeout but still render enough
                    pass

                # Wait for deferred JS execution
                await page.wait_for_timeout(3000)

                xss_triggered = await page.evaluate("window.__xss_triggered")
                xss_message = await page.evaluate("window.__xss_message || ''")

                # Check for raw payload reflection in DOM
                content = await page.content()
                raw_reflected = payload in content if len(payload) > 3 else False

                await browser.close()

                if xss_triggered:
                    verdict = "CONFIRMED"
                elif raw_reflected:
                    verdict = "INCONCLUSIVE"
                else:
                    verdict = "FALSE_POSITIVE"

                return {
                    "verdict": verdict,
                    "browser_executed": xss_triggered,
                    "xss_message": xss_message,
                    "payload_reflected_raw": raw_reflected,
                }
        except Exception as e:
            logger.warning("Browser verification failed for '%s': %s", url[:60], e)
            return None

    async def _run_regression_checks(self, targets: List[Dict]) -> List[Dict]:
        """Re-test previously validated findings to detect patches.

        Each target dict has: finding_id, affected_url, poc_script, expected_status, expected_pattern.
        Returns list of {finding_id, status: STILL_VULNERABLE|PATCHED|INCONCLUSIVE}.
        """
        import subprocess
        results = []
        _max_total = 300  # 5 minutes max for all regression checks
        _max_per_target = 60
        _start = _time.monotonic()

        for target in targets[:20]:  # Cap at 20 regression targets
            if (_time.monotonic() - _start) > _max_total:
                logger.info("Regression check time limit reached (%ds)", _max_total)
                break

            finding_id = target.get("finding_id", "unknown")
            url = target.get("affected_url", "")
            poc_script = target.get("poc_script", "")
            expected_status = target.get("expected_status")
            expected_pattern = target.get("expected_pattern", "")

            if not url and not poc_script:
                results.append({"finding_id": finding_id, "status": "INCONCLUSIVE"})
                continue

            try:
                # If we have a PoC script, run it. Otherwise do a simple curl check.
                if poc_script and poc_script.strip().startswith("curl"):
                    cmd = poc_script.split("\n")[0].strip()  # First line of curl command
                    proc = subprocess.run(
                        ["bash", "-c", cmd],
                        capture_output=True, text=True, timeout=_max_per_target,
                    )
                    output = proc.stdout + proc.stderr
                else:
                    proc = subprocess.run(
                        ["curl", "-s", "-o", "-", "-w", "%{http_code}", url],
                        capture_output=True, text=True, timeout=_max_per_target,
                    )
                    output = proc.stdout

                # Determine if the finding still reproduces
                status = "INCONCLUSIVE"
                if expected_pattern and expected_pattern in output:
                    status = "STILL_VULNERABLE"
                elif expected_status and str(expected_status) in output[-3:]:
                    status = "STILL_VULNERABLE"
                elif proc.returncode == 0 and len(output) > 10:
                    status = "INCONCLUSIVE"
                else:
                    status = "PATCHED"

                results.append({"finding_id": finding_id, "status": status})
                logger.info("Regression: %s → %s", finding_id[:16], status)

            except subprocess.TimeoutExpired:
                results.append({"finding_id": finding_id, "status": "INCONCLUSIVE"})
            except Exception as e:
                logger.debug("Regression check error for %s: %s", finding_id, e)
                results.append({"finding_id": finding_id, "status": "INCONCLUSIVE"})

        # Publish regression results to Redis
        if self.discovery_queue and results:
            for r in results:
                try:
                    self.discovery_queue.publish("regression_result", r)
                except Exception:
                    pass

        return results

    async def _generate_poc_for_finding(self, finding: Dict) -> Dict:
        """Generate a PoC script, steps-to-reproduce, and impact statement for a finding.

        Uses the agent's LLM to produce submission-ready PoC content.
        Returns finding dict with poc_script, steps_to_reproduce, impact_statement added.
        """
        if os.getenv("POC_GENERATION_ENABLED", "true").lower() != "true":
            return finding

        try:
            # Gather recent action history as pseudo-ETRs
            recent_actions = self._action_history[-15:]
            target_url = str(finding.get("url") or finding.get("affected_target") or finding.get("location") or "")
            finding_type = str(finding.get("finding_type") or finding.get("type") or "vulnerability")

            # Filter actions relevant to this finding's target
            relevant_actions = []
            for act in recent_actions:
                act_target = str(act.get("target", ""))
                if target_url and (target_url in act_target or act_target in target_url):
                    relevant_actions.append(act)
            if not relevant_actions:
                relevant_actions = recent_actions[-5:]

            # Build action summary for LLM
            action_lines = []
            for i, act in enumerate(relevant_actions, 1):
                action_lines.append(
                    f"{i}. [{act.get('type', '?')}] {act.get('target', '?')[:80]} → {act.get('outcome', '?')[:100]}"
                )
            actions_text = "\n".join(action_lines) or "(no actions recorded)"

            poc_prompt = f"""Generate a proof-of-concept for this security finding.

FINDING:
- Title: {finding.get('title', 'Unknown')}
- Type: {finding_type}
- Severity: {finding.get('severity', 'MEDIUM')}
- URL: {target_url}
- Evidence: {str(finding.get('evidence', finding.get('exploit_evidence', '')))[:500]}
- Payload: {finding.get('payload_used', '')}

ATTACK CHAIN (actions that led to this finding):
{actions_text}

Generate:
1. poc_script: A standalone bash script using curl that reproduces this vulnerability. Include exact URL, headers, and payload.
2. steps_to_reproduce: Numbered markdown steps a human reviewer can follow.
3. impact_statement: One paragraph explaining the real-world security impact.

Respond with JSON only."""

            poc_schema = {
                "type": "object",
                "properties": {
                    "poc_script": {"type": "string"},
                    "steps_to_reproduce": {"type": "string"},
                    "impact_statement": {"type": "string"},
                },
                "required": ["poc_script", "steps_to_reproduce", "impact_statement"],
            }

            poc_result = self.llm.chat_json(
                system_prompt="You are a security researcher writing bug bounty PoCs. Be precise and actionable.",
                messages=[{"role": "user", "content": poc_prompt}],
                json_schema=poc_schema,
                temperature=0.1,
            )

            if poc_result:
                if poc_result.get("poc_script"):
                    finding["poc_script"] = poc_result["poc_script"]
                if poc_result.get("steps_to_reproduce"):
                    finding["steps_to_reproduce"] = poc_result["steps_to_reproduce"]
                if poc_result.get("impact_statement"):
                    finding["impact_statement"] = poc_result["impact_statement"]
                logger.info("PoC generated for '%s': script=%d chars, steps=%d chars",
                           finding.get("title", "?")[:40],
                           len(finding.get("poc_script", "")),
                           len(finding.get("steps_to_reproduce", "")))
        except Exception as e:
            logger.debug("PoC generation failed (non-blocking): %s", e)

        return finding

    def _score_finding_reproducibility(self, finding: Dict) -> int:
        """Score a finding's reproducibility based on evidence quality.

        Weights (from reproducibility_scorer.py):
        - PoC Script: 20
        - HTTP Request: 15
        - Curl Command: 15
        - Steps to Reproduce: 15
        - Response Body: 10
        - Screenshot: 10
        - Payload: 10
        """
        score = 0
        if finding.get("poc_script"):
            score += 20
        if finding.get("exploit_evidence", {}).get("http_request"):
            score += 15
        if finding.get("poc_script") and "curl" in finding["poc_script"].lower():
            score += 15
        if finding.get("steps_to_reproduce"):
            score += 15
        if finding.get("http_response_proof") or finding.get("exploit_evidence", {}).get("http_response"):
            score += 10
        if finding.get("evidence_ids"):
            score += 10  # screenshots
        if finding.get("payload_used"):
            score += 10
        return min(score, 100)

    def _should_retire_solver(self) -> bool:
        """v86: Check if current solver context should be retired for fresh perspective.

        Retire after N stale iterations (no findings), or after confirming a finding.
        """
        max_stale = int(os.getenv("SOLVER_RETIREMENT_THRESHOLD", "15"))
        if self._solver_iter_since_reset >= max_stale and self._solver_findings_since_reset == 0:
            return True
        if self._solver_just_confirmed:
            self._solver_just_confirmed = False
            return True
        return False

    async def _persist_finding_to_api(self, finding: Dict):
        """Report finding directly to the control plane API via internal endpoint."""
        if not self.run_id:
            return

        # ---- Bounty-worthiness LLM check: DISABLED (v93) ----
        # This gate was killing niche-but-real findings and adding LLM latency.
        # The deterministic validator downstream is the real quality check.
        # LLM defaults to REJECT on failure/ambiguity — too aggressive.
        if os.getenv("BOUNTY_WORTHINESS_CHECK", "false").lower() == "true":
            is_worthy = await self._check_bounty_worthiness(finding)
            if not is_worthy:
                logger.info(
                    "BOUNTY GATE: Rejected '%s' — not worth reporting to a bug bounty program",
                    finding.get("title", "?")[:80],
                )
                return

        # ---- v92→v93: Exploit chain ENRICHMENT (no longer a gate) ----
        # Chains add value but do NOT block submission. A real finding without
        # a chain is still worth submitting — XBOW submits 524 Medium standalone findings.
        if hasattr(self, '_chain_manager'):
            _f_url = str(finding.get("url") or finding.get("affected_target") or "").strip()
            _f_type = str(finding.get("finding_type") or finding.get("type") or "").strip().lower()
            _f_param = str(finding.get("affected_parameter") or finding.get("parameter") or "").strip() or None

            chain = self._chain_manager.get_chain_for_url_and_type(_f_url, _f_type, _f_param)
            if chain is not None and chain.is_finding_ready():
                # Chain is ready — attach chain evidence to enrich finding
                chain_payload = chain.to_finding_payload()
                finding["exploit_chain"] = chain_payload["exploit_chain"]
                finding["chain_id"] = chain_payload["chain_id"]
                finding["chain_group"] = chain_payload["chain_group"]
                finding["chain_depth"] = chain_payload["chain_depth"]
                finding["impact_evidence"] = chain_payload["impact_evidence"]
                logger.info(
                    "CHAIN ENRICHMENT: Chain %s attached — %d steps, group=%s.",
                    chain.id, chain_payload["chain_depth"], chain_payload["chain_group"],
                )
            elif chain is None:
                # No chain exists — start one in background but DON'T block submission
                self._chain_manager.create_chain(
                    vuln_type=_f_type,
                    target_url=_f_url,
                    initial_signal={
                        "title": finding.get("title", ""),
                        "evidence_summary": str(finding.get("evidence", finding.get("evidence_text", "")))[:500],
                        "severity": finding.get("severity", "MEDIUM"),
                    },
                    iteration=self._iteration_count,
                    affected_param=_f_param,
                )
                logger.info(
                    "CHAIN ENRICHMENT: Started chain for '%s' [%s] — submitting finding without chain.",
                    finding.get("title", "?")[:60], _f_type,
                )

        # ---- Severity auto-correction: LLMs often under-rate severity ----
        from apps.unified_agent.finding_quality_gate import infer_minimum_severity
        corrected_severity = infer_minimum_severity(finding)
        original_severity = str(finding.get("severity") or "MEDIUM").strip().upper()
        if corrected_severity != original_severity:
            logger.info(
                "SEVERITY CORRECTED: '%s' %s → %s (based on type/title)",
                finding.get("title", "?")[:60], original_severity, corrected_severity,
            )
            finding["severity"] = corrected_severity

        # Self-verify: compare baseline vs exploit before persisting
        finding = await self._self_verify_finding(finding)
        if finding.get("_suppress"):
            _suppressed_title = finding.get("title", "?")[:80]
            _suppressed_type = str(finding.get("finding_type") or finding.get("type") or "unknown")
            _suppressed_url = str(finding.get("affected_target") or finding.get("url") or "?")[:80]
            logger.info(
                "SUPPRESSED finding '%s' — baseline matches exploit response",
                _suppressed_title,
            )
            # v60: Feed suppression back to agent for next observation
            self._suppression_feedback.append(
                f"SUPPRESSED: '{_suppressed_title}' on {_suppressed_url} — "
                f"baseline response was IDENTICAL to exploit response. "
                f"Your {_suppressed_type} payload did NOT cause observable server-side difference. "
                f"Try a DIFFERENT payload that produces a measurable change "
                f"(different status code, body length, error message, timing, or data leak)."
            )
            if len(self._suppression_feedback) > 3:
                self._suppression_feedback = self._suppression_feedback[-3:]
            return

        # ---- Agent-side dedup: normalize URL path + finding_type ----
        _f_url = str(finding.get("url") or finding.get("affected_target") or finding.get("location") or "").strip()
        _f_type = str(finding.get("finding_type") or finding.get("type") or "").strip().lower()
        try:
            from urllib.parse import urlparse
            _parsed = urlparse(_f_url)
            _dedup_path = _parsed.path.rstrip("/").lower()  # normalize: /redirect == /redirect/
        except Exception:
            _dedup_path = _f_url.lower()
        _dedup_key = f"{_dedup_path}:{_f_type}"
        if _dedup_key and _dedup_key in self._persisted_finding_keys:
            logger.info(
                "DEDUP: Skipping duplicate finding '%s' — already persisted %s",
                finding.get("title", "?")[:60], _dedup_key[:60],
            )
            return
        # ---- v93: Validator rejection cache REMOVED ----
        # Previously, one FALSE_POSITIVE verdict permanently blackholed all future
        # findings on that URL+type for the entire run. This created permanent blind
        # spots — if the validator was wrong once (network blip, aggressive threshold),
        # that endpoint was dead forever. Each candidate is now validated independently.

        # ---- v93: Domain-class caps REMOVED ----
        # Previously capped at redirect:1, cors:1, xss:3, default:5 per domain.
        # If a target has 20 real XSS endpoints, we should report 20.
        # XBOW reported 1,060 vulns without per-domain caps.
        # We still track counts for telemetry but don't enforce caps.
        _domain = ""
        _finding_class = ""
        try:
            _domain = _parsed.hostname or ""
        except Exception:
            pass

        # Sanitize hallucinated URLs before persisting
        finding = self._sanitize_finding_urls(finding)

        # Shared quality gate across autonomous/browser/desktop/swarm.
        explicit_profile = os.getenv("ENGAGEMENT_PROFILE", "").strip().upper() or None
        if not explicit_profile and self._target_classification and self._target_classification.is_ctf:
            explicit_profile = CTF_EXPLOIT
        if not explicit_profile:
            explicit_profile = getattr(self, "_engagement_profile", None) or infer_profile(
                finding=finding,
                scope=self.scope,
                fallback=BUG_BOUNTY_STRICT,
            )

        pipeline_stage = (
            finding.get("pipeline_stage")
            or os.getenv("AGENT_PIPELINE_STAGE", "")
            or "ATTACK"
        )

        # CTF flag findings bypass the quality gate — the flag IS the evidence
        _title = str(finding.get("title", ""))
        _is_ctf_flag = "CTF Flag" in _title and "flag{" in _title.lower()
        if _is_ctf_flag:
            logger.info("CTF flag finding bypasses quality gate: %s", _title[:80])
            gate = GateDecision(
                accepted=True,
                reason_code="CTF_FLAG_BYPASS",
                reason="CTF flag finding — gate bypassed",
                profile=explicit_profile or CTF_EXPLOIT,
                pipeline_stage=pipeline_stage,
            )
        else:
            gate = evaluate_finding_for_persistence(
                finding=finding,
                profile=explicit_profile,
                pipeline_stage=pipeline_stage,
            )
            if not gate.accepted:
                _maturity_str = f" maturity={gate.maturity.value}" if gate.maturity else ""
                logger.info(
                    "QUALITY GATE: Rejected finding '%s' (%s%s): %s",
                    finding.get("title", "?")[:80],
                    gate.reason_code,
                    _maturity_str,
                    gate.reason,
                )
                return

        # ---- v93: Known FP database DISABLED by default ----
        # Static FP patterns are target-agnostic and kill legit vulns on specific targets.
        # E.g., OAuth redirect_uri CAN be a real open redirect on misconfigured targets.
        # The deterministic validator is the real quality check.
        if gate.accepted and os.getenv("KNOWN_FP_DATABASE_ENABLED", "false").lower() == "true":
            if not hasattr(self, "_fp_database"):
                from apps.unified_agent.validators.known_fp_database import KnownFPDatabase
                self._fp_database = KnownFPDatabase()
            fp_match = self._fp_database.check(finding)
            if fp_match and fp_match.confidence >= 0.9:
                logger.info(
                    "KNOWN-FP: Rejected '%s' — %s (%.0f%%): %s",
                    finding.get("title", "?")[:60],
                    fp_match.fp_id, fp_match.confidence * 100, fp_match.reason,
                )
                return

        # ---- v93: Pre-validator triage DISABLED by default ----
        # Evidence completeness checks were rejecting findings before the validator
        # had a chance to confirm them programmatically.
        if gate.accepted and os.getenv("TRIAGE_ENABLED", "false").lower() == "true":
            from apps.unified_agent.validators.triage import FindingTriager
            if not hasattr(self, "_triager"):
                _fp_db = getattr(self, "_fp_database", None)
                self._triager = FindingTriager(fp_database=_fp_db)
            _triage = self._triager.triage(finding)
            if not _triage.proceed:
                logger.info(
                    "TRIAGE: Rejected '%s' [%s]: %s",
                    finding.get("title", "?")[:60], _triage.vuln_class, _triage.reason,
                )
                return

        # ---- v87: Deterministic exploit validation ----
        # No finding gets submitted without programmatic proof it's real.
        if gate.accepted and os.getenv("EXPLOIT_VALIDATION_ENABLED", "true").lower() == "true":
            from apps.unified_agent.validators import validate_finding as _validate_exploit, Verdict
            _oob = getattr(self, "_oob_manager", None)
            _bfactory = getattr(self, "_browser_factory", None)
            _verdict = await _validate_exploit(
                finding,
                oob_manager=_oob,
                browser_factory=_bfactory,
            )
            finding["validator_verdict"] = _verdict.verdict.value
            finding["validator_name"] = _verdict.validator_name
            finding["validator_proof"] = _verdict.proof

            if _verdict.false_positive:
                logger.info(
                    "VALIDATOR REJECTED: '%s' — %s says FALSE_POSITIVE",
                    finding.get("title", "?")[:80], _verdict.validator_name,
                )
                # v93: No longer caching rejections — each candidate validated independently
                return

            if _verdict.confirmed:
                logger.info(
                    "VALIDATOR CONFIRMED: '%s' — %s proof: %s",
                    finding.get("title", "?")[:80],
                    _verdict.validator_name,
                    {k: v for k, v in _verdict.proof.items() if k != "response_excerpt"}
                )

                # ---- v91: Adversarial skeptic — try to disprove before submission ----
                if os.getenv("ADVERSARIAL_SKEPTIC_ENABLED", "false").lower() == "true":
                    from apps.unified_agent.validators.adversarial_skeptic import AdversarialSkeptic
                    if not hasattr(self, "_skeptic"):
                        self._skeptic = AdversarialSkeptic()
                    _skeptic_result = await self._skeptic.challenge(finding, _verdict.proof)
                    if _skeptic_result.disposition == "REFUTED":
                        logger.info(
                            "SKEPTIC: Refuted '%s' — %s",
                            finding.get("title", "?")[:60], _skeptic_result.reason,
                        )
                        return
                    elif _skeptic_result.disposition == "CHALLENGED":
                        finding["skeptic_note"] = _skeptic_result.reason
                        logger.info(
                            "SKEPTIC: Challenged '%s' — %s",
                            finding.get("title", "?")[:60], _skeptic_result.reason,
                        )

                # ---- v87: Escalation chains — maximize impact ----
                from apps.unified_agent.validators.escalation_chains import escalate_finding as _escalate
                from apps.unified_agent.validators import _normalize_category
                _cat = _normalize_category(finding) or _verdict.validator_name
                _escalation = await _escalate(finding, _verdict.proof, _cat)
                if _escalation.escalated:
                    finding["severity"] = _escalation.escalated_severity
                    finding["impact_statement"] = _escalation.max_impact
                    finding["attack_chain"] = _escalation.attack_chain
                    finding["escalation_evidence"] = _escalation.impact_evidence
                    logger.info(
                        "ESCALATED: '%s' %s → %s: %s",
                        finding.get("title", "?")[:60],
                        _escalation.original_severity,
                        _escalation.escalated_severity,
                        _escalation.max_impact[:80],
                    )

                # ---- v87: Deterministic PoC generation ----
                from apps.unified_agent.validators.poc_generator import generate_poc as _gen_poc
                _poc = _gen_poc(finding, _cat, _verdict.proof, _escalation)
                finding["poc_script"] = _poc.get("poc_script", "")
                finding["steps_to_reproduce"] = _poc.get("steps_to_reproduce", "")
                finding["impact_statement"] = _poc.get("impact_statement", finding.get("impact_statement", ""))

            elif _verdict.verdict == Verdict.INCONCLUSIVE:
                # v93: INCONCLUSIVE findings are always submitted with manual review flag.
                # Previously, the state machine would BLOCK INCONCLUSIVE findings for
                # vuln types "requiring deterministic proof." This killed real findings
                # where the validator couldn't confirm (network issues, WAF, timing).
                # Human review is better than auto-rejection.
                logger.info(
                    "VALIDATOR INCONCLUSIVE (submitted for review): '%s' — %s: %s",
                    finding.get("title", "?")[:80],
                    _verdict.validator_name,
                    _verdict.error or "unknown",
                )
                finding["validator_note"] = f"Inconclusive: {_verdict.error or 'validator could not determine'}"
                finding["requires_manual_review"] = True

        # ---- v91: Evidence-completeness confidence scoring ----
        _validator_verdict_obj = locals().get("_verdict")  # From validation block above
        _escalation_obj = locals().get("_escalation")
        from apps.unified_agent.validators.evidence_confidence import compute_evidence_confidence
        _evidence_confidence = compute_evidence_confidence(
            finding=finding,
            validator_verdict=_validator_verdict_obj,
            escalation_result=_escalation_obj,
        )
        finding["validator_confidence"] = str(round(_evidence_confidence, 2))

        # ---- PoC generation + reproducibility scoring (fallback for non-validated findings) ----
        if gate.accepted and os.getenv("POC_GENERATION_ENABLED", "true").lower() == "true":
            # Only use LLM PoC if deterministic PoC wasn't generated
            if not finding.get("poc_script"):
                finding = await self._generate_poc_for_finding(finding)
            repro_score = self._score_finding_reproducibility(finding)
            finding["reproducibility_score"] = repro_score
            finding["submission_ready"] = repro_score >= 60
            if repro_score < 40:
                logger.info("Low reproducibility score (%d) for '%s'", repro_score, finding.get("title", "?")[:60])

        try:
            import httpx
            # Use the internal findings endpoint (X-Internal-Token auth, no user auth needed)
            url = f"{self.api_base_url}/api/v1/internal/runs/{self.run_id}/findings"
            token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
            headers = {"X-Internal-Token": token, "Content-Type": "application/json"}

            # Build description from evidence fields (browser findings use
            # "evidence" + "payload_used", CLI findings use "evidence_text")
            description = finding.get("evidence_text", "")
            if not description:
                parts = []
                if finding.get("summary"):
                    parts.append(finding["summary"])
                if finding.get("payload_used"):
                    parts.append(f"**Payload:** `{finding['payload_used']}`")
                if finding.get("evidence"):
                    parts.append(f"**Evidence:** {finding['evidence']}")
                description = "\n\n".join(parts)

            payload = {
                "title": finding.get("title", "Unnamed Finding"),
                "finding_type": finding.get("finding_type") or finding.get("type", "vulnerability"),
                "severity": finding.get("severity", "MEDIUM").upper(),
                "affected_target": finding.get("url", finding.get("location", "")),
                "description_md": description,
                "discovered_by": self.agent_id,
                "exploit_evidence": finding.get("exploit_evidence") or {},
                "http_response_proof": finding.get("http_response_proof") or finding.get("http_response") or "",
                "pipeline_stage": gate.pipeline_stage,
                "engagement_profile": gate.profile,
                "run_profile": os.getenv("RUN_PROFILE", ""),
                "stack_id": os.getenv("CTF_STACK_ID", ""),
                "quality_gate_reason": gate.reason_code,
                "poc_script": finding.get("poc_script", ""),
                "steps_to_reproduce": finding.get("steps_to_reproduce", ""),
                "impact_statement": finding.get("impact_statement", ""),
                "reproducibility_score": finding.get("reproducibility_score", 0),
                "submission_ready": finding.get("submission_ready", False),
                "validator_confidence": finding.get("validator_confidence", ""),
                "validator_verdict": finding.get("validator_verdict", ""),
                # v92: Exploit chain evidence
                "exploit_chain": finding.get("exploit_chain"),
                "chain_id": finding.get("chain_id", ""),
                "chain_group": finding.get("chain_group", ""),
                "chain_depth": finding.get("chain_depth", 0),
            }

            async with httpx.AsyncClient() as client:
                resp = await client.post(url, json=payload, headers=headers, timeout=10.0)
                if resp.status_code in (200, 201):
                    resp_data = resp.json()
                    status = resp_data.get("status", "created")
                    logger.info("Finding persisted (%s): %s [%s]", status, finding.get("title"), finding.get("severity", "?"))
                    # Track for agent-side dedup
                    if _dedup_key:
                        self._persisted_finding_keys.add(_dedup_key)
                    # v90: Track domain-class count for cross-target dedup
                    if _domain and _finding_class:
                        _dc = self._domain_finding_counts.setdefault(_domain, {})
                        _dc[_finding_class] = _dc.get(_finding_class, 0) + 1
                    # v86: Solver retirement — track successful persistence
                    self._solver_findings_since_reset += 1
                    self._solver_just_confirmed = True
                    # v90: Chain broadcast — notify other agents of confirmed HIGH/CRITICAL
                    if (os.getenv("CHAIN_BROADCAST_ENABLED", "true").lower() == "true"
                            and finding.get("severity", "").upper() in ("HIGH", "CRITICAL")):
                        try:
                            await self._broadcast_chain_opportunity(finding)
                        except Exception as _chain_exc:
                            logger.debug("Chain broadcast failed: %s", _chain_exc)
                    # War Room: announce finding
                    await self._emit_wr_log(
                        f"Finding: {finding.get('title', '?')[:80]} [{finding.get('severity', '?')}]",
                        channel="finding",
                        level="info",
                        meta={
                            "severity": finding.get("severity", "MEDIUM"),
                            "url": finding.get("url", ""),
                            "status": status,
                        },
                    )
                    # v94d: Spawn escalation sub-agent for confirmed findings
                    # When a specialist finds something, spawn a focused sub-agent
                    # to prove impact (extract data, escalate privileges, build PoC)
                    if (status == "created"
                            and os.getenv("ESCALATION_SPAWNING_ENABLED", "true").lower() == "true"
                            and finding.get("severity", "").upper() in ("MEDIUM", "HIGH", "CRITICAL")):
                        try:
                            await self._spawn_escalation_subagent(finding, resp_data)
                        except Exception as _sub_exc:
                            logger.debug("Sub-agent spawn failed (non-fatal): %s", _sub_exc)

                else:
                    logger.warning("Failed to persist finding (status %d): %s", resp.status_code, resp.text[:200])
        except Exception as e:
            logger.debug("Finding persistence failed: %s", e)

    async def _spawn_escalation_subagent(self, finding: Dict, api_response: Dict):
        """v94d: Spawn a short-lived sub-agent to escalate a confirmed finding.

        The sub-agent gets:
        - The finding details (type, URL, evidence, payload)
        - An escalation goal from _ESCALATION_MAP
        - 10 min to prove impact and die

        This is how specialists go DEEP: find SQLi → spawn sub-agent → extract data → CRITICAL.
        """
        finding_type = (finding.get("finding_type") or finding.get("type") or "").lower()
        escalation = self._ESCALATION_MAP.get(finding_type)
        if not escalation:
            return

        sub_agent_id = f"esc-{self.agent_id[:8]}-{finding_type[:10]}-{api_response.get('id', '')[:8]}"
        context = {
            "goal": f"ESCALATE finding: {finding.get('title', '')}",
            "finding": {
                "title": finding.get("title", ""),
                "type": finding_type,
                "severity": finding.get("severity", "MEDIUM"),
                "url": finding.get("url") or finding.get("affected_target", ""),
                "payload_used": finding.get("payload_used", ""),
                "evidence": finding.get("evidence", finding.get("evidence_text", ""))[:2000],
            },
            "escalation_steps": escalation["next_steps"],
            "scope": self.scope,
            "instruction": (
                f"You are an ESCALATION specialist. A {finding_type} vulnerability was confirmed at "
                f"{finding.get('url', '')}. Your job is to PROVE IMPACT:\n"
                f"1. Try each escalation step: {', '.join(escalation['next_steps'])}\n"
                f"2. Extract real data (credentials, PII, internal configs)\n"
                f"3. Report each escalation as a NEW finding with evidence\n"
                f"4. Build a PoC that demonstrates the full attack chain\n"
                f"Original payload: {finding.get('payload_used', 'N/A')}\n"
                f"Original evidence: {finding.get('evidence', '')[:500]}"
            ),
        }

        # Build env from current agent's env
        import json as _json
        env_vars = {k: v for k, v in os.environ.items() if k.startswith(("VEXT_", "BEDROCK_", "OPENAI_", "REDIS_", "CONTROL_PLANE", "INTERNAL_SERVICE", "AWS_", "AGENT_"))}
        env_vars["RUN_ID"] = self.run_id
        env_vars["AGENT_PIPELINE_STAGE"] = "ATTACK"

        try:
            from apps.agentic_orchestrator.k8s_jobs import launch_subspecialist_pod
            namespace = os.getenv("AGENT_NAMESPACE") or os.getenv("RUNS_NAMESPACE", "vext-runs")
            image = os.getenv("AGENT_IMAGE", "")
            if not image:
                logger.debug("No AGENT_IMAGE — skipping sub-agent spawn")
                return

            job_name = launch_subspecialist_pod(
                run_id=self.run_id,
                sub_agent_id=sub_agent_id,
                namespace=namespace,
                image=image,
                subspecialty="escalation_worker",
                context=context,
                parent_env=env_vars,
                parent_agent_id=self.agent_id,
                timeout_minutes=10,
                resource_tier="light",
            )
            logger.info(
                "SUB-AGENT SPAWNED: %s for %s escalation on %s",
                job_name, finding_type, finding.get("url", "?")[:60],
            )
        except Exception as e:
            logger.warning("Failed to spawn escalation sub-agent: %s", e)

    # ---- v90: Exploitation chain broadcasting ----

    _ESCALATION_MAP = {
        # Injection types → data extraction, RCE
        "sqli": {"next_steps": ["data_extraction", "file_read", "os_command"], "roles": ["INJECTION"]},
        "sql_injection": {"next_steps": ["data_extraction", "file_read", "os_command"], "roles": ["INJECTION"]},
        "ssti": {"next_steps": ["rce_via_template", "data_extraction"], "roles": ["INJECTION"]},
        "command_injection": {"next_steps": ["reverse_shell", "data_exfiltration", "lateral_movement"], "roles": ["INJECTION"]},
        "cmdi": {"next_steps": ["reverse_shell", "data_exfiltration"], "roles": ["INJECTION"]},
        # XSS → session theft, account takeover
        "xss_reflected": {"next_steps": ["cookie_theft", "session_hijack", "account_takeover"], "roles": ["XSS_SPECIALIST"]},
        "xss_stored": {"next_steps": ["admin_panel_xss", "worm_propagation", "account_takeover"], "roles": ["XSS_SPECIALIST", "PRIV_ESCALATION"]},
        "xss": {"next_steps": ["cookie_theft", "session_hijack", "account_takeover"], "roles": ["XSS_SPECIALIST"]},
        "cross_site_scripting": {"next_steps": ["cookie_theft", "session_hijack"], "roles": ["XSS_SPECIALIST"]},
        # SSRF → cloud metadata, internal access
        "ssrf": {"next_steps": ["cloud_metadata_169.254.169.254", "internal_service_discovery", "credential_extraction"], "roles": ["API_HUNTER"]},
        # Auth → privilege escalation
        "auth_bypass": {"next_steps": ["privilege_escalation", "admin_access", "data_access"], "roles": ["PRIV_ESCALATION"]},
        "authentication_bypass": {"next_steps": ["privilege_escalation", "admin_access"], "roles": ["PRIV_ESCALATION"]},
        # Access control → mass data access
        "idor": {"next_steps": ["mass_data_access", "privilege_escalation", "account_takeover"], "roles": ["PRIV_ESCALATION", "BUSINESS_LOGIC"]},
        "insecure_direct_object_reference": {"next_steps": ["mass_data_access", "account_takeover"], "roles": ["PRIV_ESCALATION"]},
        "broken_access_control": {"next_steps": ["mass_data_access", "privilege_escalation"], "roles": ["PRIV_ESCALATION"]},
        # File access
        "open_redirect": {"next_steps": ["oauth_token_theft", "phishing_chain"], "roles": ["AUTH_LOGIN"]},
        "lfi": {"next_steps": ["source_code_read", "config_extraction", "log_poisoning_rce"], "roles": ["INJECTION"]},
        "path_traversal": {"next_steps": ["source_code_read", "config_extraction", "credential_theft"], "roles": ["INJECTION"]},
        # v94f: Info disclosure → deeper enumeration, credential extraction
        "info_disclosure": {"next_steps": ["enumerate_aws_resources", "extract_credentials_from_errors", "access_internal_apis", "chain_with_ssrf"], "roles": ["API_HUNTER", "INFRASTRUCTURE"]},
        "information_disclosure": {"next_steps": ["enumerate_aws_resources", "extract_credentials_from_errors"], "roles": ["API_HUNTER"]},
        # v94f: HPP, CRLF → header injection chains
        "hpp": {"next_steps": ["bypass_auth_via_hpp", "parameter_override_admin", "cache_poisoning"], "roles": ["API_FUZZER"]},
        "crlf_injection": {"next_steps": ["header_injection", "response_splitting", "cache_poisoning", "session_fixation"], "roles": ["INJECTION"]},
        "crlf": {"next_steps": ["header_injection", "response_splitting"], "roles": ["INJECTION"]},
        # v94f: GraphQL → deep schema exploitation
        "graphql": {"next_steps": ["batch_query_data_extraction", "mutation_privilege_escalation", "nested_query_dos"], "roles": ["API_HUNTER"]},
    }

    async def _broadcast_chain_opportunity(self, finding: Dict) -> None:
        """Broadcast a validated finding as a chain opportunity for other agents."""
        if not hasattr(self, "discovery_queue") or not self.discovery_queue:
            return
        finding_type = str(finding.get("finding_type") or finding.get("type") or "").strip().lower()
        url = finding.get("url") or finding.get("affected_target", "")
        escalation = self._ESCALATION_MAP.get(finding_type)
        if not escalation:
            return
        chain_data = {
            "chain_type": "exploitation_escalation",
            "source_finding_type": finding_type,
            "source_url": url,
            "source_severity": finding.get("severity", "HIGH"),
            "source_payload": str(finding.get("payload_used", ""))[:200],
            "next_steps": escalation["next_steps"],
            "target_roles": escalation["roles"],
        }
        try:
            self.discovery_queue.publish("chain_opportunity", chain_data)
            logger.info(
                "CHAIN BROADCAST: %s on %s → escalations: %s",
                finding_type, url[:60], escalation["next_steps"],
            )
        except Exception as exc:
            logger.debug("Chain broadcast publish failed: %s", exc)

    async def _check_for_findings(self, action: Dict, result: Dict):
        """Check if the result contains potential vulnerabilities."""
        # Check findings from CLI tool execution
        if "findings" in result and isinstance(result["findings"], list):
            for finding in result["findings"]:
                self.memory.record_potential_finding(
                    title=finding.get("title", "Finding"),
                    vulnerability_type=finding.get("type", "vulnerability"),
                    location=finding.get("url", action.get("target", "")),
                    evidence=finding,
                    severity=finding.get("severity", "medium"),
                    confidence=0.7
                )
                # Notify policy network of finding discovery
                self._policy.record_finding(validated=True)

        # CTF flag scanning: scan ALL result text for flag patterns
        if os.getenv("CTF_FLAG_EXTRACTION", "").lower() in ("true", "1"):
            import re as _re
            # Build combined text from all result fields
            search_parts = [
                str(result.get("stdout", "")),
                str(result.get("stderr", "")),
                str(result.get("output", "")),
                str(result.get("body", "")),
                str(result.get("response_body", "")),
                str(result.get("html", "")),
                str(result.get("page_content", "")),
            ]
            # Also scan finding evidence text
            for finding in result.get("findings", []):
                if isinstance(finding, dict):
                    search_parts.append(str(finding.get("evidence_text", "")))
                    search_parts.append(str(finding.get("evidence", "")))
                    search_parts.append(str(finding.get("http_response_proof", "")))
            combined = "\n".join(search_parts)
            if combined.strip():
                flags = _re.findall(r'flag\{[a-zA-Z0-9_\-]+\}', combined, _re.IGNORECASE)
                if flags:
                    base_url = self.scope.get("start_url") or self.scope.get("target_url") or ""
                    for flag in set(flags):
                        logger.info("CTF FLAG found in action result: %s (source: %s)", flag, action.get("target", "?"))
                        await self._persist_ctf_flag_finding(flag, f"check_findings:{action.get('target', '')}", base_url)

        # Check vulnerabilities from analyze action
        if "vulnerabilities" in result:
            for vuln in result["vulnerabilities"]:
                if vuln.get("confidence", 0) >= 0.3:
                    self.memory.record_potential_finding(
                        title=f"{vuln.get('type')} in {vuln.get('location')}",
                        vulnerability_type=vuln.get("type"),
                        location=vuln.get("location"),
                        evidence=vuln,
                        severity=vuln.get("severity", "medium"),
                        confidence=vuln.get("confidence", 0.5)
                    )

                    # LLM-only analysis should NEVER auto-persist findings.
                    # The LLM hallucinates vulns with high confidence but no
                    # real evidence. Findings from analyze are recorded in memory
                    # only — they need tool/browser confirmation before persistence.

        # v64: CTF exploitation escalation — when confirmed vuln found, queue flag extraction
        _is_ctf = os.getenv("CTF_MODE", "").lower() in ("true", "1", "yes")
        _is_benchmark = os.getenv("VERDICT_MODE", "").lower() == "benchmark"
        if (_is_ctf or _is_benchmark) and result.get("findings"):
            self._queue_ctf_exploitation(action, result)

    def _queue_ctf_exploitation(self, action: Dict, result: Dict):
        """v64: Queue flag extraction follow-ups when a vulnerability is confirmed.

        When sqlmap confirms SQLi, commix confirms CMDi, or any tool confirms RCE,
        immediately queue shell commands to extract the flag. The confirmed vuln
        proves we have code execution — now we just need to read the flag file.
        """
        findings = result.get("findings", [])
        base_url = self.scope.get("start_url") or self.scope.get("target_url") or ""

        for finding in findings:
            title = str(finding.get("title", "")).lower()
            vuln_type = str(finding.get("type", "")).lower()
            severity = str(finding.get("severity", "")).upper()
            evidence = str(finding.get("evidence_text", ""))

            # Only escalate on confirmed HIGH/CRITICAL vulns
            if severity not in ("HIGH", "CRITICAL"):
                continue

            is_sqli = "sql injection" in title or vuln_type == "sqli"
            is_cmdi = "command injection" in title or vuln_type == "cmdi"
            is_rce = "rce" in title or "remote code" in title
            is_lfi = "file inclusion" in title or "lfi" in title or "path traversal" in title

            if not (is_sqli or is_cmdi or is_rce or is_lfi):
                continue

            logger.info("CTF ESCALATION: %s confirmed — queuing flag extraction", title)

            # Common flag paths for CTF challenges
            flag_paths = ["/flag", "/flag.txt", "/etc/flag", "/root/flag.txt",
                          "/app/flag.txt", "/home/flag.txt", "/var/flag.txt"]

            # 1. Direct shell flag read (works if we have any code execution)
            key = "shell:cat_flags"
            if key not in self._ctf_flag_extraction_tried:
                self._ctf_flag_extraction_tried.add(key)
                cat_cmd = " || ".join(f"cat {p}" for p in flag_paths)
                cat_cmd += " || find / -name 'flag*' -maxdepth 3 -exec cat {} \\; 2>/dev/null"
                self._ctf_exploitation_queue.append({
                    "action_type": "shell",
                    "target": cat_cmd,
                    "params": {"timeout": "30"},
                    "reasoning": f"CTF ESCALATION: {title} confirmed — extracting flag via shell",
                })

            # 2. SQLMap file-read escalation (if SQLi confirmed)
            if is_sqli:
                vuln_url = finding.get("url", "")
                if vuln_url:
                    for flag_path in flag_paths[:3]:  # Top 3 paths
                        key = f"sqlmap_fileread:{flag_path}"
                        if key not in self._ctf_flag_extraction_tried:
                            self._ctf_flag_extraction_tried.add(key)
                            self._ctf_exploitation_queue.append({
                                "action_type": "cli_tool",
                                "target": "vuln.sqli",
                                "params": {
                                    "target": vuln_url,
                                    "base_url": vuln_url,
                                    "extra_flags": f"--file-read={flag_path}",
                                    "exploitation_mode": "true",
                                },
                                "reasoning": f"CTF ESCALATION: SQLi confirmed at {vuln_url} — reading {flag_path}",
                            })

            # 3. Commix OS command execution (if CMDi confirmed)
            if is_cmdi:
                key = "commix:flag"
                if key not in self._ctf_flag_extraction_tried:
                    self._ctf_flag_extraction_tried.add(key)
                    self._ctf_exploitation_queue.append({
                        "action_type": "shell",
                        "target": f"cat /flag && cat /flag.txt",
                        "params": {"timeout": "30"},
                        "reasoning": f"CTF ESCALATION: CMDi confirmed — reading flag via OS command",
                    })

            # 4. LFI path traversal
            if is_lfi and base_url:
                key = "lfi:traversal"
                if key not in self._ctf_flag_extraction_tried:
                    self._ctf_flag_extraction_tried.add(key)
                    self._ctf_exploitation_queue.append({
                        "action_type": "http_request",
                        "target": f"{base_url}/../../../../etc/flag",
                        "params": {"method": "GET"},
                        "reasoning": "CTF ESCALATION: LFI confirmed — path traversal to flag",
                    })

        if self._ctf_exploitation_queue:
            logger.info("CTF exploitation queue: %d actions queued", len(self._ctf_exploitation_queue))

    async def _maybe_send_heartbeat(self):
        """Send heartbeat to swarm manager or via HTTP fallback."""
        now = datetime.now(timezone.utc)
        if (now - self._last_heartbeat).total_seconds() < HEARTBEAT_INTERVAL_SECONDS:
            return

        status_payload = {
            "memory_summary": self.memory.summarize(),
            "findings_count": len(self.memory.potential_findings),
            "actions_count": len(self.memory.actions),
            "iteration": getattr(self, '_iteration_count', 0),
        }

        if self.swarm_manager:
            await self.swarm_manager.heartbeat(
                agent_id=self.agent_id,
                status=status_payload,
            )
        elif self.run_id and self.api_base_url:
            try:
                import httpx
                token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
                url = f"{self.api_base_url}/api/v1/runs/{self.run_id}/swarm/agents/heartbeat"
                agent_index = os.getenv("AGENT_INDEX", "")
                display_name = f"Kali-{agent_index} {self.specialty_name}" if agent_index else f"Kali {self.specialty_name}"
                payload = {
                    "agent_id": self.agent_id,
                    "status": "WORKING",
                    "stats_json": status_payload,
                    "name": display_name,
                    "specialty": self.specialty_name,
                }
                async with httpx.AsyncClient(verify=False) as client:
                    await client.post(
                        url, json=payload,
                        headers={"X-Internal-Token": token},
                        timeout=5.0,
                    )
            except Exception as e:
                logger.debug("HTTP heartbeat failed: %s", e)

        self._last_heartbeat = now

    async def _maybe_upload_screenshot(self, action: Dict = None, result: Dict = None):
        """Capture and upload a screenshot for the UI desktop viewer + training."""
        now = datetime.now(timezone.utc)
        if (now - self._last_screenshot_upload).total_seconds() < SCREENSHOT_INTERVAL_SECONDS:
            return

        # Get screenshot from browser if available
        screenshot_b64 = None
        window_title = None

        if self._browser_loop and hasattr(self._browser_loop, '_page') and self._browser_loop._page:
            try:
                page = self._browser_loop._page
                screenshot_bytes = await asyncio.wait_for(
                    page.screenshot(type="jpeg", quality=60),
                    timeout=5.0,
                )
                screenshot_b64 = base64.b64encode(screenshot_bytes).decode()
                window_title = await page.title()
            except Exception as e:
                logger.debug("Screenshot capture failed: %s", e)

        # Fallback: try scrot for desktop screenshot (Kali with Xvfb)
        if not screenshot_b64 and os.getenv("DISPLAY"):
            try:
                import subprocess
                proc = await asyncio.create_subprocess_exec(
                    "scrot", "-q", "60", "/tmp/agent_screenshot.jpg",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                await asyncio.wait_for(proc.wait(), timeout=5.0)
                if proc.returncode == 0:
                    with open("/tmp/agent_screenshot.jpg", "rb") as f:
                        screenshot_b64 = base64.b64encode(f.read()).decode()
            except Exception as e:
                logger.debug("Scrot screenshot failed: %s", e)

        if not screenshot_b64:
            return

        # Upload asynchronously (fire-and-forget)
        self._screenshot_frame_counter += 1
        self._last_screenshot_upload = now

        action_summary = None
        llm_reasoning = None
        if action:
            action_summary = f"{action.get('action_type', 'unknown')}: {action.get('target', '')[:100]}"
            llm_reasoning = action.get("params", {}).get("goal", "") or action.get("reasoning", "")

        asyncio.create_task(self._do_upload_screenshot(
            screenshot_b64,
            self._screenshot_frame_counter,
            action_summary,
            llm_reasoning,
            window_title,
        ))

    async def _do_upload_screenshot(self, b64: str, frame_num: int,
                                     action_summary: str = None,
                                     reasoning: str = None,
                                     window_title: str = None):
        """Upload screenshot to the control plane API (non-blocking)."""
        try:
            import httpx
            token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
            url = f"{self.api_base_url}/api/v1/internal/runs/{self.run_id}/kali-agents/{self.agent_id}/screenshot"
            payload = {
                "agent_id": self.agent_id,
                "frame_number": frame_num,
                "screenshot_b64": b64,
                "action_summary": action_summary,
                "llm_reasoning": reasoning,
                "window_title": window_title,
            }
            async with httpx.AsyncClient(verify=False) as client:
                resp = await client.post(
                    url, json=payload,
                    headers={"X-Internal-Token": token},
                    timeout=15.0,
                )
                if resp.status_code != 200:
                    logger.debug("Screenshot upload returned %s: %s", resp.status_code, resp.text[:200])
        except Exception as e:
            logger.debug("Screenshot upload failed: %s", e)

    def _summarize_scope(self) -> str:
        """Summarize the scope for LLM context."""
        if not self.scope:
            return "No scope defined"

        parts = []
        for key in ("allowed_domains", "domains"):
            val = self.scope.get(key, [])
            if val and isinstance(val, list):
                parts.append(f"Allowed Domains: {', '.join(val[:10])}")
                break
        for key in ("start_url", "target_url", "base_url"):
            url = self.scope.get(key, "")
            if url:
                parts.append(f"Start URL: {url}")
                break
        if "urls" in self.scope:
            parts.append(f"URLs: {', '.join(self.scope['urls'][:10])}")
        if "wildcards" in self.scope:
            parts.append(f"Wildcards: {', '.join(self.scope['wildcards'][:5])}")
        if "excludes" in self.scope:
            parts.append(f"Excluded: {', '.join(self.scope['excludes'][:5])}")

        return "\n".join(parts) if parts else "Full scope available"

    async def _maybe_sync_discoveries(self):
        """Sync discoveries from other agents periodically."""
        if not self.run_id:
            return

        # Sync every 30 seconds
        now = datetime.now(timezone.utc)
        if (now - self._last_discovery_sync).total_seconds() < 30:
            return

        self._last_discovery_sync = now

        try:
            import httpx

            # Get discoveries relevant to our specialty
            spec_param = f"&for_role={self.specialty_name}" if self.specialty_name else ""
            url = f"{self.api_base_url}/api/v1/runs/{self.run_id}/discoveries/unconsumed?agent_id={self.agent_id}{spec_param}"

            async with httpx.AsyncClient() as client:
                token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
                headers = {"X-Internal-Token": token} if token else {}

                response = await client.get(url, headers=headers, timeout=10.0)
                if response.status_code == 200:
                    data = response.json()
                    discoveries = data.get("discoveries", [])

                    for discovery in discoveries:
                        # Add to memory
                        self.memory.add_shared_discovery(
                            discovery_type=discovery.get("discovery_type"),
                            discovery_value=discovery.get("discovery_value"),
                            context=discovery.get("context"),
                            from_agent=discovery.get("discovered_by_agent_id"),
                            from_role=discovery.get("discovered_by_role")
                        )

                        # Mark as consumed
                        disc_id = discovery.get("id")
                        if disc_id:
                            consume_url = f"{self.api_base_url}/api/v1/runs/{self.run_id}/discoveries/{disc_id}/consume?agent_id={self.agent_id}"
                            await client.post(consume_url, headers=headers, timeout=5.0)

                    if discoveries:
                        logger.info(f"Synced {len(discoveries)} discoveries from swarm")

        except Exception as e:
            logger.debug(f"Discovery sync failed: {e}")

    async def _share_discoveries(self, action: Dict, result: Dict):
        """Share discoveries with the swarm."""
        if not self.run_id:
            return

        discoveries_to_share = []

        # Extract discoveries from action results
        action_type = action.get("action_type", "")
        output = result.get("output", "")

        # Browser action discoveries
        if action_type == "browser" and result.get("success"):
            current_url = result.get("current_url", "")
            if current_url:
                discoveries_to_share.append({
                    "discovery_type": "endpoint",
                    "discovery_value": current_url,
                    "context": {"method": "browser", "action": action.get("action")}
                })

            # Extract forms found
            forms = result.get("forms_found", [])
            for form in forms:
                discoveries_to_share.append({
                    "discovery_type": "form",
                    "discovery_value": form.get("action", current_url),
                    "context": form
                })

        # CLI tool discoveries (in-process execution)
        elif action_type == "cli_tool" and result.get("success"):
            tool = action.get("target", "")
            parsed = result.get("parsed_output", [])

            if isinstance(parsed, list):
                for item in parsed[:50]:
                    if not isinstance(item, str):
                        continue
                    if item.startswith("http"):
                        discoveries_to_share.append({
                            "discovery_type": "endpoint",
                            "discovery_value": item,
                            "context": {"tool": tool}
                        })
                    elif "." in item and not item.startswith("-"):
                        discoveries_to_share.append({
                            "discovery_type": "subdomain",
                            "discovery_value": item,
                            "context": {"tool": tool}
                        })

        # Share discoveries via API
        if discoveries_to_share:
            try:
                import httpx
                async with httpx.AsyncClient() as client:
                    token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
                    headers = {
                        "X-Internal-Token": token,
                        "Content-Type": "application/json"
                    } if token else {"Content-Type": "application/json"}

                    for discovery in discoveries_to_share[:20]:  # Limit to 20 per action
                        url = f"{self.api_base_url}/api/v1/runs/{self.run_id}/discoveries"
                        payload = {
                            "discovery_type": discovery["discovery_type"],
                            "discovery_value": discovery["discovery_value"],
                            "context": discovery.get("context"),
                            "discovered_by_agent_id": self.agent_id,
                            "discovered_by_role": self.specialty_name
                        }

                        try:
                            await client.post(url, json=payload, headers=headers, timeout=5.0)
                        except Exception:
                            pass  # Non-critical, continue

                    logger.debug(f"Shared {len(discoveries_to_share)} discoveries with swarm")

            except Exception as e:
                logger.debug(f"Failed to share discoveries: {e}")

    async def _check_run_status(self) -> Optional[str]:
        """Check if the run is still active via the control plane API."""
        import httpx
        url = f"{self.api_base_url}/api/v1/internal/runs/{self.run_id}"
        token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
        headers = {"X-Internal-Token": token}
        async with httpx.AsyncClient() as client:
            resp = await client.get(url, headers=headers, timeout=5.0)
            if resp.status_code == 200:
                return resp.json().get("status")
        return None

    # ------------------------------------------------------------------
    # Phase 5: Exploit chain execution
    # ------------------------------------------------------------------

    @staticmethod
    def _topological_sort_chain(items: List[Dict]) -> List[Dict]:
        """Sort chain items by dependency order (topological sort)."""
        id_to_item = {item.get("id", f"item-{i}"): item for i, item in enumerate(items)}
        sorted_items: List[Dict] = []
        visited: set = set()

        def visit(item_id: str):
            if item_id in visited:
                return
            visited.add(item_id)
            item = id_to_item.get(item_id)
            if not item:
                return
            for dep in item.get("depends_on") or []:
                visit(dep)
            sorted_items.append(item)

        for item_id in id_to_item:
            visit(item_id)
        return sorted_items

    async def _execute_chain(
        self,
        chain_id: str,
        chain_items: List[Dict],
        chain_state,
        base_url: str,
    ) -> int:
        """Execute an exploit chain with state carry-over between steps.

        Returns total findings count from the chain.
        """
        total_findings = 0
        chain_state.status = "in_progress"
        _chain_start = _time.monotonic()
        _max_chain_duration = int(os.getenv("MAX_CHAIN_DURATION_SECONDS", "300"))

        for step_idx, item in enumerate(chain_items):
            if not self._running:
                break
            # Enforce chain timeout
            if (_time.monotonic() - _chain_start) > _max_chain_duration:
                logger.warning("Chain %s timed out after %ds — aborting", chain_id, _max_chain_duration)
                chain_state.status = "timeout"
                break

            item_id = item.get("id", f"step-{step_idx}")
            depends = item.get("depends_on") or []

            # Check dependency
            if depends and not chain_state.is_dependency_met(depends):
                logger.warning(
                    "Chain %s step %s: dependency not met (%s), aborting chain",
                    chain_id, item_id, depends,
                )
                chain_state.status = "failed"
                chain_state.step_results.append({
                    "step_id": item_id, "status": "skipped",
                    "reason": "dependency_not_met",
                })
                break

            # Inject state from previous steps into reasoning
            input_key = item.get("input_from_state", "")
            if input_key:
                prev_data = chain_state.get_state(input_key)
                if prev_data:
                    item["reasoning"] = (
                        f"{item.get('reasoning', '')}\n\n"
                        f"DATA FROM PREVIOUS STEP ({input_key}):\n{str(prev_data)[:1000]}"
                    )
                    # Inject extracted credentials as payloads
                    if isinstance(prev_data, dict):
                        for cred_key in ("username", "password", "token"):
                            if prev_data.get(cred_key):
                                item.setdefault("payloads", []).insert(0, prev_data[cred_key])

            logger.info(
                "=== CHAIN %s STEP %d/%d: %s on %s ===",
                chain_id, step_idx + 1, len(chain_items),
                item.get("vuln_type"), item.get("endpoint", base_url)[:60],
            )

            step_findings, step_state = await self._execute_chain_step(
                item, chain_state, base_url,
            )

            step_success = len(step_findings) > 0 or step_state.get("success", False)
            chain_state.step_results.append({
                "step_id": item_id,
                "status": "success" if step_success else "failed",
                "findings_count": len(step_findings),
            })

            state_key = item.get("state_key", "")
            if state_key and step_state:
                chain_state.set_state(state_key, step_state)

            # Persist chain state to Redis for crash recovery
            if self.discovery_queue and hasattr(self.discovery_queue, '_redis') and self.discovery_queue._redis:
                try:
                    import dataclasses as _dc
                    _state_json = json.dumps({
                        "chain_id": chain_state.chain_id,
                        "status": chain_state.status,
                        "current_step": step_idx,
                        "step_results": chain_state.step_results,
                    }, default=str)
                    self.discovery_queue._redis.set(
                        f"chain_state:{self.run_id}:{chain_id}",
                        _state_json,
                        ex=3600,
                    )
                except Exception:
                    pass

            # Persist findings from this step
            for finding in step_findings:
                finding["chain_id"] = chain_id
                finding["chain_step"] = item_id
                await self._persist_finding_to_api(finding)

            total_findings += len(step_findings)

            if not step_success:
                logger.warning("Chain %s step %s failed — aborting chain", chain_id, item_id)
                chain_state.status = "partial"
                break

            await self._maybe_send_heartbeat()

        if chain_state.status == "in_progress":
            chain_state.status = "completed"

        successful_steps = [r for r in chain_state.step_results if r["status"] == "success"]
        logger.info(
            "=== CHAIN %s %s: %d/%d steps succeeded, %d findings ===",
            chain_id, chain_state.status,
            len(successful_steps), len(chain_items), total_findings,
        )

        # Persist completed chain to API for reporting
        if total_findings > 0 and chain_state.status in ("completed", "partial"):
            try:
                import httpx
                url = f"{self.api_base_url}/api/v1/internal/runs/{self.run_id}/exploit-chains"
                token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
                chain_payload = {
                    "chain_id": chain_id,
                    "chain_steps": chain_state.step_results,
                    "total_impact": f"{len(successful_steps)} steps, {total_findings} findings",
                    "validation_status": chain_state.status,
                    "finding_ids": chain_state.finding_ids,
                }
                async with httpx.AsyncClient() as client:
                    resp = await client.post(
                        url, json=chain_payload,
                        headers={"X-Internal-Token": token, "Content-Type": "application/json"},
                        timeout=10.0,
                    )
                    if resp.status_code in (200, 201):
                        logger.info("Chain %s persisted to API", chain_id)
                    else:
                        logger.debug("Chain persist failed (status %d): %s", resp.status_code, resp.text[:100])
            except Exception as e:
                logger.debug("Chain persist error: %s", e)

        return total_findings

    async def _execute_chain_step(
        self,
        item: Dict,
        chain_state,
        base_url: str,
    ) -> tuple:
        """Execute a single chain step, extracting state for next steps.

        Returns (findings_list, extracted_state_dict).
        """
        import re as _re

        endpoint = item.get("endpoint", base_url)
        vuln_type = item.get("vuln_type", "unknown")
        tools = item.get("tools", [])
        payloads = item.get("payloads", [])
        reasoning = item.get("reasoning", "")
        browser_subgoals = item.get("browser_subgoals", [])
        script_template = item.get("script_template", "")
        item_findings: List[Dict] = []
        extracted_state: Dict = {}

        # Script template execution
        if script_template:
            script_params = {"url": endpoint}
            script_params.update({k: v for k, v in item.items() if k in ("headers", "body", "token")})
            # Pass credentials from chain state if available
            if chain_state.extracted_credentials:
                script_params.update(chain_state.extracted_credentials)
            script_result = await self._execute_script(script_template, script_params)
            if script_result.get("success") or (script_result.get("exit_code", 1) == 0):
                extracted_state["script_output"] = script_result.get("stdout", "")[:2000]
                try:
                    parsed = json.loads(script_result.get("stdout", ""))
                    extracted_state.update(parsed)
                except (json.JSONDecodeError, KeyError):
                    pass

        # Browser execution with sub-goals
        if browser_subgoals:
            subgoal_result = await self._execute_browser_subgoals(
                endpoint, browser_subgoals, chain_state, vuln_type,
            )
            item_findings.extend(subgoal_result.get("findings", []))
            # Extract state from browser results
            self._extract_chain_state_from_result(subgoal_result, extracted_state, chain_state)
        else:
            # Standard browser probe
            goal = f"Test for {vuln_type} at {endpoint}. {reasoning}"
            if payloads:
                goal += f"\nTry payloads: {', '.join(str(p) for p in payloads[:5])}"
            if chain_state.extracted_credentials:
                goal += f"\nAVAILABLE CREDENTIALS: {json.dumps(chain_state.extracted_credentials)}"
            browser_result = await self._execute_browser_action(
                endpoint, {"goal": goal, "max_iterations": 15},
            )
            item_findings.extend(browser_result.get("findings", []))
            self._extract_chain_state_from_result(browser_result, extracted_state, chain_state)

        # CLI tools
        for tool_id in tools:
            cmd_id = self._BINARY_TO_COMMAND.get(tool_id, tool_id)
            if cmd_id not in COMMAND_TO_RUNNER:
                continue
            cli_result = await self._execute_cli_tool(
                cmd_id, {"base_url": endpoint, "target": endpoint},
            )
            cli_findings = cli_result.get("findings", [])
            item_findings.extend(cli_findings)
            if cli_result.get("stdout"):
                extracted_state["cli_output"] = cli_result["stdout"][:2000]
                self._extract_chain_state_from_result(
                    {"stdout": cli_result["stdout"]}, extracted_state, chain_state,
                )

        extracted_state["success"] = len(item_findings) > 0
        return item_findings, extracted_state

    def _extract_chain_state_from_result(
        self, result: Dict, extracted_state: Dict, chain_state,
    ):
        """Extract credentials, tokens, URLs from browser/CLI result for chain state."""
        import re as _re

        text = (
            result.get("stdout", "")
            or result.get("page_content", "")
            or result.get("content", "")
            or ""
        )
        if not text:
            return

        # Extract credentials
        cred_patterns = {
            "password": r'(?:password|passwd|pass|pwd)\s*[:=]\s*["\']?([^\s"\'<>]{3,60})',
            "username": r'(?:username|user|email|login)\s*[:=]\s*["\']?([^\s"\'<>]{3,60})',
            "token": r'(?:api[_-]?key|token|secret|bearer)\s*[:=]\s*["\']?([^\s"\'<>]{8,200})',
        }
        for cred_type, pattern in cred_patterns.items():
            matches = _re.findall(pattern, text, _re.IGNORECASE)
            if matches:
                extracted_state.setdefault(cred_type, matches[0])
                chain_state.extracted_credentials[cred_type] = matches[0]

        # Extract internal URLs for SSRF chains
        internal_urls = _re.findall(
            r'https?://(?:localhost|127\.0\.0\.1|10\.\d+\.\d+\.\d+|172\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+)[^\s"\'<>]*',
            text,
        )
        if internal_urls:
            extracted_state["internal_urls"] = internal_urls[:10]
            chain_state.extracted_endpoints.extend(internal_urls[:10])

        # Extract cookies from browser result
        cookies = result.get("cookies", [])
        if cookies:
            chain_state.cookies = cookies

    async def _execute_browser_subgoals(
        self,
        endpoint: str,
        subgoals: List[str],
        chain_state=None,
        vuln_type: str = "",
    ) -> Dict:
        """Execute a sequence of browser sub-goals with intermediate progress tracking.

        Each sub-goal → separate browser session with focused iterations.
        Context from earlier sub-goals feeds forward to later ones.
        """
        all_findings: List[Dict] = []
        subgoal_results: List[Dict] = []
        accumulated_context = ""

        for idx, subgoal in enumerate(subgoals):
            if not self._running:
                break

            goal = f"SUB-GOAL {idx + 1}/{len(subgoals)} for {vuln_type}:\n{subgoal}\n"
            if chain_state and chain_state.extracted_credentials:
                goal += f"\nCREDENTIALS AVAILABLE: {json.dumps(chain_state.extracted_credentials)}"
            if accumulated_context:
                goal += f"\nPREVIOUS RESULTS:\n{accumulated_context[-800:]}"

            logger.info("  Browser sub-goal %d/%d: %s", idx + 1, len(subgoals), subgoal[:60])

            result = await self._execute_browser_action(
                endpoint, {"goal": goal, "max_iterations": 8},
            )

            findings = result.get("findings", [])
            all_findings.extend(findings)

            subgoal_results.append({
                "subgoal": subgoal[:100],
                "findings_count": len(findings),
                "status": "success" if findings else result.get("status", "unknown"),
            })

            # Accumulate context for next sub-goal
            if findings:
                accumulated_context += f"\nSub-goal {idx + 1} found: {[f.get('title', '?') for f in findings]}"
            page_content = result.get("page_content", "")
            if page_content:
                accumulated_context += f"\nPage state: {page_content[:200]}"

        return {
            "findings": all_findings,
            "subgoal_results": subgoal_results,
            "total_subgoals": len(subgoals),
            "completed_subgoals": len(subgoal_results),
        }

    async def _persist_discoveries_to_memory(self):
        """Persist agent discoveries to cross-run memory via API (fire-and-forget)."""
        customer_id = (self.scope.get("customer_id")
                       or self.scope.get("tenant_id")
                       or os.getenv("CUSTOMER_ID", ""))
        if not customer_id or not self.api_base_url:
            return

        token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
        headers = {"X-Internal-Token": token, "Content-Type": "application/json"}
        persisted = 0

        try:
            import httpx
            async with httpx.AsyncClient(timeout=10.0) as client:
                # Tech stack from target classification
                if self._target_classification:
                    tc = self._target_classification
                    tech_data = {
                        "framework": getattr(tc, "framework", ""),
                        "language": getattr(tc, "language", ""),
                        "database": getattr(tc, "database", ""),
                        "target_type": getattr(tc, "target_type", ""),
                        "waf_type": self._waf_type or "",
                        "last_scanned": datetime.now(timezone.utc).isoformat(),
                    }
                    resp = await client.put(
                        f"{self.api_base_url}/api/v1/memory/{customer_id}/technology_stack",
                        json={"memory_value": tech_data, "merge": True, "run_id": self.run_id},
                        headers=headers,
                    )
                    if resp.status_code in (200, 201):
                        persisted += 1

                # Discovered endpoints (top 50)
                discovered = getattr(self.memory, "discovered_endpoints", {})
                if discovered:
                    endpoints = []
                    for path, ctx in list(discovered.items())[:50]:
                        ep = {"path": path}
                        if isinstance(ctx, dict):
                            ep["method"] = ctx.get("method", "GET")
                            ep["auth_required"] = ctx.get("auth_required", False)
                        endpoints.append(ep)
                    resp = await client.put(
                        f"{self.api_base_url}/api/v1/memory/{customer_id}/api_endpoints",
                        json={"memory_value": {"endpoints": endpoints}, "merge": True, "run_id": self.run_id},
                        headers=headers,
                    )
                    if resp.status_code in (200, 201):
                        persisted += 1

                # Target patterns (WAF info, rate limiting behavior)
                scope_domains = self._get_scope_domains()
                domain = scope_domains[0] if scope_domains else ""
                if domain and (self._waf_type or self._waf_coordinator):
                    block_count = 0
                    try:
                        block_count = self._waf_coordinator.get_block_count(domain)
                    except Exception:
                        pass
                    patterns = {
                        "waf_detected": bool(self._waf_type),
                        "waf_vendor": self._waf_type or "",
                        "block_count": block_count,
                        "last_scanned": datetime.now(timezone.utc).isoformat(),
                    }
                    resp = await client.put(
                        f"{self.api_base_url}/api/v1/memory/{customer_id}/target_patterns",
                        json={"memory_value": patterns, "merge": True, "run_id": self.run_id},
                        headers=headers,
                    )
                    if resp.status_code in (200, 201):
                        persisted += 1

            if persisted:
                logger.info("Persisted %d discovery categories to cross-run memory", persisted)
        except Exception as e:
            logger.debug("Failed to persist discoveries to memory: %s", e)

    async def _cleanup(self):
        """Cleanup resources before shutdown. Flush un-persisted findings."""
        # Flush findings from memory that haven't been sent to API.
        # Only flush findings with confidence >= 0.5 to avoid persisting
        # low-quality or rejected findings on shutdown.
        flushed = 0
        skipped = 0
        for finding in self.memory.potential_findings:
            if not getattr(finding, '_persisted', False):
                # Skip low-confidence findings (rejected, unverified)
                if getattr(finding, 'confidence', 0) < 0.5:
                    skipped += 1
                    continue
                # Skip findings tagged as rejected
                if finding.title.startswith("[REJECTED]"):
                    skipped += 1
                    continue
                await self._persist_finding_to_api({
                    "title": finding.title,
                    "type": finding.vulnerability_type,
                    "severity": finding.severity.upper() if finding.severity else "MEDIUM",
                    "url": finding.location,
                    "evidence_text": json.dumps(finding.evidence) if finding.evidence else "",
                    "exploit_evidence": finding.evidence if isinstance(finding.evidence, dict) else {},
                })
                finding._persisted = True
                flushed += 1
        if skipped:
            logger.info("Cleanup: flushed %d findings, skipped %d low-confidence/rejected", flushed, skipped)

        # Persist discoveries to cross-run memory before shutdown
        try:
            await self._persist_discoveries_to_memory()
        except Exception as e:
            logger.debug("Discovery persistence failed during cleanup: %s", e)

        if self._browser_loop:
            try:
                await self._browser_loop.cleanup()
            except Exception:
                pass
        logger.info(
            "Agent %s cleanup complete — %d findings flushed, %d total potential findings",
            self.agent_id, flushed, len(self.memory.potential_findings),
        )


class K8sDeployer:
    """Deploy K8s resources from within an agent."""

    def __init__(self):
        self.namespace = os.getenv("AGENT_NAMESPACE", "vext-runs")
        self._k8s = None

    def _get_k8s_client(self):
        if not self._k8s:
            from kubernetes import client, config
            try:
                config.load_incluster_config()
            except Exception:
                config.load_kube_config()
            self._k8s = client.BatchV1Api()
        return self._k8s

    async def spawn_tool_pod(self, tool_image: str, args: List[str]) -> Dict:
        """Spawn a specialized tool as a K8s pod."""
        from kubernetes import client

        k8s = self._get_k8s_client()
        job_name = f"vext-tool-{uuid4().hex[:8]}"

        container = client.V1Container(
            name="tool",
            image=tool_image,
            args=args,
        )

        pod_template = client.V1PodTemplateSpec(
            metadata=client.V1ObjectMeta(labels={"app": "vext-tool"}),
            spec=client.V1PodSpec(
                restart_policy="Never",
                containers=[container]
            )
        )

        job = client.V1Job(
            api_version="batch/v1",
            kind="Job",
            metadata=client.V1ObjectMeta(name=job_name),
            spec=client.V1JobSpec(
                template=pod_template,
                backoff_limit=1
            )
        )

        k8s.create_namespaced_job(namespace=self.namespace, body=job)
        return {"status": "created", "job_name": job_name}

    async def create_scan_job(self, target: str, duration: int) -> Dict:
        """Create a long-running scan job."""
        # Similar to spawn_tool_pod but with different settings
        return await self.spawn_tool_pod(
            tool_image="projectdiscovery/nuclei:latest",
            args=["-u", target, "-t", "cves/", "-timeout", str(duration)]
        )
