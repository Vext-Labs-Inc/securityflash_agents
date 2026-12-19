"""
VEXT AGI Security Agent Loop
=============================

Unified perception-reasoning-planning-action-learning loop that chains:
  - Vision encoder (SigLIP via HTTP sidecar) for screenshot analysis
  - Brain v4 (GNN + Transformer + MCTS via HTTP sidecar) for fast decisions
  - Cipher LLM (vLLM sidecar or Bedrock fallback) for deep reasoning
  - Best-of-N sampling with Brain v4 Q-scoring
  - Chain-of-Verification for plan validation
  - Security RAG for context enrichment
  - Curiosity module for exploration incentive
  - Technique graph for attack surface memory
  - Adapter hot-swapping based on detected domain

Design invariants
-----------------
- Brain v4 handles ~70 % of decisions via fast path (<15 ms).
- Pentest-7B handles ~20 % via medium path (~200 ms) when Brain 0.5-0.9.
- Cipher is called only when Brain confidence < 0.5 or 7B uncertain (~10 %).
- Vision is called only when the browser is active (screenshot available).
- RAG enriches every reasoning call with findings/CVEs/cross-run learnings.
- All learning is real-time; the training buffer is flushed to S3 at run end.
- No ORM imports — raw SQL only (via sqlalchemy.text) to avoid mapper conflicts.
- All sidecar calls degrade gracefully: on timeout/error, fall back to Bedrock.
- Fully async; the caller drives the loop via await agent.run(target).

Sidecar ports (per-pod injection):
  - Brain v4:     http://localhost:8081  (brain-cpu container)
  - Vision:       http://localhost:8082  (vision-server container)
  - Cipher:       http://localhost:8083  (vllm or passthrough to Bedrock)
  - Pentest-7B:   http://pentest-7b.vext.svc.cluster.local:8001 (cluster service)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import httpx

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants derived from Brain v4 / state_encoder
# ---------------------------------------------------------------------------

# Matches ml/rl/state_encoder.py ACTION_VOCAB (58 tools)
ACTION_VOCAB: List[str] = [
    # Recon / OSINT
    "recon.subfinder", "recon.amass", "recon.dnsx", "recon.shodan",
    "recon.whois", "recon.cert_transparency",
    # Enumeration
    "enum.gobuster", "enum.ffuf", "enum.dirb", "enum.arjun",
    "enum.kiterunner", "enum.httpx",
    # Scanning
    "scan.nuclei", "scan.nmap", "scan.naabu", "scan.sslyze",
    "scan.testssl", "scan.nikto",
    # Injection
    "inject.sqlmap", "inject.commix", "inject.nosqlmap",
    # XSS
    "xss.dalfox", "xss.crlfuzz",
    # Auth
    "auth.jwt_tool", "auth.hydra",
    # Secrets
    "secret.trufflehog", "secret.gitleaks", "secret.secretfinder",
    # Code analysis
    "sast.semgrep", "sast.trivy", "sast.bandit",
    # Browser actions
    "browser.navigate", "browser.click", "browser.fill_form",
    "browser.submit", "browser.screenshot", "browser.extract",
    "browser.intercept", "browser.fuzz_params",
    # Cloud / infra
    "cloud.s3_enum", "cloud.iam_audit", "cloud.lambda_enum",
    "cloud.iam_privesc", "cloud.assume_role", "cloud.ec2_imds",
    # Race condition
    "race.parallel_flood", "race.timing_probe",
    # Container / K8s
    "container.escape_check", "container.sock_abuse", "k8s.rbac_enum",
    # AI red team
    "ai.prompt_inject", "ai.jailbreak", "ai.rag_poison",
    "ai.model_extract", "ai.agent_hijack",
    # HTTP Request Smuggling
    "smuggle.clte", "smuggle.tecl", "smuggle.h2",
    # Prototype Pollution
    "exploit.proto_pollution",
    # Source Map / Build Artifact Recon
    "recon.source_maps",
    # Intel — breach + CT monitoring
    "intel.breach_query", "intel.ct_monitor",
    # Behavioral fuzzing
    "fuzz.workflow", "fuzz.boundary", "fuzz.price", "fuzz.mass_assign",
    # Auth confusion testing
    "auth.token_reuse", "auth.jwt_attack", "auth.oauth_abuse",
    # Cache poisoning
    "cache.poison_probe", "cache.unkeyed_headers",
    # Auth timing oracle
    "auth.timing_oracle",
    # Utility — 3 tools (not 4: noop removed to match Brain v4 ONNX model's 60-dim output)
    "util.report_finding", "util.validate_finding",
    "util.wait",
    # Skills — composable multi-step procedures (appended at runtime)
    # Placeholder entries so Brain v4 can reference skill actions.
    # Full list is populated dynamically from SkillRegistry.
    "skill.full_recon", "skill.subdomain_takeover_check",
    "skill.technology_fingerprint", "skill.js_secret_hunt",
    "skill.test_sqli_all_params", "skill.test_xss_reflected",
    "skill.test_ssti", "skill.test_command_injection",
    "skill.test_jwt_security", "skill.brute_force_login",
    "skill.test_oauth_flows", "skill.test_idor",
    "skill.aws_ssrf_to_creds", "skill.s3_bucket_audit",
    "skill.k8s_escape_check",
    "skill.chain_xss_to_ato", "skill.chain_ssrf_to_rce",
    "skill.chain_idor_to_data_exfil",
    "skill.generate_detection_rules", "skill.compliance_gap_analysis",
]

# Matches ml/rl/state_encoder.py ACTION_TYPE_VOCAB (6 types)
ACTION_TYPES: List[str] = [
    "recon", "enumeration", "scanning", "exploitation", "browser", "reporting",
]

# Domain adapter names — mirrors Cipher fine-tuning adapter registry
DOMAIN_ADAPTERS: List[str] = [
    "base",
    "web_app_security",
    "api_security",
    "cloud_security",
    "smart_contract",
    "mobile_security",
    "iot_security",
    "ai_red_team",
    "compliance_automation",
    "cryptographic_analysis",
    "supply_chain",
    "kubernetes_security",
]

# Adapter detection keywords (lowercase match against raw context)
_ADAPTER_KEYWORDS: List[Tuple[str, str]] = [
    ("solidity", "smart_contract"),
    ("ethereum", "smart_contract"),
    ("contract address", "smart_contract"),
    ("aws", "cloud_security"),
    ("s3://", "cloud_security"),
    ("lambda", "cloud_security"),
    ("gcp", "cloud_security"),
    ("azure", "cloud_security"),
    ("kubernetes", "kubernetes_security"),
    ("k8s", "kubernetes_security"),
    ("kubectl", "kubernetes_security"),
    ("openai", "ai_red_team"),
    ("langchain", "ai_red_team"),
    ("embedding", "ai_red_team"),
    ("llm", "ai_red_team"),
    ("chatbot", "ai_red_team"),
    ("rag", "ai_red_team"),
    ("graphql", "api_security"),
    ("rest api", "api_security"),
    ("grpc", "api_security"),
    ("pci", "compliance_automation"),
    ("gdpr", "compliance_automation"),
    ("hipaa", "compliance_automation"),
    ("ios", "mobile_security"),
    ("android", "mobile_security"),
    ("apk", "mobile_security"),
    ("firmware", "iot_security"),
    ("iot", "iot_security"),
    ("mqtt", "iot_security"),
    ("rsa", "cryptographic_analysis"),
    ("aes", "cryptographic_analysis"),
    ("tls", "cryptographic_analysis"),
    ("supply chain", "supply_chain"),
    ("npm", "supply_chain"),
    ("pypi", "supply_chain"),
    ("docker", "supply_chain"),
]


# ---------------------------------------------------------------------------
# Structured tool definition for Cipher tool-calling
# ---------------------------------------------------------------------------

CIPHER_ACTION_TOOL: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "decide_action",
        "description": (
            "Decide the next security testing action to execute against the "
            "target. Choose the most effective tool based on the current state, "
            "previous results, and attack surface knowledge."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action_type": {
                    "type": "string",
                    "enum": ACTION_TYPES,
                    "description": "High-level action category.",
                },
                "tool": {
                    "type": "string",
                    "enum": ACTION_VOCAB,
                    "description": "Specific tool to execute.",
                },
                "target": {
                    "type": "string",
                    "description": "Target URL, IP, or endpoint to test.",
                },
                "params": {
                    "type": "object",
                    "description": "Tool-specific parameters.",
                    "additionalProperties": True,
                },
                "reasoning": {
                    "type": "string",
                    "description": "Brief reasoning for this action choice.",
                },
            },
            "required": ["action_type", "tool", "target", "reasoning"],
        },
    },
}

_CHAIN_FOLLOW_UPS: List[Tuple[str, str, str, Dict[str, Any]]] = [
    ("scan.nuclei", "sqli", "inject.sqlmap", {}),
    ("scan.nuclei", "xss", "xss.dalfox", {}),
    ("scan.nuclei", "cve-", "scan.nuclei", {"severity": "critical"}),
    ("scan.nuclei", "lfi", "inject.commix", {}),
    ("recon.subfinder", "found", "scan.naabu", {}),
    ("recon.amass", "found", "scan.naabu", {}),
    ("scan.naabu", "open", "scan.nmap", {"flags": "-sV -sC"}),
    ("enum.gobuster", "status: 200", "scan.nuclei", {}),
    ("enum.ffuf", "status: 200", "scan.nuclei", {}),
    ("inject.sqlmap", "injectable", "inject.sqlmap", {"flags": "--os-shell"}),
    ("secret.trufflehog", "verified", "util.report_finding", {}),
    ("secret.gitleaks", "found", "util.report_finding", {}),
    ("sast.semgrep", "finding", "util.report_finding", {}),
]

_MAX_CHAIN_DEPTH = 3


# ---------------------------------------------------------------------------
# Supporting dataclasses
# ---------------------------------------------------------------------------

_DEFAULT_BRAIN_URL = os.getenv("AGI_BRAIN_URL", "http://localhost:8081")
_DEFAULT_VISION_URL = os.getenv("AGI_VISION_URL", "http://localhost:8082")
_DEFAULT_VLLM_URL = os.getenv("AGI_VLLM_URL", "http://localhost:8083")


@dataclass
class LLMConfig:
    """Configuration for the Cipher LLM client."""
    # vLLM sidecar (preferred — fastest)
    vllm_url: str = _DEFAULT_VLLM_URL
    vllm_model: str = "vext/cipher-32b"
    vllm_timeout_s: float = 30.0

    # CIPHER vLLM (preferred — self-hosted model)
    cipher_model: str = os.getenv("CIPHER_MODEL", "cipher-v100")
    cipher_url: str = os.getenv("CIPHER_VLLM_URL", "http://cipher-vllm.vext.svc.cluster.local:8000/v1")

    # Bedrock fallback (when CIPHER is down)
    bedrock_model_id: str = "us.anthropic.claude-sonnet-4-6"
    bedrock_region: str = "us-east-1"

    # Pentest-7B middle tier (vLLM endpoint for trained 7B model)
    pentest_7b_url: str = os.getenv(
        "PENTEST_7B_URL",
        "http://pentest-7b.vext.svc.cluster.local:8001/v1",
    )
    pentest_7b_enabled: bool = os.getenv("PENTEST_7B_ENABLED", "false").lower() == "true"
    pentest_7b_confidence_threshold: float = float(
        os.getenv("PENTEST_7B_CONFIDENCE_THRESHOLD", "0.8")
    )

    # Generation params
    temperature: float = 0.3
    max_tokens: int = 2048


@dataclass
class AGIAgentConfig:
    """Full configuration for AGISecurityAgent."""
    # Identity
    run_id: str = ""
    agent_id: str = ""
    specialty: str = "agi_unified"

    # Sidecar URLs (defaults read from env vars with localhost fallback)
    brain_url: str = _DEFAULT_BRAIN_URL
    vision_url: str = _DEFAULT_VISION_URL

    # LLM
    llm_config: LLMConfig = field(default_factory=LLMConfig)

    # Loop bounds
    max_iterations: int = 500
    decision_interval_s: float = 0.5

    # Brain v4 fast-path confidence threshold
    brain_confidence_threshold: float = 0.9

    # Best-of-N sampling count (Cipher reasoning candidates)
    bon_n: int = 5

    # Curiosity exploration threshold
    curiosity_threshold: float = 0.7

    # Training buffer flush interval (iterations)
    training_flush_interval: int = 50

    # Infra
    db_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", ""))
    redis_url: str = field(default_factory=lambda: os.getenv("REDIS_URL", ""))
    api_base_url: str = field(
        default_factory=lambda: os.getenv(
            "CONTROL_PLANE_INTERNAL_URL",
            "http://vext-api.vext.svc.cluster.local:8000",
        )
    )
    internal_token: str = field(
        default_factory=lambda: os.getenv("INTERNAL_SERVICE_TOKEN", "")
    )
    s3_training_bucket: str = field(
        default_factory=lambda: os.getenv("S3_TRAINING_BUCKET", "vext-training-data")
    )


@dataclass
class TargetConfig:
    """Target description passed to the AGI agent."""
    start_url: str = ""
    scope: Dict[str, Any] = field(default_factory=dict)
    tech_stack: Dict[str, str] = field(default_factory=dict)
    customer_id: str = ""
    program_id: str = ""
    mission_brief: str = ""
    objective: str = ""  # CVE-Bench / XBOW high-priority directive

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start_url": self.start_url,
            "tech_stack": self.tech_stack,
            "domain": self._primary_domain(),
            "customer_id": self.customer_id,
            "program_id": self.program_id,
        }

    def _primary_domain(self) -> str:
        from urllib.parse import urlparse
        try:
            return urlparse(self.start_url).hostname or ""
        except Exception:
            return ""


@dataclass
class EnrichedState:
    """All perception outputs combined into a single state object."""
    # Numeric state vector for Brain v4 (RAW_STATE_DIM floats)
    vector: List[float] = field(default_factory=list)

    # Visual tokens from Vision sidecar — None when browser is idle
    # Shape when present: (729, 5120) — SigLIP patches projected to Cipher space
    screenshot_tokens: Optional[List[float]] = None

    # Graph embedding from Brain v4 GNN (128-dim)
    graph_embedding: Optional[List[float]] = None

    # Temporal embedding from Brain v4 sequence transformer (256-dim)
    history_embedding: Optional[List[float]] = None

    # RAG-enriched context string (injected into Cipher prompt)
    rag_context: str = ""

    # Raw human-readable context for CoVe verification
    raw_context: str = ""

    # Current page HTML (truncated) — set when browser is active
    page_html: str = ""

    # Current URL
    current_url: str = ""


@dataclass
class ActionPlan:
    """Output of the reasoning phase (Cipher + Best-of-N + CoVe)."""
    # Raw text from Cipher
    text: str = ""

    # Parsed action fields
    action_type: str = "recon"
    tool: str = "recon.subfinder"
    target: str = ""
    params: Dict[str, Any] = field(default_factory=dict)

    # Brain v4 action indices (for fast-path)
    action_type_idx: int = 0
    tool_idx: int = 0

    # Scoring
    q_score: float = 0.0
    confidence: float = 0.0

    # Reasoning trace (for training flywheel)
    reasoning: str = ""

    # Source: "brain_fast" | "brain_mcts" | "cipher_bon" | "cipher_cove"
    source: str = "brain_fast"

    # CoVe-verified plan steps (if CoVe ran)
    verified_steps: List[str] = field(default_factory=list)


@dataclass
class ActionResult:
    """Output of executing one action."""
    success: bool = False
    output: str = ""
    error: str = ""
    failure_class: Optional[str] = None

    # Reward signal for training
    reward: float = 0.0

    # Next-state vector (encoded after action)
    state_vector: List[float] = field(default_factory=list)

    # Finding discovered (if any)
    finding: Optional[Dict[str, Any]] = None

    # Elapsed wall time
    elapsed_ms: float = 0.0


@dataclass
class AgentResult:
    """Final result from a completed AGI agent run."""
    run_id: str = ""
    agent_id: str = ""
    iterations: int = 0
    findings_submitted: int = 0
    training_samples_buffered: int = 0
    stop_reason: str = "max_iterations"
    elapsed_s: float = 0.0


# ---------------------------------------------------------------------------
# HTTP sidecar clients
# ---------------------------------------------------------------------------

class BrainV4Client:
    """
    Thin async HTTP client for the Brain v4 sidecar (port 8081).

    Endpoints used:
      POST /predict/v4       — full path with MCTS (<50 ms), fast path if confidence high
      POST /predict/v4/fast  — fast path only (<15 ms)
      POST /predict/v4/graph_embed  — GNN embedding for technique graph
      POST /predict/v4/curiosity    — intrinsic curiosity score
      GET  /health           — readiness check
    """

    def __init__(self, url: str = _DEFAULT_BRAIN_URL, timeout_s: float = 0.2):
        self._url = url.rstrip("/")
        self._timeout = timeout_s
        self._client: Optional[httpx.AsyncClient] = None
        self._healthy = False

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self._url,
                timeout=self._timeout,
            )
        return self._client

    async def health_check(self) -> bool:
        try:
            c = await self._get_client()
            r = await c.get("/health")
            self._healthy = r.status_code == 200
        except Exception:
            self._healthy = False
        return self._healthy

    async def predict(
        self,
        state: List[float],
        action_history: Optional[List[List[float]]] = None,
        graph: Optional[Dict[str, Any]] = None,
        agent_messages: Optional[List[List[float]]] = None,
    ) -> Dict[str, Any]:
        """
        Fast-path prediction. Returns action_type_idx, tool_idx, target_priority,
        strategy_idx, confidence, curiosity_score.

        Falls back to a zero-confidence stub on any error.
        """
        payload: Dict[str, Any] = {"state": state}
        if action_history:
            payload["action_history"] = action_history
        if graph:
            payload["graph"] = graph
        if agent_messages:
            payload["agent_messages"] = agent_messages

        try:
            c = await self._get_client()
            r = await c.post("/predict/v4/fast", json=payload)
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            logger.debug("Brain v4 predict failed: %s", exc)
            return {
                "action_type_idx": 0,
                "tool_idx": 0,
                "target_priority": [0],
                "strategy_idx": 0,
                "confidence": 0.0,
                "curiosity_score": 0.0,
            }

    async def predict_full(
        self,
        state: List[float],
        action_history: Optional[List[List[float]]] = None,
        graph: Optional[Dict[str, Any]] = None,
        mcts_simulations: int = 50,
    ) -> Dict[str, Any]:
        """
        Full path with MCTS lookahead. Same response schema as predict,
        plus 'mcts_value' and 'mcts_simulations_run'.
        """
        payload: Dict[str, Any] = {
            "state": state,
            "mcts_simulations": mcts_simulations,
        }
        if action_history:
            payload["action_history"] = action_history
        if graph:
            payload["graph"] = graph

        try:
            c = await self._get_client()
            r = await c.post("/predict/v4", json=payload, timeout=0.1)
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            logger.debug("Brain v4 predict_full failed: %s", exc)
            return await self.predict(state, action_history, graph)

    async def get_graph_embedding(
        self, graph: Dict[str, Any]
    ) -> Optional[List[float]]:
        """Get GNN embedding for the current technique graph state."""
        if not graph:
            return None
        try:
            c = await self._get_client()
            r = await c.post("/predict/v4/graph_embed", json={"graph": graph})
            r.raise_for_status()
            return r.json().get("embedding")
        except Exception as exc:
            logger.debug("Brain v4 graph_embed failed: %s", exc)
            return None

    async def get_curiosity_score(
        self,
        state: List[float],
        action_idx: int,
        next_state: List[float],
    ) -> float:
        """Intrinsic curiosity reward from the forward / inverse dynamics models."""
        try:
            c = await self._get_client()
            r = await c.post(
                "/predict/v4/curiosity",
                json={
                    "state": state,
                    "action_idx": action_idx,
                    "next_state": next_state,
                },
            )
            r.raise_for_status()
            return float(r.json().get("curiosity_score", 0.0))
        except Exception as exc:
            logger.debug("Brain v4 curiosity failed: %s", exc)
            return 0.0

    async def close(self):
        if self._client and not self._client.is_closed:
            await self._client.aclose()


class VisionClient:
    """
    Async HTTP client for the Vision sidecar (port 8082).

    The sidecar runs SigLIP + VisionProjector and returns the projected
    visual tokens (729 x 5120) as a flat float list for direct injection
    into Cipher's context string (base64 or as a summary description).

    Since Cipher is called via HTTP (not direct model forward), we request
    a compact TEXT DESCRIPTION of the screenshot instead of raw embeddings —
    this is more practical when Cipher is accessed via the Bedrock API.
    """

    def __init__(self, url: str = _DEFAULT_VISION_URL, timeout_s: float = 2.0):
        self._url = url.rstrip("/")
        self._timeout = timeout_s
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self._url,
                timeout=self._timeout,
            )
        return self._client

    async def describe(self, screenshot_b64: str) -> str:
        """
        Send a base64-encoded screenshot and receive a security-focused
        text description of the UI state.

        The vision sidecar runs SigLIP to extract patch features, then
        uses a compact classifier to produce a description covering:
        - Page type (login, dashboard, API explorer, etc.)
        - Visible forms and input fields
        - Error messages or security-relevant banners
        - Detected frameworks (React, Angular, etc.)

        Falls back to empty string if sidecar is unavailable.
        """
        try:
            c = await self._get_client()
            r = await c.post(
                "/v1/describe",
                json={"screenshot_b64": screenshot_b64},
            )
            r.raise_for_status()
            return r.json().get("description", "")
        except Exception as exc:
            logger.debug("Vision sidecar describe failed: %s", exc)
            return ""

    async def encode(self, screenshot_b64: str) -> Optional[List[float]]:
        """
        Return the raw projected visual token embedding (flattened 729x5120)
        for use with local Brain v4 scoring.

        Only used when Brain v4 sidecar and Vision sidecar are co-located
        and both running locally. In prod Bedrock mode this path is skipped.
        """
        try:
            c = await self._get_client()
            r = await c.post(
                "/v1/encode",
                json={"screenshot_b64": screenshot_b64},
            )
            r.raise_for_status()
            return r.json().get("tokens")
        except Exception as exc:
            logger.debug("Vision sidecar encode failed: %s", exc)
            return None

    async def close(self):
        if self._client and not self._client.is_closed:
            await self._client.aclose()


class CipherClient:
    """
    Async LLM client for Cipher reasoning.

    Priority order:
      1. vLLM sidecar at localhost:8083 (Qwen3-32B with domain adapters)
      2. Bedrock fallback (Claude Sonnet via AWS)

    Adapter hot-swapping is forwarded to the vLLM sidecar via a metadata
    header. When the sidecar is unavailable, adapters are silently ignored
    and Bedrock handles all calls.
    """

    def __init__(self, config: LLMConfig):
        self._cfg = config
        self._vllm_client: Optional[httpx.AsyncClient] = None
        self._current_adapter: str = "base"
        self._vllm_healthy: Optional[bool] = None  # None = untested

        # CIPHER ModelRouter provider (preferred path)
        self._cipher_provider = None
        self._llm_provider_type = os.getenv("VEXT_LLM_PROVIDER", "cipher").lower()

        # Lazy Bedrock client (boto3 — sync, run in executor)
        self._bedrock = None

        # Try CIPHER first, Bedrock as fallback
        if self._llm_provider_type == "cipher":
            try:
                from apps.llm.model_router import get_provider
                self._cipher_provider = get_provider("cipher")
                logger.info(
                    "CIPHER provider initialized (model=%s, url=%s)",
                    config.cipher_model, config.cipher_url,
                )
            except Exception as exc:
                logger.warning(
                    "CIPHER provider init failed — will fall back to Bedrock. Error: %s", exc,
                )

        # Validate Bedrock credentials as fallback
        try:
            import boto3
            sts = boto3.client("sts", region_name=config.bedrock_region)
            sts.get_caller_identity()
            logger.info(
                "Bedrock credentials validated (region=%s, model=%s)",
                config.bedrock_region, config.bedrock_model_id,
            )
        except Exception as exc:
            logger.warning(
                "Bedrock credentials not available — Cipher will rely on vLLM sidecar only. "
                "Error: %s", exc,
            )

    # -- adapter management -----------------------------------------------

    async def switch_adapter(self, adapter_name: str) -> None:
        """
        Request the vLLM sidecar to activate a named LoRA adapter.

        The sidecar exposes POST /v1/adapter with {"adapter": "<name>"}.
        If the sidecar is unavailable this is a no-op.
        """
        if adapter_name == self._current_adapter:
            return
        try:
            c = await self._get_vllm_client()
            r = await c.post("/v1/adapter", json={"adapter": adapter_name}, timeout=1.0)
            if r.status_code == 200:
                logger.info(
                    "Cipher adapter: %s -> %s", self._current_adapter, adapter_name
                )
                self._current_adapter = adapter_name
        except Exception as exc:
            logger.debug("Cipher adapter switch failed (%s -> %s): %s",
                         self._current_adapter, adapter_name, exc)

    # -- generation -------------------------------------------------------

    async def generate(
        self,
        prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 2048,
        system: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """
        Generate a completion.  Tries vLLM first, falls back to Bedrock.

        When *tools* is provided, the request uses OpenAI-format tool calling.
        If the model returns a tool_call, its arguments JSON is returned as
        the text result so callers can parse it uniformly.
        """
        # Try vLLM sidecar
        if await self._vllm_available():
            result = await self._generate_vllm(
                prompt, temperature, max_tokens, system, tools=tools,
            )
            if result:
                return result

        # Bedrock fallback (tools not supported — prompt includes JSON schema)
        return await self._generate_fallback(prompt, temperature, max_tokens, system)

    def generate_sync(self, prompt: str, temperature: float = 0.3) -> str:
        """
        Synchronous wrapper used by BestOfNSampler and ChainOfVerification
        (which were designed around sync callables).
        """
        import asyncio as _asyncio

        loop = _asyncio.new_event_loop()
        try:
            return loop.run_until_complete(self.generate(prompt, temperature))
        finally:
            loop.close()

    # -- internals --------------------------------------------------------

    async def _get_vllm_client(self) -> httpx.AsyncClient:
        if self._vllm_client is None or self._vllm_client.is_closed:
            self._vllm_client = httpx.AsyncClient(
                base_url=self._cfg.vllm_url,
                timeout=self._cfg.vllm_timeout_s,
            )
        return self._vllm_client

    async def _vllm_available(self) -> bool:
        """
        Check vLLM sidecar health (cached after first check, re-tested
        every 100 calls to detect restarts).
        """
        if self._vllm_healthy is not None:
            return self._vllm_healthy
        try:
            c = await self._get_vllm_client()
            r = await c.get("/health", timeout=0.5)
            self._vllm_healthy = r.status_code == 200
        except Exception:
            self._vllm_healthy = False
        logger.info("vLLM sidecar available: %s", self._vllm_healthy)
        return self._vllm_healthy

    async def _generate_vllm(
        self,
        prompt: str,
        temperature: float,
        max_tokens: int,
        system: Optional[str],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload: Dict[str, Any] = {
            "model": self._cfg.vllm_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        # Pass active adapter via extra_body (vLLM LoRA extension)
        if self._current_adapter != "base":
            payload["extra_body"] = {"lora_name": self._current_adapter}

        # OpenAI-format structured tool calling
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        try:
            c = await self._get_vllm_client()
            r = await c.post("/v1/chat/completions", json=payload)
            r.raise_for_status()
            data = r.json()
            message = data["choices"][0]["message"]

            # If the model returned a tool_call, extract its arguments as the
            # text result so the caller can parse it the same way as free-text JSON.
            tool_calls = message.get("tool_calls")
            if tool_calls and len(tool_calls) > 0:
                func = tool_calls[0].get("function", {})
                args_str = func.get("arguments", "{}")
                logger.debug(
                    "Cipher tool_call: %s(%s)", func.get("name"), args_str[:200]
                )
                return args_str

            return message.get("content", "")
        except Exception as exc:
            logger.debug("vLLM generation failed: %s", exc)
            self._vllm_healthy = False  # force recheck on next call
            return ""

    async def _generate_fallback(
        self,
        prompt: str,
        temperature: float,
        max_tokens: int,
        system: Optional[str],
    ) -> str:
        """Fallback generation — used only when CIPHER vLLM sidecar is down."""
        # If CIPHER ModelRouter provider is available, try it first
        if self._cipher_provider is not None:
            try:
                import asyncio as _aio
                loop = _aio.get_event_loop()
                full_prompt = f"{system}\n\n{prompt}" if system else prompt
                result = await loop.run_in_executor(
                    None,
                    lambda: self._cipher_provider.chat(
                        system_prompt=system or "",
                        messages=[{"role": "user", "content": prompt}],
                        temperature=temperature,
                    ),
                )
                if result:
                    return result
            except Exception as exc:
                logger.warning("CIPHER ModelRouter fallback failed: %s — trying Bedrock", exc)

        import asyncio as _asyncio

        def _sync_invoke():
            import boto3
            if self._bedrock is None:
                self._bedrock = boto3.client(
                    "bedrock-runtime", region_name=self._cfg.bedrock_region
                )
            body: Dict[str, Any] = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
            }
            if system:
                body["system"] = system
            response = self._bedrock.invoke_model(
                modelId=self._cfg.bedrock_model_id,
                body=json.dumps(body),
                contentType="application/json",
                accept="application/json",
            )
            result = json.loads(response["body"].read())
            return result["content"][0]["text"]

        loop = _asyncio.get_event_loop()
        try:
            return await loop.run_in_executor(None, _sync_invoke)
        except Exception as exc:
            logger.error("Bedrock fallback failed: %s", exc)
            return ""

    async def close(self):
        if self._vllm_client and not self._vllm_client.is_closed:
            await self._vllm_client.aclose()


class Pentest7BClient:
    """
    Async client for the Vext-Pentest-7B model (vLLM OpenAI-compatible endpoint).

    This is a lightweight, purpose-trained 7B model that sits between Brain v4
    (fast, ~15 ms) and CIPHER 675B (slow, ~2 sec) in the three-tier decision
    pipeline.  It excels at:
      - Security tool output parsing (trained on 30 tool output formats)
      - Next-action decision making (medium confidence, ~200 ms)
      - Finding pre-validation (true-positive vs false-positive triage)

    Falls back gracefully to None on any error so callers can cascade to CIPHER.
    """

    def __init__(
        self,
        url: str = os.getenv(
            "PENTEST_7B_URL",
            "http://pentest-7b.vext.svc.cluster.local:8001/v1",
        ),
    ):
        self._url = url.rstrip("/")
        self._client: Optional[httpx.AsyncClient] = None
        self._healthy: Optional[bool] = None  # None = untested

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self._url,
                timeout=httpx.Timeout(10.0, connect=2.0),
            )
        return self._client

    async def health_check(self) -> bool:
        """Check if the 7B endpoint is reachable.  Caches result."""
        if self._healthy is not None:
            return self._healthy
        try:
            # vLLM health endpoint is at the root, not under /v1
            base = self._url.replace("/v1", "")
            client = await self._get_client()
            r = await client.get(f"{base}/health", timeout=2.0)
            self._healthy = r.status_code == 200
        except Exception:
            self._healthy = False
        return self._healthy

    async def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = 500,
        temperature: float = 0.3,
    ) -> Optional[str]:
        """
        Call /v1/chat/completions on the Pentest-7B endpoint.

        Returns the assistant message content, or None if the model is
        unavailable / errored.
        """
        if not await self.health_check():
            return None

        messages: List[Dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        try:
            client = await self._get_client()
            r = await client.post(
                "/chat/completions",
                json={
                    "model": "pentest-7b",
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                },
                timeout=5.0,
            )
            r.raise_for_status()
            data = r.json()
            return data["choices"][0]["message"]["content"]
        except Exception as exc:
            logger.debug("Pentest-7B generate failed: %s", exc)
            # Mark unhealthy so subsequent calls skip quickly until next run
            self._healthy = False
            return None

    async def close(self):
        if self._client and not self._client.is_closed:
            await self._client.aclose()


# ---------------------------------------------------------------------------
# Training buffer
# ---------------------------------------------------------------------------

class TrainingBuffer:
    """
    Accumulates (state, action, reward, next_state, reasoning) tuples
    in memory, then flushes as JSONL to S3 for the training flywheel.

    Flush strategy:
      - Every N iterations (configurable, default 50)
      - On run completion
      - On SIGTERM (best-effort)

    Each record is a decision transformer / PPO training example.
    """

    def __init__(
        self,
        run_id: str = "",
        agent_id: str = "",
        s3_bucket: str = "vext-training-data",
        max_buffer_size: int = 1000,
    ):
        self._run_id = run_id
        self._agent_id = agent_id
        self._s3_bucket = s3_bucket
        self._max = max_buffer_size
        self._buffer: List[Dict[str, Any]] = []
        self._flushed_count = 0

    def append(
        self,
        state: List[float],
        action: int,
        reward: float,
        next_state: List[float],
        reasoning: str = "",
        action_type: str = "",
        tool_name: str = "",
        iteration: int = 0,
    ) -> None:
        record = {
            "run_id": self._run_id,
            "agent_id": self._agent_id,
            "iteration": iteration,
            "state": state,
            "action": action,
            "action_type": action_type,
            "tool_name": tool_name,
            "reward": reward,
            "next_state": next_state,
            "reasoning": reasoning,
            "ts": time.time(),
        }
        self._buffer.append(record)
        if len(self._buffer) >= self._max:
            # Drop oldest when buffer is full to avoid OOM
            self._buffer = self._buffer[-self._max:]

    def size(self) -> int:
        return len(self._buffer)

    async def flush_to_s3(self) -> int:
        """
        Write buffered records as JSONL to S3 and clear the buffer.
        Returns number of records flushed.

        Runs the S3 upload in a thread executor to avoid blocking the
        event loop.
        """
        if not self._buffer:
            return 0

        records = list(self._buffer)
        self._buffer.clear()

        import asyncio as _asyncio

        def _upload():
            import boto3
            import io

            s3 = boto3.client("s3", region_name="us-east-1")
            lines = "\n".join(json.dumps(r) for r in records)
            key = (
                f"training/agi_loop/{self._run_id}/"
                f"{self._agent_id}-{int(time.time())}.jsonl"
            )
            s3.put_object(
                Bucket=self._s3_bucket,
                Key=key,
                Body=lines.encode(),
                ContentType="application/x-ndjson",
            )
            return key

        loop = _asyncio.get_event_loop()
        try:
            key = await loop.run_in_executor(None, _upload)
            self._flushed_count += len(records)
            logger.info(
                "TrainingBuffer: flushed %d records to s3://%s/%s",
                len(records), self._s3_bucket, key,
            )
        except Exception as exc:
            logger.warning("TrainingBuffer: S3 flush failed: %s", exc)
            # Put records back (prepend so ordering is preserved)
            self._buffer = records + self._buffer

        return len(records)

    @property
    def total_flushed(self) -> int:
        return self._flushed_count


# ---------------------------------------------------------------------------
# Failure classifier (mirrors autonomous_agent.py)
# ---------------------------------------------------------------------------

_FAILURE_PATTERNS = {
    "WAF_BLOCK": ["403 forbidden", "waf", "blocked by", "access denied", "rate limit"],
    "RATE_LIMIT": ["429", "too many requests", "rate limit", "throttl"],
    "SANITIZATION": ["stripped", "encoded", "sanitized", "filtered input"],
    "AUTH_BARRIER": ["401", "unauthorized", "authentication required", "login required"],
    "TIMEOUT": ["timeout", "timed out", "connection refused", "eof"],
    "TOOL_ERROR": ["error:", "exception:", "traceback", "command not found"],
}


def classify_failure(error_text: str) -> str:
    if not error_text:
        return "UNKNOWN"
    low = error_text.lower()
    for cls, patterns in _FAILURE_PATTERNS.items():
        if any(p in low for p in patterns):
            return cls
    return "UNKNOWN"


# ---------------------------------------------------------------------------
# Main AGI Security Agent
# ---------------------------------------------------------------------------

class AGISecurityAgent:
    """
    VEXT AGI Security Agent — unified perception-reasoning-planning-action-learning loop.

    Chains:
    - Vision encoder (SigLIP) for screenshot analysis
    - Brain v4 (GNN + Transformer + MCTS) for fast decisions + planning
    - Cipher LLM (Qwen3-32B + domain adapters) for deep reasoning
    - Best-of-N sampling with Brain v4 scoring
    - Chain-of-Verification for plan validation
    - Security RAG for context enrichment
    - Curiosity module for exploration incentive
    - Technique graph for attack surface memory
    - Adapter hot-swapping based on domain context

    The loop runs autonomously until the target is fully tested or budget exhausted.
    """

    def __init__(self, config: AGIAgentConfig):
        self.config = config

        # -- Sidecar clients -----------------------------------------------
        self.brain = BrainV4Client(
            url=config.brain_url,
            timeout_s=0.05,  # 50 ms — fast path budget
        )
        self.vision = VisionClient(url=config.vision_url)
        self.cipher = CipherClient(config.llm_config)

        # Pentest-7B middle-tier client (between Brain fast-path and CIPHER)
        self._pentest_7b: Optional[Pentest7BClient] = None
        if config.llm_config.pentest_7b_enabled:
            self._pentest_7b = Pentest7BClient(url=config.llm_config.pentest_7b_url)
            logger.info(
                "Pentest7BClient initialized (url=%s, threshold=%.2f)",
                config.llm_config.pentest_7b_url,
                config.llm_config.pentest_7b_confidence_threshold,
            )

        # -- Reasoning enhancements ----------------------------------------
        # Import from ml.reasoning.inference_scaling (already in repo)
        from ml.reasoning.inference_scaling import (
            BestOfNSampler,
            ChainOfVerification,
            SecurityRAG,
        )
        self.best_of_n = BestOfNSampler(
            n_candidates=config.bon_n,
            temperature=config.llm_config.temperature,
            brain_v3_url=config.brain_url,  # Brain v4 exposes /v1/score compat endpoint
            brain_v3_timeout_ms=50,
        )
        self.cove = ChainOfVerification(confidence_threshold=0.5, min_plan_steps=3)
        self.rag = SecurityRAG(
            db_url=config.db_url,
            redis_url=config.redis_url,
            max_context_tokens=4000,
        )

        # -- Learning components -------------------------------------------
        # TechniqueGraph lives in the agent repo (not ml/)
        from apps.unified_agent.technique_graph import TechniqueGraph

        import redis as _redis_lib
        self._redis_client = None
        if config.redis_url:
            try:
                self._redis_client = _redis_lib.Redis.from_url(
                    config.redis_url, decode_responses=True, socket_timeout=2
                )
            except Exception as exc:
                logger.warning("Redis connection failed: %s", exc)

        self.technique_graph = TechniqueGraph(
            redis_client=self._redis_client,
            run_id=config.run_id,
        )
        self.training_buffer = TrainingBuffer(
            run_id=config.run_id,
            agent_id=config.agent_id,
            s3_bucket=config.s3_training_bucket,
        )

        # -- Contextual Bandits (Thompson Sampling for tool selection) -----
        self._bandit = None
        try:
            from ml.cortex.contextual_bandits import ContextualBanditSelector
            self._bandit = ContextualBanditSelector(
                tools=[t.split(".")[-1] for t in ACTION_VOCAB],
            )
            logger.info("ContextualBanditSelector initialized")
        except Exception as exc:
            logger.warning("ContextualBanditSelector init failed (non-critical): %s", exc)

        # -- Online Brain Learner (real-time SGD on Brain v4 weights) ------
        self._online_learner = None
        try:
            from ml.cortex.online_learner import OnlineBrainLearner
            self._online_learner = OnlineBrainLearner(
                s3_bucket=config.s3_training_bucket,
            )
            if self._online_learner.is_ready:
                logger.info("OnlineBrainLearner initialized and ready")
            else:
                logger.info("OnlineBrainLearner initialized (model not loaded — updates disabled)")
        except Exception as exc:
            logger.warning("OnlineBrainLearner init failed (non-critical): %s", exc)

        # -- Attack Graph Reasoner (kill chain detection) ------------------
        self._attack_graph = None
        self._pending_chains: List[Any] = []  # chains queued for _act()
        try:
            from apps.unified_agent.attack_graph import AttackGraphReasoner
            self._attack_graph = AttackGraphReasoner(
                run_id=config.run_id,
                agent_id=config.agent_id,
                redis_client=self._redis_client,
                kill_chain_graph=None,  # set below after KCG init if available
                api_base_url=config.api_base_url,
                internal_token=config.internal_token,
            )
            logger.info("AttackGraphReasoner initialized")
        except Exception as exc:
            logger.warning("AttackGraphReasoner init failed (non-critical): %s", exc)

        # -- Semantic Application Model (business logic understanding) ------
        self._semantic_model = None
        try:
            from apps.unified_agent.semantic_app_model import (
                SemanticApplicationModel,
                SEMANTIC_MODEL_ENABLED,
            )
            if SEMANTIC_MODEL_ENABLED:
                self._semantic_model = SemanticApplicationModel(
                    run_id=config.run_id,
                    agent_id=config.agent_id,
                    redis_client=self._redis_client,
                    cipher_client=self.cipher,
                )
                self._semantic_model.load_from_redis()
                logger.info("SemanticApplicationModel initialized")
        except Exception as exc:
            logger.info("SemanticApplicationModel init failed (non-critical): %s", exc)

        # -- Workflow Permutation Engine (exhaustive reorder testing) ------
        self._permutation_engine = None
        self._permutation_running = False
        try:
            from apps.unified_agent.permutation_engine import (
                WorkflowPermutationEngine,
            )
            if self._semantic_model is not None:
                self._permutation_engine = WorkflowPermutationEngine(
                    timeout=config.request_timeout if hasattr(config, "request_timeout") else 15.0,
                    concurrency=10,
                )
                logger.info("WorkflowPermutationEngine initialized")
        except Exception as exc:
            logger.info("WorkflowPermutationEngine init failed (non-critical): %s", exc)

        # -- Task Manager (decoupled tasks that outlive agents) ---------------
        self._task_manager = None
        try:
            from apps.unified_agent.task_manager import TaskManager
            if self._redis_client:
                self._task_manager = TaskManager(
                    run_id=config.run_id,
                    agent_id=config.agent_id,
                    redis_client=self._redis_client,
                )
                self._task_manager.heartbeat()
                logger.info("TaskManager initialized")
        except Exception as exc:
            logger.info("TaskManager init failed (non-critical): %s", exc)

        # -- Cognitive Overload Orchestrator (concurrent multi-vector) -----
        self._cognitive_overload = None
        try:
            from apps.unified_agent.cognitive_overload import (
                CognitiveOverloadOrchestrator,
                COGNITIVE_OVERLOAD_ENABLED,
            )
            if COGNITIVE_OVERLOAD_ENABLED:
                self._cognitive_overload = CognitiveOverloadOrchestrator(
                    run_id=config.run_id,
                    agent_id=config.agent_id,
                    redis_client=self._redis_client,
                )
                logger.info("CognitiveOverloadOrchestrator initialized")
        except Exception as exc:
            logger.info("CognitiveOverloadOrchestrator init failed (non-critical): %s", exc)

        # -- VAULT Knowledge Graph + Experience Replay ---------------------
        self._vault_kg = None
        self._vault_vector = None
        self._vault_replay = None
        try:
            from ml.vault.knowledge_graph import VaultKnowledgeGraph
            self._vault_kg = VaultKnowledgeGraph()
            logger.info("VAULT KnowledgeGraph initialized")
        except Exception as exc:
            logger.info("VAULT KnowledgeGraph unavailable (non-critical): %s", exc)
        try:
            from ml.vault.vector_store import VaultVectorStore
            self._vault_vector = VaultVectorStore()
            logger.info("VAULT VectorStore initialized")
        except Exception as exc:
            logger.info("VAULT VectorStore unavailable (non-critical): %s", exc)
        try:
            from ml.vault.experience_replay import ExperienceReplayBuffer
            self._vault_replay = ExperienceReplayBuffer()
            logger.info("VAULT ExperienceReplayBuffer initialized")
        except Exception as exc:
            logger.info("VAULT ExperienceReplayBuffer unavailable (non-critical): %s", exc)

        # -- Exploitation Memory (collaborative cross-agent memory) --------
        self._exploitation_memory = None
        try:
            from ml.vault.exploitation_memory import ExploitationMemory
            self._exploitation_memory = ExploitationMemory(vault_kg=self._vault_kg)
            logger.info("ExploitationMemory initialized")
        except Exception as exc:
            logger.info("ExploitationMemory unavailable (non-critical): %s", exc)

        # -- Pattern Transfer Engine (cross-target pattern transfer) -------
        self._pattern_transfer = None
        try:
            from apps.unified_agent.pattern_transfer_engine import PatternTransferEngine
            self._pattern_transfer = PatternTransferEngine(
                vault_kg=self._vault_kg,
                vault_vector=self._vault_vector,
                vault_replay=self._vault_replay,
                redis_client=self._redis_client,
            )
            logger.info("PatternTransferEngine initialized")
        except Exception as exc:
            logger.info("PatternTransferEngine unavailable (non-critical): %s", exc)

        # -- Generative Planner (novel attack plans from first principles) --
        self._generative_planner = None
        self._stagnation_counter: int = 0
        self._stagnation_threshold: int = 15  # iterations without progress
        try:
            from apps.unified_agent.generative_planner import (
                GenerativePlanner,
                GENERATIVE_PLANNER_ENABLED,
            )
            if GENERATIVE_PLANNER_ENABLED:
                self._generative_planner = GenerativePlanner(
                    cipher_client=self.cipher,
                    vault_kg=self._vault_kg,
                    vault_vector=self._vault_vector,
                    redis_client=self._redis_client,
                    run_id=config.run_id,
                    agent_id=config.agent_id,
                )
                logger.info("GenerativePlanner initialized")
        except Exception as exc:
            logger.info("GenerativePlanner init failed (non-critical): %s", exc)

        # -- Tool execution ------------------------------------------------
        from apps.operator_agent.local_executor import LocalExecutor
        self.executor = LocalExecutor()

        # -- Skills Registry -----------------------------------------------
        self._skill_registry = None
        try:
            from apps.unified_agent.skills import load_all as _load_skills
            self._skill_registry = _load_skills()
            logger.info(
                "SkillRegistry initialized: %d skills loaded",
                len(self._skill_registry.list_all()),
            )
        except Exception as exc:
            logger.warning("SkillRegistry init failed (non-critical): %s", exc)

        # -- Browser (lazy init) ------------------------------------------
        self._browser = None
        self._browser_active = False

        # -- State tracking ------------------------------------------------
        self.current_adapter: str = "base"
        self.iteration: int = 0
        self._action_history: List[Dict[str, Any]] = []  # raw dicts for Brain v4
        self._history_tensor_cache: Optional[List[List[float]]] = None
        self._history_dirty = True

        # -- Autonomous Exploit Developer (PoC generation) ------------------
        self._exploit_developer = None
        try:
            from apps.unified_agent.exploit_developer import AutonomousExploitDeveloper
            self._exploit_developer = AutonomousExploitDeveloper(
                cipher_client=self.cipher,
                scope_domains=[],  # populated in run() from target scope
            )
            logger.info("AutonomousExploitDeveloper initialized")
        except Exception as exc:
            logger.info("AutonomousExploitDeveloper init failed (non-critical): %s", exc)

        # -- Predictive Vulnerability Scorecard ----------------------------
        self._vuln_scorecard = None
        self._vuln_predictor = None
        try:
            from apps.unified_agent.predictive_engine import (
                BayesianVulnPredictor,
            )
            self._vuln_predictor = BayesianVulnPredictor()
            logger.info("BayesianVulnPredictor initialized for scorecard")
        except Exception as exc:
            logger.info("BayesianVulnPredictor init failed (non-critical): %s", exc)

        # -- Collaboration Board (real-time intel sharing) -------------------
        self._collab_board = None
        try:
            from apps.unified_agent.collab_board import CollaborationBoard
            self._collab_board = CollaborationBoard(
                run_id=config.run_id,
                agent_id=config.agent_id,
                redis_url=config.redis_url,
            )
            # Subscribe with a no-op callback; _perceive polls for intel
            self._collab_board.subscribe(lambda msg: None)
            logger.info("CollaborationBoard initialized and subscribed")
        except Exception as exc:
            logger.info("CollaborationBoard init failed (non-critical): %s", exc)

        # -- Swarm Intelligence (pheromone trails) -------------------------
        self._swarm: Optional[Any] = None
        try:
            from apps.unified_agent.swarm_intelligence import SwarmIntelligence
            self._swarm = SwarmIntelligence(
                run_id=config.run_id,
                agent_id=config.agent_id,
                redis_client=self._redis_client,
                half_life_s=300.0,
                convergence_threshold=3,
            )
            logger.info("SwarmIntelligence initialized")
        except Exception as exc:
            logger.info("SwarmIntelligence init failed (non-critical): %s", exc)

        # -- Predictive Engine (Bayesian + zero-shot) ----------------------
        self._predictor: Optional[Any] = None
        try:
            from apps.unified_agent.predictive_engine import BayesianVulnPredictor
            self._predictor = BayesianVulnPredictor()
            logger.info("BayesianVulnPredictor initialized")
        except Exception as exc:
            logger.info("BayesianVulnPredictor init failed (non-critical): %s", exc)

        # -- Zero-shot attack plan (populated in run() before main loop) ---
        self._zero_shot_plan: Optional[Dict[str, Any]] = None

        # -- Counter-Defense Adapter (real-time bypass of evolving defenses) --
        self._counter_defense = None
        try:
            from apps.unified_agent.counter_defense import CounterDefenseAdapter
            self._counter_defense = CounterDefenseAdapter(
                run_id=config.run_id,
                agent_id=config.agent_id,
                redis_url=config.redis_url,
                collab_board=self._collab_board,
            )
            logger.info("CounterDefenseAdapter initialized")
        except Exception as exc:
            logger.info("CounterDefenseAdapter init failed (non-critical): %s", exc)

        # -- Adversarial Reasoner (code reconstruction + SAST) ---------------
        self._adversarial_reasoner = None
        try:
            from apps.unified_agent.adversarial_reasoner import AdversarialReasoner
            self._adversarial_reasoner = AdversarialReasoner(
                run_id=config.run_id,
                agent_id=config.agent_id,
                redis_url=config.redis_url,
                collab_board=self._collab_board,
            )
            logger.info("AdversarialReasoner initialized")
        except Exception as exc:
            logger.info("AdversarialReasoner init failed (non-critical): %s", exc)

        # -- WAF Adversarial ML (decision boundary mapping) ----------------
        self._waf_boundary_mapper = None
        try:
            from apps.unified_agent.waf_adversarial_ml import (
                WAFBoundaryMapper,
                WAF_ADVERSARIAL_ML_ENABLED,
            )
            if WAF_ADVERSARIAL_ML_ENABLED:
                self._waf_boundary_mapper = WAFBoundaryMapper(
                    run_id=config.run_id,
                    agent_id=config.agent_id,
                    redis_client=self._redis_client,
                    http_client=None,  # set in run() when _http is initialized
                    scope_domains=[],  # populated in run() from target scope
                )
                logger.info("WAFBoundaryMapper initialized")
        except Exception as exc:
            logger.info("WAFBoundaryMapper init failed (non-critical): %s", exc)

        # -- Application State Enumerator (authz gap detection) ------------
        self._state_enumerator = None
        try:
            from apps.unified_agent.state_enumerator import (
                ApplicationStateEnumerator,
                STATE_ENUMERATOR_ENABLED,
            )
            if STATE_ENUMERATOR_ENABLED:
                self._state_enumerator = ApplicationStateEnumerator(
                    run_id=config.run_id,
                    agent_id=config.agent_id,
                    redis_client=self._redis_client,
                    http_client=None,  # set in run() when _http is initialized
                    scope_domains=[],  # populated in run() from target scope
                )
                self._state_enumerator.load_from_redis()
                logger.info("ApplicationStateEnumerator initialized")
        except Exception as exc:
            logger.info("ApplicationStateEnumerator init failed (non-critical): %s", exc)

        # -- Tool Forge (dynamic tool creation) --------------------------------
        self._tool_forge = None
        try:
            from apps.unified_agent.tool_forge import ToolForge, TOOL_FORGE_ENABLED
            if TOOL_FORGE_ENABLED:
                self._tool_forge = ToolForge(
                    cipher_client=self.cipher,
                    scope_domains=[],  # populated in run() from target scope
                    run_id=config.run_id,
                    agent_id=config.agent_id,
                    redis_client=self._redis_client,
                )
                logger.info("ToolForge initialized")
        except Exception as exc:
            logger.info("ToolForge init failed (non-critical): %s", exc)

        # -- Forged Tools (load promoted tools into ACTION_VOCAB) --------------
        try:
            from apps.unified_agent.forged_tools import load_forged_tools
            forged_keys, _forged_registry = load_forged_tools()
            if forged_keys:
                for key in forged_keys:
                    if key not in ACTION_VOCAB:
                        ACTION_VOCAB.append(key)
                logger.info(
                    "Loaded %d promoted forged tools into ACTION_VOCAB", len(forged_keys)
                )
        except Exception as exc:
            logger.info("Forged tools load failed (non-critical): %s", exc)

        # -- Meta-Cognition Layer (self-assessment) ----------------------------
        self._meta_cognition = None
        try:
            from apps.unified_agent.meta_cognition import (
                MetaCognitionLayer,
                META_COGNITION_ENABLED,
            )
            if META_COGNITION_ENABLED:
                self._meta_cognition = MetaCognitionLayer(
                    run_id=config.run_id,
                    agent_id=config.agent_id,
                    redis_client=self._redis_client,
                )
                logger.info("MetaCognitionLayer initialized")
        except Exception as exc:
            logger.info("MetaCognitionLayer init failed (non-critical): %s", exc)

        # -- Evaluator Agent (independent quality assessment) -----------------
        self._evaluator = None
        try:
            from apps.unified_agent.evaluator_agent import (
                EvaluatorAgent,
                EVALUATOR_AGENT_ENABLED,
            )
            if EVALUATOR_AGENT_ENABLED:
                self._evaluator = EvaluatorAgent(
                    cipher_client=self.cipher,
                    run_id=config.run_id,
                    agent_id=config.agent_id,
                    redis_client=self._redis_client,
                )
                logger.info("EvaluatorAgent initialized")
        except Exception as exc:
            logger.info("EvaluatorAgent init failed (non-critical): %s", exc)

        # Failure tracking for strategy evolution
        self._failure_class_counts: Dict[str, int] = {}
        self._consecutive_failures: int = 0

        # Findings submitted this run
        self._findings_submitted: int = 0

        # Three-tier decision metrics
        self._brain_decisions: int = 0
        self._pentest_7b_decisions: int = 0
        self._cipher_decisions: int = 0
        self._pentest_7b_savings: float = 0.0  # estimated $ saved by skipping CIPHER

        # HTTP client for finding submission
        self._http: Optional[httpx.AsyncClient] = None

        # Run timing
        self._start_time = time.monotonic()

        logger.info(
            "AGISecurityAgent initialized: run_id=%s agent_id=%s specialty=%s",
            config.run_id, config.agent_id, config.specialty,
        )

    # =========================================================================
    # Parallel Prefetch — warm up all connections concurrently at startup
    # =========================================================================

    async def _prefetch_connections(self) -> None:
        """Warm up all sidecar and infrastructure connections in parallel.

        Called at the start of run(). Cuts startup latency from ~5s (sequential)
        to ~1s (parallel) by issuing health checks concurrently.
        """
        async def _brain_health_check() -> bool:
            return await self.brain.health_check()

        async def _pentest_7b_health_check() -> bool:
            if self._pentest_7b is None:
                return False
            try:
                return await self._pentest_7b.health_check()
            except Exception:
                return False

        async def _cipher_health_check() -> bool:
            try:
                # Quick test generation to warm CIPHER connection
                c = await self.cipher._get_client()
                return c is not None
            except Exception:
                return False

        async def _redis_connect() -> bool:
            if self._redis_client is None:
                return False
            try:
                return self._redis_client.ping()
            except Exception:
                return False

        async def _vault_connect() -> bool:
            if self._vault_kg is None:
                return False
            try:
                # VaultKnowledgeGraph has a graph attribute if loaded
                return hasattr(self._vault_kg, "graph") and self._vault_kg.graph is not None
            except Exception:
                return False

        names = ["brain", "7b", "cipher", "redis", "vault"]
        tasks = [
            _brain_health_check(),
            _pentest_7b_health_check(),
            _cipher_health_check(),
            _redis_connect(),
            _vault_connect(),
        ]

        t0 = time.monotonic()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        elapsed_ms = (time.monotonic() - t0) * 1000

        for name, result in zip(names, results):
            if isinstance(result, Exception):
                logger.warning("%s prefetch failed: %s", name, result)
            elif result:
                logger.info("%s ready", name)
            else:
                logger.info("%s not available (non-critical)", name)

        logger.info("Prefetch completed in %.0f ms", elapsed_ms)

    # =========================================================================
    # Public entry point
    # =========================================================================

    async def run(self, target: TargetConfig) -> AgentResult:
        """
        Main AGI loop — runs until target is fully tested or budget exhausted.

        Phases per iteration:
          PERCEIVE -> REASON -> PLAN -> ACT -> LEARN -> ADAPT
        """
        # Warm up all connections in parallel (Brain, 7B, CIPHER, Redis, VAULT)
        await self._prefetch_connections()
        brain_ok = self.brain._healthy  # already checked in _prefetch_connections
        logger.info("Brain v4 sidecar healthy: %s", brain_ok)

        # ═══ ZERO-SHOT ATTACK PLAN ═══
        # Before any scanning, use Bayesian posterior + VAULT playbook
        # to generate a complete attack plan. Inject as hypothesis nodes.
        if self._predictor:
            try:
                from apps.unified_agent.predictive_engine import TargetFeatures
                tf = TargetFeatures(
                    frameworks=list(target.tech_stack.keys()) if target.tech_stack else [],
                    languages=[],
                    servers=[],
                    auth_mechanism=target.tech_stack.get("auth", None),
                    api_style=target.tech_stack.get("api_style", None),
                )
                tf.compute_derived_features()

                self._zero_shot_plan = self._predictor.zero_shot_attack_plan(
                    target_features=tf,
                    endpoints=[target.start_url] if target.start_url else None,
                    vault_kg=self._vault_kg,
                    tech_stack=target.tech_stack,
                )

                hypothesis_count = len(self._zero_shot_plan.get("hypothesis_nodes", []))
                confidence = self._zero_shot_plan.get("confidence_summary", {}).get("assessment", "unknown")
                logger.info(
                    "Zero-shot attack plan generated: %d hypotheses, confidence=%s",
                    hypothesis_count, confidence,
                )
            except Exception as exc:
                logger.warning("Zero-shot attack plan generation failed: %s", exc)
                self._zero_shot_plan = None

        # ═══ VULNERABILITY SCORECARD ═══
        # Generate a complete predictive scorecard BEFORE testing begins.
        # Uses Bayesian model + VAULT KG to estimate vulnerability distribution.
        if self._vuln_predictor:
            try:
                from apps.unified_agent.predictive_engine import (
                    TargetFeatures as _SCTargetFeatures,
                    generate_scorecard,
                )
                sc_tf = _SCTargetFeatures(
                    frameworks=list(target.tech_stack.keys()) if target.tech_stack else [],
                    languages=[],
                    servers=[],
                    auth_mechanism=target.tech_stack.get("auth", None),
                    api_style=target.tech_stack.get("api_style", None),
                )
                sc_tf.compute_derived_features()

                self._vuln_scorecard = generate_scorecard(
                    predictor=self._vuln_predictor,
                    target_features=sc_tf,
                    target_url=target.start_url,
                    vault_kg=self._vault_kg,
                )
                logger.info(
                    "Vulnerability scorecard generated: %d entries, risk=%.1f",
                    len(self._vuln_scorecard.entries),
                    self._vuln_scorecard.overall_risk_score,
                )
            except Exception as exc:
                logger.warning("Vulnerability scorecard generation failed: %s", exc)
                self._vuln_scorecard = None

        # Set exploit developer scope from target
        if self._exploit_developer and target.scope:
            allowed = target.scope.get("allowed_domains", [])
            if allowed:
                self._exploit_developer._scope_domains = allowed
            # No explicit allowed_domains: scope stays empty and the exploit
            # developer refuses to run (fail closed).

        # Set ToolForge scope from target
        if self._tool_forge:
            allowed = target.scope.get("allowed_domains", []) if target.scope else []
            if allowed:
                self._tool_forge._scope_domains = allowed
            elif target.start_url:
                from urllib.parse import urlparse as _tf_urlparse
                _tf_host = _tf_urlparse(target.start_url).hostname
                if _tf_host:
                    self._tool_forge._scope_domains = [_tf_host]

        # Negotiate sprint contract with evaluator before main loop
        if self._evaluator:
            try:
                remaining_iters = self.config.max_iterations
                await self._evaluator.negotiate_sprint_contract(
                    target=target.start_url,
                    tech_stack=target.tech_stack or {},
                    available_iterations=remaining_iters,
                    phase="ATTACK",
                )
            except Exception as exc:
                logger.debug("EvaluatorAgent sprint contract negotiation failed: %s", exc)

        # Set WAF Boundary Mapper scope + HTTP client from target
        if self._waf_boundary_mapper:
            allowed = target.scope.get("allowed_domains", []) if target.scope else []
            if allowed:
                self._waf_boundary_mapper._scope_domains = allowed
            elif target.start_url:
                from urllib.parse import urlparse as _waf_urlparse
                _waf_host = _waf_urlparse(target.start_url).hostname
                if _waf_host:
                    self._waf_boundary_mapper._scope_domains = [_waf_host]

        # Set State Enumerator scope + HTTP client from target
        if self._state_enumerator:
            allowed = target.scope.get("allowed_domains", []) if target.scope else []
            if allowed:
                self._state_enumerator._scope_domains = allowed
            elif target.start_url:
                from urllib.parse import urlparse as _se_urlparse
                _se_host = _se_urlparse(target.start_url).hostname
                if _se_host:
                    self._state_enumerator._scope_domains = [_se_host]

        # ═══ CROSS-TARGET PATTERN TRANSFER ═══
        # Generate transfer playbook from VAULT KG before any scanning.
        # Injects high-priority targets from similar targets' validated findings.
        self._transfer_playbook = None
        if self._pattern_transfer:
            try:
                self._transfer_playbook = self._pattern_transfer.generate_transfer_playbook(
                    target_url=target.start_url,
                    tech_stack=target.tech_stack or {},
                    waf_type=target.tech_stack.get("waf", ""),
                )
                if self._transfer_playbook.patterns:
                    logger.info(
                        "Transfer playbook: %d patterns (tech_sim=%.2f, "
                        "%d matching targets)",
                        len(self._transfer_playbook.patterns),
                        self._transfer_playbook.tech_similarity,
                        self._transfer_playbook.matching_targets,
                    )
            except Exception as exc:
                logger.warning("Transfer playbook generation failed: %s", exc)

        # ═══ INSTANT EXPLOITATION PLAYBOOK ═══
        # Synthesize matching exploitation traces into an ordered attack plan.
        # Uses Bayesian priors from the full corpus for initial Brain v4 strategy.
        self._instant_playbook = None
        if self._exploitation_memory:
            try:
                self._instant_playbook = self._exploitation_memory.generate_instant_playbook(
                    target_url=target.start_url,
                    tech_stack=target.tech_stack or {},
                    waf_type=target.tech_stack.get("waf", ""),
                )
                if self._instant_playbook.steps:
                    logger.info(
                        "Instant playbook: %d steps from %d matching traces "
                        "(%d corpus total)",
                        len(self._instant_playbook.steps),
                        self._instant_playbook.matching_traces,
                        self._instant_playbook.corpus_size,
                    )
            except Exception as exc:
                logger.warning("Instant playbook generation failed: %s", exc)

        stop_reason = "max_iterations"

        try:
            while self.iteration < self.config.max_iterations:
                self.iteration += 1
                iter_start = time.monotonic()

                try:
                    # ═══ PERCEIVE ═══
                    state = await self._perceive(target)

                    # ═══ PLAN (Brain v4 fast path first) ═══
                    strategy, brain_conf, final_plan = await self._plan(state, target)

                    # ═══ ACT ═══
                    result = await self._act(final_plan, target)

                    # ═══ LEARN ═══
                    await self._learn(state, final_plan, result)

                    # ═══ ADAPT ═══
                    await self._adapt(
                        state, final_plan, result,
                        strategy_idx=strategy,
                        brain_confidence=brain_conf,
                    )

                    # Flush training buffer periodically
                    if self.iteration % self.config.training_flush_interval == 0:
                        await self.training_buffer.flush_to_s3()

                    # TaskManager: heartbeat + claim orphaned tasks
                    if self._task_manager and self.iteration % 10 == 0:
                        self._task_manager.heartbeat()
                        orphans = self._task_manager.get_orphaned_tasks()
                        for orphan in orphans[:3]:  # max 3 per check
                            if self._task_manager.claim_task(orphan.id):
                                logger.info(
                                    "Claimed orphaned task %s (type=%s target=%s)",
                                    orphan.id, orphan.type, orphan.target[:60],
                                )

                    # Rate limiting
                    iter_elapsed = time.monotonic() - iter_start
                    sleep_s = max(0.0, self.config.decision_interval_s - iter_elapsed)
                    if sleep_s > 0:
                        await asyncio.sleep(sleep_s)

                    # Stop conditions
                    if await self._should_stop(state, result, target):
                        stop_reason = "target_exhausted"
                        break

                except asyncio.CancelledError:
                    stop_reason = "cancelled"
                    break
                except Exception as exc:
                    logger.error(
                        "AGI loop iteration %d error: %s", self.iteration, exc, exc_info=True
                    )
                    self._consecutive_failures += 1
                    if self._consecutive_failures >= 10:
                        logger.error("Too many consecutive failures — stopping")
                        stop_reason = "too_many_errors"
                        break
                    await asyncio.sleep(2.0)

        finally:
            # Final flush and cleanup
            await self.training_buffer.flush_to_s3()

            # Persist bandit arm states to Redis/DB for cross-run learning
            if self._bandit:
                try:
                    rows = self._bandit.persist_to_db()
                    logger.info("Bandit arms persisted to DB: %d rows", rows)
                except Exception as exc:
                    logger.debug("Bandit persist_to_db failed: %s", exc)

            # Save online learner checkpoint to S3
            if self._online_learner and self._online_learner.is_ready:
                try:
                    key = self._online_learner.save_checkpoint(
                        tag=f"run_{self.config.run_id}_{int(time.time())}",
                    )
                    if key:
                        logger.info("Online learner checkpoint saved: %s", key)
                except Exception as exc:
                    logger.debug("Online learner checkpoint save failed: %s", exc)

            await self.brain.close()
            await self.vision.close()
            await self.cipher.close()
            if self._http and not self._http.is_closed:
                await self._http.aclose()
            if self._browser_active and self._browser:
                try:
                    await self._browser.close()
                except Exception:
                    pass

        elapsed = time.monotonic() - self._start_time
        logger.info(
            "AGI run complete: iterations=%d findings=%d training_samples=%d "
            "stop=%s elapsed=%.1fs",
            self.iteration,
            self._findings_submitted,
            self.training_buffer.total_flushed + self.training_buffer.size(),
            stop_reason,
            elapsed,
        )

        return AgentResult(
            run_id=self.config.run_id,
            agent_id=self.config.agent_id,
            iterations=self.iteration,
            findings_submitted=self._findings_submitted,
            training_samples_buffered=(
                self.training_buffer.total_flushed + self.training_buffer.size()
            ),
            stop_reason=stop_reason,
            elapsed_s=elapsed,
        )

    # =========================================================================
    # PERCEIVE
    # =========================================================================

    async def _perceive(self, target: TargetConfig) -> EnrichedState:
        """
        Combine all perception sources into a single EnrichedState.

        Runs vision, graph embedding, and RAG enrichment concurrently.
        """
        state_vector = self._encode_state(target)
        current_url = self._current_url()
        page_html = self._current_page_html()

        # Run perception calls concurrently for speed
        screenshot_desc_task = None
        graph_embed_task = None

        if self._browser_active and self._browser:
            screenshot_b64 = await self._take_screenshot()
            if screenshot_b64:
                screenshot_desc_task = asyncio.create_task(
                    self.vision.describe(screenshot_b64)
                )

        graph_tensor = self.technique_graph.to_tensor() if self.technique_graph else None
        if graph_tensor:
            graph_embed_task = asyncio.create_task(
                self.brain.get_graph_embedding(graph_tensor)
            )

        # Build RAG context (sync — fast in-process retrieval)
        rag_context = self.rag.enrich_prompt(
            prompt="",
            target_info=target.to_dict(),
            run_id=self.config.run_id,
            customer_id=target.customer_id,
        )

        # VAULT knowledge graph enrichment — query known vulns/techniques
        # for this target domain and append to RAG context
        vault_context = ""
        if self._vault_kg:
            try:
                vault_intel = self._vault_kg.query_target_intel(target.start_url)
                vault_parts = []
                if vault_intel.get("cves"):
                    cve_strs = [
                        f"  - {c['cve_id']} ({c.get('severity', '?')}, CVSS {c.get('cvss_score', '?')})"
                        for c in vault_intel["cves"][:10]
                    ]
                    vault_parts.append("VAULT — Known CVEs:\n" + "\n".join(cve_strs))
                if vault_intel.get("findings"):
                    finding_strs = [
                        f"  - [{f.get('severity', '?')}] {f.get('title', '?')} ({f.get('category', '?')})"
                        for f in vault_intel["findings"][:10]
                    ]
                    vault_parts.append("VAULT — Past Findings:\n" + "\n".join(finding_strs))
                if vault_intel.get("bypasses"):
                    bypass_strs = [
                        f"  - {b.get('bypass_technique', '?')} vs {b.get('waf', '?')} (success={b.get('success', '?')})"
                        for b in vault_intel["bypasses"][:5]
                    ]
                    vault_parts.append("VAULT — Bypass Intel:\n" + "\n".join(bypass_strs))
                if vault_parts:
                    vault_context = "\n".join(vault_parts)
            except Exception as exc:
                logger.debug("VAULT target intel query failed: %s", exc)

        # VAULT vector search — find similar past techniques for context
        if self._vault_vector and target.tech_stack:
            try:
                tech_desc = ", ".join(f"{k} {v}" for k, v in target.tech_stack.items())
                similar_techniques = self._vault_vector.search_techniques_for_context(
                    tech_desc, top_k=5,
                )
                if similar_techniques:
                    tech_strs = [
                        f"  - {t.get('content', '')[:100]} (sim={t.get('similarity', 0):.2f})"
                        for t in similar_techniques
                    ]
                    vault_context += "\nVAULT — Similar Techniques:\n" + "\n".join(tech_strs)
            except Exception as exc:
                logger.debug("VAULT vector search failed: %s", exc)

        if vault_context:
            rag_context = rag_context + "\n\n" + vault_context if rag_context else vault_context

        # Collaboration Board — pull intel from other agents in the swarm
        collab_context = ""
        if self._collab_board:
            try:
                shared = self._collab_board.get_shared_state()
                collab_parts = []
                if shared.endpoints:
                    recent_eps = list(shared.endpoints)[-10:]
                    collab_parts.append(
                        "SWARM — Discovered endpoints:\n"
                        + "\n".join(f"  - {ep}" for ep in recent_eps)
                    )
                if shared.dead_ends:
                    collab_parts.append(
                        "SWARM — Dead ends (skip these):\n"
                        + "\n".join(f"  - {ep}" for ep in list(shared.dead_ends)[-10:])
                    )
                if shared.waf_bypasses:
                    bypass_strs = [
                        f"  - {waf}: {payload[:60]}"
                        for waf, payload in shared.waf_bypasses.items()
                    ]
                    collab_parts.append("SWARM — WAF bypasses:\n" + "\n".join(bypass_strs))
                if shared.tech_stack:
                    tech_strs = [f"  - {k}: {v}" for k, v in shared.tech_stack.items()]
                    collab_parts.append("SWARM — Tech stack:\n" + "\n".join(tech_strs))
                if collab_parts:
                    collab_context = "\n".join(collab_parts)
            except Exception as exc:
                logger.debug("Collab board perception failed: %s", exc)

        if collab_context:
            rag_context = rag_context + "\n\n" + collab_context if rag_context else collab_context

        # Collect concurrent results
        screenshot_desc = ""
        if screenshot_desc_task:
            try:
                screenshot_desc = await asyncio.wait_for(screenshot_desc_task, timeout=3.0)
            except asyncio.TimeoutError:
                logger.debug("Vision describe timed out")

        graph_embedding = None
        if graph_embed_task:
            try:
                graph_embedding = await asyncio.wait_for(graph_embed_task, timeout=0.1)
            except asyncio.TimeoutError:
                logger.debug("Graph embedding timed out")

        # Build raw context string
        raw_context = self._build_context_string(
            target, current_url, page_html, screenshot_desc
        )

        # Semantic Application Model — ingest current interaction into model
        if self._semantic_model and current_url:
            try:
                from urllib.parse import urlparse
                parsed = urlparse(current_url)
                self._semantic_model.ingest_endpoint(
                    endpoint=parsed.path or "/",
                    method="GET",  # default; overridden by actual action in _learn
                    behavior=screenshot_desc[:200] if screenshot_desc else "",
                )
            except Exception as exc:
                logger.debug("Semantic model ingest failed: %s", exc)

        # Semantic Model — periodic full build + hypothesis generation (every 20 iterations)
        if self._semantic_model and self.iteration > 0 and self.iteration % 20 == 0:
            try:
                await self._semantic_model.build_business_logic_model()
                hypotheses = await self._semantic_model.generate_logic_flaw_hypotheses()
                if hypotheses:
                    await self._semantic_model.prioritize_by_business_impact()
                    model_summary = self._semantic_model.get_model_summary()
                    if model_summary:
                        rag_context = (
                            rag_context + "\n\nSEMANTIC MODEL:\n" + model_summary
                            if rag_context else "SEMANTIC MODEL:\n" + model_summary
                        )
            except Exception as exc:
                logger.debug("Semantic model build/hypothesis failed: %s", exc)

        # Permutation Engine — trigger when semantic model identifies multi-step workflow
        # Runs once per run (heavy operation), fires after semantic model builds at iteration 20+
        if (
            self._permutation_engine
            and self._semantic_model
            and not self._permutation_running
            and self.iteration > 0
            and self.iteration % 20 == 0
            and len(self._semantic_model._endpoints) >= 3
        ):
            self._permutation_running = True
            try:
                # Pick the most promising multi-step flow from the semantic model
                endpoint_keys = list(self._semantic_model._endpoints.keys())
                if len(endpoint_keys) >= 3 and current_url:
                    report = await self._permutation_engine.run_full_analysis(
                        start_url=current_url,
                        target_config={
                            "max_workflow_depth": min(len(endpoint_keys), 12),
                        },
                        max_permutations=min(50_000, 100_000),
                    )
                    if report.findings:
                        for finding in report.findings:
                            await self._submit_finding(finding)
                        logger.info(
                            "[agi_loop] Permutation engine: %d findings from %d permutations",
                            len(report.findings), report.total_permutations_tested,
                        )
                    if report.fsm:
                        fsm_summary = (
                            f"WORKFLOW FSM: {len(report.fsm.states)} states, "
                            f"{len(report.fsm.impossible_transitions)} impossible transitions, "
                            f"{len(report.fsm.enforced_preconditions)} enforced"
                        )
                        rag_context = (
                            rag_context + "\n\n" + fsm_summary
                            if rag_context else fsm_summary
                        )
            except Exception as exc:
                logger.debug("Permutation engine failed: %s", exc)
                self._permutation_running = False  # allow retry on failure

        return EnrichedState(
            vector=state_vector,
            screenshot_tokens=None,  # not used in API mode (description used instead)
            graph_embedding=graph_embedding,
            history_embedding=None,  # not exposed via sidecar separately
            rag_context=rag_context,
            raw_context=raw_context,
            page_html=page_html,
            current_url=current_url,
        )

    # =========================================================================
    # REASON
    # =========================================================================

    async def _generate_candidate(self, prompt: str, temp: float):
        """Generate a single Cipher candidate for async Best-of-N sampling."""
        from ml.reasoning.inference_scaling import ScoredCandidate
        t0 = time.monotonic()
        try:
            text = await self.cipher.generate(prompt, temp)
        except Exception as exc:
            logger.warning("Async Best-of-N candidate failed: %s", exc)
            return None
        latency = (time.monotonic() - t0) * 1000
        parsed = self.best_of_n._parse_action(text)
        return ScoredCandidate(
            text=text,
            action_type=parsed[0],
            tool=parsed[1],
            target=parsed[2],
            latency_ms=latency,
        )

    async def _reason(self, state: EnrichedState, target: TargetConfig) -> ActionPlan:
        """
        Use Cipher + Best-of-N + CoVe for deep reasoning.

        This is only called when Brain v4 confidence < threshold (slow path).
        The caller (_plan) decides whether to use this or the fast path.

        Best-of-N candidates are generated concurrently via asyncio.gather,
        then scored with Brain v4.  Falls back to sync serial generation if
        the async path fails.
        """
        # Build full reasoning prompt
        prompt = self._build_reasoning_prompt(state, target)

        # Async Best-of-N: run N Cipher calls concurrently via asyncio.gather
        try:
            temp = self.best_of_n.temperature
            n = self.best_of_n.n_candidates
            tasks = [self._generate_candidate(prompt, temp) for _ in range(n)]
            gather_results = await asyncio.gather(*tasks, return_exceptions=True)

            candidates = [
                r for r in gather_results
                if r is not None and not isinstance(r, BaseException)
            ]

            if candidates:
                # Score all candidates with Brain v4 and pick the best
                best_candidate = self.best_of_n.score_candidates(
                    candidates, state.vector,
                )
                logger.info(
                    "Async Best-of-%d: %d/%d candidates succeeded, best q=%.4f",
                    n, len(candidates), n, best_candidate.q_score,
                )
            else:
                raise RuntimeError("All %d async candidates failed" % n)
        except Exception as exc:
            logger.warning("Async Best-of-N failed: %s — trying sync fallback", exc)
            # Sync fallback: serial generation via new event loops (original path)
            def _cipher_callable_sync(p: str, t: float) -> str:
                import asyncio as _asyncio
                loop = _asyncio.new_event_loop()
                try:
                    return loop.run_until_complete(self.cipher.generate(p, t))
                finally:
                    loop.close()

            try:
                best_candidate = self.best_of_n.generate_best(
                    prompt=prompt,
                    state_vector=state.vector,
                    llm_callable=_cipher_callable_sync,
                )
            except Exception as inner_exc:
                logger.warning("Sync Best-of-N fallback also failed: %s", inner_exc)
                raw_text = await self.cipher.generate(
                    prompt, tools=[CIPHER_ACTION_TOOL],
                )
                return self._parse_action_plan(raw_text, source="cipher_fallback")

        # CoVe plan verification (only for plans with enough steps)
        raw_text = best_candidate.text
        verified_steps: List[str] = []

        # CoVe still uses sync callable — keep a lightweight wrapper
        def _cipher_callable_cove(p: str, t: float) -> str:
            import asyncio as _asyncio
            loop = _asyncio.new_event_loop()
            try:
                return loop.run_until_complete(self.cipher.generate(p, t))
            finally:
                loop.close()

        try:
            verified_plan = self.cove.verify_plan(
                plan_text=raw_text,
                context=state.raw_context,
                llm_callable=_cipher_callable_cove,
            )
            if verified_plan.revised_text:
                raw_text = verified_plan.revised_text
            verified_steps = [vs.step_text for vs in verified_plan.steps]
        except Exception as exc:
            logger.debug("CoVe verification failed: %s", exc)

        plan = self._parse_action_plan(raw_text, source="cipher_bon")
        plan.q_score = best_candidate.q_score
        plan.verified_steps = verified_steps
        return plan

    # =========================================================================
    # PENTEST-7B MIDDLE-TIER HELPERS
    # =========================================================================

    async def _plan_with_pentest_7b(
        self,
        state: EnrichedState,
        target: TargetConfig,
        brain_result: Dict[str, Any],
    ) -> Optional[ActionPlan]:
        """
        Call Pentest-7B for a mid-tier decision.  Returns an ActionPlan if the
        7B model is confident enough (>= threshold), otherwise None so the
        caller falls through to CIPHER.
        """
        if not self._pentest_7b:
            return None

        # Build a concise context prompt for the 7B
        recent_actions = [
            {"tool": h.get("tool", ""), "success": h.get("success", False)}
            for h in self._action_history[-5:]
        ]
        prompt = json.dumps({
            "target": target.start_url,
            "current_url": state.current_url if hasattr(state, "current_url") else "",
            "tech_stack": target.tech_stack or {},
            "findings_so_far": self._findings_submitted,
            "recent_actions": recent_actions,
            "brain_suggestion": {
                "tool_idx": int(brain_result.get("tool_idx", 0)),
                "tool": ACTION_VOCAB[int(brain_result.get("tool_idx", 0))]
                if 0 <= int(brain_result.get("tool_idx", 0)) < len(ACTION_VOCAB) else "",
                "confidence": float(brain_result.get("confidence", 0.0)),
            },
        }, indent=2)

        # Include available skill names in the 7B system prompt
        skill_names_hint = ""
        if self._skill_registry:
            try:
                names = self._skill_registry.list_names()[:20]
                skill_names_hint = (
                    f" You can also invoke skills (multi-step procedures) by name "
                    f"using 'skill.<name>' format. Available skills: {', '.join(names)}."
                )
            except Exception:
                pass

        system = (
            "You are a security testing decision engine. Given the current state, "
            "decide the next tool to run. Respond ONLY with JSON: "
            '{"tool": "<action_vocab_tool>", "target": "<url>", '
            '"params": {}, "reasoning": "<brief>", "confidence": 0.0-1.0}.'
            + skill_names_hint
        )

        try:
            raw = await self._pentest_7b.generate(
                prompt=prompt,
                system=system,
                max_tokens=500,
                temperature=0.3,
            )
            if not raw:
                return None

            # Parse JSON from the response (handle markdown fences)
            text = raw.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            parsed = json.loads(text)

            p7b_confidence = float(parsed.get("confidence", 0.0))
            threshold = self.config.llm_config.pentest_7b_confidence_threshold

            if p7b_confidence < threshold:
                logger.debug(
                    "Pentest-7B confidence %.2f < threshold %.2f — falling through to CIPHER",
                    p7b_confidence, threshold,
                )
                return None

            tool = parsed.get("tool", "")
            if tool not in ACTION_VOCAB:
                # Try fuzzy match
                for vocab_tool in ACTION_VOCAB:
                    if vocab_tool.endswith(f".{tool}") or tool in vocab_tool:
                        tool = vocab_tool
                        break
                else:
                    logger.debug("Pentest-7B suggested unknown tool '%s' — ignoring", tool)
                    return None

            plan = ActionPlan(
                text=parsed.get("reasoning", ""),
                action_type=tool.split(".")[0] if "." in tool else "scanning",
                tool=tool,
                target=parsed.get("target", target.start_url),
                params=parsed.get("params", {}),
                confidence=p7b_confidence,
                reasoning=f"[Pentest-7B] {parsed.get('reasoning', '')}",
                source="pentest_7b",
            )
            if tool in ACTION_VOCAB:
                plan.tool_idx = ACTION_VOCAB.index(tool)
            action_type = plan.action_type
            if action_type in ACTION_TYPES:
                plan.action_type_idx = ACTION_TYPES.index(action_type)

            logger.info(
                "Pentest-7B decision: tool=%s confidence=%.2f target=%s",
                tool, p7b_confidence, plan.target[:80],
            )
            return plan

        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            logger.debug("Pentest-7B response parse failed: %s", exc)
            return None
        except Exception as exc:
            logger.debug("Pentest-7B planning call failed: %s", exc)
            return None

    async def _prevalidate_finding_with_7b(
        self, finding: Dict[str, Any],
    ) -> Optional[bool]:
        """
        Ask Pentest-7B whether a finding is true-positive or false-positive.

        Returns:
          True  — 7B says true_positive (proceed to full validation)
          False — 7B says false_positive with high confidence (skip validation)
          None  — 7B unavailable or unsure (proceed to full validation)
        """
        if not self._pentest_7b:
            return None

        prompt = json.dumps({
            "task": "finding_validation",
            "finding": {
                "title": finding.get("title", ""),
                "finding_type": finding.get("finding_type", ""),
                "severity": finding.get("severity", ""),
                "url": finding.get("url", ""),
                "evidence": str(finding.get("evidence", ""))[:2000],
                "description": str(finding.get("description", ""))[:1000],
            },
        }, indent=2)

        system = (
            "You are a security finding validator. Determine if this finding is a "
            "true positive or false positive. Respond ONLY with JSON: "
            '{"verdict": "true_positive"|"false_positive", "confidence": 0.0-1.0, '
            '"reason": "<brief explanation>"}'
        )

        try:
            raw = await self._pentest_7b.generate(
                prompt=prompt,
                system=system,
                max_tokens=300,
                temperature=0.1,
            )
            if not raw:
                return None

            text = raw.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            parsed = json.loads(text)

            verdict = parsed.get("verdict", "").lower()
            conf = float(parsed.get("confidence", 0.0))

            if verdict == "false_positive" and conf >= 0.9:
                logger.info(
                    "Pentest-7B pre-validation: FALSE_POSITIVE (conf=%.2f) — %s — %s",
                    conf, finding.get("title", "untitled"),
                    parsed.get("reason", "")[:100],
                )
                return False

            # true_positive or uncertain — proceed to full validation
            return True

        except Exception as exc:
            logger.debug("Pentest-7B pre-validation failed: %s", exc)
            return None

    async def _parse_tool_output_with_7b(
        self,
        tool_name: str,
        raw_output: str,
    ) -> Optional[List[Dict[str, Any]]]:
        """
        Ask Pentest-7B to parse raw tool output into structured findings.

        The 7B was specifically trained on output from 30 security tools.
        Returns a list of finding dicts, or None if unavailable/failed.
        """
        if not self._pentest_7b:
            return None
        if not raw_output or len(raw_output) < 20:
            return None

        # Truncate to keep 7B context manageable
        truncated = raw_output[:4000]

        prompt = json.dumps({
            "task": "parse_tool_output",
            "tool_name": tool_name,
            "raw_output": truncated,
        }, indent=2)

        system = (
            "You are a security tool output parser. Parse the raw output from "
            f"'{tool_name}' and extract any security findings. Respond ONLY with "
            "a JSON array of findings: "
            '[{"title": "...", "finding_type": "...", "severity": "LOW|MEDIUM|HIGH|CRITICAL", '
            '"url": "...", "evidence": "...", "description": "..."}]. '
            "Return [] if no findings."
        )

        try:
            raw = await self._pentest_7b.generate(
                prompt=prompt,
                system=system,
                max_tokens=1000,
                temperature=0.1,
            )
            if not raw:
                return None

            text = raw.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            parsed = json.loads(text)

            if isinstance(parsed, list):
                logger.info(
                    "Pentest-7B parsed %d findings from %s output",
                    len(parsed), tool_name,
                )
                return parsed
            return None

        except Exception as exc:
            logger.debug("Pentest-7B tool output parsing failed: %s", exc)
            return None

    def _log_tier_distribution(self) -> None:
        """Log three-tier decision distribution every 50 iterations."""
        total = self._brain_decisions + self._pentest_7b_decisions + self._cipher_decisions
        if total == 0 or total % 50 != 0:
            return
        brain_pct = (self._brain_decisions / total) * 100
        p7b_pct = (self._pentest_7b_decisions / total) * 100
        cipher_pct = (self._cipher_decisions / total) * 100
        logger.info(
            "Three-tier distribution (%d decisions): "
            "Brain: %.0f%% (%d), Pentest-7B: %.0f%% (%d), CIPHER: %.0f%% (%d) "
            "| 7B savings: $%.3f",
            total,
            brain_pct, self._brain_decisions,
            p7b_pct, self._pentest_7b_decisions,
            cipher_pct, self._cipher_decisions,
            self._pentest_7b_savings,
        )

    # =========================================================================
    # PLAN
    # =========================================================================

    async def _plan(
        self,
        state: EnrichedState,
        target: TargetConfig,
    ) -> Tuple[int, float, ActionPlan]:
        """
        Three-tier decision pipeline:

        Returns (strategy_idx, brain_confidence, final_action_plan).

        Tier 1 — Brain v4 (confidence >= 0.9): direct decision, ~15 ms.
        Tier 2 — Pentest-7B (confidence 0.5-0.9): medium model, ~200 ms.
                  If 7B confidence >= threshold, use it.  Otherwise cascade.
        Tier 3 — CIPHER 675B (confidence < 0.5 or 7B uncertain): deep reasoning, ~2 sec.
                  Optionally enhanced with Brain v4 MCTS lookahead.
        """
        history_tensor = self._get_history_tensor()
        graph_tensor = self.technique_graph.to_tensor() if self.technique_graph else None

        brain_result = await self.brain.predict(
            state=state.vector,
            action_history=history_tensor,
            graph=graph_tensor,
        )

        strategy_idx = int(brain_result.get("strategy_idx", 0))
        confidence = float(brain_result.get("confidence", 0.0))

        if confidence >= self.config.brain_confidence_threshold:
            # Tier 1 — fast path: convert Brain v4 output directly to ActionPlan
            plan = self._brain_result_to_plan(brain_result)
            plan.source = "brain_fast"
            self._brain_decisions += 1
            self._log_tier_distribution()
            return strategy_idx, confidence, plan

        # ═══ TIER 2 — PENTEST-7B MIDDLE PATH (confidence 0.5-0.9) ═══
        if (
            self._pentest_7b
            and 0.5 <= confidence < self.config.brain_confidence_threshold
        ):
            p7b_plan = await self._plan_with_pentest_7b(state, target, brain_result)
            if p7b_plan is not None:
                self._pentest_7b_decisions += 1
                # Estimated savings: CIPHER call costs ~$0.003, 7B is free (self-hosted)
                self._pentest_7b_savings += 0.003
                self._log_tier_distribution()
                return strategy_idx, confidence, p7b_plan

        # Moderate confidence (0.5-0.9): use bandit as secondary signal
        # to break ties — bandit may override tool selection
        if self._bandit and 0.5 <= confidence < self.config.brain_confidence_threshold:
            try:
                bandit_context = {
                    "target_type": target.tech_stack.get("framework", ""),
                    "tech_stack": target.tech_stack,
                    "waf_type": "detected" if self._failure_class_counts.get("WAF_BLOCK", 0) > 0 else "none",
                    "current_phase": self._derive_phase(),
                }
                bandit_result = self._bandit.select_tool(bandit_context)
                if (
                    bandit_result.get("source") == "bandit"
                    and bandit_result.get("confidence", 0) > confidence
                ):
                    # Bandit has more data-backed confidence — use its tool
                    bandit_tool = bandit_result["tool"]
                    # Find matching full tool name in ACTION_VOCAB
                    matched_tool = None
                    for vocab_tool in ACTION_VOCAB:
                        if vocab_tool.endswith(f".{bandit_tool}") or vocab_tool == bandit_tool:
                            matched_tool = vocab_tool
                            break
                    if matched_tool:
                        plan = self._brain_result_to_plan(brain_result)
                        plan.tool = matched_tool
                        if matched_tool in ACTION_VOCAB:
                            plan.tool_idx = ACTION_VOCAB.index(matched_tool)
                        plan.source = "brain_fast+bandit"
                        logger.info(
                            "Bandit override: tool=%s bandit_conf=%.3f brain_conf=%.3f obs=%d",
                            matched_tool, bandit_result["confidence"],
                            confidence, bandit_result.get("total_observations", 0),
                        )
                        return strategy_idx, confidence, plan
            except Exception as exc:
                logger.debug("Bandit tie-break failed: %s", exc)

        # Adversarial Reasoner — when Brain confidence is low and enough
        # responses accumulated, run code reconstruction -> SAST -> attack pipeline
        if self._adversarial_reasoner and confidence < self.config.brain_confidence_threshold:
            try:
                ready_groups = self._adversarial_reasoner.get_ready_groups()
                for group_prefix, corpus in ready_groups[:1]:  # Process max 1 per iteration
                    hypothesis = await self._adversarial_reasoner.build_code_hypothesis(corpus)
                    if hypothesis:
                        vulns = await self._adversarial_reasoner.analyze_hypothesis(hypothesis)
                        if vulns:
                            attacks = self._adversarial_reasoner.generate_targeted_attacks(vulns)
                            if attacks:
                                # Use the best predicted attack as the plan
                                best = attacks[0]
                                adversarial_plan = ActionPlan(
                                    text=best.get("reasoning", ""),
                                    action_type=best.get("action_type", "scanning"),
                                    tool=best.get("tool", "scan.nuclei"),
                                    target=best.get("target", ""),
                                    params=best.get("params", {}),
                                    confidence=best.get("confidence", 0.4),
                                    reasoning=best.get("reasoning", ""),
                                    source="adversarial_reasoner",
                                )
                                if best.get("tool") in ACTION_VOCAB:
                                    adversarial_plan.tool_idx = ACTION_VOCAB.index(best["tool"])
                                logger.info(
                                    "AdversarialReasoner override: %s on %s (confidence=%.2f)",
                                    adversarial_plan.tool, adversarial_plan.target,
                                    adversarial_plan.confidence,
                                )
                                return strategy_idx, confidence, adversarial_plan
            except Exception as exc:
                logger.debug("Adversarial reasoner plan failed: %s", exc)

        # ToolForge: when Brain confidence is very low AND repeated failures,
        # suggest forging a custom tool instead of retrying standard tools
        if (
            self._tool_forge
            and confidence < 0.3
            and self._consecutive_failures >= 3
        ):
            try:
                current_target = state.raw_context.get("current_url", target.start_url)
                last_tool = (
                    self._action_history[-1].get("tool", "")
                    if self._action_history else ""
                )
                if current_target and self._tool_forge.should_forge(
                    current_target, last_tool,
                ):
                    # Build forge objective from context
                    objective = (
                        f"Test {current_target} — standard tools failed "
                        f"{self._consecutive_failures}x"
                    )
                    forged = await self._tool_forge.forge(
                        endpoint=current_target,
                        objective=objective,
                        context={
                            "tech_stack": target.tech_stack,
                            "url": current_target,
                        },
                    )
                    if forged:
                        forge_plan = ActionPlan(
                            text=f"Execute forged tool: {forged.name}",
                            action_type="exploitation",
                            tool=forged.name,
                            target=current_target,
                            params={"forged_tool_name": forged.name},
                            confidence=0.5,
                            reasoning=f"Forged custom tool after {self._consecutive_failures} failures",
                            source="tool_forge",
                        )
                        logger.info(
                            "ToolForge override: %s on %s",
                            forged.name, current_target,
                        )
                        return strategy_idx, confidence, forge_plan
            except Exception as exc:
                logger.debug("ToolForge plan failed: %s", exc)

        # Tier 3 — slow path: Brain v4 is uncertain — invoke Cipher for deep reasoning
        self._cipher_decisions += 1
        self._log_tier_distribution()
        cipher_plan = await self._reason(state, target)

        # Optionally run MCTS for deeper lookahead when confidence is very low
        if confidence < 0.5:
            # Adaptive simulation count: explore more early, exploit late.
            # Formula: max(20, int(80 * (1 - (progress ** 0.5))))
            max_iter = max(1, self.config.max_iterations)
            progress = self.iteration / max_iter
            mcts_sims = max(20, int(80 * (1 - (progress ** 0.5))))
            logger.debug(
                "Adaptive MCTS: iteration=%d/%d progress=%.2f sims=%d",
                self.iteration, max_iter, progress, mcts_sims,
            )
            mcts_result = await self.brain.predict_full(
                state=state.vector,
                action_history=history_tensor,
                graph=graph_tensor,
                mcts_simulations=mcts_sims,
            )
            mcts_confidence = float(mcts_result.get("confidence", 0.0))
            # If MCTS is more confident, use its tool/type recommendation but
            # keep Cipher's reasoning text
            if mcts_confidence > cipher_plan.confidence:
                cipher_plan.action_type_idx = int(
                    mcts_result.get("action_type_idx", cipher_plan.action_type_idx)
                )
                cipher_plan.tool_idx = int(
                    mcts_result.get("tool_idx", cipher_plan.tool_idx)
                )
                cipher_plan.confidence = mcts_confidence
                cipher_plan.source = "cipher_bon+mcts"

        # ═══ GENERATIVE PLANNER ═══
        # When Brain v4 confidence < 0.5 AND agent is stagnating
        # (many iterations without new findings), generate novel attack
        # plans from first principles instead of standard playbooks
        if (
            self._generative_planner
            and confidence < 0.5
            and self._stagnation_counter >= self._stagnation_threshold
        ):
            try:
                blind_spots = []
                if self.technique_graph:
                    try:
                        all_nodes = self.technique_graph.get_all_nodes()
                        tested_types = {n.get("action_type", "") for n in all_nodes}
                        blind_spots = list(set(ACTION_TYPES) - tested_types)
                    except Exception:
                        pass

                vault_context = {}
                if self._vault_kg:
                    try:
                        vault_context = self._vault_kg.get_similar_targets(
                            tech_stack=target.tech_stack or {}, limit=5,
                        )
                    except Exception:
                        pass

                failed = [
                    {"tool": h.get("tool", ""), "failure": h.get("failure_class", "")}
                    for h in self._action_history[-20:]
                    if not h.get("success", False)
                ]

                novel_plan = await self._generative_planner.generate_novel_plan(
                    target_profile={
                        "tech_stack": target.tech_stack or {},
                        "endpoints": [target.start_url] if target.start_url else [],
                        "defenses": list(self._failure_class_counts.keys()),
                    },
                    vault_context=vault_context if isinstance(vault_context, dict) else {},
                    blind_spots=blind_spots,
                    failed_approaches=failed,
                )

                if novel_plan.steps:
                    best_step = novel_plan.steps[0]
                    gen_plan = ActionPlan(
                        text=novel_plan.reasoning_summary,
                        action_type=best_step.reasoning[:20] if best_step.reasoning else "scanning",
                        tool=best_step.tool if best_step.tool in ACTION_VOCAB else cipher_plan.tool,
                        target=best_step.target or cipher_plan.target,
                        params=best_step.params,
                        confidence=novel_plan.overall_confidence,
                        reasoning=f"[GenerativePlanner] {best_step.reasoning}",
                        source="generative_planner",
                    )
                    if gen_plan.tool in ACTION_VOCAB:
                        gen_plan.tool_idx = ACTION_VOCAB.index(gen_plan.tool)
                    self._stagnation_counter = 0
                    logger.info(
                        "GenerativePlanner override: tool=%s confidence=%.2f "
                        "blind_spots=%d stagnation_was=%d",
                        gen_plan.tool, novel_plan.overall_confidence,
                        len(blind_spots), self._stagnation_threshold,
                    )
                    return strategy_idx, confidence, gen_plan
            except Exception as exc:
                logger.debug("GenerativePlanner plan failed: %s", exc)

        return strategy_idx, confidence, cipher_plan

    # =========================================================================
    # ACT
    # =========================================================================

    async def _act(self, action: ActionPlan, target: TargetConfig) -> ActionResult:
        """
        Execute the chosen action, then observe-and-chain follow-ups.

        Inner loop:
          1. Execute the planned action
          2. Observe the result for chain-worthy signals
          3. If a follow-up rule matches, execute it immediately
          4. Cap at _MAX_CHAIN_DEPTH chained actions per call
          5. Return the final (most recent) result; all intermediate
             results are recorded in _action_history.
        """
        chain_depth = 0
        current_action = action
        final_result = ActionResult()

        while chain_depth <= _MAX_CHAIN_DEPTH:
            result = await self._execute_single_action(
                current_action, target,
            )

            # Resolve tool name for history recording
            tool_name = current_action.tool
            if not tool_name and 0 <= current_action.tool_idx < len(ACTION_VOCAB):
                tool_name = ACTION_VOCAB[current_action.tool_idx]

            # Record in action history for Brain v4 temporal reasoning
            self._action_history.append({
                "tool": tool_name,
                "action_type_idx": current_action.action_type_idx,
                "tool_idx": current_action.tool_idx,
                "success": result.success,
                "reward": result.reward,
                "state": self._encode_state(target),
            })
            if len(self._action_history) > 64:
                self._action_history = self._action_history[-64:]
            self._history_dirty = True

            if result.success:
                self._consecutive_failures = 0
            else:
                self._consecutive_failures += 1

            final_result = result
            chain_depth += 1

            # Check if we should chain a follow-up action
            if chain_depth > _MAX_CHAIN_DEPTH:
                break

            follow_up = self._determine_follow_up(
                tool_name, result, target,
            )
            if follow_up is None:
                break

            logger.info(
                "Chain follow-up %d/%d: %s -> %s (signal matched)",
                chain_depth, _MAX_CHAIN_DEPTH,
                tool_name, follow_up.tool,
            )
            current_action = follow_up

        return final_result

    async def _execute_single_action(
        self, action: ActionPlan, target: TargetConfig,
    ) -> ActionResult:
        """Execute one action without chaining. Used by _act inner loop."""
        t0 = time.monotonic()
        tool_name = action.tool

        if not tool_name and 0 <= action.tool_idx < len(ACTION_VOCAB):
            tool_name = ACTION_VOCAB[action.tool_idx]

        # Check collab board for DEAD_END markers before wasting cycles
        if self._collab_board and action.target:
            try:
                if self._collab_board.is_dead_end(action.target):
                    logger.info(
                        "Skipping dead-end target %s (marked by swarm)",
                        action.target,
                    )
                    return ActionResult(
                        success=False,
                        output="Skipped — endpoint marked as dead end by swarm",
                        error="dead_end",
                        failure_class="DEAD_END",
                        reward=-0.1,
                    )
            except Exception:
                pass  # Non-critical — proceed with action

        result = ActionResult()

        try:
            if tool_name.startswith("skill.") and self._skill_registry:
                # Execute a registered skill (multi-step procedure)
                result = await self._act_skill(tool_name, action, target)
            elif tool_name.startswith("forge.") and self._tool_forge:
                # Execute a forged tool from the ToolForge registry
                result = await self._act_forged_tool(tool_name, action, target)
            elif tool_name.startswith("browser."):
                result = await self._act_browser(action, target)
            elif tool_name.startswith("util.report_finding"):
                result = await self._act_report_finding(action)
            elif tool_name.startswith("util.wait") or tool_name.startswith("util.noop"):
                result = ActionResult(
                    success=True, output="no-op", reward=0.0,
                )
            else:
                result = await self._act_cli(tool_name, action, target)
        except Exception as exc:
            logger.warning(
                "Action execution error (tool=%s): %s", tool_name, exc,
            )
            result.success = False
            result.error = str(exc)
            result.failure_class = classify_failure(str(exc))

        result.elapsed_ms = (time.monotonic() - t0) * 1000
        return result

    def _determine_follow_up(
        self,
        tool_name: str,
        result: ActionResult,
        target: TargetConfig,
    ) -> Optional[ActionPlan]:
        """
        Observe an action result and determine if a follow-up action
        should be chained immediately.

        Returns a new ActionPlan if a follow-up is warranted, else None.
        Uses the _CHAIN_FOLLOW_UPS rules to match tool output signals.
        """
        if not result.success or not result.output:
            return None

        output_lower = result.output.lower()

        for rule_tool, signal, follow_tool, extra_params in _CHAIN_FOLLOW_UPS:
            if not tool_name.startswith(rule_tool):
                continue
            if signal not in output_lower:
                continue

            # Build follow-up action plan
            follow_params = dict(extra_params)

            # For report_finding follow-ups, inject the finding data
            if follow_tool == "util.report_finding" and result.finding:
                follow_params["finding"] = result.finding

            follow_target = target.start_url

            # Map tool prefix to action type
            follow_prefix = follow_tool.split(".")[0]
            _type_map = {
                "scan": "scanning", "inject": "exploitation",
                "xss": "exploitation", "recon": "recon",
                "enum": "enumeration", "util": "reporting",
                "secret": "recon", "sast": "scanning",
            }
            action_type = _type_map.get(follow_prefix, "scanning")

            follow_plan = ActionPlan(
                text=(
                    f"[auto-chain] {tool_name} -> {follow_tool} "
                    f"(signal: {signal})"
                ),
                action_type=action_type,
                tool=follow_tool,
                target=follow_target,
                params=follow_params,
                reasoning=(
                    f"Chained from {tool_name}: output contained "
                    f"'{signal}' indicating {follow_tool} should run"
                ),
                source="chain_follow_up",
            )
            if follow_plan.action_type in ACTION_TYPES:
                follow_plan.action_type_idx = ACTION_TYPES.index(
                    follow_plan.action_type,
                )
            if follow_plan.tool in ACTION_VOCAB:
                follow_plan.tool_idx = ACTION_VOCAB.index(
                    follow_plan.tool,
                )

            return follow_plan

        return None

    async def _act_browser(
        self, action: ActionPlan, target: TargetConfig
    ) -> ActionResult:
        """Execute a browser action."""
        browser = await self._get_browser()
        if browser is None:
            return ActionResult(
                success=False,
                error="Browser unavailable",
                failure_class="TOOL_ERROR",
            )

        tool = action.tool
        params = action.params or {}

        try:
            if tool == "browser.navigate":
                url = params.get("url") or action.target or target.start_url
                await browser.goto(url)
                self._browser_active = True
                return ActionResult(success=True, output=f"Navigated to {url}", reward=0.1)

            elif tool == "browser.click":
                selector = params.get("selector", "")
                if selector:
                    await browser.click(selector)
                return ActionResult(success=True, output=f"Clicked {selector}", reward=0.1)

            elif tool == "browser.fill_form":
                fields = params.get("fields", {})
                for selector, value in fields.items():
                    await browser.fill(selector, value)
                return ActionResult(success=True, output="Form filled", reward=0.2)

            elif tool == "browser.submit":
                selector = params.get("selector", "form")
                await browser.press(selector, "Enter")
                return ActionResult(success=True, output="Form submitted", reward=0.2)

            elif tool == "browser.screenshot":
                self._browser_active = True
                return ActionResult(success=True, output="Screenshot taken", reward=0.05)

            elif tool == "browser.extract":
                content = await browser.content()
                return ActionResult(
                    success=True,
                    output=content[:4000],
                    reward=0.1,
                )

            elif tool == "browser.fuzz_params":
                # Handled by the CLI fuzz tools — just navigate to the target
                url = params.get("url") or action.target
                if url:
                    await browser.goto(url)
                return ActionResult(success=True, output="Browser fuzz navigation", reward=0.1)

            else:
                return ActionResult(
                    success=False,
                    error=f"Unknown browser tool: {tool}",
                    failure_class="TOOL_ERROR",
                )

        except Exception as exc:
            return ActionResult(
                success=False,
                error=str(exc),
                failure_class=classify_failure(str(exc)),
            )

    async def _act_cli(
        self, tool_name: str, action: ActionPlan, target: TargetConfig
    ) -> ActionResult:
        """Execute a CLI tool via LocalExecutor."""
        # Map tool_name to the runner ID used by LocalExecutor
        runner_id = self._tool_name_to_runner(tool_name)
        params = dict(action.params or {})

        # Inject target URL if not explicitly provided
        if "target" not in params and "url" not in params and "base_url" not in params:
            params["target"] = action.target or target.start_url

        try:
            output = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.executor.run(runner_id, params),
            )
            # output is a dict: {"stdout": ..., "stderr": ..., "exit_code": ..., "findings": [...]}
            stdout = output.get("stdout", "") if isinstance(output, dict) else str(output)
            findings_raw = output.get("findings", []) if isinstance(output, dict) else []
            exit_code = output.get("exit_code", 0) if isinstance(output, dict) else 0

            # Nuclei returns exit code 1 for no-findings — treat as success
            success = exit_code in (0, 1) or bool(findings_raw)

            # Pentest-7B tool output parsing: the 7B was trained on 30 tool
            # output formats.  Use it to extract findings when the built-in
            # parser found nothing.
            if not findings_raw and self._pentest_7b and stdout and success:
                try:
                    p7b_findings = await self._parse_tool_output_with_7b(
                        tool_name, stdout,
                    )
                    if p7b_findings:
                        findings_raw = p7b_findings
                except Exception as exc:
                    logger.debug("Pentest-7B output parsing skipped: %s", exc)

            first_finding = findings_raw[0] if findings_raw else None
            reward = 1.0 if first_finding else (0.1 if success else -0.1)

            return ActionResult(
                success=success,
                output=stdout[:8000],
                reward=reward,
                finding=first_finding,
            )
        except Exception as exc:
            return ActionResult(
                success=False,
                error=str(exc),
                failure_class=classify_failure(str(exc)),
                reward=-0.2,
            )

    async def _act_forged_tool(
        self, tool_name: str, action: ActionPlan, target: TargetConfig,
    ) -> ActionResult:
        """Execute a forged tool from the ToolForge registry."""
        forged_name = action.params.get("forged_tool_name", tool_name)
        forged_tool = self._tool_forge.get_tool(forged_name)
        if not forged_tool:
            return ActionResult(
                success=False,
                error=f"Forged tool '{forged_name}' not found in registry",
                failure_class="TOOL_ERROR",
                reward=-0.1,
            )

        target_url = action.target or target.start_url
        exec_result = self._tool_forge.sandbox_execute(
            forged_tool.code, target_url,
        )

        # Track outcome
        self._tool_forge.record_tool_outcome(forged_name, exec_result.success)

        # Build finding from forged tool output if successful
        finding = None
        if exec_result.success and exec_result.parsed_json:
            evidence = exec_result.parsed_json.get("evidence", "")
            details = exec_result.parsed_json.get("details", "")
            if evidence:
                finding = {
                    "title": f"Forged tool finding: {forged_tool.objective[:60]}",
                    "finding_type": "custom_tool_finding",
                    "severity": "MEDIUM",
                    "url": target_url,
                    "evidence": evidence,
                    "description": details,
                    "payload_used": f"Custom tool: {forged_name}",
                    "pipeline_stage": "ATTACK",
                }

        reward = 1.0 if exec_result.success else -0.1
        return ActionResult(
            success=exec_result.success,
            output=exec_result.stdout[:8000],
            error=exec_result.error_summary if not exec_result.success else "",
            reward=reward,
            finding=finding,
        )

    async def _act_skill(
        self, tool_name: str, action: ActionPlan, target: TargetConfig,
    ) -> ActionResult:
        """Execute a registered skill (multi-step procedure) and return result."""
        skill_name = tool_name.removeprefix("skill.")
        skill = self._skill_registry.get(skill_name) if self._skill_registry else None

        if skill is None:
            return ActionResult(
                success=False,
                error=f"Skill '{skill_name}' not found in registry",
                failure_class="TOOL_ERROR",
                reward=-0.1,
            )

        skill_target = action.target or target.start_url

        # Build context dict for the skill
        skill_context: Dict[str, Any] = {
            "executor": self.executor,
            "technique_graph": self.technique_graph,
            "agent_id": self.config.agent_id,
            "run_id": self.config.run_id,
            "tech_stack": target.tech_stack or {},
            "scope": target.scope or {},
        }

        logger.info(
            "Executing skill '%s' against %s (est %ds)",
            skill_name, skill_target, skill.estimated_duration_sec,
        )

        try:
            skill_result = await asyncio.wait_for(
                skill.execute(skill_target, action.params, skill_context),
                timeout=max(skill.estimated_duration_sec * 2, 60),
            )
        except asyncio.TimeoutError:
            logger.warning(
                "Skill '%s' timed out after %ds",
                skill_name, skill.estimated_duration_sec * 2,
            )
            return ActionResult(
                success=False,
                error=f"Skill '{skill_name}' timed out",
                failure_class="TIMEOUT",
                reward=-0.2,
            )
        except Exception as exc:
            logger.warning("Skill '%s' execution error: %s", skill_name, exc)
            return ActionResult(
                success=False,
                error=str(exc)[:512],
                failure_class="TOOL_ERROR",
                reward=-0.1,
            )

        # Convert SkillResult to ActionResult
        from apps.unified_agent.skills import SkillStatus
        success = skill_result.status in (SkillStatus.COMPLETED, SkillStatus.PARTIAL)

        # Submit any findings discovered by the skill
        for finding in skill_result.findings[:10]:
            try:
                await self._submit_finding(finding)
            except Exception as exc:
                logger.debug("Skill finding submission failed: %s", exc)

        # Build summary output
        output_parts = [
            f"Skill '{skill_name}' {skill_result.status.value}: {skill_result.summary}",
            f"Steps: {len(skill_result.steps)}, "
            f"Findings: {len(skill_result.findings)}, "
            f"Duration: {skill_result.total_duration_s:.1f}s",
        ]
        if skill_result.suggested_skills:
            output_parts.append(
                f"Suggested next: {', '.join(skill_result.suggested_skills)}"
            )

        reward = (
            2.0 if skill_result.findings
            else 0.5 if success
            else -0.1
        )

        return ActionResult(
            success=success,
            output="\n".join(output_parts),
            reward=reward,
            finding=skill_result.findings[0] if skill_result.findings else None,
        )

    async def _act_report_finding(self, action: ActionPlan) -> ActionResult:
        """Submit a finding to the control plane."""
        finding_data = action.params.get("finding") or {}
        if not finding_data:
            return ActionResult(success=False, error="No finding data in params")

        submitted = await self._submit_finding(finding_data)
        reward = 2.0 if submitted else -0.1
        return ActionResult(
            success=submitted,
            output="Finding submitted" if submitted else "Finding submission failed",
            reward=reward,
        )

    # =========================================================================
    # LEARN
    # =========================================================================

    async def _learn(
        self,
        state: EnrichedState,
        action: ActionPlan,
        result: ActionResult,
    ) -> None:
        """Update all learning components after each action."""
        # 1. Update technique graph
        try:
            from apps.unified_agent.technique_graph import TechniqueNode
            node = TechniqueNode(
                technique_id=f"{self.config.run_id}-{self.iteration}",
                action_type=action.action_type or ACTION_TYPES[action.action_type_idx],
                command_id=action.tool or ACTION_VOCAB[min(action.tool_idx, len(ACTION_VOCAB)-1)],
                success=result.success,
                failure_class=result.failure_class if not result.success else None,
            )
            self.technique_graph.add_node(node)
        except Exception as exc:
            logger.debug("Technique graph update failed: %s", exc)

        # 2. Compute curiosity reward (async, non-blocking)
        curiosity = 0.0
        if result.state_vector and state.vector:
            try:
                curiosity = await asyncio.wait_for(
                    self.brain.get_curiosity_score(
                        state=state.vector,
                        action_idx=action.tool_idx,
                        next_state=result.state_vector,
                    ),
                    timeout=0.05,
                )
            except (asyncio.TimeoutError, Exception):
                curiosity = 0.0

        # 3. Buffer training example
        self.training_buffer.append(
            state=state.vector,
            action=action.tool_idx,
            reward=result.reward + curiosity,
            next_state=result.state_vector or state.vector,
            reasoning=action.reasoning,
            action_type=action.action_type,
            tool_name=action.tool,
            iteration=self.iteration,
        )

        # 3b. Meta-cognition: record action and outcome
        if self._meta_cognition:
            try:
                tool_name_mc = action.tool or (
                    ACTION_VOCAB[min(action.tool_idx, len(ACTION_VOCAB) - 1)]
                )
                self._meta_cognition.record_action(tool_name_mc)
                self._meta_cognition.record_technique_attempted(
                    action.action_type or ACTION_TYPES[action.action_type_idx]
                )
                if action.target:
                    self._meta_cognition.record_endpoint_tested(action.target)
                # Record Brain prediction for calibration
                self._meta_cognition.record_prediction(
                    confidence=action.confidence,
                    actual_success=result.success,
                    tool=tool_name_mc,
                    iteration=self.iteration,
                )
            except Exception as exc:
                logger.debug("Meta-cognition recording failed: %s", exc)

        # 3c. ToolForge: record failures for forge triggering
        if self._tool_forge and not result.success:
            try:
                tool_name_tf = action.tool or (
                    ACTION_VOCAB[min(action.tool_idx, len(ACTION_VOCAB) - 1)]
                )
                target_url_tf = action.target or state.raw_context.get("current_url", "")
                if target_url_tf:
                    self._tool_forge.record_failure(
                        tool_name=tool_name_tf,
                        endpoint=target_url_tf,
                        error_summary=result.error[:200] if result.error else "unknown",
                        iteration=self.iteration,
                    )
            except Exception as exc:
                logger.debug("ToolForge failure recording failed: %s", exc)

        # 4. Submit any discovered finding immediately (quality-gated + evaluator)
        if result.finding:
            from apps.unified_agent.finding_quality_gate import evaluate_finding_for_persistence
            gate = evaluate_finding_for_persistence(result.finding)

            # Pentest-7B pre-validation: cheap triage before expensive evaluator
            if gate.accepted and self._pentest_7b:
                try:
                    p7b_verdict = await self._prevalidate_finding_with_7b(result.finding)
                    if p7b_verdict is False:
                        # 7B is very confident this is a false positive — skip
                        logger.info(
                            "Finding rejected by Pentest-7B pre-validation: %s",
                            result.finding.get("title", "untitled"),
                        )
                        # Mutate gate decision in-place to reject
                        gate.accepted = False
                        gate.reason_code = "pentest_7b_fp"
                        gate.reason = "Pentest-7B false-positive pre-filter (confidence >= 0.9)"
                except Exception as exc:
                    logger.debug("Pentest-7B pre-validation error: %s", exc)

            # Evaluator agent: independent quality assessment before submission
            evaluator_ok = True
            if gate.accepted and self._evaluator:
                try:
                    from apps.unified_agent.evaluator_agent import EvaluationVerdict
                    eval_result = await self._evaluator.evaluate_finding(
                        finding=result.finding,
                        evidence=str(result.finding.get("evidence", "")),
                    )
                    if eval_result.verdict == EvaluationVerdict.REJECT:
                        evaluator_ok = False
                        logger.info(
                            "Finding rejected by EvaluatorAgent: %s — %s",
                            result.finding.get("title", "untitled"),
                            "; ".join(eval_result.issues[:2]),
                        )
                    elif eval_result.verdict == EvaluationVerdict.NEEDS_WORK:
                        # Still submit but log the issues for improvement
                        logger.info(
                            "EvaluatorAgent: NEEDS_WORK — %s (%s)",
                            result.finding.get("title", "untitled"),
                            "; ".join(eval_result.suggestions[:2]),
                        )
                    # Adjust severity if evaluator disagrees
                    if not eval_result.severity_accurate and eval_result.suggested_severity:
                        logger.info(
                            "EvaluatorAgent severity correction: %s -> %s",
                            result.finding.get("severity"),
                            eval_result.suggested_severity,
                        )
                        result.finding["severity"] = eval_result.suggested_severity
                except Exception as exc:
                    logger.debug("EvaluatorAgent evaluation failed: %s", exc)

            if gate.accepted and evaluator_ok:
                # Track finding for meta-cognition
                if self._meta_cognition:
                    self._meta_cognition.record_finding(self.iteration)
                await self._submit_finding(result.finding)
                # Auto-submit to bug bounty platform if enabled and finding is validated
                auto_submit_enabled = os.getenv("AUTO_SUBMIT_ENABLED", "false").lower() == "true"
                finding_status = result.finding.get("validation_status", "")
                if auto_submit_enabled and finding_status == "VALIDATED":
                    try:
                        from apps.unified_agent.auto_submit import auto_submit_finding
                        submitted = await auto_submit_finding(
                            finding=result.finding,
                            run_id=self.config.run_id,
                            api_base_url=self.config.api_base_url,
                            internal_token=self.config.internal_token,
                        )
                        if submitted:
                            logger.info(
                                "Auto-submitted validated finding to bug bounty platform: %s",
                                result.finding.get("title", "untitled"),
                            )
                    except ImportError:
                        logger.debug("auto_submit module not available — skipping auto-submission")
                    except Exception as exc:
                        logger.warning("Auto-submit failed: %s", exc)
            else:
                logger.info(
                    "Finding rejected by quality gate: %s — %s",
                    gate.reason_code, gate.reason,
                )

        # 4b. Attack Graph Reasoning — check if finding completes a kill chain
        if result.finding and self._attack_graph:
            try:
                new_chains = self._attack_graph.on_finding(result.finding)
                if new_chains:
                    self._pending_chains.extend(new_chains)
                    logger.info(
                        "[agi_loop] %d kill chains detected — queued for exploitation",
                        len(new_chains),
                    )
                    # Attempt top chain immediately if high-scoring
                    for chain in sorted(new_chains, key=lambda c: c.total_score, reverse=True):
                        if chain.total_score >= 7.0 and not chain.attempted:
                            try:
                                validated = await self._attack_graph.attempt_chain(chain)
                                if validated.combined_finding:
                                    await self._submit_finding(validated.combined_finding)
                                    logger.info(
                                        "[agi_loop] KILL CHAIN SUBMITTED: %s",
                                        validated.combined_finding.get("title", ""),
                                    )
                            except Exception as chain_exc:
                                logger.debug("Chain attempt failed: %s", chain_exc)
            except Exception as exc:
                logger.debug("Attack graph on_finding failed: %s", exc)

        # 4b2. Generative Planner — compose novel chains from findings
        if result.finding and self._generative_planner:
            try:
                all_findings = self._action_history_findings()
                if len(all_findings) >= 2:
                    novel_chains = await self._generative_planner.compose_attack_chain(
                        findings_so_far=all_findings,
                        target_model={"tech_stack": state.raw_context.get("tech_stack", {})},
                    )
                    for chain in novel_chains:
                        if chain.confidence >= 0.6:
                            logger.info(
                                "[agi_loop] NOVEL CHAIN: %s (confidence=%.2f, severity=%s)",
                                chain.impact[:80], chain.confidence, chain.combined_severity,
                            )
                            # Submit as a combined finding
                            chain_finding = {
                                "title": f"Novel Attack Chain: {chain.impact[:80]}",
                                "vulnerability_type": "attack_chain",
                                "severity": chain.combined_severity,
                                "description": chain.reasoning,
                                "evidence": json.dumps(chain.steps, default=str),
                                "source": "generative_planner",
                            }
                            await self._submit_finding(chain_finding)
            except Exception as exc:
                logger.debug("Generative planner chain composition failed: %s", exc)

        # 4d. WAF Adversarial ML — on WAF block, probe decision boundary
        if not result.success and result.failure_class == "WAF_BLOCK" and self._waf_boundary_mapper:
            try:
                endpoint = action.params.get("url", "") or action.params.get("target", "")
                if endpoint:
                    # Load cached boundary or probe fresh
                    from urllib.parse import urlparse as _waf_urlparse
                    domain = _waf_urlparse(endpoint).hostname or ""
                    boundary = self._waf_boundary_mapper.load_from_redis(domain)
                    if not boundary:
                        boundary = await self._waf_boundary_mapper.probe_decision_boundary(
                            endpoint=endpoint,
                            vuln_type=action.params.get("vuln_type", "sqli"),
                            n_probes=500,  # quick probe, not full 10K
                        )
                    if boundary and boundary.accuracy > 0.6:
                        bypass_payloads = self._waf_boundary_mapper.generate_boundary_payloads(
                            boundary=boundary,
                            n_payloads=10,
                            vuln_type=action.params.get("vuln_type", "sqli"),
                        )
                        if bypass_payloads:
                            logger.info(
                                "[agi_loop] WAF ML generated %d bypass candidates for %s",
                                len(bypass_payloads), domain,
                            )
            except Exception as exc:
                logger.debug("WAF Adversarial ML failed: %s", exc)

        # 4e. State Enumerator — on auth-related actions, feed state graph
        if self._state_enumerator and result.success:
            try:
                from apps.unified_agent.state_enumerator import AppState, AuthState as _SEAuthState
                endpoint = action.params.get("url", "") or action.tool or ""
                if endpoint:
                    indicators = frozenset()
                    if result.output:
                        from apps.unified_agent.state_enumerator import (
                            _extract_indicators_from_html,
                            _extract_indicators_from_json,
                        )
                        try:
                            import json as _se_json
                            data = _se_json.loads(result.output)
                            indicators = _extract_indicators_from_json(data)
                        except (ValueError, TypeError):
                            indicators = _extract_indicators_from_html(result.output[:20000])

                    if indicators:
                        new_state = AppState(
                            endpoint=endpoint,
                            method=action.params.get("method", "GET"),
                            response_indicators=indicators,
                            status_code=200 if result.success else 403,
                        )
                        self._state_enumerator._graph.add_state(new_state)
            except Exception as exc:
                logger.debug("State enumerator feed failed: %s", exc)

        # 5. Update contextual bandits with action outcome
        if self._bandit:
            try:
                bandit_context = {
                    "target_type": "",
                    "tech_stack": {},
                    "waf_type": "detected" if self._failure_class_counts.get("WAF_BLOCK", 0) > 0 else "none",
                    "current_phase": self._derive_phase(),
                }
                tool_short = (action.tool or "").split(".")[-1]
                bandit_reward = 1.0 if result.success else 0.0
                if result.finding:
                    bandit_reward = 1.0  # finding discovery is always a success
                self._bandit.update(bandit_context, tool_short, bandit_reward)
            except Exception as exc:
                logger.debug("Bandit update failed: %s", exc)

        # 6. Online Brain Learner — real-time SGD update
        if self._online_learner and self._online_learner.is_ready:
            try:
                loss = self._online_learner.update_after_action(
                    state=state.vector,
                    action={
                        "action_type_idx": action.action_type_idx,
                        "tool_idx": action.tool_idx,
                    },
                    reward=result.reward + curiosity,
                    next_state=result.state_vector or state.vector,
                    confidence=action.confidence,
                )
                if loss is not None:
                    logger.debug("OnlineBrainLearner SGD step: loss=%.6f", loss)
            except Exception as exc:
                logger.debug("Online learner update failed: %s", exc)

        # 7. VAULT — store successful attack chains in experience replay
        if result.success and result.finding and self._vault_replay:
            try:
                # Build the attack chain entry from this action
                chain_entry = {
                    "action_type": action.action_type,
                    "tool": action.tool,
                    "target": action.target,
                    "success": result.success,
                    "reward": result.reward,
                }
                # Store in experience replay with target profile
                from urllib.parse import urlparse
                target_profile = {
                    "tech_stack": {},  # will be populated from target in run()
                    "domain_type": urlparse(action.target or "").hostname or "",
                }
                self._vault_replay.store_experience(
                    target_profile=target_profile,
                    attack_chain=[chain_entry],
                    outcome="success" if result.finding else "partial",
                    reward=result.reward,
                    run_id=self.config.run_id,
                    findings_count=1 if result.finding else 0,
                )
            except Exception as exc:
                logger.debug("VAULT experience replay store failed: %s", exc)

        # 8. VAULT KG — store finding with technique chain
        if result.finding and self._vault_kg:
            try:
                technique_chain = [action.tool or ACTION_VOCAB[min(action.tool_idx, len(ACTION_VOCAB)-1)]]
                self._vault_kg.add_finding(
                    finding=result.finding,
                    technique_chain=technique_chain,
                    target_url=action.target or "",
                )
            except Exception as exc:
                logger.debug("VAULT KG finding store failed: %s", exc)

        # 8b. Update vulnerability scorecard live
        if result.finding and self._vuln_scorecard:
            try:
                from apps.unified_agent.predictive_engine import update_scorecard_live
                update_scorecard_live(self._vuln_scorecard, result.finding)
            except Exception as exc:
                logger.debug("Scorecard live update failed: %s", exc)

        # 8c. Exploitation Memory — store trace after every action
        if self._exploitation_memory:
            try:
                from ml.vault.exploitation_memory import ExploitationTrace as _EMTrace
                from urllib.parse import urlparse as _em_urlparse
                _em_endpoint = action.target or ""
                _em_path = _em_urlparse(_em_endpoint).path if _em_endpoint else ""
                _em_trace = _EMTrace(
                    target_url=action.target or "",
                    tech_stack={},
                    waf_type="",
                    endpoint_pattern=_em_path,
                    vuln_type=(
                        result.finding.get("vulnerability_type", "")
                        or result.finding.get("category", "")
                    ) if result.finding else "",
                    tool_sequence=[action.tool or ACTION_VOCAB[min(action.tool_idx, len(ACTION_VOCAB) - 1)]],
                    payload_class=action.action_type or "",
                    success=result.success,
                    severity=(result.finding.get("severity", "") if result.finding else ""),
                    finding_id=(
                        result.finding.get("finding_id", "") or result.finding.get("id", "")
                        if result.finding else ""
                    ),
                    reward=result.reward,
                    run_id=self.config.run_id,
                    agent_id=self.config.agent_id,
                    total_attempts=1,
                )
                self._exploitation_memory.store_exploitation_trace(_em_trace)
            except Exception as exc:
                logger.debug("Exploitation memory store failed: %s", exc)

        # 8c-ii. Update pattern transfer bandit priors on action result
        if self._pattern_transfer and getattr(self, "_transfer_playbook", None):
            try:
                for _tp_pat in getattr(self._transfer_playbook, "patterns", []):
                    if _tp_pat.vuln_type and result.finding:
                        _tp_fvt = (
                            result.finding.get("vulnerability_type", "")
                            or result.finding.get("category", "")
                        ).lower()
                        if _tp_pat.vuln_type.lower() in _tp_fvt or _tp_fvt in _tp_pat.vuln_type.lower():
                            self._pattern_transfer.update_on_result(_tp_pat, result.success)
                            break
            except Exception as exc:
                logger.debug("Pattern transfer bandit update failed: %s", exc)

        # 8d. Exploit Developer -- generate stronger PoC for weak evidence
        if result.finding and self._exploit_developer:
            _ev_str = result.finding.get("evidence", "")
            _ev_cat = result.finding.get("category", "")
            _wm = ["blind", "timing", "time-based", "delay", "sleep"]
            _is_weak = (
                len(_ev_str) < 100
                or any(m in _ev_cat.lower() for m in _wm)
                or any(m in _ev_str.lower() for m in _wm)
            )
            if _is_weak:
                try:
                    _poc = await self._exploit_developer.develop_poc(
                        finding=result.finding,
                        evidence=_ev_str or result.output,
                        target_url=action.target,
                        max_iterations=5,
                    )
                    if _poc and _poc.test_result and _poc.test_result.success:
                        result.finding["poc_script"] = _poc.script
                        result.finding["poc_evidence"] = _poc.evidence_summary
                        result.finding["poc_readme"] = _poc.readme
                        result.finding["evidence"] = (
                            _ev_str + "\n\n--- Automated PoC ---\n" + _poc.evidence_summary
                        )
                        logger.info("PoC validated for: %s", result.finding.get("title", ""))
                    elif _poc:
                        logger.info("PoC unvalidated for: %s", result.finding.get("title", ""))
                except Exception as exc:
                    logger.debug("Exploit developer failed: %s", exc)

        # 9. Update failure class counts for strategy evolution
        if not result.success and result.failure_class:
            self._failure_class_counts[result.failure_class] = (
                self._failure_class_counts.get(result.failure_class, 0) + 1
            )

        # 10. Collaboration Board — publish findings and discoveries
        if self._collab_board:
            try:
                from apps.unified_agent.collab_board import MsgType
                if result.finding:
                    self._collab_board.publish(MsgType.VULN_FOUND, {
                        "vuln_type": result.finding.get("category", "unknown"),
                        "severity": result.finding.get("severity", "unknown"),
                        "endpoint": action.target or "",
                        "tool": action.tool or "",
                        "title": result.finding.get("title", ""),
                    })
                # Publish discovered endpoints from recon/enum tools
                if result.success and action.action_type in ("recon", "enumeration"):
                    self._collab_board.publish(MsgType.ENDPOINT_DISCOVERED, {
                        "url": action.target or "",
                        "tool": action.tool or "",
                    })
                    # Track for meta-cognition coverage
                    if self._meta_cognition and action.target:
                        self._meta_cognition.record_endpoint_discovered(action.target)
            except Exception as exc:
                logger.debug("Collab board publish failed: %s", exc)

        # 11. Swarm Intelligence — deposit pheromone when reward > 0.3
        if self._swarm and result.reward > 0.3 and action.target:
            try:
                # Infer attack vector from tool name
                tool_name = action.tool or ""
                vector = "unknown"
                _tool_to_vector = {
                    "sqlmap": "sqli", "nosqlmap": "nosql_injection",
                    "dalfox": "xss", "crlfuzz": "xss",
                    "commix": "command_injection",
                    "nuclei": "information_disclosure",
                    "jwt_tool": "jwt_bypass", "jwt_attack": "jwt_bypass",
                    "trufflehog": "credential_exposure",
                    "fuzz_params": "injection",
                    "intercept": "auth_bypass",
                }
                tool_short = tool_name.split(".")[-1] if "." in tool_name else tool_name
                vector = _tool_to_vector.get(tool_short, action.action_type or "unknown")

                # If a finding was discovered, use its category as the vector
                if result.finding:
                    vector = result.finding.get("category", vector)

                self._swarm.deposit_pheromone(
                    endpoint=action.target,
                    vector=vector,
                    strength=min(1.0, result.reward),
                    details={
                        "tool": tool_name,
                        "success": result.success,
                        "has_finding": result.finding is not None,
                        "iteration": self.iteration,
                    },
                )

                # Register endpoint for coverage tracking
                self._swarm.register_endpoints([action.target])
            except Exception as exc:
                logger.debug("Swarm pheromone deposit failed: %s", exc)

        # 12. Counter-Defense Adapter — feed every result into defense timeline
        if self._counter_defense:
            try:
                blocked = (
                    not result.success
                    and result.failure_class in ("WAF_BLOCK", "RATE_LIMIT", "SANITIZATION")
                )
                payload_cat = action.action_type or "unknown"
                if action.tool:
                    _tool_cat_map = {
                        "sqlmap": "sqli", "nosqlmap": "nosql",
                        "dalfox": "xss", "crlfuzz": "xss",
                        "commix": "cmdi", "nuclei": "scan",
                    }
                    tool_short = action.tool.split(".")[-1]
                    payload_cat = _tool_cat_map.get(tool_short, payload_cat)

                self._counter_defense.observe(
                    endpoint=action.target or "",
                    payload_category=payload_cat,
                    payload_fragment=action.params.get(
                        "payload", action.text[:100] if action.text else "",
                    ),
                    http_status=(
                        int(result.output.split(" ")[0])
                        if result.output and result.output[:3].isdigit() else 0
                    ),
                    blocked=blocked,
                    response_body_preview=result.output[:500] if result.output else "",
                    response_time_ms=result.elapsed_ms,
                )
            except Exception as exc:
                logger.debug("Counter-defense observe failed: %s", exc)

        # 13. Adversarial Reasoner — ingest every response for code reconstruction
        if self._adversarial_reasoner:
            try:
                status_code = 0
                if result.output and result.output[:3].isdigit():
                    try:
                        status_code = int(result.output.split(" ")[0])
                    except (ValueError, IndexError):
                        pass
                self._adversarial_reasoner.ingest_response(
                    endpoint=action.target or "",
                    method=action.params.get("method", "GET"),
                    status=status_code,
                    headers=action.params.get("response_headers", {}),
                    body_snippet=result.output[:500] if result.output else "",
                    response_time=result.elapsed_ms,
                    error_traces=[result.error] if result.error else None,
                )
            except Exception as exc:
                logger.debug("Adversarial reasoner ingest failed: %s", exc)

    # =========================================================================
    # ADAPT
    # =========================================================================

    async def _adapt(
        self,
        state: EnrichedState,
        action: ActionPlan,
        result: ActionResult,
        strategy_idx: Optional[int] = None,
        brain_confidence: float = 0.0,
    ) -> None:
        """Adapt strategy and domain adapter based on results."""
        # Detect domain shift and switch adapter — use Brain v4 strategy
        # as primary signal when confidence is high enough
        new_adapter = self._detect_domain(
            state.raw_context,
            strategy_idx=strategy_idx,
            brain_confidence=brain_confidence,
        )
        if new_adapter != self.current_adapter:
            logger.info(
                "Domain adapter shift: %s -> %s (iteration %d)",
                self.current_adapter, new_adapter, self.iteration,
            )
            await self.cipher.switch_adapter(new_adapter)
            self.current_adapter = new_adapter

        # Strategy evolution: 3+ failures of same class triggers a directive
        for failure_cls, count in self._failure_class_counts.items():
            if count >= 3:
                # Clear counter to avoid repeated messages
                self._failure_class_counts[failure_cls] = 0
                logger.info(
                    "Strategy evolution: %d %s failures detected — adapting",
                    count, failure_cls,
                )
                # No direct Brain v4 weight update at inference time,
                # but log the failure pattern so the training buffer
                # captures it with negative reward for future training.

        # Stagnation tracking for Generative Planner trigger
        if result.finding:
            self._stagnation_counter = 0  # reset on finding
        elif not result.success:
            self._stagnation_counter += 1

        # Generative Planner — first-principles reasoning on blind spots
        # Every 25 iterations when stagnating, reason about untested tech
        if (
            self._generative_planner
            and self._stagnation_counter > 0
            and self.iteration % 25 == 0
            and self._stagnation_counter >= 10
        ):
            try:
                observation = json.dumps(
                    [h.get("tool", "") for h in self._action_history[-15:]],
                    default=str,
                )
                tech_stack = state.raw_context.get("tech_stack", {})
                if tech_stack:
                    hypotheses = await self._generative_planner.reason_from_first_principles(
                        observation=f"Tested {self.iteration} iterations. Recent tools: {observation}",
                        tech_stack=tech_stack,
                    )
                    if hypotheses:
                        # Inject top hypothesis into technique graph as exploration target
                        for hyp in hypotheses[:3]:
                            if self.technique_graph:
                                try:
                                    from apps.unified_agent.technique_graph import TechniqueNode
                                    node = TechniqueNode(
                                        technique_id=hyp.hypothesis_id,
                                        action_type=hyp.vuln_class.lower(),
                                        command_id=hyp.test_plan[0].get("tool", "") if hyp.test_plan else "",
                                        success=None,  # untested hypothesis
                                        failure_class=None,
                                    )
                                    self.technique_graph.add_node(node)
                                except Exception:
                                    pass
                        logger.info(
                            "[agi_loop] First-principles: %d hypotheses generated "
                            "for stack=%s (stagnation=%d)",
                            len(hypotheses), list(tech_stack.keys())[:3],
                            self._stagnation_counter,
                        )
            except Exception as exc:
                logger.debug("First-principles reasoning failed: %s", exc)

        # Swarm convergence check — every 10 iterations, check for hotspots
        # where 3+ agents independently deposited pheromone
        if self._swarm and self.iteration % 10 == 0:
            try:
                convergence_event = self._swarm.suggest_convergence_target()
                if convergence_event:
                    sub_agent_tasks = self._swarm.handle_convergence_event(convergence_event)
                    logger.info(
                        "SWARM CONVERGENCE: %s [%s] — %d specialist tasks generated",
                        convergence_event.endpoint,
                        convergence_event.attack_vector,
                        len(sub_agent_tasks),
                    )
                    # Publish convergence event to Redis for orchestrator to
                    # spawn specialist sub-agents (if sub-agent spawner is available)
                    if self._redis_client and sub_agent_tasks:
                        try:
                            import json as _json
                            for task in sub_agent_tasks:
                                self._redis_client.xadd(
                                    f"disc:{self.config.run_id}:convergence",
                                    {"data": _json.dumps(task)},
                                    maxlen=100,
                                )
                        except Exception as pub_exc:
                            logger.debug("Convergence event publish failed: %s", pub_exc)
            except Exception as exc:
                logger.debug("Swarm convergence check failed: %s", exc)

        # Counter-Defense Adaptation — every 5 iterations, detect defense changes
        if self._counter_defense and self.iteration % 5 == 0:
            try:
                change_event = self._counter_defense.detect_defense_change()
                if change_event:
                    logger.warning(
                        "DEFENSE CHANGE DETECTED (severity=%.2f) — "
                        "pausing for bypass generation",
                        change_event.severity,
                    )
                    fingerprint = await self._counter_defense.fingerprint_new_rule(
                        change_event,
                    )
                    bypasses = await self._counter_defense.generate_bypass(fingerprint)
                    if bypasses:
                        self._counter_defense.adapt_campaign(bypasses)
                        logger.info(
                            "Counter-defense: %d bypasses generated and deployed",
                            len(bypasses),
                        )
            except Exception as exc:
                logger.debug("Counter-defense adapt failed: %s", exc)

        # Counter-Defense evasion maintenance — every 10 iterations
        if self._counter_defense and self.iteration % 10 == 0:
            try:
                re_adapt = await self._counter_defense.maintain_evasion_profile()
                if re_adapt:
                    logger.warning(
                        "Evasion profile degraded — triggering re-adaptation",
                    )
                    fingerprint = await self._counter_defense.fingerprint_new_rule(
                        re_adapt,
                    )
                    bypasses = await self._counter_defense.generate_bypass(fingerprint)
                    if bypasses:
                        self._counter_defense.adapt_campaign(bypasses)
            except Exception as exc:
                logger.debug("Counter-defense evasion maintenance failed: %s", exc)

        # Cognitive Overload Campaign — every 50 iterations on mature runs
        # (iteration >= 100 ensures agent has enough endpoint data)
        if (
            self._cognitive_overload
            and self.iteration >= 100
            and self.iteration % 50 == 0
        ):
            try:
                # Gather known endpoints from technique graph
                endpoints = []
                if self.technique_graph:
                    nodes = self.technique_graph.get_all_nodes()
                    endpoints = [
                        n.get("endpoint", n.get("url", ""))
                        for n in nodes
                        if n.get("endpoint") or n.get("url")
                    ][:10]  # cap at 10 endpoints

                if endpoints:
                    target_url = state.raw_context.get("target_url", "")
                    if target_url:
                        logger.info(
                            "Launching 60-second cognitive overload campaign "
                            "(iteration %d, %d endpoints)",
                            self.iteration, len(endpoints),
                        )
                        campaign = await self._cognitive_overload.launch_overload_campaign(
                            target_url=target_url,
                            endpoints=endpoints,
                            duration_s=60,
                        )
                        # Submit findings from confirmed overload-dependent vulns
                        findings = self._cognitive_overload.build_findings(campaign)
                        for finding in findings:
                            await self._submit_finding(finding)
            except Exception as exc:
                logger.debug("Cognitive overload campaign failed: %s", exc)

        # Meta-Cognition assessment — every 50 iterations
        if self._meta_cognition and self.iteration % 50 == 0:
            try:
                assessment = self._meta_cognition.assess_progress(
                    iteration=self.iteration,
                    findings_count=self._findings_submitted,
                    actions_history=self._action_history,
                )

                # Act on the assessment
                from apps.unified_agent.meta_cognition import ProgressStatus
                if assessment.status == ProgressStatus.SPINNING:
                    logger.warning(
                        "MetaCognition: SPINNING detected — forcing strategy change"
                    )
                    # Clear failure counts to allow fresh approach
                    self._failure_class_counts.clear()
                    self._consecutive_failures = 0

                elif assessment.status == ProgressStatus.STAGNATING:
                    logger.warning(
                        "MetaCognition: STAGNATING — %s",
                        "; ".join(assessment.recommendations[:2]),
                    )
                    # If spinning for 100+ iterations, request help
                    if assessment.iterations_since_finding >= 100:
                        self._meta_cognition.request_help(
                            situation=(
                                f"Stagnating for {assessment.iterations_since_finding} "
                                f"iterations with {assessment.endpoint_coverage_ratio:.0%} "
                                f"endpoint coverage"
                            ),
                            iteration=self.iteration,
                        )

                # Calibrate Brain confidence threshold
                new_threshold = self._meta_cognition.calibrate_confidence()
                if new_threshold != self.config.brain_confidence_threshold:
                    old = self.config.brain_confidence_threshold
                    self.config.brain_confidence_threshold = new_threshold
                    logger.info(
                        "MetaCognition: Brain threshold calibrated %.2f -> %.2f",
                        old, new_threshold,
                    )
            except Exception as exc:
                logger.debug("MetaCognition assessment failed: %s", exc)

        # Evaluator campaign progress — every 50 iterations
        if self._evaluator and self.iteration % 50 == 0 and self.iteration >= 50:
            try:
                run_stats = {
                    "iterations": self.iteration,
                    "findings_submitted": self._findings_submitted,
                    "consecutive_failures": self._consecutive_failures,
                }
                coverage = {
                    "total_endpoints": len(
                        self._meta_cognition._discovered_endpoints
                    ) if self._meta_cognition else 1,
                    "tested_endpoints": len(
                        self._meta_cognition._tested_endpoints
                    ) if self._meta_cognition else 0,
                }
                campaign_eval = await self._evaluator.evaluate_campaign_progress(
                    run_stats=run_stats,
                    findings=[],  # findings are tracked internally by evaluator
                    coverage=coverage,
                )
                if campaign_eval.bugs:
                    logger.warning(
                        "EvaluatorAgent: %d campaign bugs filed (grade=%s)",
                        len(campaign_eval.bugs), campaign_eval.grade.value,
                    )
            except Exception as exc:
                logger.debug("EvaluatorAgent campaign eval failed: %s", exc)

    # =========================================================================
    # Stop conditions
    # =========================================================================

    async def _should_stop(
        self,
        state: EnrichedState,
        result: ActionResult,
        target: TargetConfig,
    ) -> bool:
        """Return True if the agent should stop the loop."""
        # Hard stop if explicitly requested (e.g. orchestrator patch)
        if self._redis_client is not None:
            try:
                stop_signal_key = f"stop:{self.config.run_id}:{self.config.agent_id}"
                if self._redis_client.get(stop_signal_key):
                    logger.info("Stop signal received from Redis")
                    return True
            except Exception:
                pass

        # Meta-cognition intelligent stop
        if self._meta_cognition and self._meta_cognition._last_assessment:
            try:
                should = self._meta_cognition.should_stop(
                    assessment=self._meta_cognition._last_assessment,
                    iteration=self.iteration,
                    max_iterations=self.config.max_iterations,
                )
                if should:
                    logger.info(
                        "MetaCognition: recommending early stop at iteration %d",
                        self.iteration,
                    )
                    return True
            except Exception:
                pass

        return False

    # =========================================================================
    # State encoding helpers
    # =========================================================================

    def _encode_state(self, target: TargetConfig) -> List[float]:
        """
        Encode the current agent state as a full 270-dim float vector for Brain v4.

        Delegates to _encode_state_full which builds a complete RawState from
        all available telemetry and encodes it using the shared state_encoder,
        matching the exact feature layout Brain v4 was trained on.
        """
        return self._encode_state_full(target)

    def _encode_state_full(self, target: TargetConfig) -> List[float]:
        """Full 270-dim state encoding matching ml/rl/state_encoder.py layout."""
        from apps.unified_agent.state_encoder import (
            RawState as _RawState,
            encode_state as _encode,
        )
        from urllib.parse import urlparse as _urlparse

        max_iter = max(1, self.config.max_iterations)
        elapsed_s = time.monotonic() - self._start_time

        # -- Tech stack from TargetConfig ---------------------------------
        tech_list: List[str] = []
        if target.tech_stack:
            for key, val in target.tech_stack.items():
                tech_list.append(key.lower())
                if isinstance(val, str) and val:
                    tech_list.append(val.lower())

        # -- WAF detection from failure history ---------------------------
        waf_blocks = self._failure_class_counts.get("WAF_BLOCK", 0)
        waf_detected = waf_blocks > 0

        # -- HTTP code distribution from action history -------------------
        http_dist: Dict[str, int] = {"2xx": 0, "3xx": 0, "4xx": 0, "5xx": 0}
        for step in self._action_history:
            code = step.get("http_status", 0)
            if 200 <= code < 300:
                http_dist["2xx"] += 1
            elif 300 <= code < 400:
                http_dist["3xx"] += 1
            elif 400 <= code < 500:
                http_dist["4xx"] += 1
            elif 500 <= code < 600:
                http_dist["5xx"] += 1

        # -- Current phase -- derive from iteration progress --------------
        progress = self.iteration / max_iter
        if progress < 0.15:
            phase = "PASSIVE_RECON"
        elif progress < 0.30:
            phase = "ACTIVE_RECON"
        elif progress < 0.45:
            phase = "ENUMERATION"
        elif progress < 0.60:
            phase = "VULNERABILITY_SCANNING"
        elif progress < 0.75:
            phase = "WEB_APPLICATION_TESTING"
        elif progress < 0.85:
            phase = "INPUT_VALIDATION"
        elif progress < 0.95:
            phase = "POST_EXPLOITATION"
        else:
            phase = "REPORTING"

        # -- Specialty from config ----------------------------------------
        specialty = self.config.specialty.upper()
        if specialty == "AGI_UNIFIED":
            specialty = "GENERALIST"

        # -- Recent actions in RawState format ----------------------------
        recent_actions: List[Dict[str, Any]] = []
        for step in self._action_history[-10:]:
            tool = step.get("tool", "")
            action_type = "cli_tool"
            if tool.startswith("browser."):
                action_type = "browser"
            elif tool.startswith("util.wait"):
                action_type = "wait"
            elif tool.startswith("util.report") or tool.startswith("util.validate"):
                action_type = "analyze"
            recent_actions.append({
                "action_type": action_type,
                "command_id": tool,
                "success": step.get("success", False),
            })

        # -- Per-tool success counts --------------------------------------
        tool_success_counts: Dict[str, Tuple[int, int]] = {}
        for step in self._action_history:
            tool = step.get("tool", "")
            if not tool:
                continue
            prev = tool_success_counts.get(tool, (0, 0))
            success_inc = 1 if step.get("success", False) else 0
            tool_success_counts[tool] = (prev[0] + success_inc, prev[1] + 1)

        # -- Endpoint context ---------------------------------------------
        current_url = ""
        endpoint_depth = 0
        endpoint_has_params = False
        try:
            current_url = self._current_url() or target.start_url
            parsed = _urlparse(current_url)
            endpoint_depth = len([s for s in parsed.path.split("/") if s])
            endpoint_has_params = bool(parsed.query)
        except Exception:
            pass

        endpoint_action_count = 0
        endpoint_success_count = 0
        endpoint_failure_classes: Dict[str, int] = {}
        for step in self._action_history:
            step_target = step.get("target_url", "")
            if step_target and current_url and step_target == current_url:
                endpoint_action_count += 1
                if step.get("success", False):
                    endpoint_success_count += 1
                fc = step.get("failure_class", "")
                if fc:
                    endpoint_failure_classes[fc] = (
                        endpoint_failure_classes.get(fc, 0) + 1
                    )

        # -- Discovery state ----------------------------------------------
        total_findings = self._findings_submitted
        total_actions = max(1, len(self._action_history))
        finding_rate = (total_findings / total_actions) * 100.0
        time_since_last = elapsed_s  # conservative fallback

        unique_domains: set = set()
        unique_params: set = set()
        for step in self._action_history:
            t_url = step.get("target_url", "")
            if t_url:
                try:
                    p = _urlparse(t_url)
                    if p.hostname:
                        unique_domains.add(p.hostname)
                    if p.query:
                        for param in p.query.split("&"):
                            k = param.split("=")[0]
                            if k:
                                unique_params.add(k)
                except Exception:
                    pass

        graph_size = (
            len(self.technique_graph._local_nodes)
            if hasattr(self.technique_graph, "_local_nodes")
            else 0
        )

        # -- Cross-run context from Redis ---------------------------------
        past_finding_count = 0
        past_bypass_count = 0
        hardened_count = 0
        past_fp_count = 0
        technique_eff: Dict[str, float] = {}
        if self._redis_client is not None:
            try:
                cid = target.customer_id or ""
                pf = self._redis_client.get(f"cross_run:{cid}:past_findings")
                if pf:
                    past_finding_count = int(pf)
                pb = self._redis_client.get(f"cross_run:{cid}:past_bypasses")
                if pb:
                    past_bypass_count = int(pb)
                hc = self._redis_client.get(f"cross_run:{cid}:hardened_endpoints")
                if hc:
                    hardened_count = int(hc)
                fp = self._redis_client.get(f"cross_run:{cid}:false_positives")
                if fp:
                    past_fp_count = int(fp)
                te_key = f"cross_run:{cid}:technique_eff"
                te_data = self._redis_client.hgetall(te_key)
                if te_data:
                    for k, v in te_data.items():
                        try:
                            technique_eff[k] = float(v)
                        except (ValueError, TypeError):
                            pass
            except Exception:
                pass

        raw = _RawState(
            tech_stack=tech_list,
            waf_detected=waf_detected,
            waf_vendor="cloudflare" if waf_detected else "none",
            http_code_dist=http_dist,
            current_phase=phase,
            specialty=specialty,
            recent_actions=recent_actions,
            tool_success_counts=tool_success_counts,
            current_endpoint=current_url,
            endpoint_action_count=endpoint_action_count,
            endpoint_failure_classes=endpoint_failure_classes,
            endpoint_success_count=endpoint_success_count,
            endpoint_has_params=endpoint_has_params,
            endpoint_has_forms=False,
            endpoint_depth=endpoint_depth,
            total_findings=total_findings,
            validated_findings=0,
            false_positives=0,
            finding_rate=finding_rate,
            time_since_last_finding_sec=time_since_last,
            unique_domains=len(unique_domains),
            unique_params=len(unique_params),
            queue_depth=graph_size,
            past_finding_count=past_finding_count,
            past_bypass_count=past_bypass_count,
            hardened_endpoint_count=hardened_count,
            past_false_positive_count=past_fp_count,
            technique_effectiveness=technique_eff,
        )

        return _encode(raw)

    def _get_history_tensor(self) -> Optional[List[List[float]]]:
        """
        Convert action_history to a list of token vectors for Brain v4's
        sequence transformer.

        Token format: [state_vector | action_type_onehot | tool_onehot | reward]
        This matches Brain v4's seq_token_dim = RAW_STATE_DIM + NUM_ACTION_TYPES + NUM_ACTIONS + 1
        """
        if not self._action_history:
            return None
        if not self._history_dirty and self._history_tensor_cache is not None:
            return self._history_tensor_cache

        from apps.unified_agent.state_encoder import (
            RAW_STATE_DIM, NUM_ACTIONS, NUM_ACTION_TYPES,
        )

        tokens = []
        for step in self._action_history[-64:]:
            state_part = step.get("state", [0.0] * RAW_STATE_DIM)
            if len(state_part) < RAW_STATE_DIM:
                state_part = state_part + [0.0] * (RAW_STATE_DIM - len(state_part))

            # action_type one-hot
            at_idx = int(step.get("action_type_idx", 0))
            at_onehot = [0.0] * NUM_ACTION_TYPES
            if 0 <= at_idx < NUM_ACTION_TYPES:
                at_onehot[at_idx] = 1.0

            # tool one-hot
            t_idx = int(step.get("tool_idx", 0))
            t_onehot = [0.0] * NUM_ACTIONS
            if 0 <= t_idx < NUM_ACTIONS:
                t_onehot[t_idx] = 1.0

            reward = [float(step.get("reward", 0.0))]
            token = state_part + at_onehot + t_onehot + reward
            tokens.append(token)

        self._history_tensor_cache = tokens
        self._history_dirty = False
        return tokens

    def _derive_phase(self) -> str:
        """Derive the current pentest phase from iteration progress."""
        max_iter = max(1, self.config.max_iterations)
        progress = self.iteration / max_iter
        if progress < 0.15:
            return "PASSIVE_RECON"
        elif progress < 0.30:
            return "ACTIVE_RECON"
        elif progress < 0.45:
            return "ENUMERATION"
        elif progress < 0.60:
            return "VULNERABILITY_SCANNING"
        elif progress < 0.75:
            return "WEB_APPLICATION_TESTING"
        elif progress < 0.85:
            return "INPUT_VALIDATION"
        elif progress < 0.95:
            return "POST_EXPLOITATION"
        else:
            return "REPORTING"

    def _encode_action_history(self) -> Optional[List[float]]:
        """Flat encoding of recent action types (used when history tensor not needed)."""
        if not self._action_history:
            return None
        recent = self._action_history[-10:]
        flat = []
        for step in recent:
            flat.append(float(step.get("tool_idx", 0)) / max(1, len(ACTION_VOCAB)))
            flat.append(1.0 if step.get("success") else 0.0)
        return flat

    # =========================================================================
    # Prompt construction
    # =========================================================================

    def _build_reasoning_prompt(
        self, state: EnrichedState, target: TargetConfig
    ) -> str:
        """Build the full Cipher reasoning prompt for the current state."""
        parts = []

        if target.objective:
            parts.append(f"OBJECTIVE (highest priority): {target.objective}")

        if target.mission_brief:
            parts.append(f"MISSION: {target.mission_brief}")

        parts.append(f"TARGET: {target.start_url}")
        parts.append(f"SCOPE: {json.dumps(target.scope, indent=2)}")

        if state.current_url:
            parts.append(f"CURRENT URL: {state.current_url}")

        if state.rag_context:
            parts.append(state.rag_context)

        if state.raw_context:
            parts.append(f"CONTEXT:\n{state.raw_context}")

        # VAULT — inject effective techniques and replay intel for Cipher
        if self._vault_kg:
            try:
                tech_stack = target.tech_stack or {}
                waf_type = None
                if self._failure_class_counts.get("WAF_BLOCK", 0) > 0:
                    waf_type = "detected"
                effective = self._vault_kg.query_effective_techniques(tech_stack, waf_type)
                if effective:
                    tech_lines = [
                        f"  - {t.get('technique', '?')} (findings={t.get('finding_count', 0)})"
                        for t in effective[:8]
                    ]
                    parts.append("VAULT — Effective Techniques for this stack:\n" + "\n".join(tech_lines))
            except Exception as exc:
                logger.debug("VAULT effective techniques query failed: %s", exc)

        if self._vault_replay:
            try:
                past_experiences = self._vault_replay.replay_best(
                    target_profile={"tech_stack": target.tech_stack or {}},
                    top_k=3,
                )
                if past_experiences:
                    exp_lines = []
                    for exp in past_experiences:
                        chain_summary = ", ".join(
                            a.get("tool", "?") for a in (exp.get("attack_chain") or [])[:5]
                        )
                        exp_lines.append(
                            f"  - reward={exp.get('reward', 0):.1f} findings={exp.get('findings_count', 0)} "
                            f"chain=[{chain_summary}]"
                        )
                    parts.append("VAULT — Best Past Experiences:\n" + "\n".join(exp_lines))
            except Exception as exc:
                logger.debug("VAULT experience replay query failed: %s", exc)

        # Swarm Intelligence — inject top-5 pheromone hotspots
        if self._swarm:
            try:
                swarm_prompt = self._swarm.format_for_prompt(top_k=5)
                if swarm_prompt:
                    parts.append(swarm_prompt)
            except Exception as exc:
                logger.debug("Swarm prompt formatting failed: %s", exc)

        # Zero-shot hypotheses — inject top-3 remaining hypotheses
        if self._zero_shot_plan and self._zero_shot_plan.get("hypothesis_nodes"):
            try:
                hypotheses = self._zero_shot_plan["hypothesis_nodes"]
                # Filter to hypotheses not yet tested (simple heuristic:
                # keep those whose vuln_type hasn't been found yet)
                untested = hypotheses[:3]
                if untested:
                    hyp_lines = ["ZERO-SHOT HYPOTHESES (pre-scan predictions):"]
                    for h in untested:
                        hyp_lines.append(
                            f"  - [{h['severity']}] {h['vuln_type']} at {h.get('endpoint', '*')} "
                            f"P={h['probability']:.2f} — {h.get('reasoning', '')[:120]}"
                        )
                    parts.append("\n".join(hyp_lines))
            except Exception as exc:
                logger.debug("Zero-shot hypothesis injection failed: %s", exc)

        # Meta-Cognition blind spots — inject untested attack types
        if self._meta_cognition:
            try:
                blind_spot_text = self._meta_cognition.format_blind_spots_for_prompt(
                    tech_stack=target.tech_stack or {},
                    max_spots=5,
                )
                if blind_spot_text:
                    parts.append(blind_spot_text)
            except Exception as exc:
                logger.debug("Meta-cognition blind spots injection failed: %s", exc)

        # Evaluator bug context — inject recent campaign bugs for course correction
        if self._evaluator:
            try:
                bug_text = self._evaluator.get_bug_summary_for_prompt()
                if bug_text:
                    parts.append(bug_text)
            except Exception as exc:
                logger.debug("Evaluator bug injection failed: %s", exc)

        # Skills — inject available skills for the LLM to invoke by name
        if self._skill_registry:
            try:
                skills_prompt = self._skill_registry.format_for_prompt(max_skills=25)
                if skills_prompt:
                    parts.append(skills_prompt)
            except Exception as exc:
                logger.debug("Skills prompt injection failed: %s", exc)

        parts.append(
            f"ITERATION: {self.iteration}/{self.config.max_iterations} "
            f"| ADAPTER: {self.current_adapter} "
            f"| CONSECUTIVE FAILURES: {self._consecutive_failures}"
        )

        parts.append(
            "\nDecide the next security testing action. "
            "You can invoke a single tool OR a skill (multi-step procedure). "
            "To invoke a skill, set tool to 'skill.<name>' (e.g., 'skill.test_sqli_all_params'). "
            "Call the decide_action tool with your chosen action. "
            "If tool calling is unavailable, respond in JSON:\n"
            '{"action_type": "...", "tool": "...", '
            '"target": "...", "params": {...}, '
            '"reasoning": "..."}'
        )

        return "\n\n".join(parts)

    def _build_context_string(
        self,
        target: TargetConfig,
        current_url: str,
        page_html: str,
        screenshot_desc: str,
    ) -> str:
        """Build a raw human-readable context string (for CoVe verification)."""
        parts = [
            f"Target: {target.start_url}",
            f"Current URL: {current_url}",
            f"Iteration: {self.iteration}",
        ]
        if screenshot_desc:
            parts.append(f"Visual context: {screenshot_desc}")
        if page_html:
            parts.append(f"Page HTML (truncated): {page_html[:2000]}")
        return "\n".join(parts)

    # =========================================================================
    # Action plan parsing
    # =========================================================================

    def _parse_action_plan(self, text: str, source: str = "cipher") -> ActionPlan:
        """
        Parse Cipher output into an ActionPlan.

        Parsing priority:
          1. Direct JSON parse (structured tool-call output is clean JSON)
          2. Regex extraction of embedded JSON object
          3. Line-based key:value fallback for non-tool-calling models
        """
        import re

        plan = ActionPlan(text=text, source=source)

        def _populate_from_obj(obj: Dict[str, Any]) -> ActionPlan:
            """Fill an ActionPlan from a parsed JSON object."""
            plan.action_type = obj.get("action_type", "recon")
            plan.tool = obj.get("tool", obj.get("command_id", "recon.subfinder"))
            plan.target = obj.get("target", obj.get("target_endpoint", ""))
            plan.params = obj.get("params", {}) or {}
            plan.reasoning = obj.get("reasoning", "")
            if plan.action_type in ACTION_TYPES:
                plan.action_type_idx = ACTION_TYPES.index(plan.action_type)
            if plan.tool in ACTION_VOCAB:
                plan.tool_idx = ACTION_VOCAB.index(plan.tool)
            return plan

        # 1) Direct JSON parse — works when output is pure JSON from tool_calls
        stripped = text.strip()
        if stripped.startswith("{"):
            try:
                obj = json.loads(stripped)
                if "action_type" in obj or "tool" in obj:
                    return _populate_from_obj(obj)
            except (json.JSONDecodeError, ValueError):
                pass

        # 2) Regex extraction — handles free-text with embedded JSON
        json_match = re.search(
            r"\{[^{}]*\"action_type\"[^{}]*\}", text, re.DOTALL
        )
        if json_match:
            try:
                obj = json.loads(json_match.group())
                return _populate_from_obj(obj)
            except (json.JSONDecodeError, ValueError):
                pass

        # 3) Line-based fallback for non-tool-calling models
        for line in text.splitlines():
            low = line.lower().strip()
            if low.startswith("action_type:") or low.startswith("action:"):
                plan.action_type = low.split(":", 1)[1].strip()
            elif low.startswith("tool:") or low.startswith("command:"):
                plan.tool = low.split(":", 1)[1].strip()
            elif low.startswith("target:") or low.startswith("endpoint:"):
                plan.target = low.split(":", 1)[1].strip()

        return plan

    def _brain_result_to_plan(self, brain_result: Dict[str, Any]) -> ActionPlan:
        """Convert a Brain v4 fast-path response to an ActionPlan."""
        at_idx = int(brain_result.get("action_type_idx", 0))
        t_idx = int(brain_result.get("tool_idx", 0))

        tool_name = ACTION_VOCAB[t_idx] if 0 <= t_idx < len(ACTION_VOCAB) else "util.noop"
        action_type = ACTION_TYPES[at_idx] if 0 <= at_idx < len(ACTION_TYPES) else "recon"

        targets = brain_result.get("target_priority", [0])
        target_idx = targets[0] if targets else 0

        return ActionPlan(
            text="",
            action_type=action_type,
            tool=tool_name,
            action_type_idx=at_idx,
            tool_idx=t_idx,
            confidence=float(brain_result.get("confidence", 0.0)),
            source="brain_fast",
        )

    # =========================================================================
    # Domain detection
    # =========================================================================

    # Brain v4 strategy_idx -> FORGE adapter mapping.  The strategy indices are
    # aligned with the RL reward heads trained in ml/rl/brain_v4.py:
    #   0=general, 1=web, 2=api, 3=cloud, 4=smart_contract, 5=mobile,
    #   6=iot, 7=ai, 8=compliance, 9=crypto, 10=supply_chain, 11=k8s
    _STRATEGY_IDX_TO_ADAPTER: Dict[int, str] = {
        0: "base",
        1: "web_app_security",
        2: "api_security",
        3: "cloud_security",
        4: "smart_contract",
        5: "mobile_security",
        6: "iot_security",
        7: "ai_red_team",
        8: "compliance_automation",
        9: "cryptographic_analysis",
        10: "supply_chain",
        11: "kubernetes_security",
    }

    def _detect_domain(
        self,
        raw_context: str,
        strategy_idx: Optional[int] = None,
        brain_confidence: float = 0.0,
    ) -> str:
        """Detect which domain adapter to use.

        Primary signal: Brain v4's ``strategy_idx`` when confidence is
        above the adapter-switch threshold (0.6).  This is more reliable
        than keyword matching because it incorporates the full state
        vector + action history.

        Fallback: substring keyword matching against raw context.
        """
        # -- Primary: Brain v4 strategy index --------------------------------
        if (
            strategy_idx is not None
            and brain_confidence >= 0.6
            and strategy_idx in self._STRATEGY_IDX_TO_ADAPTER
        ):
            adapter = self._STRATEGY_IDX_TO_ADAPTER[strategy_idx]
            logger.info(
                "Adapter selected via Brain v4 strategy_idx=%d confidence=%.3f -> %s",
                strategy_idx, brain_confidence, adapter,
            )
            return adapter

        # -- Fallback: keyword matching --------------------------------------
        low = raw_context.lower()
        for keyword, adapter in _ADAPTER_KEYWORDS:
            if keyword in low:
                logger.info(
                    "Adapter selected via keyword match '%s' -> %s"
                    " (Brain confidence=%.3f too low for strategy_idx)",
                    keyword, adapter, brain_confidence,
                )
                return adapter

        logger.debug(
            "No adapter signal from Brain (strategy_idx=%s conf=%.3f) or keywords; using 'base'",
            strategy_idx, brain_confidence,
        )
        return "base"

    # =========================================================================
    # Browser helpers
    # =========================================================================

    async def _get_browser(self):
        """Lazy-initialize Playwright browser."""
        if self._browser is not None:
            return self._browser
        try:
            from playwright.async_api import async_playwright
            playwright = await async_playwright().start()
            self._browser = await playwright.chromium.launch(headless=True)
            self._browser_active = False
            logger.info("Playwright browser initialized")
        except Exception as exc:
            logger.warning("Playwright init failed: %s", exc)
            self._browser = None
        return self._browser

    async def _take_screenshot(self) -> Optional[str]:
        """Take a screenshot and return base64-encoded PNG."""
        if not self._browser:
            return None
        try:
            pages = self._browser.contexts
            if not pages:
                return None
            context = pages[0] if pages else None
            if not context:
                return None
            page_list = context.pages
            if not page_list:
                return None
            page = page_list[0]
            import base64
            data = await page.screenshot(type="png")
            return base64.b64encode(data).decode("utf-8")
        except Exception as exc:
            logger.debug("Screenshot failed: %s", exc)
            return None

    def _current_url(self) -> str:
        """Return the current browser URL, or empty string."""
        if not self._browser or not self._browser_active:
            return ""
        try:
            contexts = self._browser.contexts
            if contexts:
                pages = contexts[0].pages
                if pages:
                    return pages[0].url
        except Exception:
            pass
        return ""

    def _current_page_html(self) -> str:
        """Return truncated current page HTML, or empty string."""
        # Can only get this synchronously here; browser actions do it async.
        # Return cached value if available.
        return ""

    # =========================================================================
    # Finding submission
    # =========================================================================

    def _action_history_findings(self) -> List[Dict[str, Any]]:
        """Extract all findings from action history for chain composition."""
        findings = []
        for entry in self._action_history:
            finding = entry.get("finding")
            if finding and isinstance(finding, dict):
                findings.append(finding)
        return findings

    async def _submit_finding(self, finding: Dict[str, Any]) -> bool:
        """Submit a finding to the control plane API."""
        if not finding:
            return False

        url = (
            f"{self.config.api_base_url.rstrip('/')}"
            f"/api/v1/internal/runs/{self.config.run_id}/findings"
        )

        payload = {
            "title": finding.get("title", "Security Finding"),
            "description": finding.get("description", ""),
            "severity": finding.get("severity", "MEDIUM"),
            "category": finding.get("category", ""),
            "evidence": finding.get("evidence", ""),
            "url": finding.get("url", ""),
            "source": f"agi_agent:{self.config.agent_id}",
        }

        headers = {
            "Content-Type": "application/json",
            "X-Internal-Token": self.config.internal_token,
        }

        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(timeout=10.0)

        try:
            r = await self._http.post(url, json=payload, headers=headers)
            if r.status_code in (200, 201):
                self._findings_submitted += 1
                logger.info(
                    "Finding submitted: %s [%s] (total=%d)",
                    payload["title"],
                    payload["severity"],
                    self._findings_submitted,
                )
                return True
            else:
                logger.warning(
                    "Finding submission failed: status=%d body=%s",
                    r.status_code,
                    r.text[:200],
                )
                return False
        except Exception as exc:
            logger.warning("Finding submission error: %s", exc)
            return False

    # =========================================================================
    # Tool routing
    # =========================================================================

    def _tool_name_to_runner(self, tool_name: str) -> str:
        """
        Map AGI tool name (e.g. 'recon.subfinder') to the LocalExecutor
        runner ID (e.g. 'subfinder').

        Falls back to the suffix after the last dot.
        """
        _MAP = {
            "recon.subfinder": "subfinder",
            "recon.amass": "amass",
            "recon.dnsx": "dnsx",
            "recon.shodan": "shodan",
            "recon.whois": "whois",
            "recon.cert_transparency": "crtsh",
            "enum.gobuster": "gobuster",
            "enum.ffuf": "ffuf",
            "enum.dirb": "dirb",
            "enum.arjun": "arjun",
            "enum.kiterunner": "kiterunner",
            "enum.httpx": "httpx",
            "scan.nuclei": "nuclei",
            "scan.nmap": "nmap",
            "scan.naabu": "naabu",
            "scan.sslyze": "sslyze",
            "scan.testssl": "testssl",
            "scan.nikto": "nikto",
            "inject.sqlmap": "sqlmap",
            "inject.commix": "commix",
            "inject.nosqlmap": "nosqlmap",
            "xss.dalfox": "dalfox",
            "xss.crlfuzz": "crlfuzz",
            "auth.jwt_tool": "jwt_tool",
            "auth.hydra": "hydra",
            "secret.trufflehog": "trufflehog",
            "secret.gitleaks": "gitleaks",
            "secret.secretfinder": "secretfinder",
            "sast.semgrep": "semgrep",
            "sast.trivy": "trivy",
            "sast.bandit": "bandit",
            "cloud.s3_enum": "s3_enum",
            "cloud.iam_audit": "iam_audit",
            "cloud.lambda_enum": "lambda_enum",
            "ai.prompt_inject": "prompt_inject",
            "ai.jailbreak": "jailbreak",
            "ai.rag_poison": "rag_poison",
            "ai.model_extract": "model_extract",
            "ai.agent_hijack": "agent_hijack",
        }
        return _MAP.get(tool_name, tool_name.split(".")[-1])

    # =========================================================================
    # Compile results (legacy helper)
    # =========================================================================

    def _compile_results(self) -> AgentResult:
        elapsed = time.monotonic() - self._start_time
        return AgentResult(
            run_id=self.config.run_id,
            agent_id=self.config.agent_id,
            iterations=self.iteration,
            findings_submitted=self._findings_submitted,
            training_samples_buffered=(
                self.training_buffer.total_flushed + self.training_buffer.size()
            ),
            stop_reason="max_iterations",
            elapsed_s=elapsed,
        )
