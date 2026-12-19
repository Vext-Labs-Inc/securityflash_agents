"""
Multi-Model Router for vLLM Fleet — Tiered Architecture

Routes LLM requests to the optimal self-hosted model across three tiers:

Tier 1 (Agent Execution) — vext-security-v1 on vllm-brain:
  Fast, security-domain fine-tuned, zero rate limits. For all agent tasks.

Tier 2a (Strategic Thinking) — DeepSeek-V3.2 on vllm-deepseek:
  Strong reasoning at low cost. Swarm manager, commanders, strategist.

Tier 2b (Deep Reasoning) — DeepSeek-R1 on vllm-deepseek-r1:
  Chain-of-thought reasoning. Complex exploit chains, hard problems.

Architecture:
- vllm-brain:        vext-security-v1 (T1) — agents, validators, browser
- vllm-deepseek:     DeepSeek-V3.2 (T2a) — strategist, commanders, planning
- vllm-deepseek-r1:  DeepSeek-R1 (T2b) — complex exploits, deep analysis
- vllm-grounding:    UI-TARS-7B-DPO — desktop agent visual grounding
"""
import logging
import os
from enum import Enum
from typing import Optional, Dict, Any
from dataclasses import dataclass

from apps.llm.base import LLMProvider, VLLM_PLACEHOLDER_KEY
from apps.llm.openai_provider import OpenAIProvider

logger = logging.getLogger(__name__)


class TaskType(str, Enum):
    """Task types for model selection."""
    # Fast validators (1-2s latency critical)
    VALIDATE_FINDING = "validate_finding"
    CLASSIFY_SEVERITY = "classify_severity"
    QUICK_CHECK = "quick_check"

    # Code/tool parsing (speed + understanding)
    PARSE_TOOL_OUTPUT = "parse_tool_output"
    RECON_LOOP_ANALYSIS = "recon_loop_analysis"
    TOOL_PARAM_EXTRACTION = "tool_param_extraction"
    CODE_REVIEW = "code_review"

    # Browser agents (reasoning important, ~5-10s acceptable)
    BROWSER_ACTION = "browser_action"
    BROWSER_GOAL_PLANNING = "browser_goal_planning"

    # Attack planning (high quality, ~10-30s acceptable)
    STRATEGIST_REASONING = "strategist_reasoning"
    ATTACK_CHAIN_PLANNING = "attack_chain_planning"
    VULN_ANALYSIS = "vuln_analysis"

    # Report generation (quality critical)
    FINDING_DESCRIPTION = "finding_description"
    IMPACT_ANALYSIS = "impact_analysis"
    REMEDIATION_GUIDANCE = "remediation_guidance"

    # Complex exploits (deep analysis, 15-60s acceptable)
    EXPLOIT_DEVELOPMENT = "exploit_development"
    COMPLEX_CHAIN = "complex_chain"


class ComplexityLevel(str, Enum):
    """Complexity level for dynamic routing."""
    SIMPLE = "simple"      # Use fastest model
    MEDIUM = "medium"      # Use standard model
    HARD = "hard"          # Use high-quality model
    VERY_HARD = "very_hard"  # Use deepest analysis model


@dataclass
class ModelEndpoint:
    """Configuration for a model endpoint."""
    name: str
    url: str
    model: str
    max_concurrent: int
    latency_target_ms: int
    description: str


class MultiModelRouter:
    """
    Routes LLM requests to optimal vLLM model based on task type and complexity.

    Uses OpenAI-compatible API (vLLM) for all models.
    """

    # Model endpoint configurations — Tiered architecture
    ENDPOINTS = {
        # Tier 1: Agent execution — vext-security-v1 (DeepHat-V1-7B, 441K security fine-tune)
        "brain": ModelEndpoint(
            name="brain",
            url=os.getenv("VLLM_BRAIN_URL", "http://vllm-brain-vext-llm.vext-llm.svc.cluster.local:8000"),
            model=os.getenv("VEXT_MODEL_NAME", "vext-security-v1"),
            max_concurrent=128,
            latency_target_ms=30000,
            description="T1: Agent execution — security-tuned, zero rate limits"
        ),
        # Tier 2a: Strategic thinking — DeepSeek V3.2 (671B MoE, 37B active)
        "deepseek": ModelEndpoint(
            name="deepseek",
            url=os.getenv("VLLM_DEEPSEEK_URL", "http://vllm-deepseek-vext-llm.vext-llm.svc.cluster.local:8000"),
            model=os.getenv("VLLM_DEEPSEEK_MODEL", "deepseek-ai/DeepSeek-V3.2"),
            max_concurrent=16,
            latency_target_ms=60000,
            description="T2a: Strategic reasoning — commanders, strategist, planning"
        ),
        # Tier 2b: Deep reasoning — DeepSeek R1 (chain-of-thought reasoning)
        "deepseek-r1": ModelEndpoint(
            name="deepseek-r1",
            url=os.getenv("VLLM_DEEPSEEK_R1_URL", "http://vllm-deepseek-r1-vext-llm.vext-llm.svc.cluster.local:8000"),
            model=os.getenv("VLLM_DEEPSEEK_R1_MODEL", "deepseek-ai/DeepSeek-R1"),
            max_concurrent=8,
            latency_target_ms=120000,
            description="T2b: Deep chain-of-thought reasoning — complex exploits"
        ),
    }

    # Division-specific LoRA adapters (loaded into vLLM brain)
    # When an adapter is active, requests route to brain with the adapter model name.
    # Set env var to enable (e.g. LORA_ADAPTER_VULN=vext-vuln-v1).
    DIVISION_ADAPTERS: Dict[str, Optional[str]] = {
        "DC_VULN": os.getenv("LORA_ADAPTER_VULN"),
        "DC_RECON": os.getenv("LORA_ADAPTER_RECON"),
        "DC_EXPLOIT": os.getenv("LORA_ADAPTER_EXPLOIT"),
        "DC_EVASION": os.getenv("LORA_ADAPTER_EVASION"),
    }

    # Task type to model mapping — tiered routing
    TASK_MODEL_MAP = {
        # T1: Agent execution → brain (vext-security-v1)
        TaskType.VALIDATE_FINDING: "brain",
        TaskType.CLASSIFY_SEVERITY: "brain",
        TaskType.QUICK_CHECK: "brain",
        TaskType.BROWSER_ACTION: "brain",
        TaskType.RECON_LOOP_ANALYSIS: "brain",
        TaskType.TOOL_PARAM_EXTRACTION: "brain",
        TaskType.PARSE_TOOL_OUTPUT: "brain",

        # T2a: Strategic thinking → deepseek (V3.2)
        TaskType.STRATEGIST_REASONING: "deepseek",
        TaskType.ATTACK_CHAIN_PLANNING: "deepseek",
        TaskType.VULN_ANALYSIS: "deepseek",
        TaskType.BROWSER_GOAL_PLANNING: "deepseek",
        TaskType.FINDING_DESCRIPTION: "deepseek",
        TaskType.IMPACT_ANALYSIS: "deepseek",
        TaskType.REMEDIATION_GUIDANCE: "deepseek",
        TaskType.CODE_REVIEW: "deepseek",

        # T2b: Deep reasoning → deepseek-r1
        TaskType.EXPLOIT_DEVELOPMENT: "deepseek-r1",
        TaskType.COMPLEX_CHAIN: "deepseek-r1",
    }

    def __init__(self, default_endpoint: str = "brain"):
        """
        Initialize multi-model router.

        Args:
            default_endpoint: Default endpoint to use if task type not mapped
        """
        self.default_endpoint = default_endpoint
        self._providers: Dict[str, LLMProvider] = {}
        logger.info(f"Initialized MultiModelRouter with {len(self.ENDPOINTS)} endpoints")

    def _get_provider(self, endpoint_name: str) -> LLMProvider:
        """Get or create provider for endpoint."""
        if endpoint_name not in self._providers:
            if endpoint_name not in self.ENDPOINTS:
                logger.warning(f"Unknown endpoint: {endpoint_name}, using default: {self.default_endpoint}")
                endpoint_name = self.default_endpoint

            endpoint = self.ENDPOINTS[endpoint_name]

            # Create OpenAI provider pointing to vLLM endpoint
            self._providers[endpoint_name] = OpenAIProvider(
                api_key=VLLM_PLACEHOLDER_KEY,  # vLLM doesn't require real key
                model=endpoint.model,
                base_url=endpoint.url,
                timeout=endpoint.latency_target_ms / 1000.0  # Convert to seconds
            )

            logger.info(f"Created provider for {endpoint_name}: {endpoint.url}")

        return self._providers[endpoint_name]

    def select_endpoint(
        self,
        task_type: Optional[TaskType] = None,
        complexity: ComplexityLevel = ComplexityLevel.MEDIUM
    ) -> str:
        """
        Select best endpoint for task based on type and complexity.

        Args:
            task_type: Type of task being performed
            complexity: Complexity level of the task

        Returns:
            Endpoint name (brain, deepseek, or deepseek-r1)
        """
        # Override based on complexity
        if complexity == ComplexityLevel.VERY_HARD:
            return "deepseek-r1"  # T2b: Deep chain-of-thought reasoning
        elif complexity == ComplexityLevel.HARD:
            return "deepseek"    # T2a: Strong reasoning (V3.2)
        elif complexity == ComplexityLevel.SIMPLE:
            return "brain"       # T1: Fast agent execution

        # Medium complexity: use task type mapping
        if task_type:
            return self.TASK_MODEL_MAP.get(task_type, self.default_endpoint)

        return self.default_endpoint

    def generate(
        self,
        prompt: str,
        task_type: Optional[TaskType] = None,
        complexity: ComplexityLevel = ComplexityLevel.MEDIUM,
        system_message: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 2000,
        endpoint_override: Optional[str] = None
    ) -> str:
        """
        Generate completion using optimal model.

        Args:
            prompt: User prompt
            task_type: Type of task (for routing)
            complexity: Complexity level (for routing)
            system_message: System message (optional)
            temperature: Sampling temperature (0.0-1.0)
            max_tokens: Maximum tokens to generate
            endpoint_override: Force specific endpoint (for testing)

        Returns:
            Generated text
        """
        # Select endpoint
        if endpoint_override:
            endpoint_name = endpoint_override
            logger.info(f"Using overridden endpoint: {endpoint_name}")
        else:
            endpoint_name = self.select_endpoint(task_type, complexity)
            logger.debug(f"Selected endpoint: {endpoint_name} for task={task_type}, complexity={complexity}")

        # Get provider
        provider = self._get_provider(endpoint_name)

        # Generate
        messages = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": prompt})

        response = provider.generate(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )

        return response

    def get_adapter_for_division(self, division: str) -> Optional[str]:
        """Get the LoRA adapter name for a division, if configured."""
        return self.DIVISION_ADAPTERS.get(division)

    def generate_for_division(
        self,
        prompt: str,
        division: str,
        task_type: Optional[TaskType] = None,
        system_message: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 2000,
    ) -> str:
        """
        Generate completion using division-specific LoRA adapter if available.

        Falls back to standard routing if no adapter is configured for the division.
        """
        adapter = self.get_adapter_for_division(division)
        if adapter:
            # Route to brain endpoint with adapter model name
            provider = self._get_provider("brain")
            messages = []
            if system_message:
                messages.append({"role": "system", "content": system_message})
            messages.append({"role": "user", "content": prompt})

            logger.info(f"Using LoRA adapter '{adapter}' for division {division}")
            return provider.generate(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                model=adapter,
            )

        # No adapter — fall back to standard routing
        return self.generate(
            prompt=prompt,
            task_type=task_type,
            system_message=system_message,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def get_endpoint_info(self, endpoint_name: str) -> Optional[ModelEndpoint]:
        """Get information about an endpoint."""
        return self.ENDPOINTS.get(endpoint_name)

    def list_endpoints(self) -> Dict[str, ModelEndpoint]:
        """List all available endpoints."""
        return self.ENDPOINTS.copy()


# Global singleton instance
_router_instance: Optional[MultiModelRouter] = None


def get_router(default_endpoint: str = "brain") -> MultiModelRouter:
    """
    Get global MultiModelRouter instance (singleton).

    Args:
        default_endpoint: Default endpoint to use

    Returns:
        MultiModelRouter instance
    """
    global _router_instance
    if _router_instance is None:
        _router_instance = MultiModelRouter(default_endpoint=default_endpoint)
    return _router_instance
