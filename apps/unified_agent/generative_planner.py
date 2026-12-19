"""
VEXT Generative Planner — Novel Attack Planning from First Principles
=====================================================================

Creates novel attack plans by reasoning from first principles rather than
selecting from known playbooks. Uses Cipher LLM for deep reasoning about
target-specific vulnerabilities, blind spot coverage, and creative
technique composition.

Integrates with:
- agi_loop.py: invoked when Brain v4 confidence is low + stagnation detected
- VAULT knowledge graph: supplies similar target history
- Technique graph: supplies blind spot analysis

Design invariants:
- All LLM calls degrade gracefully on timeout/error
- No ORM imports — raw SQL only via sqlalchemy.text
- Fully async; caller drives via await
- Returns structured plans, not raw text
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)

GENERATIVE_PLANNER_ENABLED = os.getenv("GENERATIVE_PLANNER_ENABLED", "true").lower() == "true"

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class NovelPlanStep:
    """A single step in a novel attack plan."""
    step_index: int = 0
    tool: str = ""
    target: str = ""
    params: Dict[str, Any] = field(default_factory=dict)
    reasoning: str = ""
    confidence: float = 0.0
    expected_outcome: str = ""
    fallback_strategy: str = ""
    depends_on: List[int] = field(default_factory=list)


@dataclass
class NovelPlan:
    """A complete novel attack plan generated from first principles."""
    plan_id: str = ""
    steps: List[NovelPlanStep] = field(default_factory=list)
    overall_confidence: float = 0.0
    reasoning_summary: str = ""
    blind_spots_addressed: List[str] = field(default_factory=list)
    novel_techniques: List[str] = field(default_factory=list)
    estimated_duration_s: float = 0.0


@dataclass
class NovelChain:
    """A novel attack chain combining existing findings."""
    chain_id: str = ""
    steps: List[Dict[str, Any]] = field(default_factory=list)
    impact: str = ""
    confidence: float = 0.0
    reasoning: str = ""
    combined_severity: str = ""
    trust_boundary_crossings: List[str] = field(default_factory=list)


@dataclass
class DynamicAction:
    """A dynamically generated action not in the static ACTION_VOCAB."""
    action_id: str = ""
    name: str = ""
    description: str = ""
    approach: str = ""  # "tool_combo", "http_custom", "custom_script"
    execution_plan: List[Dict[str, Any]] = field(default_factory=list)
    tools_used: List[str] = field(default_factory=list)
    confidence: float = 0.0
    reasoning: str = ""


@dataclass
class Hypothesis:
    """A test hypothesis generated from first-principles reasoning."""
    hypothesis_id: str = ""
    description: str = ""
    vuln_class: str = ""
    test_plan: List[Dict[str, Any]] = field(default_factory=list)
    expected_result: str = ""
    confidence: float = 0.0
    reasoning: str = ""
    tech_components: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Generative Planner
# ---------------------------------------------------------------------------


class GenerativePlanner:
    """
    Creates novel attack plans from first principles using Cipher LLM.

    When Brain v4 confidence is low and meta-cognition detects stagnation,
    this planner generates creative approaches not found in standard
    playbooks by reasoning about the target's architecture, defenses,
    and blind spots.
    """

    def __init__(
        self,
        cipher_client: Any = None,
        vault_kg: Any = None,
        vault_vector: Any = None,
        redis_client: Any = None,
        run_id: str = "",
        agent_id: str = "",
    ):
        self._cipher = cipher_client
        self._vault_kg = vault_kg
        self._vault_vector = vault_vector
        self._redis = redis_client
        self._run_id = run_id
        self._agent_id = agent_id
        self._plan_counter = 0

        # Track generated plans for deduplication
        self._generated_plan_hashes: set = set()

        logger.info(
            "GenerativePlanner initialized: run_id=%s agent_id=%s",
            run_id, agent_id,
        )

    # ------------------------------------------------------------------
    # 1. Generate Novel Plan
    # ------------------------------------------------------------------

    async def generate_novel_plan(
        self,
        target_profile: Dict[str, Any],
        vault_context: Dict[str, Any],
        blind_spots: List[str],
        failed_approaches: List[Dict[str, Any]],
    ) -> NovelPlan:
        """
        Generate a novel attack plan from first principles.

        Called when Brain v4 confidence < 0.5 AND stagnation is detected.
        Uses Cipher to reason creatively about the target rather than
        selecting from known playbooks.

        Args:
            target_profile: tech_stack, endpoints, observed defenses
            vault_context: similar targets from VAULT, what worked/didn't
            blind_spots: untested areas identified by coverage analysis
            failed_approaches: what was already tried and failed

        Returns:
            NovelPlan with structured steps, confidence, reasoning
        """
        self._plan_counter += 1
        plan_id = f"novel-{self._run_id[:8]}-{self._plan_counter}"

        if not self._cipher:
            logger.warning("GenerativePlanner: no cipher client — returning empty plan")
            return NovelPlan(plan_id=plan_id)

        # Build the reasoning prompt
        tech_stack_str = json.dumps(target_profile.get("tech_stack", {}), indent=2)
        endpoints_str = json.dumps(target_profile.get("endpoints", [])[:20], indent=2)
        defenses_str = json.dumps(target_profile.get("defenses", []), indent=2)
        vault_str = json.dumps(vault_context, default=str, indent=2)[:3000]
        blind_spots_str = "\n".join(f"  - {bs}" for bs in blind_spots[:15])
        failed_str = json.dumps(failed_approaches[:10], default=str, indent=2)[:2000]

        prompt = f"""You are planning an attack against a target with this profile:

TECHNOLOGY STACK:
{tech_stack_str}

KNOWN ENDPOINTS ({len(target_profile.get('endpoints', []))} total):
{endpoints_str}

OBSERVED DEFENSES:
{defenses_str}

VAULT HISTORY (similar targets — what worked, what didn't):
{vault_str}

BLIND SPOTS (untested areas):
{blind_spots_str}

FAILED APPROACHES (already tried):
{failed_str}

Generate a NOVEL attack plan that:
1. Combines techniques in ways not in any standard playbook
2. Targets the specific blind spots identified
3. Accounts for the defenses observed
4. Includes confidence estimates for each step (0.0-1.0)

Return ONLY valid JSON with this structure:
{{
  "reasoning_summary": "Brief explanation of the novel approach",
  "steps": [
    {{
      "step_index": 0,
      "tool": "tool.name from ACTION_VOCAB or 'custom'",
      "target": "specific endpoint or target",
      "params": {{}},
      "reasoning": "why this step",
      "confidence": 0.7,
      "expected_outcome": "what we expect to find",
      "fallback_strategy": "what to do if this fails",
      "depends_on": []
    }}
  ],
  "blind_spots_addressed": ["list of blind spots this plan covers"],
  "novel_techniques": ["list of novel technique combinations used"],
  "overall_confidence": 0.6,
  "estimated_duration_s": 300
}}"""

        try:
            response = await self._cipher.generate(
                prompt=prompt,
                system="You are an expert penetration tester generating novel attack plans. "
                       "Think creatively — combine techniques in unexpected ways. "
                       "Return ONLY valid JSON.",
                temperature=0.7,  # Higher temperature for creative exploration
                max_tokens=2048,
            )

            parsed = self._parse_json_response(response)
            if not parsed:
                logger.warning("GenerativePlanner: failed to parse LLM response")
                return NovelPlan(plan_id=plan_id)

            # Build structured plan
            steps = []
            for raw_step in parsed.get("steps", []):
                steps.append(NovelPlanStep(
                    step_index=raw_step.get("step_index", len(steps)),
                    tool=raw_step.get("tool", ""),
                    target=raw_step.get("target", ""),
                    params=raw_step.get("params", {}),
                    reasoning=raw_step.get("reasoning", ""),
                    confidence=float(raw_step.get("confidence", 0.0)),
                    expected_outcome=raw_step.get("expected_outcome", ""),
                    fallback_strategy=raw_step.get("fallback_strategy", ""),
                    depends_on=raw_step.get("depends_on", []),
                ))

            plan = NovelPlan(
                plan_id=plan_id,
                steps=steps,
                overall_confidence=float(parsed.get("overall_confidence", 0.0)),
                reasoning_summary=parsed.get("reasoning_summary", ""),
                blind_spots_addressed=parsed.get("blind_spots_addressed", []),
                novel_techniques=parsed.get("novel_techniques", []),
                estimated_duration_s=float(parsed.get("estimated_duration_s", 0)),
            )

            # Publish to Redis for cross-agent visibility
            if self._redis:
                try:
                    self._redis.xadd(
                        f"disc:{self._run_id}:novel_plans",
                        {"data": json.dumps({
                            "plan_id": plan_id,
                            "agent_id": self._agent_id,
                            "steps": len(steps),
                            "confidence": plan.overall_confidence,
                            "blind_spots": plan.blind_spots_addressed,
                        }, default=str)},
                        maxlen=50,
                    )
                except Exception:
                    pass

            logger.info(
                "Novel plan generated: id=%s steps=%d confidence=%.2f blind_spots=%d",
                plan_id, len(steps), plan.overall_confidence,
                len(plan.blind_spots_addressed),
            )
            return plan

        except Exception as exc:
            logger.warning("GenerativePlanner.generate_novel_plan failed: %s", exc)
            return NovelPlan(plan_id=plan_id)

    # ------------------------------------------------------------------
    # 2. Compose Attack Chain
    # ------------------------------------------------------------------

    async def compose_attack_chain(
        self,
        findings_so_far: List[Dict[str, Any]],
        target_model: Dict[str, Any],
    ) -> List[NovelChain]:
        """
        Given current findings, generate novel chains NOT in the 55 hardcoded rules.

        Looks for creative combinations: data flow between components,
        trust boundary crossings, timing dependencies, authentication
        state transitions, caching behaviors.

        Args:
            findings_so_far: list of findings discovered this run
            target_model: target tech stack and architecture info

        Returns:
            List of NovelChain with steps, impact, confidence
        """
        if not self._cipher or not findings_so_far:
            return []

        findings_summary = json.dumps(
            [
                {
                    "title": f.get("title", ""),
                    "type": f.get("vulnerability_type", f.get("finding_type", "")),
                    "severity": f.get("severity", ""),
                    "endpoint": f.get("affected_target", f.get("endpoint", "")),
                    "description": (f.get("description", "") or "")[:200],
                }
                for f in findings_so_far[:20]
            ],
            indent=2,
        )

        target_str = json.dumps(target_model, default=str, indent=2)[:2000]

        prompt = f"""Given these findings on this target:

FINDINGS ({len(findings_so_far)} total, showing top 20):
{findings_summary}

TARGET MODEL:
{target_str}

Think creatively: can ANY combination of these findings be chained into a higher-impact attack?

Consider:
- Data flow between components (e.g., SSRF + internal service → data exfiltration)
- Trust boundary crossings (e.g., XSS + CSRF → account takeover)
- Timing dependencies (e.g., race condition + IDOR → privilege escalation)
- Authentication state transitions (e.g., JWT confusion + IDOR)
- Caching behaviors (e.g., cache poisoning + XSS → persistent attack)
- Second-order effects (e.g., stored XSS triggered by admin action)

Return ONLY valid JSON:
{{
  "chains": [
    {{
      "chain_id": "chain-1",
      "steps": [
        {{"finding_ref": "title of finding used", "role": "what this finding contributes"}}
      ],
      "impact": "description of the combined impact",
      "confidence": 0.7,
      "reasoning": "why this chain works",
      "combined_severity": "CRITICAL|HIGH|MEDIUM",
      "trust_boundary_crossings": ["boundary1", "boundary2"]
    }}
  ]
}}"""

        try:
            response = await self._cipher.generate(
                prompt=prompt,
                system="You are a creative security researcher specializing in "
                       "chaining vulnerabilities for maximum impact. "
                       "Only propose chains where the combination is MORE impactful "
                       "than individual findings. Return ONLY valid JSON.",
                temperature=0.6,
                max_tokens=2048,
            )

            parsed = self._parse_json_response(response)
            if not parsed:
                return []

            chains = []
            for raw_chain in parsed.get("chains", []):
                chains.append(NovelChain(
                    chain_id=raw_chain.get("chain_id", f"chain-{len(chains)}"),
                    steps=raw_chain.get("steps", []),
                    impact=raw_chain.get("impact", ""),
                    confidence=float(raw_chain.get("confidence", 0.0)),
                    reasoning=raw_chain.get("reasoning", ""),
                    combined_severity=raw_chain.get("combined_severity", "MEDIUM"),
                    trust_boundary_crossings=raw_chain.get("trust_boundary_crossings", []),
                ))

            logger.info(
                "Novel chains composed: %d chains from %d findings",
                len(chains), len(findings_so_far),
            )
            return chains

        except Exception as exc:
            logger.warning("GenerativePlanner.compose_attack_chain failed: %s", exc)
            return []

    # ------------------------------------------------------------------
    # 3. Expand Action Vocabulary
    # ------------------------------------------------------------------

    async def expand_action_vocabulary(
        self,
        situation: str,
        available_tools: List[str],
        objective: str = "",
    ) -> List[DynamicAction]:
        """
        When no existing tool fits, propose novel approaches.

        Generates temporary additions to ACTION_VOCAB for this run
        using creative combinations of existing tools, custom HTTP
        requests, or inline scripts.

        Args:
            situation: description of current testing context
            available_tools: list of tool names currently available
            objective: what the agent is trying to achieve

        Returns:
            List of DynamicAction — temporary vocab extensions
        """
        if not self._cipher:
            return []

        tools_str = ", ".join(available_tools[:30])

        prompt = f"""The agent needs to: {objective}

Current situation: {situation}

None of these tools can directly achieve the objective: {tools_str}

Propose 3 approaches using:
(a) Existing tools in novel combinations
(b) HTTP requests with custom logic (curl/httpx patterns)
(c) A custom inline script (Python, max 50 lines)

For each, provide the exact execution plan.

Return ONLY valid JSON:
{{
  "actions": [
    {{
      "name": "descriptive_action_name",
      "description": "what this does",
      "approach": "tool_combo|http_custom|custom_script",
      "execution_plan": [
        {{"step": 1, "action": "description", "tool": "tool.name or 'http' or 'script'", "params": {{}}}}
      ],
      "tools_used": ["tool1", "tool2"],
      "confidence": 0.6,
      "reasoning": "why this approach should work"
    }}
  ]
}}"""

        try:
            response = await self._cipher.generate(
                prompt=prompt,
                system="You are a creative security tooling expert. "
                       "Generate practical, executable approaches. "
                       "Return ONLY valid JSON.",
                temperature=0.5,
                max_tokens=1536,
            )

            parsed = self._parse_json_response(response)
            if not parsed:
                return []

            actions = []
            for i, raw in enumerate(parsed.get("actions", [])):
                actions.append(DynamicAction(
                    action_id=f"dyn-{self._run_id[:8]}-{self._plan_counter}-{i}",
                    name=raw.get("name", f"dynamic_action_{i}"),
                    description=raw.get("description", ""),
                    approach=raw.get("approach", "tool_combo"),
                    execution_plan=raw.get("execution_plan", []),
                    tools_used=raw.get("tools_used", []),
                    confidence=float(raw.get("confidence", 0.0)),
                    reasoning=raw.get("reasoning", ""),
                ))

            logger.info(
                "Dynamic actions generated: %d actions for objective=%s",
                len(actions), objective[:80],
            )
            return actions

        except Exception as exc:
            logger.warning("GenerativePlanner.expand_action_vocabulary failed: %s", exc)
            return []

    # ------------------------------------------------------------------
    # 4. Reason from First Principles
    # ------------------------------------------------------------------

    async def reason_from_first_principles(
        self,
        observation: str,
        tech_stack: Dict[str, Any],
    ) -> List[Hypothesis]:
        """
        When VAULT has no history for this technology combination,
        reason from first principles about how the stack works internally.

        Generates specific test hypotheses based on known vulnerability
        patterns for the observed technologies.

        Args:
            observation: what the agent has observed so far
            tech_stack: detected technology stack

        Returns:
            List of Hypothesis with test plans and expected results
        """
        if not self._cipher:
            return []

        stack_str = json.dumps(tech_stack, indent=2)

        prompt = f"""I've never seen this technology combination before:

TECHNOLOGY STACK:
{stack_str}

OBSERVATIONS SO FAR:
{observation[:3000]}

Reasoning from how these technologies work internally:
- What are the common vulnerability patterns in each framework/library?
- How does the database/datastore typically handle user input?
- Where are the trust boundaries in this architecture?
- What are the default misconfigurations?
- What authentication/authorization edge cases exist?

Generate specific, testable security hypotheses.

Return ONLY valid JSON:
{{
  "hypotheses": [
    {{
      "description": "Hypothesis description",
      "vuln_class": "SQLI|XSS|SSRF|IDOR|AUTH_BYPASS|...",
      "test_plan": [
        {{"step": 1, "action": "what to do", "tool": "tool.name", "params": {{}}}}
      ],
      "expected_result": "what confirms the hypothesis",
      "confidence": 0.6,
      "reasoning": "technical reasoning for why this might work",
      "tech_components": ["component1", "component2"]
    }}
  ]
}}"""

        try:
            response = await self._cipher.generate(
                prompt=prompt,
                system="You are a security researcher with deep knowledge of "
                       "software internals. Reason about vulnerability patterns "
                       "from first principles — how the technology ACTUALLY works, "
                       "not just known CVEs. Return ONLY valid JSON.",
                temperature=0.5,
                max_tokens=2048,
            )

            parsed = self._parse_json_response(response)
            if not parsed:
                return []

            hypotheses = []
            for i, raw in enumerate(parsed.get("hypotheses", [])):
                hypotheses.append(Hypothesis(
                    hypothesis_id=f"hyp-{self._run_id[:8]}-{self._plan_counter}-{i}",
                    description=raw.get("description", ""),
                    vuln_class=raw.get("vuln_class", "UNKNOWN"),
                    test_plan=raw.get("test_plan", []),
                    expected_result=raw.get("expected_result", ""),
                    confidence=float(raw.get("confidence", 0.0)),
                    reasoning=raw.get("reasoning", ""),
                    tech_components=raw.get("tech_components", []),
                ))

            logger.info(
                "First-principles hypotheses: %d hypotheses for stack=%s",
                len(hypotheses),
                list(tech_stack.keys())[:5],
            )
            return hypotheses

        except Exception as exc:
            logger.warning("GenerativePlanner.reason_from_first_principles failed: %s", exc)
            return []

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _parse_json_response(self, response: str) -> Optional[Dict[str, Any]]:
        """Extract JSON from LLM response, handling markdown code blocks."""
        if not response:
            return None

        text = response.strip()

        # Strip markdown code fences
        if text.startswith("```"):
            lines = text.split("\n")
            # Remove first and last line if they are fences
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Try to find JSON object in the text
            start = text.find("{")
            end = text.rfind("}") + 1
            if start >= 0 and end > start:
                try:
                    return json.loads(text[start:end])
                except json.JSONDecodeError:
                    pass

        logger.debug("Failed to parse JSON from LLM response: %s...", text[:200])
        return None

    def get_stats(self) -> Dict[str, Any]:
        """Return planner statistics for telemetry."""
        return {
            "plans_generated": self._plan_counter,
            "unique_plans": len(self._generated_plan_hashes),
            "run_id": self._run_id,
            "agent_id": self._agent_id,
        }
