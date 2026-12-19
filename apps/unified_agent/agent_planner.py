"""
Agent Planner — Lightweight multi-step planning for autonomous agents.

Agents generate short tactical plans (3-5 steps) and track progress.
Plans complement (don't replace) orchestrator-level strategic plans.
"""
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)


@dataclass
class PlanStep:
    id: str
    description: str
    hypothesis: str
    expected_outcome: str
    status: str = "pending"  # pending, in_progress, completed, invalidated
    actual_outcome: Optional[str] = None


@dataclass
class AgentPlan:
    plan_id: str
    objective: str
    steps: List[PlanStep]
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    invalidated: bool = False
    invalidation_reason: Optional[str] = None

    def current_step(self) -> Optional[PlanStep]:
        for s in self.steps:
            if s.status in ("pending", "in_progress"):
                return s
        return None

    def is_complete(self) -> bool:
        return all(s.status in ("completed", "invalidated") for s in self.steps)

    def progress_summary(self) -> str:
        completed = sum(1 for s in self.steps if s.status == "completed")
        total = len(self.steps)
        current = self.current_step()
        current_desc = current.description[:60] if current else "ALL DONE"
        return f"{self.objective[:60]} ({completed}/{total} done). Current: {current_desc}"

    def mark_current_completed(self, outcome: str = ""):
        current = self.current_step()
        if current:
            current.status = "completed"
            current.actual_outcome = outcome[:200]
            # Auto-advance next step to in_progress
            nxt = self.current_step()
            if nxt:
                nxt.status = "in_progress"

    def mark_current_invalidated(self, reason: str = ""):
        current = self.current_step()
        if current:
            current.status = "invalidated"
            current.actual_outcome = f"INVALIDATED: {reason[:150]}"


PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "objective": {"type": "string"},
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "description": {"type": "string"},
                    "hypothesis": {"type": "string"},
                    "expected_outcome": {"type": "string"},
                },
                "required": ["description", "hypothesis", "expected_outcome"],
            },
        },
    },
    "required": ["objective", "steps"],
}


def generate_plan(
    llm,
    system_prompt: str,
    conversation: List[Dict[str, str]],
    context: str,
    attack_plan_items: Optional[List[Dict]] = None,
) -> Optional[AgentPlan]:
    """Ask LLM to generate a 3-5 step testing plan.

    Uses a separate LLM call (not part of the main conversation).
    """
    plan_context = context

    if attack_plan_items:
        plan_context += "\n\nORCHESTRATOR PRIORITIES:\n"
        for item in attack_plan_items[:5]:
            plan_context += f"  - {item.get('vuln_type', '?')}: {item.get('endpoint', '?')[:60]}\n"
        plan_context += "Decompose these into your tactical plan.\n"

    plan_prompt = (
        "Based on your testing session so far, create a 3-5 step tactical plan. "
        "Each step should test a specific hypothesis about the target. "
        "Be CONCRETE — each step should map to a single action.\n\n"
        f"{plan_context}\n\n"
        "Respond with JSON: {\"objective\": \"...\", \"steps\": [{\"description\": \"...\", "
        "\"hypothesis\": \"...\", \"expected_outcome\": \"...\"}]}"
    )

    # Use recent conversation for context but don't modify the main history
    planning_messages = list(conversation[-6:]) if conversation else []
    planning_messages.append({"role": "user", "content": plan_prompt})

    try:
        response = llm.chat_json(
            system_prompt=system_prompt + "\nYou are creating a tactical testing plan. Respond with JSON.",
            messages=planning_messages,
            json_schema=PLAN_SCHEMA,
            temperature=0.4,
        )

        steps = []
        for i, s in enumerate(response.get("steps", [])[:5]):
            steps.append(PlanStep(
                id=f"step-{i}",
                description=s.get("description", "?"),
                hypothesis=s.get("hypothesis", "?"),
                expected_outcome=s.get("expected_outcome", "?"),
                status="in_progress" if i == 0 else "pending",
            ))

        if not steps:
            return None

        plan = AgentPlan(
            plan_id=f"plan-{uuid4().hex[:8]}",
            objective=response.get("objective", "Testing plan"),
            steps=steps,
        )

        logger.info("Generated plan '%s' with %d steps", plan.objective[:50], len(steps))
        return plan

    except Exception as e:
        logger.warning("Plan generation failed: %s", e)
        return None


def should_replan(plan: Optional[AgentPlan], result: Dict, iteration: int) -> bool:
    """Check if we should generate a new plan."""
    if plan is None:
        return True
    if plan.is_complete():
        return True
    if plan.invalidated:
        return True
    # Replan every 30 iterations as a refresh
    if iteration > 0 and iteration % 30 == 0:
        return True
    return False
