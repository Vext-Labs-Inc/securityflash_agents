"""
ReWOO Planner — Reasoning WithOut Observation for deterministic tool chains.

For phases with predictable tool sequences (recon, enum, scan), generates the
full execution plan in a single LLM call instead of one call per step. This
yields 3-5x reduction in LLM calls for chain operations.

When a step fails or produces unexpected output, the planner "breaks" out of
ReWOO mode and hands control back to the standard ReAct loop.
"""
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
from uuid import uuid4

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Phases eligible for ReWOO planning (deterministic tool chains)
# ---------------------------------------------------------------------------
REWOO_ELIGIBLE_PHASES = {"PASSIVE_RECON", "ENUMERATION", "AUTOMATED_SCANNING"}

# ---------------------------------------------------------------------------
# Static chain definitions — pre-defined tool sequences per phase
# ---------------------------------------------------------------------------
RECON_CHAIN: List[Dict[str, Any]] = [
    {"tool_id": "subfinder", "arguments": {"flags": "-silent"}, "expected_output_format": "text",
     "breakpoint_conditions": ["exit_code != 0"], "depends_on": None},
    {"tool_id": "dnsx", "arguments": {"flags": "-silent -a -resp"}, "expected_output_format": "text",
     "breakpoint_conditions": ["exit_code != 0", "no_output"], "depends_on": 0},
    {"tool_id": "naabu", "arguments": {"flags": "-silent -top-ports 1000"}, "expected_output_format": "text",
     "breakpoint_conditions": ["exit_code != 0"], "depends_on": 1},
    {"tool_id": "katana", "arguments": {"flags": "-silent -d 3 -jc"}, "expected_output_format": "text",
     "breakpoint_conditions": ["exit_code != 0"], "depends_on": None},
    {"tool_id": "linkfinder", "arguments": {}, "expected_output_format": "text",
     "breakpoint_conditions": ["exit_code != 0"], "depends_on": 3},
    {"tool_id": "trufflehog", "arguments": {"flags": "--json"}, "expected_output_format": "JSON",
     "breakpoint_conditions": ["exit_code != 0"], "depends_on": None},
]

ENUM_CHAIN: List[Dict[str, Any]] = [
    {"tool_id": "gobuster", "arguments": {"mode": "dir", "flags": "-q"}, "expected_output_format": "text",
     "breakpoint_conditions": ["exit_code != 0", "no_output"], "depends_on": None},
    {"tool_id": "arjun", "arguments": {"flags": "-q"}, "expected_output_format": "JSON",
     "breakpoint_conditions": ["exit_code != 0"], "depends_on": None},
    {"tool_id": "httpx", "arguments": {"flags": "-silent -status-code -title -tech-detect"},
     "expected_output_format": "JSON", "breakpoint_conditions": ["exit_code != 0"], "depends_on": 0},
    {"tool_id": "kiterunner", "arguments": {}, "expected_output_format": "text",
     "breakpoint_conditions": ["exit_code != 0", "no_output"], "depends_on": 0},
]

SCAN_CHAIN: List[Dict[str, Any]] = [
    {"tool_id": "nuclei", "arguments": {"flags": "-silent -severity medium,high,critical"},
     "expected_output_format": "JSON", "breakpoint_conditions": [], "depends_on": None},
    {"tool_id": "dalfox", "arguments": {"flags": "--silence"}, "expected_output_format": "text",
     "breakpoint_conditions": ["exit_code != 0"], "depends_on": None},
    {"tool_id": "crlfuzz", "arguments": {"flags": "-s"}, "expected_output_format": "text",
     "breakpoint_conditions": ["exit_code != 0"], "depends_on": None},
    {"tool_id": "sslyze", "arguments": {"flags": "--json_out=-"}, "expected_output_format": "JSON",
     "breakpoint_conditions": ["exit_code != 0"], "depends_on": None},
    {"tool_id": "testssl", "arguments": {"flags": "--jsonfile=-"}, "expected_output_format": "JSON",
     "breakpoint_conditions": ["exit_code != 0"], "depends_on": None},
]

PHASE_CHAIN_MAP: Dict[str, List[Dict[str, Any]]] = {
    "PASSIVE_RECON": RECON_CHAIN,
    "ENUMERATION": ENUM_CHAIN,
    "AUTOMATED_SCANNING": SCAN_CHAIN,
}

# Maximum time multiplier before a step is considered hung
_STEP_TIMEOUT_MULTIPLIER = 2.0
_DEFAULT_STEP_TIMEOUT_SEC = 120


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class PlannedStep:
    tool_id: str
    arguments: Dict[str, Any]
    expected_output_format: str  # "JSON", "text", etc.
    breakpoint_conditions: List[str]
    depends_on: Optional[int] = None  # index of prerequisite step
    result: Optional[Dict[str, Any]] = field(default=None, repr=False)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None


@dataclass
class ReWOOPlan:
    plan_id: str
    phase: str
    steps: List[PlannedStep]
    current_step: int = 0
    status: str = "EXECUTING"  # EXECUTING, COMPLETED, BROKEN
    llm_calls_saved: int = 0

    def is_done(self) -> bool:
        return self.status in ("COMPLETED", "BROKEN")

    def remaining_steps(self) -> int:
        return max(0, len(self.steps) - self.current_step)


# ---------------------------------------------------------------------------
# ReWOO Planner
# ---------------------------------------------------------------------------
class ReWOOPlanner:
    """
    Generates and executes full tool-chain plans for deterministic phases.

    For eligible phases the planner emits the entire chain in one shot —
    either from a static definition or via a single LLM call — then
    steps through execution without additional LLM reasoning. If any step
    triggers a breakpoint condition the plan is marked BROKEN and control
    returns to the normal ReAct agent loop.
    """

    def __init__(self, llm_caller: Optional[Callable] = None):
        """
        Args:
            llm_caller: Optional async/sync callable that accepts a prompt
                        string and returns the LLM response text. Used only
                        by ``generate_plan`` for dynamic plan generation.
        """
        self._llm_caller = llm_caller

    # ------------------------------------------------------------------
    # Eligibility
    # ------------------------------------------------------------------
    def is_rewoo_eligible(self, phase: str, plan_type: str = None) -> bool:
        """Return True if the phase supports deterministic ReWOO planning."""
        phase_upper = phase.upper()
        if phase_upper in REWOO_ELIGIBLE_PHASES:
            return True
        # Allow explicit override via plan_type
        if plan_type and plan_type.upper() == "REWOO":
            return True
        return False

    # ------------------------------------------------------------------
    # Plan generation
    # ------------------------------------------------------------------
    def generate_plan(
        self,
        target: str,
        phase: str,
        tech_stack: Optional[List[str]] = None,
        scope: Optional[Dict] = None,
    ) -> ReWOOPlan:
        """Generate a full tool-chain plan via a single LLM call.

        Falls back to ``get_static_plan`` if no LLM caller is configured or
        if the LLM response cannot be parsed.
        """
        phase_upper = phase.upper()
        if self._llm_caller is None:
            logger.info("No LLM caller configured — using static plan for %s", phase_upper)
            return self.get_static_plan(phase_upper, target)

        prompt = self._build_plan_prompt(target, phase_upper, tech_stack, scope)
        try:
            response = self._llm_caller(prompt)
            plan = self._parse_llm_plan(response, phase_upper, target)
            if plan is not None:
                logger.info(
                    "ReWOO plan generated via LLM for %s — %d steps (saves ~%d LLM calls)",
                    phase_upper, len(plan.steps), max(0, len(plan.steps) - 1),
                )
                plan.llm_calls_saved = max(0, len(plan.steps) - 1)
                return plan
        except Exception:
            logger.warning("LLM plan generation failed for %s — falling back to static", phase_upper, exc_info=True)

        return self.get_static_plan(phase_upper, target)

    def get_static_plan(self, phase: str, target: str) -> ReWOOPlan:
        """Return a pre-defined chain for *phase* without any LLM call."""
        phase_upper = phase.upper()
        chain = PHASE_CHAIN_MAP.get(phase_upper, [])
        if not chain:
            logger.warning("No static chain defined for phase %s — returning empty plan", phase_upper)

        steps = []
        for entry in chain:
            args = dict(entry["arguments"])
            args.setdefault("target", target)
            steps.append(
                PlannedStep(
                    tool_id=entry["tool_id"],
                    arguments=args,
                    expected_output_format=entry.get("expected_output_format", "text"),
                    breakpoint_conditions=list(entry.get("breakpoint_conditions", [])),
                    depends_on=entry.get("depends_on"),
                )
            )

        plan = ReWOOPlan(
            plan_id=str(uuid4()),
            phase=phase_upper,
            steps=steps,
            llm_calls_saved=max(0, len(steps) - 1),
        )
        logger.info(
            "Static ReWOO plan created for %s — %d steps, ~%d LLM calls saved",
            phase_upper, len(steps), plan.llm_calls_saved,
        )
        return plan

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------
    def execute_step(self, plan: ReWOOPlan) -> Tuple[bool, Dict]:
        """Advance to the next step in the plan and prepare execution context.

        Returns:
            (should_continue, step_context) where *step_context* contains the
            ``tool_id``, ``arguments``, and ``step_index`` for the caller to
            dispatch. When the plan is done or broken, ``should_continue`` is
            False.
        """
        if plan.is_done():
            return False, {"reason": f"plan already {plan.status}"}

        if plan.current_step >= len(plan.steps):
            plan.status = "COMPLETED"
            logger.info("ReWOO plan %s COMPLETED — saved %d LLM calls", plan.plan_id, plan.llm_calls_saved)
            return False, {"reason": "all steps completed"}

        step = plan.steps[plan.current_step]
        step.started_at = time.monotonic()

        # Forward outputs from dependency if present
        if step.depends_on is not None and 0 <= step.depends_on < plan.current_step:
            dep = plan.steps[step.depends_on]
            if dep.result and dep.result.get("stdout"):
                step.arguments["input_from_previous"] = dep.result["stdout"]

        context = {
            "tool_id": step.tool_id,
            "arguments": step.arguments,
            "step_index": plan.current_step,
            "expected_output_format": step.expected_output_format,
            "plan_id": plan.plan_id,
        }
        return True, context

    def record_step_result(self, plan: ReWOOPlan, result: Dict) -> None:
        """Record the result of the current step and advance the pointer."""
        if plan.current_step >= len(plan.steps):
            return
        step = plan.steps[plan.current_step]
        step.result = result
        step.finished_at = time.monotonic()
        plan.current_step += 1

    def should_break(self, step_result: Dict, plan: ReWOOPlan) -> bool:
        """Evaluate breakpoint conditions — True means exit ReWOO, fall back to ReAct."""
        if plan.current_step == 0:
            return False  # nothing executed yet

        step = plan.steps[plan.current_step - 1]

        # --- Condition: non-zero exit code ---
        exit_code = step_result.get("exit_code")
        if "exit_code != 0" in step.breakpoint_conditions:
            if exit_code is not None and exit_code != 0:
                # nuclei exit_code 1 means "no findings" — not a real error
                if step.tool_id == "nuclei" and exit_code == 1:
                    pass
                else:
                    logger.info("ReWOO BREAK: %s returned exit_code=%s", step.tool_id, exit_code)
                    plan.status = "BROKEN"
                    return True

        # --- Condition: no output when output expected ---
        stdout = step_result.get("stdout", "")
        if "no_output" in step.breakpoint_conditions:
            if not stdout or not stdout.strip():
                logger.info("ReWOO BREAK: %s produced no output", step.tool_id)
                plan.status = "BROKEN"
                return True

        # --- Condition: step took >2x expected time ---
        if step.started_at and step.finished_at:
            elapsed = step.finished_at - step.started_at
            if elapsed > _DEFAULT_STEP_TIMEOUT_SEC * _STEP_TIMEOUT_MULTIPLIER:
                logger.info(
                    "ReWOO BREAK: %s took %.1fs (>%.0fs threshold)",
                    step.tool_id, elapsed, _DEFAULT_STEP_TIMEOUT_SEC * _STEP_TIMEOUT_MULTIPLIER,
                )
                plan.status = "BROKEN"
                return True

        return False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _build_plan_prompt(
        self, target: str, phase: str, tech_stack: Optional[List[str]], scope: Optional[Dict]
    ) -> str:
        tech_info = f"\nDetected tech stack: {', '.join(tech_stack)}" if tech_stack else ""
        scope_info = f"\nScope constraints: {scope}" if scope else ""
        return (
            f"You are a penetration testing planner. Generate a deterministic tool chain "
            f"for the {phase} phase against target: {target}.{tech_info}{scope_info}\n\n"
            f"Output a JSON array of steps. Each step has: tool_id, arguments (dict), "
            f"expected_output_format ('JSON' or 'text'), breakpoint_conditions (list of strings), "
            f"depends_on (int index or null).\n\n"
            f"Available tool chains for reference:\n"
            f"  RECON: subfinder, dnsx, naabu, katana, linkfinder, trufflehog\n"
            f"  ENUM: gobuster, arjun, httpx, kiterunner\n"
            f"  SCAN: nuclei, dalfox, crlfuzz, sslyze, testssl\n\n"
            f"Return ONLY the JSON array, no explanation."
        )

    def _parse_llm_plan(self, response: str, phase: str, target: str) -> Optional[ReWOOPlan]:
        """Best-effort parse of LLM JSON response into a ReWOOPlan."""
        import json

        text = response.strip()
        # Strip markdown code fences if present
        if text.startswith("```"):
            text = text.split("\n", 1)[-1]
            if text.endswith("```"):
                text = text[: text.rfind("```")]

        try:
            raw_steps = json.loads(text)
        except json.JSONDecodeError:
            logger.warning("Failed to parse LLM plan response as JSON")
            return None

        if not isinstance(raw_steps, list) or len(raw_steps) == 0:
            return None

        steps = []
        for entry in raw_steps:
            if not isinstance(entry, dict) or "tool_id" not in entry:
                continue
            args = dict(entry.get("arguments", {}))
            args.setdefault("target", target)
            steps.append(
                PlannedStep(
                    tool_id=entry["tool_id"],
                    arguments=args,
                    expected_output_format=entry.get("expected_output_format", "text"),
                    breakpoint_conditions=list(entry.get("breakpoint_conditions", [])),
                    depends_on=entry.get("depends_on"),
                )
            )

        if not steps:
            return None

        return ReWOOPlan(plan_id=str(uuid4()), phase=phase, steps=steps)
