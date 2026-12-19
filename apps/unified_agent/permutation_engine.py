"""
Workflow Permutation Engine — Exhaustive multi-step workflow reorder testing.

Human pentesters test workflows top-to-bottom. They might try skipping a step
or replaying the last step. They cannot test all N! orderings of an N-step
workflow. This engine can.

For a 6-step checkout flow (register -> add-to-cart -> apply-coupon -> enter-address
-> pay -> confirm), there are 720 permutations. A human might try 5. This engine
tries all 720 and statistically detects which orderings break server-side
assumptions (missing precondition checks, state machine bypasses, TOCTOU flaws).

For flows with N>8 steps (N! > 40320), we use Latin Hypercube Sampling over the
permutation space plus targeted adjacent transpositions to guarantee coverage of
every pairwise ordering while staying within the budget.

Anomaly detection uses z-score outlier analysis on the response vector
(status code, body length, response time) to find permutations where the server
behaves unexpectedly — the signature of a logic flaw.

The FSM builder constructs a state machine from observed transitions, then
identifies "impossible" transitions: steps that succeeded without their
required preconditions. These are the actual vulnerabilities.

All testing is authorized and scoped to the target's bug bounty program.
"""
from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import logging
import math
import random
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

import httpx

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class StepMethod(str, Enum):
    GET = "GET"
    POST = "POST"
    PUT = "PUT"
    PATCH = "PATCH"
    DELETE = "DELETE"


@dataclass
class WorkflowStep:
    """A single step in a multi-step workflow."""
    step_id: str = ""
    url: str = ""
    method: StepMethod = StepMethod.GET
    form_fields: Dict[str, str] = field(default_factory=dict)
    headers: Dict[str, str] = field(default_factory=dict)
    expected_status: int = 200
    expected_body_contains: str = ""
    # Tokens/cookies set by this step (extracted from response)
    sets_tokens: List[str] = field(default_factory=list)
    # Tokens/cookies required by this step
    requires_tokens: List[str] = field(default_factory=list)
    # Human-readable label
    label: str = ""

    def fingerprint(self) -> str:
        return hashlib.sha256(
            f"{self.method.value}:{self.url}:{json.dumps(self.form_fields, sort_keys=True)}".encode()
        ).hexdigest()[:12]


@dataclass
class PermutationResult:
    """Result of executing one permutation of the workflow."""
    ordering: Tuple[int, ...] = ()
    step_results: List[StepExecutionResult] = field(default_factory=list)
    total_elapsed_ms: float = 0.0
    anomaly_score: float = 0.0
    is_anomalous: bool = False
    anomaly_reasons: List[str] = field(default_factory=list)


@dataclass
class StepExecutionResult:
    """Result of executing a single step within a permutation."""
    step_id: str = ""
    step_index: int = 0
    status_code: int = 0
    body_length: int = 0
    elapsed_ms: float = 0.0
    body_snippet: str = ""
    error: str = ""
    # Whether this step succeeded without its precondition steps having run first
    precondition_bypass: bool = False


@dataclass
class FSMTransition:
    """A transition in the reconstructed state machine."""
    from_state: str = ""
    to_state: str = ""
    step_id: str = ""
    observed_count: int = 0
    success_count: int = 0
    # True if this transition was observed succeeding without required preconditions
    is_impossible: bool = False


@dataclass
class WorkflowFSM:
    """Finite State Machine reconstructed from observed workflow permutations."""
    states: List[str] = field(default_factory=list)
    transitions: List[FSMTransition] = field(default_factory=list)
    initial_state: str = "START"
    # Steps that succeeded without their preconditions
    impossible_transitions: List[FSMTransition] = field(default_factory=list)
    # Steps that always fail regardless of ordering (truly enforced)
    enforced_preconditions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "states": self.states,
            "transitions": [asdict(t) for t in self.transitions],
            "initial_state": self.initial_state,
            "impossible_transitions": [asdict(t) for t in self.impossible_transitions],
            "enforced_preconditions": self.enforced_preconditions,
        }


@dataclass
class PermutationReport:
    """Full report from the permutation engine."""
    workflow_name: str = ""
    total_steps: int = 0
    total_permutations_tested: int = 0
    anomalous_permutations: List[PermutationResult] = field(default_factory=list)
    fsm: Optional[WorkflowFSM] = None
    findings: List[Dict[str, Any]] = field(default_factory=list)
    elapsed_s: float = 0.0

    def summarize(self) -> str:
        lines = [
            f"Permutation Engine Report: {self.workflow_name}",
            f"  Steps: {self.total_steps}",
            f"  Permutations tested: {self.total_permutations_tested}",
            f"  Anomalous: {len(self.anomalous_permutations)}",
            f"  Findings: {len(self.findings)}",
            f"  Duration: {self.elapsed_s:.1f}s",
        ]
        if self.fsm:
            lines.append(f"  FSM states: {len(self.fsm.states)}")
            lines.append(
                f"  Impossible transitions: {len(self.fsm.impossible_transitions)}"
            )
            lines.append(
                f"  Enforced preconditions: {len(self.fsm.enforced_preconditions)}"
            )
        for f in self.findings[:5]:
            lines.append(f"  FINDING: {f.get('title', 'untitled')}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# WorkflowPermutationEngine
# ---------------------------------------------------------------------------

class WorkflowPermutationEngine:
    """
    Exhaustive workflow permutation tester.

    Usage:
        engine = WorkflowPermutationEngine(timeout=15.0)
        steps = await engine.discover_workflow_steps(
            "https://target.com/register",
            target_config,
        )
        schedule = engine.generate_permutation_schedule(steps, max_permutations=5000)
        results = await engine.execute_all_permutations(steps, schedule)
        anomalies = engine.detect_anomalies(results)
        fsm = engine.build_state_machine(results)
    """

    def __init__(
        self,
        timeout: float = 15.0,
        user_agent: str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        concurrency: int = 10,
    ):
        self._timeout = timeout
        self._user_agent = user_agent
        self._concurrency = concurrency
        # Z-score threshold for anomaly detection
        self._z_threshold = 2.5

    # ------------------------------------------------------------------
    # 1. Workflow Discovery
    # ------------------------------------------------------------------

    async def discover_workflow_steps(
        self,
        start_url: str,
        target_config: Dict[str, Any],
    ) -> List[WorkflowStep]:
        """
        Walk a multi-step workflow via HTTP, recording each step.

        Starts at start_url and follows the happy path by:
        1. GET the page, extract forms and links
        2. Submit forms with minimal valid data
        3. Follow redirects and record each step
        4. Stop when we hit a terminal page (no new forms) or loop

        Returns an ordered list of WorkflowStep objects representing
        the canonical (happy-path) ordering.
        """
        steps: List[WorkflowStep] = []
        visited: Set[str] = set()
        current_url = start_url
        cookies: Dict[str, str] = {}
        max_depth = target_config.get("max_workflow_depth", 20)

        async with httpx.AsyncClient(
            timeout=self._timeout,
            follow_redirects=False,
            verify=False,
            headers={"User-Agent": self._user_agent},
        ) as client:
            for depth in range(max_depth):
                if current_url in visited:
                    logger.info(
                        "Workflow discovery: loop detected at %s, stopping",
                        current_url,
                    )
                    break
                visited.add(current_url)

                try:
                    resp = await client.get(
                        current_url,
                        cookies=cookies,
                    )
                except httpx.HTTPError as exc:
                    logger.warning(
                        "Workflow discovery: HTTP error at %s: %s",
                        current_url, exc,
                    )
                    break

                # Update cookies from response
                for name, value in resp.cookies.items():
                    cookies[name] = value

                # Extract forms from the response body
                body = resp.text
                forms = self._extract_forms(body, current_url)

                if not forms:
                    # Terminal page — record as a GET step
                    step = WorkflowStep(
                        step_id=f"step_{depth}",
                        url=current_url,
                        method=StepMethod.GET,
                        expected_status=resp.status_code,
                        label=f"GET {current_url}",
                    )
                    steps.append(step)

                    # Try following links to continue the workflow
                    next_url = self._find_next_link(body, current_url, visited)
                    if next_url:
                        current_url = next_url
                        continue
                    break

                # Take the first form (primary workflow action)
                form = forms[0]
                form_action = form.get("action", current_url)
                form_method = form.get("method", "POST").upper()
                form_fields = form.get("fields", {})

                # Record GET step (loading the page)
                get_step = WorkflowStep(
                    step_id=f"step_{depth}_get",
                    url=current_url,
                    method=StepMethod.GET,
                    expected_status=resp.status_code,
                    label=f"Load {current_url}",
                )
                steps.append(get_step)

                # Fill form fields with minimal valid data
                filled_fields = self._fill_form_fields(form_fields, target_config)

                # Record POST step (submitting the form)
                post_step = WorkflowStep(
                    step_id=f"step_{depth}_post",
                    url=form_action,
                    method=StepMethod(form_method) if form_method in StepMethod.__members__ else StepMethod.POST,
                    form_fields=filled_fields,
                    expected_status=200,
                    label=f"Submit {form_action}",
                )

                # Execute the POST to continue the flow
                try:
                    post_resp = await client.post(
                        form_action,
                        data=filled_fields,
                        cookies=cookies,
                    )
                    post_step.expected_status = post_resp.status_code

                    # Track tokens set by this step
                    for name, value in post_resp.cookies.items():
                        cookies[name] = value
                        post_step.sets_tokens.append(name)

                    steps.append(post_step)

                    # Follow redirect if present
                    if post_resp.status_code in (301, 302, 303, 307, 308):
                        location = post_resp.headers.get("location", "")
                        if location:
                            if location.startswith("/"):
                                from urllib.parse import urlparse, urlunparse
                                parsed = urlparse(form_action)
                                location = urlunparse(
                                    (parsed.scheme, parsed.netloc, location, "", "", "")
                                )
                            current_url = location
                            continue

                    # Try to find next URL in response body
                    next_url = self._find_next_link(
                        post_resp.text, form_action, visited,
                    )
                    if next_url:
                        current_url = next_url
                    else:
                        break

                except httpx.HTTPError as exc:
                    logger.warning(
                        "Workflow discovery: POST to %s failed: %s",
                        form_action, exc,
                    )
                    steps.append(post_step)
                    break

        # Infer token dependencies between steps
        self._infer_token_dependencies(steps)

        logger.info(
            "Workflow discovery complete: %d steps from %s",
            len(steps), start_url,
        )
        return steps

    # ------------------------------------------------------------------
    # 2. Permutation Schedule Generation
    # ------------------------------------------------------------------

    def generate_permutation_schedule(
        self,
        steps: List[WorkflowStep],
        max_permutations: int = 100_000,
    ) -> List[Tuple[int, ...]]:
        """
        Generate a schedule of step orderings to test.

        For N <= 8 steps: exhaustive N! permutations (max 40320).
        For N > 8: Latin Hypercube Sampling over the permutation space
        plus targeted adjacent transpositions for pairwise coverage.

        Returns a list of tuples, each being an ordering of step indices.
        """
        n = len(steps)
        if n == 0:
            return []
        if n == 1:
            return [(0,)]

        # Canonical ordering
        canonical = tuple(range(n))

        if n <= 8:
            # Exhaustive: all N! permutations
            perms = list(itertools.permutations(range(n)))
            if len(perms) > max_permutations:
                # Shouldn't happen for n<=8 (max 40320) but safety check
                random.shuffle(perms)
                perms = perms[:max_permutations]
            logger.info(
                "Permutation schedule: exhaustive %d! = %d permutations",
                n, len(perms),
            )
            return perms

        # N > 8: hybrid sampling strategy
        schedule: List[Tuple[int, ...]] = []
        schedule_set: Set[Tuple[int, ...]] = set()

        def _add(perm: Tuple[int, ...]) -> None:
            if perm not in schedule_set and len(schedule) < max_permutations:
                schedule_set.add(perm)
                schedule.append(perm)

        # 1. Always include canonical ordering
        _add(canonical)

        # 2. Always include reverse ordering
        _add(tuple(reversed(canonical)))

        # 3. Adjacent transpositions — swap every pair of adjacent steps
        #    This guarantees pairwise ordering coverage (every pair of steps
        #    appears in both possible relative orders).
        for i in range(n - 1):
            perm = list(canonical)
            perm[i], perm[i + 1] = perm[i + 1], perm[i]
            _add(tuple(perm))

        # 4. Skip-step permutations — remove each step and test remaining
        for skip_idx in range(n):
            remaining = [j for j in range(n) if j != skip_idx]
            _add(tuple(remaining + [skip_idx]))  # skipped step at end
            _add(tuple([skip_idx] + remaining))  # skipped step at start

        # 5. Latin Hypercube Sampling over permutation space
        #    Generate random permutations that are well-distributed.
        #    We use a stratified approach: divide the permutation space into
        #    strata based on the position of the first element.
        lhs_budget = max_permutations - len(schedule)
        if lhs_budget > 0:
            strata_per_position = max(1, lhs_budget // n)
            for first_elem in range(n):
                rest = [j for j in range(n) if j != first_elem]
                for _ in range(strata_per_position):
                    if len(schedule) >= max_permutations:
                        break
                    random.shuffle(rest)
                    _add(tuple([first_elem] + rest[:]))

        # 6. Fill remaining budget with pure random permutations
        attempts = 0
        while len(schedule) < max_permutations and attempts < max_permutations * 2:
            perm = list(range(n))
            random.shuffle(perm)
            _add(tuple(perm))
            attempts += 1

        logger.info(
            "Permutation schedule: %d steps, %d permutations "
            "(LHS + adjacent transpositions)",
            n, len(schedule),
        )
        return schedule

    # ------------------------------------------------------------------
    # 3. Permutation Execution
    # ------------------------------------------------------------------

    async def execute_permutation(
        self,
        steps: List[WorkflowStep],
        ordering: Tuple[int, ...],
        client: Optional[httpx.AsyncClient] = None,
    ) -> PermutationResult:
        """
        Execute the workflow steps in the given ordering.

        Each permutation gets a fresh session (no shared cookies) to isolate
        state-dependent behavior. Records status code, body length, and
        response time for each step.
        """
        result = PermutationResult(ordering=ordering)
        t0 = time.monotonic()

        own_client = client is None
        if own_client:
            client = httpx.AsyncClient(
                timeout=self._timeout,
                follow_redirects=False,
                verify=False,
                headers={"User-Agent": self._user_agent},
            )

        cookies: Dict[str, str] = {}
        completed_step_ids: Set[str] = set()

        try:
            for exec_idx, step_idx in enumerate(ordering):
                if step_idx >= len(steps):
                    continue
                step = steps[step_idx]

                step_result = StepExecutionResult(
                    step_id=step.step_id,
                    step_index=step_idx,
                )

                # Check if this step's preconditions have been met
                if step.requires_tokens:
                    missing = [
                        t for t in step.requires_tokens
                        if t not in cookies
                    ]
                    if missing:
                        step_result.precondition_bypass = False  # will be set to True if it succeeds anyway

                req_t0 = time.monotonic()
                try:
                    if step.method == StepMethod.GET:
                        resp = await client.get(step.url, cookies=cookies)
                    else:
                        resp = await client.request(
                            method=step.method.value,
                            url=step.url,
                            data=step.form_fields if step.form_fields else None,
                            cookies=cookies,
                            headers=step.headers if step.headers else None,
                        )

                    elapsed_ms = (time.monotonic() - req_t0) * 1000
                    step_result.status_code = resp.status_code
                    step_result.body_length = len(resp.content)
                    step_result.elapsed_ms = elapsed_ms
                    step_result.body_snippet = resp.text[:200] if resp.text else ""

                    # Update cookies
                    for name, value in resp.cookies.items():
                        cookies[name] = value

                    # Detect precondition bypass: step succeeded (2xx) without
                    # its required tokens having been set by prior steps
                    if step.requires_tokens and 200 <= resp.status_code < 300:
                        required_steps = {
                            s.step_id for s in steps
                            if any(t in step.requires_tokens for t in s.sets_tokens)
                        }
                        if not required_steps.issubset(completed_step_ids):
                            step_result.precondition_bypass = True

                    completed_step_ids.add(step.step_id)

                except httpx.HTTPError as exc:
                    elapsed_ms = (time.monotonic() - req_t0) * 1000
                    step_result.elapsed_ms = elapsed_ms
                    step_result.error = str(exc)[:256]

                result.step_results.append(step_result)

        finally:
            if own_client:
                await client.aclose()

        result.total_elapsed_ms = (time.monotonic() - t0) * 1000
        return result

    async def execute_all_permutations(
        self,
        steps: List[WorkflowStep],
        schedule: List[Tuple[int, ...]],
    ) -> List[PermutationResult]:
        """
        Execute all permutations in the schedule with bounded concurrency.

        Uses asyncio.Semaphore to limit concurrent requests and avoid
        overwhelming the target.
        """
        results: List[PermutationResult] = []
        semaphore = asyncio.Semaphore(self._concurrency)

        async def _run_one(ordering: Tuple[int, ...]) -> PermutationResult:
            async with semaphore:
                return await self.execute_permutation(steps, ordering)

        # Process in chunks to provide progress logging
        chunk_size = self._concurrency * 5
        for chunk_start in range(0, len(schedule), chunk_size):
            chunk = schedule[chunk_start:chunk_start + chunk_size]
            tasks = [_run_one(ordering) for ordering in chunk]
            chunk_results = await asyncio.gather(*tasks, return_exceptions=True)

            for cr in chunk_results:
                if isinstance(cr, PermutationResult):
                    results.append(cr)
                else:
                    logger.warning("Permutation execution error: %s", cr)

            if chunk_start > 0 and chunk_start % (chunk_size * 10) == 0:
                logger.info(
                    "Permutation progress: %d/%d complete",
                    chunk_start, len(schedule),
                )

        logger.info(
            "Permutation execution complete: %d/%d successful",
            len(results), len(schedule),
        )
        return results

    # ------------------------------------------------------------------
    # 4. Anomaly Detection
    # ------------------------------------------------------------------

    def detect_anomalies(
        self,
        results: List[PermutationResult],
    ) -> List[PermutationResult]:
        """
        Detect statistical outliers in permutation results.

        For each step position, computes the distribution of (status_code,
        body_length, elapsed_ms) across all permutations. A permutation is
        anomalous if any step has a z-score > threshold on any dimension.

        Uses z-score based detection: any step whose response deviates
        more than 2.5 sigma from the population mean for that step position
        is flagged.

        Returns only the anomalous PermutationResult objects, with
        anomaly_score and anomaly_reasons populated.
        """
        if not results:
            return []

        # Build per-step-position distributions
        # Key: (step_position_in_ordering, dimension) -> list of values
        n_steps = max(len(r.step_results) for r in results) if results else 0

        status_by_pos: Dict[int, List[int]] = {i: [] for i in range(n_steps)}
        body_len_by_pos: Dict[int, List[int]] = {i: [] for i in range(n_steps)}
        timing_by_pos: Dict[int, List[float]] = {i: [] for i in range(n_steps)}

        for r in results:
            for pos, sr in enumerate(r.step_results):
                status_by_pos[pos].append(sr.status_code)
                body_len_by_pos[pos].append(sr.body_length)
                timing_by_pos[pos].append(sr.elapsed_ms)

        # Compute per-position statistics
        def _stats(values: list) -> Tuple[float, float]:
            if not values:
                return 0.0, 1.0
            n = len(values)
            mean = sum(values) / n
            if n < 2:
                return mean, 1.0
            variance = sum((x - mean) ** 2 for x in values) / (n - 1)
            std = math.sqrt(variance) if variance > 0 else 1.0
            return mean, std

        status_stats = {pos: _stats(vals) for pos, vals in status_by_pos.items()}
        body_stats = {pos: _stats(vals) for pos, vals in body_len_by_pos.items()}
        timing_stats = {pos: _stats(vals) for pos, vals in timing_by_pos.items()}

        # Score each permutation
        anomalous: List[PermutationResult] = []

        for r in results:
            max_z = 0.0
            reasons: List[str] = []

            for pos, sr in enumerate(r.step_results):
                # Status code z-score
                s_mean, s_std = status_stats.get(pos, (0.0, 1.0))
                if s_std > 0:
                    z_status = abs(sr.status_code - s_mean) / s_std
                    if z_status > self._z_threshold:
                        max_z = max(max_z, z_status)
                        reasons.append(
                            f"step[{pos}]({sr.step_id}): status={sr.status_code} "
                            f"(expected ~{s_mean:.0f}, z={z_status:.1f})"
                        )

                # Body length z-score
                b_mean, b_std = body_stats.get(pos, (0.0, 1.0))
                if b_std > 0:
                    z_body = abs(sr.body_length - b_mean) / b_std
                    if z_body > self._z_threshold:
                        max_z = max(max_z, z_body)
                        reasons.append(
                            f"step[{pos}]({sr.step_id}): body_len={sr.body_length} "
                            f"(expected ~{b_mean:.0f}, z={z_body:.1f})"
                        )

                # Timing z-score
                t_mean, t_std = timing_stats.get(pos, (0.0, 1.0))
                if t_std > 0:
                    z_timing = abs(sr.elapsed_ms - t_mean) / t_std
                    if z_timing > self._z_threshold:
                        max_z = max(max_z, z_timing)
                        reasons.append(
                            f"step[{pos}]({sr.step_id}): timing={sr.elapsed_ms:.1f}ms "
                            f"(expected ~{t_mean:.1f}ms, z={z_timing:.1f})"
                        )

                # Precondition bypass is always anomalous
                if sr.precondition_bypass:
                    max_z = max(max_z, 10.0)
                    reasons.append(
                        f"step[{pos}]({sr.step_id}): PRECONDITION BYPASS — "
                        f"succeeded (status={sr.status_code}) without required prior steps"
                    )

            if max_z > self._z_threshold:
                r.anomaly_score = max_z
                r.is_anomalous = True
                r.anomaly_reasons = reasons
                anomalous.append(r)

        # Sort by anomaly score descending (most anomalous first)
        anomalous.sort(key=lambda r: r.anomaly_score, reverse=True)

        logger.info(
            "Anomaly detection: %d/%d permutations are anomalous (z > %.1f)",
            len(anomalous), len(results), self._z_threshold,
        )
        return anomalous

    # ------------------------------------------------------------------
    # 5. FSM Construction
    # ------------------------------------------------------------------

    def build_state_machine(
        self,
        results: List[PermutationResult],
    ) -> WorkflowFSM:
        """
        Construct a Finite State Machine from observed workflow transitions.

        States are step_ids. Transitions are (from_step, to_step) edges
        observed across all permutation executions. An "impossible" transition
        is one where a step succeeded (2xx status) when executed before its
        precondition steps — indicating a missing server-side state check.

        The FSM reveals which state transitions the server actually enforces
        vs. which ones it merely assumes happen in order.
        """
        fsm = WorkflowFSM()
        fsm.initial_state = "START"

        # Track all observed transitions and their outcomes
        transition_key_to_data: Dict[str, Dict[str, Any]] = {}
        all_step_ids: Set[str] = set()

        for r in results:
            prev_state = "START"

            for sr in r.step_results:
                all_step_ids.add(sr.step_id)
                key = f"{prev_state}->{sr.step_id}"

                if key not in transition_key_to_data:
                    transition_key_to_data[key] = {
                        "from_state": prev_state,
                        "to_state": sr.step_id,
                        "step_id": sr.step_id,
                        "observed_count": 0,
                        "success_count": 0,
                        "bypass_count": 0,
                    }

                data = transition_key_to_data[key]
                data["observed_count"] += 1
                if 200 <= sr.status_code < 300:
                    data["success_count"] += 1
                if sr.precondition_bypass:
                    data["bypass_count"] += 1

                prev_state = sr.step_id

        # Build state list
        fsm.states = sorted(all_step_ids)

        # Build transitions
        for key, data in transition_key_to_data.items():
            t = FSMTransition(
                from_state=data["from_state"],
                to_state=data["to_state"],
                step_id=data["step_id"],
                observed_count=data["observed_count"],
                success_count=data["success_count"],
                is_impossible=data["bypass_count"] > 0,
            )
            fsm.transitions.append(t)

            if t.is_impossible:
                fsm.impossible_transitions.append(t)

        # Identify enforced preconditions: steps that NEVER succeeded
        # when executed out of canonical order
        # A step is "enforced" if it failed in every permutation where
        # its precondition steps hadn't been completed first
        step_success_without_precond: Dict[str, int] = {}
        step_attempts_without_precond: Dict[str, int] = {}

        for r in results:
            completed: Set[str] = set()
            for sr in r.step_results:
                # Check if any transitions to this step were marked as bypasses
                if sr.precondition_bypass:
                    step_success_without_precond[sr.step_id] = (
                        step_success_without_precond.get(sr.step_id, 0) + 1
                    )
                completed.add(sr.step_id)

        # Steps that were never successfully bypassed
        for step_id in all_step_ids:
            if step_id not in step_success_without_precond:
                # Check if this step was ever attempted out of order
                for t in fsm.transitions:
                    if t.to_state == step_id and t.success_count == 0:
                        fsm.enforced_preconditions.append(step_id)
                        break

        logger.info(
            "FSM built: %d states, %d transitions, %d impossible, %d enforced",
            len(fsm.states),
            len(fsm.transitions),
            len(fsm.impossible_transitions),
            len(fsm.enforced_preconditions),
        )
        return fsm

    # ------------------------------------------------------------------
    # Full pipeline
    # ------------------------------------------------------------------

    async def run_full_analysis(
        self,
        start_url: str,
        target_config: Dict[str, Any],
        max_permutations: int = 100_000,
    ) -> PermutationReport:
        """
        End-to-end: discover -> schedule -> execute -> detect -> build FSM.

        Returns a PermutationReport with all findings.
        """
        t0 = time.monotonic()
        report = PermutationReport()

        # Discover workflow
        steps = await self.discover_workflow_steps(start_url, target_config)
        if not steps:
            report.elapsed_s = time.monotonic() - t0
            logger.warning("No workflow steps discovered from %s", start_url)
            return report

        report.workflow_name = f"Workflow from {start_url}"
        report.total_steps = len(steps)

        # Generate permutation schedule
        schedule = self.generate_permutation_schedule(steps, max_permutations)
        report.total_permutations_tested = len(schedule)

        # Execute all permutations
        results = await self.execute_all_permutations(steps, schedule)

        # Detect anomalies
        anomalies = self.detect_anomalies(results)
        report.anomalous_permutations = anomalies

        # Build FSM
        fsm = self.build_state_machine(results)
        report.fsm = fsm

        # Convert impossible transitions and precondition bypasses into findings
        report.findings = self._generate_findings(
            steps, anomalies, fsm, start_url,
        )

        report.elapsed_s = time.monotonic() - t0
        logger.info(
            "Full permutation analysis complete: %s",
            report.summarize(),
        )
        return report

    # ------------------------------------------------------------------
    # Finding generation
    # ------------------------------------------------------------------

    def _generate_findings(
        self,
        steps: List[WorkflowStep],
        anomalies: List[PermutationResult],
        fsm: WorkflowFSM,
        target_url: str,
    ) -> List[Dict[str, Any]]:
        """Convert anomalies and impossible transitions into structured findings."""
        findings: List[Dict[str, Any]] = []

        # FSM impossible transitions -> findings
        for t in fsm.impossible_transitions:
            findings.append({
                "title": (
                    f"Workflow State Bypass: {t.step_id} succeeds without "
                    f"precondition ({t.from_state})"
                ),
                "category": "BUSINESS_LOGIC",
                "severity": "high",
                "description": (
                    f"Step '{t.step_id}' succeeded ({t.success_count}/{t.observed_count} "
                    f"times) when executed directly after '{t.from_state}', bypassing "
                    f"required precondition steps. This indicates the server does not "
                    f"enforce the expected workflow ordering."
                ),
                "target": target_url,
                "evidence": {
                    "transition": asdict(t),
                    "type": "state_machine_bypass",
                },
                "remediation": (
                    "Implement server-side state machine validation. Each step "
                    "should verify that all prerequisite steps have been completed "
                    "in the current session before proceeding."
                ),
            })

        # Anomalous permutations with precondition bypasses -> findings
        seen_bypasses: Set[str] = set()
        for perm in anomalies:
            for sr in perm.step_results:
                if sr.precondition_bypass and sr.step_id not in seen_bypasses:
                    seen_bypasses.add(sr.step_id)
                    findings.append({
                        "title": (
                            f"Missing Precondition Check: {sr.step_id} "
                            f"(status {sr.status_code})"
                        ),
                        "category": "BUSINESS_LOGIC",
                        "severity": "medium",
                        "description": (
                            f"Step '{sr.step_id}' returned status {sr.status_code} "
                            f"when executed without its required precondition steps. "
                            f"Ordering: {perm.ordering}. This may allow skipping "
                            f"payment, authentication, or validation steps."
                        ),
                        "target": target_url,
                        "evidence": {
                            "ordering": list(perm.ordering),
                            "step_result": asdict(sr),
                            "anomaly_score": perm.anomaly_score,
                            "type": "precondition_bypass",
                        },
                    })

        # Statistical anomalies (non-bypass) -> lower severity findings
        for perm in anomalies[:10]:  # Top 10 most anomalous
            if not any(sr.precondition_bypass for sr in perm.step_results):
                findings.append({
                    "title": (
                        f"Anomalous Workflow Response: ordering {perm.ordering[:4]}..."
                    ),
                    "category": "BUSINESS_LOGIC",
                    "severity": "low",
                    "description": (
                        f"Permutation with ordering {perm.ordering} produced "
                        f"statistically anomalous responses (z-score={perm.anomaly_score:.1f}). "
                        f"Reasons: {'; '.join(perm.anomaly_reasons[:3])}"
                    ),
                    "target": target_url,
                    "evidence": {
                        "ordering": list(perm.ordering),
                        "anomaly_score": perm.anomaly_score,
                        "reasons": perm.anomaly_reasons,
                        "type": "statistical_anomaly",
                    },
                })

        return findings

    # ------------------------------------------------------------------
    # HTML form extraction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_forms(
        html: str,
        base_url: str,
    ) -> List[Dict[str, Any]]:
        """
        Extract forms from HTML using simple regex parsing.

        Returns list of dicts: {action, method, fields: {name: type}}.
        No lxml/BeautifulSoup dependency — pure regex for minimal footprint.
        """
        import re
        from urllib.parse import urljoin

        forms: List[Dict[str, Any]] = []

        # Find all <form> blocks
        form_pattern = re.compile(
            r'<form[^>]*>(.*?)</form>',
            re.DOTALL | re.IGNORECASE,
        )
        action_pattern = re.compile(
            r'action=["\']([^"\']*)["\']',
            re.IGNORECASE,
        )
        method_pattern = re.compile(
            r'method=["\']([^"\']*)["\']',
            re.IGNORECASE,
        )
        input_pattern = re.compile(
            r'<input[^>]*?(?:name=["\']([^"\']*)["\'])[^>]*?>',
            re.IGNORECASE,
        )
        input_type_pattern = re.compile(
            r'type=["\']([^"\']*)["\']',
            re.IGNORECASE,
        )

        for form_match in form_pattern.finditer(html):
            form_html = form_match.group(0)
            form_body = form_match.group(1)

            # Extract action
            action_match = action_pattern.search(form_html)
            action = action_match.group(1) if action_match else ""
            if action and not action.startswith("http"):
                action = urljoin(base_url, action)
            elif not action:
                action = base_url

            # Extract method
            method_match = method_pattern.search(form_html)
            method = method_match.group(1).upper() if method_match else "POST"

            # Extract input fields
            fields: Dict[str, str] = {}
            for input_match in input_pattern.finditer(form_body):
                name = input_match.group(1)
                if name:
                    type_match = input_type_pattern.search(input_match.group(0))
                    input_type = type_match.group(1) if type_match else "text"
                    fields[name] = input_type

            forms.append({
                "action": action,
                "method": method,
                "fields": fields,
            })

        return forms

    @staticmethod
    def _find_next_link(
        html: str,
        current_url: str,
        visited: Set[str],
    ) -> Optional[str]:
        """Find the next likely workflow link in an HTML page."""
        import re
        from urllib.parse import urljoin

        # Look for links that suggest workflow progression
        workflow_keywords = [
            "next", "continue", "proceed", "step", "checkout",
            "confirm", "submit", "verify", "complete", "finish",
        ]

        link_pattern = re.compile(
            r'<a[^>]*href=["\']([^"\']*)["\'][^>]*>(.*?)</a>',
            re.DOTALL | re.IGNORECASE,
        )

        candidates: List[Tuple[str, int]] = []  # (url, priority)

        for match in link_pattern.finditer(html):
            href = match.group(1)
            text = match.group(2).strip().lower()

            if not href or href.startswith("#") or href.startswith("javascript:"):
                continue

            full_url = urljoin(current_url, href)
            if full_url in visited:
                continue

            # Score by keyword presence
            priority = 0
            for kw in workflow_keywords:
                if kw in text or kw in href.lower():
                    priority += 1

            if priority > 0:
                candidates.append((full_url, priority))

        if not candidates:
            return None

        # Return highest priority link
        candidates.sort(key=lambda c: c[1], reverse=True)
        return candidates[0][0]

    @staticmethod
    def _fill_form_fields(
        fields: Dict[str, str],
        target_config: Dict[str, Any],
    ) -> Dict[str, str]:
        """
        Fill form fields with minimal valid data for workflow traversal.

        Uses the target_config for any pre-configured credentials, otherwise
        generates plausible test data.
        """
        filled: Dict[str, str] = {}
        test_values = target_config.get("test_form_values", {})

        for name, input_type in fields.items():
            # Use configured value if available
            if name in test_values:
                filled[name] = str(test_values[name])
                continue

            # Generate by field name/type
            name_lower = name.lower()
            if "email" in name_lower:
                filled[name] = "test@vext-security.com"
            elif "password" in name_lower or "pass" in name_lower:
                filled[name] = "TestP@ssw0rd123!"
            elif "user" in name_lower or "login" in name_lower:
                filled[name] = "vext_test_user"
            elif "phone" in name_lower or "tel" in name_lower:
                filled[name] = "+15555555555"
            elif "amount" in name_lower or "price" in name_lower:
                filled[name] = "100"
            elif "card" in name_lower or "cc" in name_lower:
                filled[name] = "4111111111111111"
            elif "cvv" in name_lower or "cvc" in name_lower:
                filled[name] = "123"
            elif "zip" in name_lower or "postal" in name_lower:
                filled[name] = "10001"
            elif "name" in name_lower:
                filled[name] = "VEXT Test"
            elif input_type == "hidden":
                # Hidden fields often have preset values; skip filling
                continue
            elif input_type == "checkbox":
                filled[name] = "on"
            elif input_type == "number":
                filled[name] = "1"
            else:
                filled[name] = "test_value"

        return filled

    @staticmethod
    def _infer_token_dependencies(steps: List[WorkflowStep]) -> None:
        """
        Infer token/cookie dependencies between steps.

        If step B requires a cookie that step A sets, mark B as depending on A.
        This is used for precondition bypass detection.
        """
        # Build a map of which steps set which tokens
        token_to_setter: Dict[str, str] = {}
        for step in steps:
            for token in step.sets_tokens:
                token_to_setter[token] = step.step_id

        # For each step, check if it uses cookies that were set by prior steps
        # We infer required tokens from the happy-path execution:
        # if a step appears after a token-setting step, it likely requires that token
        seen_tokens: Set[str] = set()
        for step in steps:
            # Any token that has been set before this step is a potential requirement
            step.requires_tokens = [
                t for t in seen_tokens
                if t not in step.sets_tokens  # don't require your own tokens
            ]
            for t in step.sets_tokens:
                seen_tokens.add(t)
