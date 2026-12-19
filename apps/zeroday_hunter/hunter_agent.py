"""Zero-Day Hunter Agent — hypothesis-driven hunting with Claude Opus 4.6.

Key differences from standard agent:
1. Uses Claude Opus 4.6 exclusively (deep reasoning for logic bugs)
2. Hypothesis-driven: every action justified by a falsifiable hypothesis
3. Cross-target pattern library: patterns from Target A inform Target B
4. Hunt cycles (~2 hours per target) instead of open-ended run_forever()
5. Publishes generalized patterns to Redis for cross-target transfer
"""
import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)

# Hypothesis generation prompt (Opus reasoning)
HYPOTHESIS_GENERATION_PROMPT = """You are an elite zero-day vulnerability researcher.

Given the recon data below, generate {max_hypotheses} testable hypotheses about potential vulnerabilities in this target.

TARGET: {target_url}
TECHNOLOGIES DETECTED: {technologies}
HUNTING MODE: {hunting_mode}

RECON DATA:
{recon_data}

CROSS-TARGET PATTERNS (confirmed on similar targets):
{pattern_context}

For each hypothesis, provide:
- endpoint: The FULL URL path to test (must exist in recon data)
- vuln_type: Vulnerability class (e.g., idor, auth_bypass, race_condition, mass_assignment, ssrf)
- reasoning: Why you suspect this vulnerability exists based on the recon data
- test_procedure: A SPECIFIC 3-step test plan (see format below)
- severity: Expected severity if confirmed (critical/high/medium/low)

TEST PROCEDURE FORMAT (MANDATORY — vague procedures will be rejected):
Each test_procedure MUST follow this exact format:
"1. SEND: [HTTP method] [full URL] with [exact headers/body/params]. 2. EXPECT: [specific response that CONFIRMS the vuln — status code, body content, header value]. 3. CONTRAST: [what a SAFE response looks like — how to distinguish true positive from false positive]."

EXAMPLE GOOD test_procedure:
"1. SEND: POST /api/v1/users/123/profile with body {{\"role\": \"admin\"}} (where 123 is your own user ID). 2. EXPECT: response contains \"role\": \"admin\" — confirms mass assignment. 3. CONTRAST: if response returns 403 or ignores the role field, NOT vulnerable."

EXAMPLE BAD test_procedure (DO NOT GENERATE):
"Test the endpoint for injection vulnerabilities" — TOO VAGUE, will be auto-rejected.

CRITICAL RULES:
- Every hypothesis MUST be falsifiable — it can be confirmed OR denied by the test
- Focus on LOGIC bugs, not scanner-detectable issues (no XSS/SQLi unless novel)
- For zd_supply_chain_hunter: focus on dependency manifests (package.json, requirements.txt, go.mod), package names that may be claimable on public registries, pinned versions with known CVEs, build pipeline configs (.github/workflows), and smart contract dependency versions
- For zd_rce_hunter: focus on deserialization endpoints (file upload, API accepting serialized data), template rendering pages (user-controlled content in rendered output), eval/exec sinks (calculators, formula processors, query builders), and command injection points (filename params, URL fetch endpoints, PDF generators)
- Prioritize by severity × testability
- Only target endpoints visible in the recon data
- If you cannot specify an EXACT payload for a hypothesis, DO NOT include it

Return ONLY valid JSON:
{{"hypotheses": [
  {{"endpoint": "/api/users/{{id}}", "vuln_type": "idor", "reasoning": "User ID in URL path suggests direct object reference", "test_procedure": "1. SEND: GET /api/users/999 with your auth token. 2. EXPECT: 200 with another user's data — confirms IDOR. 3. CONTRAST: 403 or empty response means access control works.", "severity": "high"}},
  ...
]}}"""

# Hypothesis test prompt (evaluates test results)
HYPOTHESIS_TEST_PROMPT = """You are testing a vulnerability hypothesis.

HYPOTHESIS:
- Endpoint: {endpoint}
- Vulnerability type: {vuln_type}
- Reasoning: {reasoning}
- Test procedure: {test_procedure}

TEST RESULTS:
{test_output}

Based on the test results, determine the verdict:

- CONFIRMED: Clear evidence the vulnerability exists (different data for different users, bypass works, etc.)
- DENIED: The application is NOT vulnerable to this specific attack (proper access control, input validation, etc.)
- INCONCLUSIVE: Can't determine from these results — need a different test approach

If CONFIRMED, provide:
- proof: A concise description of the proof of exploitation
- severity: Actual severity based on impact (critical/high/medium/low)
- finding_title: A professional finding title for the bug bounty report

Return ONLY valid JSON:
{{"verdict": "CONFIRMED|DENIED|INCONCLUSIVE", "proof": "...", "severity": "...", "finding_title": "...", "explanation": "..."}}"""


@dataclass
class Hypothesis:
    """A testable hypothesis about a potential vulnerability."""

    id: str = ""
    target_endpoint: str = ""
    vuln_type: str = ""
    reasoning: str = ""
    test_procedure: str = ""
    severity: str = "medium"
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    status: str = "pending"  # pending, confirmed, denied, inconclusive, abandoned
    proof: str = ""
    finding_title: str = ""
    from_pattern: bool = False
    pattern_hash: str = ""
    created_at: float = 0.0
    resolved_at: float = 0.0
    hunting_mode: str = ""

    @property
    def is_chain(self) -> bool:
        """Whether this hypothesis describes a multi-step attack chain."""
        return "_to_" in self.vuln_type or self.hunting_mode == "zd_chain_hunter"

    def __post_init__(self):
        if not self.id:
            self.id = uuid4().hex[:12]
        if not self.created_at:
            self.created_at = time.time()


class ZeroDayHunterAgent:
    """Continuous zero-day hunter with Opus brain and hypothesis-driven testing.

    4-phase hunt cycle:
        Phase 1: Recon — browser + CLI mapping of target application
        Phase 2: Hypothesis generation — Opus generates falsifiable hypotheses
        Phase 3: Systematic testing — test each hypothesis with browser/CLI
        Phase 4: Pattern publishing — generalize confirmed findings for cross-target use
    """

    def __init__(
        self,
        hunter_id: str,
        redis_url: str,
        api_base_url: str,
        llm_provider,
        pattern_library,
    ):
        self.hunter_id = hunter_id
        self.redis_url = redis_url
        self.api_base_url = api_base_url
        self.llm = llm_provider
        self.pattern_library = pattern_library

        self._hypotheses: List[Hypothesis] = []
        self._hunt_start: float = 0
        self._max_hunt_duration_min = int(os.getenv("ZERODAY_TARGET_ROTATION_MIN", "120"))
        self._max_hypotheses = int(os.getenv("ZERODAY_MAX_HYPOTHESES_PER_CYCLE", "20"))
        self._findings_submitted: int = 0
        self._bounty_gate_accepted: list = []  # findings that passed bounty gate

    async def hunt_cycle(
        self,
        target: Dict[str, Any],
        hunting_mode: str,
    ) -> Dict[str, Any]:
        """Execute one hypothesis-driven hunting cycle on a target.

        Returns summary dict with hunt results for DB persistence and Slack.
        """
        self._hunt_start = time.time()
        self._hypotheses = []
        self._findings_submitted = 0
        self._bounty_gate_accepted = []
        hunt_id = uuid4().hex[:12]

        project_id = target.get("project_id", "")
        project_name = target.get("project_name", "")
        target_url = target.get("target_url", "")
        scope = target.get("scope", {})

        logger.info(
            "=== HUNT CYCLE START === hunter=%s target=%s mode=%s hunt_id=%s",
            self.hunter_id, target_url, hunting_mode, hunt_id,
        )

        # Load cross-target patterns for this tech stack
        technologies = self._detect_technologies(target)
        patterns = self.pattern_library.get_patterns_for_target(technologies)
        pattern_context = self.pattern_library.format_for_prompt(patterns)

        # Build hunting-mode-specific system prompt
        from apps.zeroday_hunter.hunting_specializations import get_hunting_prompt
        hunting_prompt = get_hunting_prompt(hunting_mode, pattern_context)

        # Create agent instance (for browser + CLI tool access)
        agent = await self._create_agent(project_id, hunt_id, scope, hunting_prompt, hunting_mode)
        if not agent:
            return self._build_summary(hunt_id, project_id, project_name, target_url, hunting_mode, technologies)

        try:
            # ---- Phase 1: Recon (20% of time) ----
            recon_data = await self._phase_recon(agent, target_url)

            if self._time_remaining_min() < 10:
                logger.warning("Recon consumed too much time, skipping further phases")
                return self._build_summary(hunt_id, project_id, project_name, target_url, hunting_mode, technologies)

            # ---- Phase 2: Hypothesis Generation (10% of time) ----
            await self._phase_generate_hypotheses(
                target_url, technologies, hunting_mode, pattern_context, recon_data,
            )

            if not self._hypotheses:
                logger.info("No hypotheses generated — ending hunt cycle")
                return self._build_summary(hunt_id, project_id, project_name, target_url, hunting_mode, technologies)

            # ---- Phase 3: Systematic Testing (60% of time) ----
            await self._phase_test_hypotheses(agent, target_url)

            # ---- Phase 4: Pattern Publishing (10% of time) ----
            self._phase_publish_patterns(technologies)

        except Exception as e:
            logger.error("Hunt cycle error: %s", e, exc_info=True)
        finally:
            try:
                await agent._cleanup()
            except Exception:
                pass

        summary = self._build_summary(hunt_id, project_id, project_name, target_url, hunting_mode, technologies)
        logger.info(
            "=== HUNT CYCLE END === hunter=%s target=%s mode=%s duration=%.1fmin "
            "hypotheses=%d confirmed=%d findings=%d",
            self.hunter_id, target_url, hunting_mode,
            summary["duration_min"], summary["hypotheses_tested"],
            summary["hypotheses_confirmed"], summary["findings_submitted"],
        )
        return summary

    # =========================================================================
    # Phase 1: Recon
    # =========================================================================
    async def _phase_recon(self, agent, target_url: str) -> str:
        """Map the target application using browser + CLI tools.

        Returns recon data as a text summary for hypothesis generation.
        """
        logger.info("Phase 1: RECON — mapping %s", target_url)
        recon_parts = []

        # 1a. Browse the main page to discover structure
        try:
            result = await agent._execute_action({
                "action_type": "browser",
                "target": target_url,
                "params": {"action": "navigate", "url": target_url},
                "reasoning": "Map main page structure, forms, links, and API endpoints",
            })
            page_content = result.get("stdout", "") or result.get("page_text", "") or ""
            if page_content:
                recon_parts.append(f"=== MAIN PAGE ===\n{page_content[:3000]}")
        except Exception as e:
            logger.warning("Browser recon failed: %s", e)

        # 1b. Run katana for endpoint discovery
        try:
            result = await agent._execute_action({
                "action_type": "cli_tool",
                "target": "web.crawl",
                "params": {
                    "command_id": "web.crawl",
                    "target_url": target_url,
                    "depth": "2",
                    "max_urls": "100",
                },
                "reasoning": "Crawl target to discover API endpoints, forms, and hidden paths",
            })
            crawl_output = result.get("stdout", "") or ""
            if crawl_output:
                recon_parts.append(f"=== CRAWL RESULTS ===\n{crawl_output[:3000]}")
        except Exception as e:
            logger.warning("Crawl failed: %s", e)

        # 1c. Run httpx for technology fingerprinting
        try:
            result = await agent._execute_action({
                "action_type": "cli_tool",
                "target": "http.probe",
                "params": {
                    "command_id": "http.probe",
                    "target_url": target_url,
                    "tech_detect": "true",
                },
                "reasoning": "Fingerprint technologies, frameworks, headers, and server info",
            })
            probe_output = result.get("stdout", "") or ""
            if probe_output:
                recon_parts.append(f"=== TECH FINGERPRINT ===\n{probe_output[:2000]}")
        except Exception as e:
            logger.warning("HTTP probe failed: %s", e)

        recon_data = "\n\n".join(recon_parts) if recon_parts else f"Target URL: {target_url} (recon tools failed — generate hypotheses from URL and known patterns)"
        logger.info("Phase 1 complete: %d bytes of recon data", len(recon_data))
        return recon_data

    # =========================================================================
    # Phase 2: Hypothesis Generation
    # =========================================================================
    async def _phase_generate_hypotheses(
        self,
        target_url: str,
        technologies: List[str],
        hunting_mode: str,
        pattern_context: str,
        recon_data: str,
    ) -> None:
        """Use Opus to generate falsifiable hypotheses from recon data."""
        logger.info("Phase 2: HYPOTHESIS GENERATION — generating up to %d hypotheses", self._max_hypotheses)

        prompt = HYPOTHESIS_GENERATION_PROMPT.format(
            max_hypotheses=self._max_hypotheses,
            target_url=target_url,
            technologies=", ".join(technologies),
            hunting_mode=hunting_mode,
            recon_data=recon_data[:6000],  # Cap recon data to avoid token limits
            pattern_context=pattern_context[:2000],
        )

        try:
            response = self.llm.chat(
                system_prompt="You are a zero-day vulnerability researcher. Return ONLY valid JSON.",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.4,
            )

            # Parse hypotheses from JSON response
            hypotheses_data = self._parse_json_response(response)
            raw_hypotheses = hypotheses_data.get("hypotheses", [])

            for h_data in raw_hypotheses[:self._max_hypotheses]:
                hypothesis = Hypothesis(
                    target_endpoint=h_data.get("endpoint", ""),
                    vuln_type=h_data.get("vuln_type", "unknown"),
                    reasoning=h_data.get("reasoning", ""),
                    test_procedure=h_data.get("test_procedure", ""),
                    severity=h_data.get("severity", "medium"),
                )
                self._hypotheses.append(hypothesis)

            logger.info("Phase 2 complete: %d hypotheses generated", len(self._hypotheses))

        except Exception as e:
            logger.error("Hypothesis generation failed: %s", e)

    # =========================================================================
    # Phase 3: Systematic Testing
    # =========================================================================
    async def _phase_test_hypotheses(self, agent, target_url: str) -> None:
        """Test each hypothesis using browser + CLI tools."""
        logger.info(
            "Phase 3: TESTING — %d hypotheses, %.0f min remaining",
            len(self._hypotheses), self._time_remaining_min(),
        )

        for i, hypothesis in enumerate(self._hypotheses):
            if self._time_remaining_min() < 5:
                logger.info("Time limit approaching — stopping testing at hypothesis %d/%d", i, len(self._hypotheses))
                for remaining in self._hypotheses[i:]:
                    remaining.status = "abandoned"
                break

            logger.info(
                "Testing hypothesis %d/%d: [%s] %s on %s",
                i + 1, len(self._hypotheses),
                hypothesis.vuln_type, hypothesis.reasoning[:60], hypothesis.target_endpoint,
            )

            try:
                await self._test_single_hypothesis(agent, hypothesis, target_url)
            except Exception as e:
                logger.warning("Hypothesis %s test error: %s", hypothesis.id, e)
                hypothesis.status = "abandoned"

            # Brief pause between hypotheses to avoid rate limiting
            await asyncio.sleep(2)

        tested = [h for h in self._hypotheses if h.status != "pending"]
        confirmed = [h for h in self._hypotheses if h.status == "confirmed"]
        logger.info(
            "Phase 3 complete: %d tested, %d confirmed, %d denied",
            len(tested), len(confirmed),
            len([h for h in self._hypotheses if h.status == "denied"]),
        )

    async def _test_single_hypothesis(self, agent, hypothesis: Hypothesis, target_url: str) -> None:
        """Test a single hypothesis and update its status."""
        # Build the full endpoint URL
        endpoint = hypothesis.target_endpoint
        if endpoint.startswith("/"):
            from urllib.parse import urljoin
            endpoint = urljoin(target_url, endpoint)

        # Execute the test via browser (most hypothesis testing needs interactive HTTP)
        test_output_parts = []

        # Try browser-based testing first (handles cookies, JS, redirects)
        try:
            result = await agent._execute_action({
                "action_type": "browser",
                "target": endpoint,
                "params": {"action": "navigate", "url": endpoint},
                "reasoning": f"Test hypothesis: {hypothesis.vuln_type} — {hypothesis.reasoning[:100]}",
            })
            output = result.get("stdout", "") or result.get("page_text", "") or ""
            status_code = result.get("status_code", "")
            test_output_parts.append(f"Browser response (status={status_code}):\n{output[:2000]}")
        except Exception as e:
            test_output_parts.append(f"Browser test failed: {e}")

        # Also try a direct HTTP probe for header/response analysis
        try:
            result = await agent._execute_action({
                "action_type": "cli_tool",
                "target": "http.probe",
                "params": {
                    "command_id": "http.probe",
                    "target_url": endpoint,
                },
                "reasoning": f"Probe endpoint for {hypothesis.vuln_type} indicators",
            })
            probe_output = result.get("stdout", "") or ""
            if probe_output:
                test_output_parts.append(f"HTTP probe:\n{probe_output[:1500]}")
        except Exception:
            pass

        test_output = "\n\n".join(test_output_parts)

        # Ask Opus to evaluate the test results
        eval_prompt = HYPOTHESIS_TEST_PROMPT.format(
            endpoint=hypothesis.target_endpoint,
            vuln_type=hypothesis.vuln_type,
            reasoning=hypothesis.reasoning,
            test_procedure=hypothesis.test_procedure,
            test_output=test_output[:4000],
        )

        try:
            eval_response = self.llm.chat(
                system_prompt="You are a vulnerability validation expert. Return ONLY valid JSON.",
                messages=[{"role": "user", "content": eval_prompt}],
                temperature=0.1,  # Low temp for deterministic evaluation
            )

            verdict_data = self._parse_json_response(eval_response)
            verdict = verdict_data.get("verdict", "INCONCLUSIVE").upper()

            if verdict == "CONFIRMED":
                hypothesis.status = "confirmed"
                hypothesis.proof = verdict_data.get("proof", "")
                hypothesis.finding_title = verdict_data.get("finding_title", f"{hypothesis.vuln_type} on {hypothesis.target_endpoint}")
                hypothesis.severity = verdict_data.get("severity", hypothesis.severity)
                hypothesis.resolved_at = time.time()
                hypothesis.evidence.append({"test_output": test_output[:2000], "verdict": verdict_data})

                # Record as a potential finding on the agent
                try:
                    if hasattr(agent, "memory"):
                        agent.memory.record_potential_finding(
                            title=hypothesis.finding_title,
                            vulnerability_type=hypothesis.vuln_type,
                            location=hypothesis.target_endpoint,
                            evidence={"proof": hypothesis.proof, "test_output": test_output[:1000]},
                            severity=hypothesis.severity,
                            confidence=0.8,
                        )
                        self._findings_submitted += 1
                        # Track for Slack — bounty gate runs inside agent flush, so
                        # we record here and let the gate filter at notification time
                        self._bounty_gate_accepted.append({
                            "title": hypothesis.finding_title,
                            "severity": hypothesis.severity,
                            "vuln_type": hypothesis.vuln_type,
                            "affected_target": hypothesis.target_endpoint,
                            "description": hypothesis.proof[:300],
                        })
                except Exception as e:
                    logger.warning("Failed to record finding: %s", e)

                logger.info(
                    "CONFIRMED: [%s] %s — %s",
                    hypothesis.severity.upper(), hypothesis.finding_title, hypothesis.proof[:100],
                )
            elif verdict == "DENIED":
                hypothesis.status = "denied"
                hypothesis.resolved_at = time.time()
                logger.info("DENIED: %s on %s", hypothesis.vuln_type, hypothesis.target_endpoint)
            else:
                hypothesis.status = "inconclusive"
                hypothesis.resolved_at = time.time()
                logger.info("INCONCLUSIVE: %s on %s", hypothesis.vuln_type, hypothesis.target_endpoint)

        except Exception as e:
            logger.warning("Hypothesis evaluation failed: %s", e)
            hypothesis.status = "inconclusive"

    # =========================================================================
    # Phase 4: Pattern Publishing
    # =========================================================================
    def _phase_publish_patterns(self, technologies: List[str]) -> None:
        """Generalize confirmed findings into cross-target patterns."""
        confirmed = [h for h in self._hypotheses if h.status == "confirmed"]
        if not confirmed:
            logger.info("Phase 4: No confirmed hypotheses — skipping pattern publishing")
            return

        logger.info("Phase 4: PATTERN PUBLISHING — %d confirmed findings", len(confirmed))

        from apps.zeroday_hunter.pattern_library import ZeroDayPattern

        for hypothesis in confirmed:
            try:
                pattern = ZeroDayPattern(
                    vuln_class=hypothesis.vuln_type,
                    technology_match=",".join(technologies),
                    detection_heuristic=f"Look for {hypothesis.vuln_type} on endpoints matching: {hypothesis.target_endpoint}",
                    test_procedure=hypothesis.test_procedure,
                    sample_payload=hypothesis.proof[:500],
                    severity=hypothesis.severity,
                )
                self.pattern_library.publish_pattern(pattern)
                logger.info("Published pattern: %s (%s)", hypothesis.vuln_type, pattern.technology_match)
            except Exception as e:
                logger.warning("Failed to publish pattern for %s: %s", hypothesis.vuln_type, e)

    # =========================================================================
    # Agent Factory
    # =========================================================================
    async def _create_agent(self, project_id, hunt_id, scope, hunting_prompt, hunting_mode):
        """Create an AutonomousHybridAgent instance for tool access."""
        try:
            from apps.unified_agent.autonomous_agent import AutonomousHybridAgent

            os.environ["AGENT_ZD_HUNTING_MODE"] = hunting_mode
            os.environ["AGENT_ZD_HUNT_ID"] = hunt_id
            os.environ["AUTONOMOUS_MAX_DURATION_MINUTES"] = str(self._max_hunt_duration_min)

            agent = AutonomousHybridAgent(
                program_id=project_id or hunt_id,
                scope=scope,
                llm_provider=self.llm,
                specialty_name="zero_day_hunter",
                run_id=project_id or hunt_id,
                api_base_url=self.api_base_url,
                redis_url=self.redis_url,
            )

            # Inject hunting-mode system prompt
            if agent.specialty:
                try:
                    agent.specialty.system_prompt = hunting_prompt
                except Exception:
                    pass

            return agent
        except Exception as e:
            logger.error("Failed to create agent: %s", e)
            return None

    # =========================================================================
    # Helpers
    # =========================================================================
    def _build_summary(
        self, hunt_id, project_id, project_name, target_url, hunting_mode, technologies,
    ) -> Dict[str, Any]:
        """Build hunt cycle summary dict."""
        return {
            "hunt_id": hunt_id,
            "hunter_id": self.hunter_id,
            "project_id": project_id,
            "program_name": project_name or target_url,
            "target_url": target_url,
            "hunting_mode": hunting_mode,
            "started_at": self._hunt_start,
            "ended_at": time.time(),
            "duration_min": round((time.time() - self._hunt_start) / 60, 1),
            "hypotheses_tested": len([h for h in self._hypotheses if h.status != "pending"]),
            "hypotheses_confirmed": len([h for h in self._hypotheses if h.status == "confirmed"]),
            "findings_submitted": self._findings_submitted,
            "bounty_gate_accepted": self._bounty_gate_accepted,
            "technologies_detected": technologies,
            "patterns_from_library": len([h for h in self._hypotheses if h.from_pattern]),
        }

    def _parse_json_response(self, response: str) -> Dict[str, Any]:
        """Extract JSON from LLM response (handles markdown code blocks)."""
        text = response.strip()

        # Try direct parse first
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Extract from markdown code block
        if "```" in text:
            for block in text.split("```"):
                block = block.strip()
                if block.startswith("json"):
                    block = block[4:].strip()
                try:
                    return json.loads(block)
                except json.JSONDecodeError:
                    continue

        # Try to find JSON object in the response
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end])
            except json.JSONDecodeError:
                pass

        logger.warning("Failed to parse JSON from LLM response: %s...", text[:200])
        return {}

    def _detect_technologies(self, target: Dict[str, Any]) -> List[str]:
        """Extract technology hints from target metadata and scope."""
        technologies = []
        scope = target.get("scope", {})

        for key in ["technologies", "tech_stack", "frameworks"]:
            techs = scope.get(key, [])
            if isinstance(techs, list):
                technologies.extend(t.lower() for t in techs if isinstance(t, str))
            elif isinstance(techs, str):
                technologies.append(techs.lower())

        target_url = target.get("target_url", "").lower()
        url_tech_hints = {
            "wordpress": ["wordpress"], "wp-content": ["wordpress"],
            "drupal": ["drupal"], "joomla": ["joomla"],
            "laravel": ["laravel", "php"], "django": ["django", "python"],
            "rails": ["ruby_on_rails"], "express": ["express", "nodejs"],
            "spring": ["spring_boot", "java"], "graphql": ["graphql"],
            ".php": ["php"], ".aspx": ["aspnet"], ".jsp": ["java"],
        }
        for hint, techs in url_tech_hints.items():
            if hint in target_url:
                technologies.extend(techs)

        return list(set(technologies)) or ["generic_web"]

    def _time_remaining_min(self) -> float:
        """Minutes remaining in this hunt cycle."""
        elapsed = (time.time() - self._hunt_start) / 60
        return max(0, self._max_hunt_duration_min - elapsed)

    async def persist_hunt_to_db(self, summary: Dict[str, Any], db_session) -> None:
        """Persist hunt session and hypotheses to the database."""
        from sqlalchemy import text as sa_text
        from datetime import datetime, timezone

        try:
            hunt_id = uuid4()
            db_session.execute(sa_text("""
                INSERT INTO zeroday_hunts (id, hunter_id, project_id, target_url, hunting_mode,
                    started_at, ended_at, hypotheses_tested, hypotheses_confirmed,
                    patterns_discovered, findings_submitted, technologies_detected, summary)
                VALUES (:id, :hunter_id, :project_id, :target_url, :hunting_mode,
                    :started_at, :ended_at, :hypotheses_tested, :hypotheses_confirmed,
                    :patterns_discovered, :findings_submitted, :technologies, :summary)
            """), {
                "id": str(hunt_id),
                "hunter_id": summary["hunter_id"],
                "project_id": summary.get("project_id") or None,
                "target_url": summary["target_url"],
                "hunting_mode": summary["hunting_mode"],
                "started_at": datetime.fromtimestamp(summary["started_at"], tz=timezone.utc),
                "ended_at": datetime.fromtimestamp(summary["ended_at"], tz=timezone.utc),
                "hypotheses_tested": summary["hypotheses_tested"],
                "hypotheses_confirmed": summary["hypotheses_confirmed"],
                "patterns_discovered": len([h for h in self._hypotheses if h.status == "confirmed"]),
                "findings_submitted": summary["findings_submitted"],
                "technologies": json.dumps(summary.get("technologies_detected", [])),
                "summary": json.dumps(summary),
            })

            # Also persist individual hypotheses
            for h in self._hypotheses:
                if h.status == "pending":
                    continue
                try:
                    db_session.execute(sa_text("""
                        INSERT INTO zeroday_hypotheses (id, hunt_id, target_endpoint, vuln_type,
                            reasoning, status, proof, from_pattern, created_at)
                        VALUES (:id, :hunt_id, :endpoint, :vuln_type, :reasoning, :status,
                            :proof, :from_pattern, :created_at)
                    """), {
                        "id": str(uuid4()),
                        "hunt_id": str(hunt_id),
                        "endpoint": h.target_endpoint,
                        "vuln_type": h.vuln_type,
                        "reasoning": h.reasoning[:500],
                        "status": h.status,
                        "proof": h.proof[:500] if h.proof else None,
                        "from_pattern": h.from_pattern,
                        "created_at": datetime.fromtimestamp(h.created_at, tz=timezone.utc),
                    })
                except Exception as e:
                    logger.warning("Failed to persist hypothesis %s: %s", h.id, e)

            db_session.commit()
            logger.info("Hunt %s persisted to DB (%d hypotheses)", hunt_id, len(self._hypotheses))
        except Exception as e:
            logger.warning("Failed to persist hunt to DB: %s", e)
            try:
                db_session.rollback()
            except Exception:
                pass
